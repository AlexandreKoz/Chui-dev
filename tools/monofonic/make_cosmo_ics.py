#!/usr/bin/env python3
"""Make initial conditions for a periodic cosmological gas deck with monofonIC.

CHUI's fixed-grid hydro needs one gas cell on every site of a Cartesian lattice.
monofonIC can give the gas as grid fields (``generic`` output, Eulerian) and the
dark matter as particles (``gadget_hdf5_double``), so it is run twice with the
same seed and the two results are joined into one GADGET-style HDF5 file with
lengths in kpc, masses in Msun and ``velocity = u_peculiar / sqrt(a)`` in km/s,
which is what the decks' ``gadget_arepo_bridge_v1`` settings declare.
"""
from __future__ import annotations

import argparse
import configparser
import math
import subprocess
from pathlib import Path

import h5py
import numpy as np

MONOFONIC_REVISION = "31df2a4"
MPC_SI = 3.0856775814913673e22
MSUN_SI = 1.98847e30
G_SI = 6.67430e-11
BOLTZMANN_SI = 1.380649e-23
PROTON_MASS_SI = 1.67262192369e-27
# Neutral primordial gas, hydrogen mass fraction about 0.76.
MEAN_MOLECULAR_WEIGHT = 1.22
GAMMA = 5.0 / 3.0


def read_deck(path: Path) -> dict[str, float]:
    """Return the values of a .param.txt deck that the initial conditions depend on."""
    parser = configparser.ConfigParser(inline_comment_prefixes=("#",), strict=True)
    # Decks have keys ahead of the first section header.
    parser.read_string("[__top__]\n" + path.read_text(encoding="utf-8"))
    cosmology = parser["cosmology"]
    number, unit = cosmology["box_size"].split()
    if unit != "mpc":
        raise ValueError(f"box_size must be given in mpc, got {unit!r}")
    if not parser.has_option("numerics", "a_begin"):
        raise ValueError("the deck must set numerics.a_begin")
    values = {key: float(cosmology[key]) for key in (
        "omega_matter", "omega_lambda", "omega_baryon", "hubble_param", "sigma8", "scalar_index_ns")}
    values["box_mpc"] = float(number)
    values["a_begin"] = parser.getfloat("numerics", "a_begin")
    return values


def monofonic_config(deck: dict[str, float], grid: int, seed: int, *, gas_fields: bool) -> str:
    """Return the monofonIC input. Both runs differ only in the [output] section."""
    output = ("format = generic\ngeneric_out_eulerian = yes\nfilename = gas.hdf5" if gas_fields
              else "format = gadget_hdf5_double\nfilename = dm.hdf5\nUseLongids = yes")
    h = deck["hubble_param"]
    return f"""[setup]
GridRes = {grid}
BoxLength = {deck["box_mpc"] * h!r}
zstart = {1.0 / deck["a_begin"] - 1.0!r}
LPTorder = 2
DoBaryons = yes
DoBaryonVrel = no
DoFixing = no
DoInversion = no
ParticleLoad = sc

[cosmology]
ParameterSet = none
Omega_m = {deck["omega_matter"]!r}
Omega_b = {deck["omega_baryon"]!r}
Omega_L = {deck["omega_lambda"]!r}
H0 = {100.0 * h!r}
n_s = {deck["scalar_index_ns"]!r}
sigma_8 = {deck["sigma8"]!r}
Tcmb = 2.7255
YHe = 0.245
ZeroRadiation = true
m_nu1 = 0.0
m_nu2 = 0.0
m_nu3 = 0.0
transfer = eisenstein

[random]
generator = NGENIC
seed = {seed}

[execution]
NumThreads = 4

[output]
{output}
"""


def gas_internal_energy(temperature_k: float) -> float:
    """Specific internal energy in (km/s)^2 of neutral primordial gas."""
    return (BOLTZMANN_SI * temperature_k /
            ((GAMMA - 1.0) * MEAN_MOLECULAR_WEIGHT * PROTON_MASS_SI)) / 1.0e6


def combine(deck: dict[str, float], dm_path: Path, gas_path: Path, output_path: Path,
            temperature_k: float, provenance: dict[str, str] | None = None) -> None:
    """Join the monofonIC particle file and grid-field file into one CHUI input."""
    h = deck["hubble_param"]
    a = deck["a_begin"]
    box_kpc = 1000.0 * deck["box_mpc"]
    with h5py.File(gas_path, "r") as gas:
        delta = gas["BA_delta"][()]
        # monofonIC divides grid velocities by the box length and leaves the
        # GADGET factor boxlen / sqrt(a) (boxlen in Mpc/h) to the output plugin.
        velocity_scale = deck["box_mpc"] * h / math.sqrt(a)
        gas_velocity = [gas[f"BA_v{axis}"][()] * velocity_scale for axis in "xyz"]
    grid = delta.shape[0]
    if delta.shape != (grid, grid, grid):
        raise ValueError(f"gas fields must be cubic, got {delta.shape}")
    if not np.all(delta > -1.0):
        raise ValueError("monofonIC gave a non-positive gas density")
    cells = grid**3
    spacing = box_kpc / grid

    with h5py.File(dm_path, "r") as dm:
        # The gas fields are sampled on the points i * spacing. monofonIC writes the
        # particles on those points as PartType1 and a second set, displaced by the
        # same fields, half a cell away as PartType0. Use the second set: particles
        # on gas cell centres would give gravity pairs at zero separation. Cell
        # centres are at (i + 1/2) * spacing here, so both move by half a cell.
        # monofonIC positions are in Mpc/h.
        dm_position = np.mod(dm["PartType0/Coordinates"][()] * (1000.0 / h) + 0.5 * spacing, box_kpc)
        dm_velocity = dm["PartType0/Velocities"][()]
    if len(dm_position) != cells:
        raise ValueError(f"expected {cells} dark-matter particles, got {len(dm_position)}")

    hubble_si = 100.0e3 * h / MPC_SI
    critical_density = 3.0 * hubble_si**2 / (8.0 * math.pi * G_SI)
    box_mass = critical_density * (deck["box_mpc"] * MPC_SI) ** 3 / MSUN_SI
    baryon_mass = box_mass * deck["omega_baryon"]
    cell_mass = baryon_mass / cells * (1.0 + delta)
    dm_mass = box_mass * (deck["omega_matter"] - deck["omega_baryon"]) / cells

    # CHUI reads the lattice in any order; write x changing fastest.
    def x_fastest(field: np.ndarray) -> np.ndarray:
        return field.transpose(2, 1, 0).reshape(cells)

    centres = (np.arange(grid) + 0.5) * spacing
    z, y, x = np.meshgrid(centres, centres, centres, indexing="ij")
    with h5py.File(output_path, "w") as out:
        header = out.create_group("Header").attrs
        counts = np.array([cells, cells, 0, 0, 0, 0], dtype=np.uint64)
        header["NumPart_ThisFile"] = counts
        header["NumPart_Total"] = counts
        header["MassTable"] = np.zeros(6)
        header["Time"] = a
        header["Redshift"] = 1.0 / a - 1.0
        header["BoxSize"] = box_kpc
        header["NumFilesPerSnapshot"] = 1
        header["Omega0"] = deck["omega_matter"]
        header["OmegaLambda"] = deck["omega_lambda"]
        header["HubbleParam"] = h
        record = out.create_group("InitialConditionSource").attrs
        for key, value in (provenance or {}).items():
            record[key] = value
        part0 = out.create_group("PartType0")
        part0["Coordinates"] = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        part0["Velocities"] = np.stack([x_fastest(v) for v in gas_velocity], axis=1)
        part0["ParticleIDs"] = np.arange(cells + 1, 2 * cells + 1, dtype=np.uint64)
        part0["Masses"] = x_fastest(cell_mass)
        part0["Density"] = x_fastest(cell_mass) / spacing**3
        part0["InternalEnergy"] = np.full(cells, gas_internal_energy(temperature_k))
        part1 = out.create_group("PartType1")
        part1["Coordinates"] = dm_position
        part1["Velocities"] = dm_velocity
        part1["ParticleIDs"] = np.arange(1, cells + 1, dtype=np.uint64)
        part1["Masses"] = np.full(cells, dm_mass)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--monofonic", required=True, type=Path, help="monofonIC executable")
    parser.add_argument("--monofonic-source", required=True, type=Path,
                        help=f"git checkout the executable was built from, at {MONOFONIC_REVISION}")
    parser.add_argument("--deck", required=True, type=Path, help=".param.txt deck to match")
    parser.add_argument("--work-dir", required=True, type=Path,
                        help="directory for monofonIC configs, logs and output (keep it outside the repository)")
    parser.add_argument("--output", type=Path, help="default: <work-dir>/cosmo_cube_ics.hdf5")
    parser.add_argument("--grid", type=int, default=64, help="cells and particles per axis")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--temperature", type=float, default=12.0, help="uniform gas temperature in K")
    args = parser.parse_args()

    revision = subprocess.run(["git", "-C", str(args.monofonic_source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    if not revision.startswith(MONOFONIC_REVISION):
        raise SystemExit(f"monofonIC source is at {revision}, not the pinned {MONOFONIC_REVISION}")
    deck = read_deck(args.deck)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    executable = args.monofonic.resolve()
    for name, gas_fields in (("dm", False), ("gas", True)):
        (args.work_dir / f"{name}.conf").write_text(
            monofonic_config(deck, args.grid, args.seed, gas_fields=gas_fields), encoding="utf-8")
        with open(args.work_dir / f"{name}.log", "w", encoding="utf-8") as log:
            subprocess.run([str(executable), f"{name}.conf"], cwd=args.work_dir, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    output = args.output or args.work_dir / "cosmo_cube_ics.hdf5"
    combine(deck, args.work_dir / "dm.hdf5", args.work_dir / "gas.hdf5", output, args.temperature, {
        "monofonic_revision": revision, "seed": str(args.seed), "gas_temperature_k": str(args.temperature),
        "dm_config": (args.work_dir / "dm.conf").read_text(encoding="utf-8"),
        "gas_config": (args.work_dir / "gas.conf").read_text(encoding="utf-8")})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
