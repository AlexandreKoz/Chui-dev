#!/usr/bin/env python3
"""Sightline and map products across `chui run DECK --resume PATH` (EXP-S03-a).

The lifecycle observables inputs (an AMR gas box) are turned into a comoving
periodic run, which the Lyman alpha forest and HI cube need, with every product
on. It is run straight through the command for two steps (it refines at step 2),
then resumed from the step-1 checkpoint in a second directory. The resumed step
must publish the same FITS data and checkpoint datasets as the straight run,
with every patch refined. On 2 and 4 ranks every product must also agree with a
one-rank run to the round-off of the reduction order. This checks the product
path, not the physics of a 2 pc box.

The gas and dark matter are diluted by 1e-18, so that the neutral box transmits
some Lyman alpha flux and the forest is not zero everywhere. Sightlines run along
x, the direction of the flow, plus a bulk 0.5 km/s, so the kinetic SZ sum is not
a cancelled round-off. At the deck's own density (about 3e9 hydrogen atoms per
cm^3) the gas energy differs by 1.6e-4 between rank counts after one step with
cooling on (1e-12 with it off); that is outside this test.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_command_resume import datasets, import_error, require  # noqa: E402

if import_error is None:
    import h5py
    import numpy


# The one value the photon and neutrino background fixes for a closed universe.
OMEGA_LAMBDA = "0.68994604366451362"
SCALE_FACTOR = 0.5
DILUTION = 1.0e-18


def cosmological_deck(text: str, ranks: int) -> str:
    def sub(pattern: str, replacement: str) -> None:
        nonlocal text
        text, count = re.subn(pattern, replacement, text)
        require(count == 1, f"the deck holds one line matching {pattern}")

    sub(r"(?m)^mode = isolated_galaxy$", "mode = cosmo_cube")
    sub(r"(?m)^coordinate_frame = physical$", "coordinate_frame = comoving")
    sub(r"(?m)^hydro_boundary = open$", "hydro_boundary = periodic")
    sub(r"(?m)^gravity_boundary = .*$", "gravity_boundary = periodic")
    sub(r"(?m)^box_size = 0.002 kpc$",
        "box_size = 0.002 kpc\nradiation_background = photons_neutrinos\nt_cmb0_k = 2.7255\n"
        f"omega_matter = 0.31\nomega_lambda = {OMEGA_LAMBDA}\nhubble_param = 0.677")
    sub(r"(?m)^time_begin_code = .*$", f"a_begin = {SCALE_FACTOR}")
    sub(r"(?m)^time_end_code = .*$", "a_end = 0.6")
    sub(r"(?m)^max_global_steps = .*$", "max_global_steps = 2")
    sub(r"(?m)^amr_refine_cell_mass_code = .*$", f"amr_refine_cell_mass_code = {500000.0 * DILUTION}")
    sub(r"(?m)^treepm_pm_grid = 8$", "treepm_pm_grid = 8\ntreepm_rcut_cells = 3.5\ntreepm_asmth_cells = 1.25")
    sub(r"(?m)^mpi_ranks_expected = .*$", f"mpi_ranks_expected = {ranks}")
    sub(r"(?m)^\[observables\]$",
        "[observables]\nlyman_alpha_forest = true\nforest_pixels = 64\nhi_cube = true\nhi_channels = 32\n"
        "hi_velocity_half_width_km_s = 100\nlos_axis = x")
    return text


def data_units(path: Path) -> bytes:
    """The FITS bytes after the primary header, whose cards name the run."""
    raw = path.read_bytes()
    for at in range(0, len(raw), 80):
        if raw[at:at + 8] == b"END     ":
            return raw[(at // 2880 + 1) * 2880:]
    raise AssertionError(f"{path.name}: no END card")


def values(path: Path):
    raw = path.read_bytes()
    bitpix = int(re.search(rb"BITPIX  = +(-?\d+)", raw[:2880]).group(1))
    cards = {raw[at:at + 8].decode().strip(): raw[at + 10:at + 30] for at in range(0, len(raw) - len(data_units(path)), 80)}
    shape = [int(cards[f"NAXIS{axis}"]) for axis in range(1, int(cards["NAXIS"]) + 1)]
    require(bitpix in (-32, -64), f"{path.name}: BITPIX {bitpix}")
    return numpy.frombuffer(data_units(path), dtype=f">f{-bitpix // 8}", count=int(numpy.prod(shape))).astype(float)


def products(root: Path, step: int) -> dict:
    found = {path.name: data_units(path) for path in root.rglob(f"*_step{step}.fits")
             if "staging" not in str(path)}
    require(len(found) == 6 and any("lya_flux" in name for name in found) and any("hi_cube" in name for name in found),
            f"expected the maps, forest and HI products at step {step}, got {sorted(found)}")
    return found


def main() -> int:
    if import_error is not None:
        print(f"skipped: {import_error}")
        return 77
    chui, harness, ranks, inputs = sys.argv[1:5]
    ranks = int(ranks)
    suffix = "hdf5" if ranks == 1 else "complete"
    with tempfile.TemporaryDirectory(prefix="chui_observables_resume_") as temp:
        straight, resumed = Path(temp) / "straight", Path(temp) / "resumed"

        def run(root: Path, extra: list, ranks: int = ranks) -> None:
            root.mkdir()
            shutil.copy(Path(inputs) / "amr_gas_ics.hdf5", root)
            with h5py.File(root / "amr_gas_ics.hdf5", "r+") as file:
                header = file["Header"].attrs
                header["Time"] = SCALE_FACTOR
                header["Redshift"] = 1.0 / SCALE_FACTOR - 1.0
                header["OmegaLambda"] = float(OMEGA_LAMBDA)
                for name in ("PartType0/Masses", "PartType0/Density", "PartType1/Masses"):
                    file[name][...] = file[name][()] * DILUTION
                # A bulk flow along the sightlines, so the kinetic SZ sum does not cancel.
                file["PartType0/Velocities"][:, 0] += 0.5
            deck = (Path(inputs) / "deck.param.txt").read_text()
            (root / "deck.param.txt").write_text(cosmological_deck(deck, ranks))
            command = [sys.executable, chui, "run", "deck.param.txt", "--exe", harness, *extra]
            if ranks > 1:
                command += ["--mpi", str(ranks)]
            done = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            require(done.returncode == 0, f"{command} failed:\n" + done.stdout[-4000:] + done.stderr[-4000:])

        run(straight, [])
        checkpoints = sorted(straight.rglob(f"restart_001.{suffix}"))
        require(len(checkpoints) == 1, f"expected one step-1 checkpoint, got {checkpoints}")
        run(resumed, ["--resume", str(checkpoints[0])])
        if ranks > 1:
            one = Path(temp) / "one_rank"
            run(one, [], ranks=1)
            reference = {path.name: path for path in one.rglob("*_step2.fits") if "staging" not in str(path)}
            ours = {path.name: path for path in straight.rglob("*_step2.fits") if "staging" not in str(path)}
            require(reference.keys() == ours.keys(), "one-rank and split runs publish different products")
            for name, path in reference.items():
                want, have = values(path), values(ours[name])
                peak = numpy.abs(want).max()
                require(peak > 0.0, f"{name}: empty product")
                require(numpy.abs(have - want).max() <= 1.0e-11 * peak,
                        f"{name}: differs from one rank by {numpy.abs(have - want).max() / peak:.3e} of peak")

        require(not list(resumed.rglob("*_step1.fits")), "the resumed run published the step before the restart")
        expected, got = products(straight, 2), products(resumed, 2)
        require(expected.keys() == got.keys(), "product names differ")
        different = [name for name in expected if expected[name] != got[name]]
        require(not different, f"maps differ after resume: {different}")

        pairs = list(zip(sorted(straight.rglob("restart_002*.hdf5")), sorted(resumed.rglob("restart_002*.hdf5"))))
        require(len(pairs) == ranks, f"step-2 checkpoints: {pairs}")
        levels = []  # over all ranks: a rank may own no patch
        for straight_path, resumed_path in pairs:
            a, b = datasets(straight_path), datasets(resumed_path)
            require(a.keys() == b.keys(), f"{resumed_path.name}: datasets differ")
            levels.extend(a["state/patches/level"].tolist())
            differ = [name for name in a if name != "provenance_record" and a[name].tobytes() != b[name].tobytes()]
            require(not differ, f"{resumed_path.name}: {differ}")
        require(bool(levels) and min(levels) >= 1, f"the run did not refine: {levels}")
        print(f"command resume reproduces the maps of an AMR run on {ranks} rank(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
