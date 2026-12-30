#!/usr/bin/env python3
"""Convert BPASS v2.2.1 SSP spectra to the CHUI stellar source tables (order C12).

Input: SSP_Spectra_BPASSv2.2.1_bin-imf_chab100.hdf5 from
https://zenodo.org/records/6338460 (spectra in Lsun/Hz per Msun formed).

Writes two files:
  * chui_ssp_group_luminosity_v1: luminosity and photon rate per Msun of birth
    mass in the ionizing3 groups, by age and metallicity;
  * chui_ssp_sed_table_v1: one spectral shape, Z = 0.002 after 300 Myr of
    steady star formation, used for the within-group constants.

Owner settings (2026-12-29): ages 0 to 1 Myr use the 1 Myr values; the top
group edge is 100 eV. The runtime (not this converter) maps Z < 1e-5 to 1e-5.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

CONVERTER = "chui_bpass_ssp_converter_v1"
C_M_S = 299792458.0
H_J_S = 6.62607015e-34
EV_J = 1.602176634e-19
LSUN_W = 3.827e26  # the source file's own spectra unitsInSI
ERG_PER_J = 1.0e7
# Edges of the CHUI ionizing3 profile (radiation_spectrum.hpp) with the top edge.
EDGES_EV = (13.598434, 24.587389, 54.417765, 100.0)
# BPASS v2.2 metallicity grid (mass fraction). The file stores log10(Z/0.020).
METALLICITIES = (1e-5, 1e-4, 1e-3, 0.002, 0.003, 0.004, 0.006, 0.008, 0.010, 0.014, 0.020, 0.030, 0.040)
SED_METALLICITY = 0.002
SED_STAR_FORMATION_YR = 3.0e8
SED_ENERGY_RANGE_EV = (10.0, 110.0)


def read_bpass(path: Path):
    with h5py.File(path, "r") as f:
        wavelength_a = f["wavelengths"][:]
        age_yr = f["ages"][:] * 1.0e9
        log_z = f["metallicities"][:]
        spectra = f["spectra"][:]
        if f["spectra"].attrs["units"].decode() != "L\u2609/Hz" or f["ages"].attrs["units"].decode() != "Gigayears":
            raise SystemExit("unexpected units in the source file")
    z = 0.020 * 10.0 ** log_z
    if z.shape != (len(METALLICITIES),) or not np.allclose(z, METALLICITIES, rtol=1e-5, atol=0.0):
        raise SystemExit(f"unexpected metallicity grid {z}")
    if spectra.shape != (z.size, age_yr.size, wavelength_a.size):
        raise SystemExit("spectra shape does not match its axes")
    if not (np.all(np.diff(wavelength_a) > 0.0) and np.all(np.diff(age_yr) > 0.0)):
        raise SystemExit("wavelengths and ages must ascend")
    if not (np.isclose(age_yr[0], 1.0e6, rtol=1e-6) and np.all(np.isfinite(spectra)) and np.all(spectra >= 0.0)):
        raise SystemExit("unexpected first age or non-finite/negative spectra")
    return wavelength_a, age_yr, spectra


def band_rates(wavelength_a, l_nu, lower_ev, upper_ev):
    """(erg/s, photons/s) of L_nu [Lsun/Hz] between two photon energies; last axis is wavelength."""
    hc_ev_a = H_J_S * C_M_S / EV_J * 1.0e10
    lo, hi = hc_ev_a / upper_ev, hc_ev_a / lower_ev
    if lo < wavelength_a[0] or hi > wavelength_a[-1]:
        raise SystemExit("band outside the source wavelength range")
    # L_lambda per Angstrom is linear between samples, with the band edges added.
    l_lambda = l_nu * LSUN_W * C_M_S / (wavelength_a * 1.0e-10) ** 2 * 1.0e-10
    inside = (wavelength_a > lo) & (wavelength_a < hi)
    nodes = np.concatenate(([lo], wavelength_a[inside], [hi]))

    def at(x):
        i = int(np.searchsorted(wavelength_a, x, side="right")) - 1
        i = min(max(i, 0), wavelength_a.size - 2)
        t = (x - wavelength_a[i]) / (wavelength_a[i + 1] - wavelength_a[i])
        return (1.0 - t) * l_lambda[..., i] + t * l_lambda[..., i + 1]

    values = np.concatenate((at(lo)[..., None], l_lambda[..., inside], at(hi)[..., None]), axis=-1)
    photon_energy_j = H_J_S * C_M_S / (nodes * 1.0e-10)
    watts = np.trapezoid(values, nodes, axis=-1)
    photons = np.trapezoid(values / photon_energy_j, nodes, axis=-1)
    return watts * ERG_PER_J, photons


def steady_star_formation_shape(age_yr, ssp, duration_yr):
    """Mean SSP spectrum over ages [0, duration]; linear in age, held at the first node below it."""
    nodes = np.concatenate(([0.0], age_yr[age_yr < duration_yr], [duration_yr]))
    values = np.array([[np.interp(t, age_yr, ssp[:, i]) for i in range(ssp.shape[1])] for t in nodes])
    return np.trapezoid(values, nodes, axis=0) / duration_yr


def write_luminosity(path: Path, wavelength_a, age_yr, spectra, source: str) -> None:
    rates = [band_rates(wavelength_a, spectra, EDGES_EV[g], EDGES_EV[g + 1]) for g in range(3)]
    ages = np.concatenate(([0.0], age_yr))
    lines = [
        "# schema: chui_ssp_group_luminosity_v1",
        f"# source: {source}",
        "# imf: BPASS imf_chab100 (Chabrier 2003, upper mass 100 Msun)",
        "# group_edges_ev: " + ", ".join(repr(e) for e in EDGES_EV),
        "# metallicities: " + ", ".join(repr(z) for z in METALLICITIES),
        "# ages_below_first_node: 0 to 1 Myr use the 1 Myr values (owner setting 2026-12-29)",
        "# columns: age_yr metallicity group L_erg_s_per_msun Q_photons_s_per_msun",
    ]
    for ia, age in enumerate(ages):
        source_age = max(ia - 1, 0)
        for iz, z in enumerate(METALLICITIES):
            for g in range(3):
                lines.append(f"{age:.10g} {z!r} {g} {rates[g][0][iz, source_age]:.10e} {rates[g][1][iz, source_age]:.10e}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_sed(path: Path, wavelength_a, age_yr, spectra, source: str) -> None:
    hc_ev_a = H_J_S * C_M_S / EV_J * 1.0e10
    keep = (wavelength_a >= hc_ev_a / SED_ENERGY_RANGE_EV[1]) & (wavelength_a <= hc_ev_a / SED_ENERGY_RANGE_EV[0])
    iz = METALLICITIES.index(SED_METALLICITY)
    shape = steady_star_formation_shape(age_yr, spectra[iz][:, keep], SED_STAR_FORMATION_YR)
    energy = hc_ev_a / wavelength_a[keep]
    order = np.argsort(energy)
    lines = [
        "# schema: chui_ssp_sed_table_v1",
        f"# source: {source}",
        "# shape: Z = 0.002, 300 Myr of steady star formation (owner setting 2026-12-29)",
        "# columns: energy_eV L_nu (relative units)",
    ]
    lines += [f"{energy[i]:.10e} {shape[i]:.10e}" for i in order]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--luminosity-output", type=Path, required=True)
    parser.add_argument("--sed-output", type=Path, required=True)
    args = parser.parse_args(argv)
    digest = hashlib.sha256()
    with args.input.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    source = (f"BPASS v2.2.1 binaries (Eldridge et al. 2017; Stanway & Eldridge 2018), zenodo.org/records/6338460, "
              f"source sha256 {digest.hexdigest()}, {CONVERTER}")
    wavelength_a, age_yr, spectra = read_bpass(args.input)
    write_luminosity(args.luminosity_output, wavelength_a, age_yr, spectra, source)
    write_sed(args.sed_output, wavelength_a, age_yr, spectra, source)
    for path in (args.luminosity_output, args.sed_output):
        print(path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
