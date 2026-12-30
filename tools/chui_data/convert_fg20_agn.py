#!/usr/bin/env python3
"""Build the CHUI AGN source spectrum from the FG20 intrinsic quasar prescription (order C12).

Faucher-Giguere (2020, MNRAS 493, 1614) section on the AGN template:
  lambda >= 912 A : Krawczyk et al. (2013, ApJS 206, 4) mean quasar SED
                    (machine-readable Table 2, column "All");
  600-912 A       : F_nu ~ nu^-1.7 (Lusso et al. 2015);
  > 0.5 keV       : photon index 1.8, cut-off 300 keV;
  600 A - 0.5 keV : one power law joining the two;
  X-ray amplitude : alpha_OX at L_B = 10^43.3 erg/s. FG20 prints no
                    coefficients and says it follows Shen et al. (2020), who
                    use Steffen et al. (2006): log L_2keV = 0.721 log L_2500 + 4.531.
FG20's X-ray reflection component only matters above the upper limit used here.
The table spans 1 micron to 2 keV (Krawczyk's L_disk range, without dust
re-emission or hard X-rays); CHUI takes each radiation group's share of the
whole table. Obscuration is not included: this is the intrinsic source.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

CONVERTER = "chui_fg20_agn_converter_v1"
C_A_S = 2.99792458e18
H_EV_S = 4.135667696e-15
EUV_INDEX = -1.7
XRAY_PHOTON_INDEX = 1.8
XRAY_CUTOFF_EV = 3.0e5
AOX_SLOPE, AOX_INTERCEPT = 0.721, 4.531
LOG_L_B = 43.3
LOWER_A = 1.0e4
UPPER_EV = 2.0e3


def read_mean_sed(path: Path):
    """(log10 nu [Hz], log10 nu L_nu [erg/s]) of the all-quasar mean."""
    lines = path.read_text(encoding="ascii").splitlines()
    start = max(i for i, line in enumerate(lines) if line.startswith("-----")) + 1
    rows = [(float(line[0:5]), float(line[6:12])) for line in lines[start:] if line[6:12].strip()]
    log_nu, log_nl = map(np.array, zip(*rows))
    if log_nu.size < 100 or not np.all(np.diff(log_nu) > 0.0):
        raise SystemExit("unexpected mean SED table")
    return log_nu, log_nl


def build_spectrum(log_nu, log_nl):
    """Return (energy_eV, L_nu in erg/s/Hz) on a strictly increasing grid."""
    def lg(wavelength_a):
        return np.log10(C_A_S / wavelength_a)

    def lg_ev(energy_ev):
        return np.log10(energy_ev / H_EV_S)

    def template(x):
        return 10.0 ** np.interp(x, log_nu, log_nl) / 10.0 ** x

    x_low, x912, x600, x05, x2, x_high = lg(LOWER_A), lg(912.0), lg(600.0), lg_ev(500.0), lg_ev(2000.0), lg_ev(UPPER_EV)
    if x_low < log_nu[0] or x912 > log_nu[-1]:
        raise SystemExit("mean SED does not cover 1 micron to 912 A")
    scale = (10.0 ** LOG_L_B / 10.0 ** lg(4400.0)) / template(lg(4400.0))
    l2500 = template(lg(2500.0)) * scale
    l2kev = 10.0 ** (AOX_SLOPE * np.log10(l2500) + AOX_INTERCEPT)
    l912 = template(x912) * scale
    l600 = l912 * 10.0 ** (EUV_INDEX * (x600 - x912))

    def xray(x):
        energy = H_EV_S * 10.0 ** x
        return l2kev * (energy / 2000.0) ** (1.0 - XRAY_PHOTON_INDEX) * np.exp(-(energy - 2000.0) / XRAY_CUTOFF_EV)

    bridge = np.log10(xray(x05) / l600) / (x05 - x600)

    # Template nodes and the two joins are exact for log-log interpolation; the
    # cut-off power law is sampled finely.
    x = np.concatenate(([x_low], log_nu[(log_nu > x_low) & (log_nu < x912)], [x912, x600],
                        np.linspace(x05, x_high, 241)))
    l_nu = np.where(x <= x912, template(x) * scale,
                    np.where(x <= x600, l912 * 10.0 ** (EUV_INDEX * (x - x912)),
                             np.where(x < x05, l600 * 10.0 ** (bridge * (x - x600)), xray(x))))
    energy = H_EV_S * 10.0 ** x
    return energy, l_nu


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mean-sed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source_sha = hashlib.sha256(args.mean_sed.read_bytes()).hexdigest()
    energy, l_nu = build_spectrum(*read_mean_sed(args.mean_sed))
    lines = [
        "# schema: chui_agn_sed_table_v1",
        f"# source: FG20 intrinsic AGN prescription on the Krawczyk et al. 2013 mean SED (sha256 {source_sha}), {CONVERTER}",
        "# range: 1 micron to 2 keV; L_B = 10^43.3 erg/s sets alpha_OX (Steffen et al. 2006)",
        "# columns: energy_eV L_nu (erg/s/Hz at L_B; CHUI uses the shape only)",
    ]
    lines += [f"{e:.10e} {v:.10e}" for e, v in zip(energy, l_nu)]
    args.output.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(args.output, hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
