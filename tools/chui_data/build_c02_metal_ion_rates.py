#!/usr/bin/env python3
"""Rebuild the C02 metal-ion ladder table from its published upstream sources.

Output: chui_metal_ion_rates_v1_C_O_Si_Fe_unverified.txt
(schema chui_metal_ion_rates_v1, SHA-256 633a66ee...2d00; see
tools/chui_data/dataset_registry.json, entry C02_metal_ion_rates_C_O_Si_Fe_unverified).

This script reproduces, byte for byte, the table first assembled on
2026-11-08 by the owner's research package (whose builder was never committed).
It reads only the published files listed in UPSTREAM, each pinned by SHA-256,
and refuses any input whose bytes differ. It never builds or runs CHUI, and it
is not a scientific qualification (the table stays ``verification unverified``).

Sources (all public; redistribution terms in THIRD_PARTY_NOTICES.md):
  * Gnat & Ferland 2012, ApJS 199, 20: ion-by-ion cooling efficiencies, the
    AAS machine-readable tables (datafile1F..) for C, O, Si, Fe.
  * D. A. Verner's atomic-data archive (www.pa.uky.edu/~verner/):
      cfit.dat   Voronov 1997, ADNDT 65, 1 (collisional ionization, thresholds)
      table1.dat Verner & Ferland 1996, ApJS 103, 467 (radiative recombination)
      pl.dat     power-law radiative recombination (Aldrovandi & Pequignot 1973;
                 Shull & van Steenberg 1982; Arnaud & Rothenflug 1985)
      ar1.dat    Arnaud & Raymond 1992, ApJ 398, 394 (Fe radiative recombination)
      hdr.dat    high-temperature dielectronic recombination (same compilation)
      ar2.dat    Arnaud & Raymond 1992 (Fe dielectronic recombination)

Update laws (T in K; u = dE / (k_B T), k_B = 8.617333262145e-5 eV/K, CODATA 2018);
"stage s" is the ion with charge s, N_r = Z - s + 1 is the electron count of the
recombined ion s-1:
  collisional_ionization(s)  = A (1 + P sqrt(u)) u^K exp(-u) / (X + u), 0 if u > 80,
                               0 for the bare nucleus (s = Z)          [cfit.dat]
  recombination(s), s >= 1   = RR + DR; 0 for the neutral atom (s = 0)
    RR: N_r <= 3 or N_r = 11  -> Verner & Ferland
            A / [sqrt(T/T0) (1+sqrt(T/T0))^(1-B) (1+sqrt(T/T1))^(1+B)]  [table1.dat]
        Fe with 4 <= N_r <= 13 -> Ar (T/1e4)^-(a + b log10(T/1e4))      [ar1.dat]
        otherwise              -> A (T/1e4)^-B                          [pl.dat]
        (the fits are selected, never summed)
    DR: Fe -> T^-1.5 sum_i c_i exp(-E_i / k_B T)                         [ar2.dat]
        C, O, Si -> A T^-1.5 exp(-T0/T) (1 + B exp(-T1/T))               [hdr.dat]
        0 for recombination of the bare nucleus and where no fit exists
  cooling(s)                 = log10 of the Gnat & Ferland efficiency, rounded to
                               0.001 dex (the published two-significant-digit
                               values); 0 -> -inf
  ionization_potential(s)    = dE of cfit.dat (Voronov threshold, not NIST)
All rates are written as log10 with 9 decimals ("-inf" for a zero rate); the
temperature grid is log10 of the 189 Gnat & Ferland temperatures (10 decimals).

Usage:
  build_c02_metal_ion_rates.py --gnat-ferland DIR --verner DIR --output FILE
DIR for Gnat & Ferland holds C.txt O.txt Si.txt Fe.txt; DIR for Verner holds
the six .dat files. tools/chui_data/fetch_and_convert.sh downloads both.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

BUILDER_ID = "chui_c02_metal_ion_builder_v1"
EXPECTED_OUTPUT_SHA256 = "633a66ee793e686ff932dd891fb7ac8f1e198924582a7fcf3b57ce5afa6c2d00"
K_BOLTZMANN_EV_PER_K = 8.617333262145e-5

UPSTREAM = {
    "gnat_ferland": {
        "C.txt": "c44bcf1694ec56b10e39c42306667ca30f2fbcd2f77d5c698e7004d2be8f7e53",
        "O.txt": "9281e9c3bed00ea86a3065fcbcd1b9120c191d331dd0f13cb14c8d95f20e3165",
        "Si.txt": "426c7e44d8631fbf9fbe2c5ee89a8153cf89f2f0e8303d48c944995dbce46284",
        "Fe.txt": "8fbab3ff116d05209afab7d3788e89e7ee20ce9825aabf82ecbe03f5ccf57d15",
    },
    "verner": {
        "cfit.dat": "470ea3078c64159eece6a469314dde2356e2d6ccaf618f4eaecb46649d61a5cd",
        "table1.dat": "2382f6896fe58ee1da58c9bd563fd7d02c0d94410dbd4150767eed26a54f5091",
        "pl.dat": "666258903b068ec2d942be7758f5e3d0c2f0207657ec46de38adca65ab8fed79",
        "ar1.dat": "e934f581e8fb28443a2789924bf49bf6d0632c1d8e2ed2ba6059cf3ee2fa0e3c",
        "hdr.dat": "81780904ce47e46856e617c8a0e5d93aee1f7eb6613e508064d803e38a58c26d",
        "ar2.dat": "867c3932bcd0f44bdcea0f5d6b6a0188204386284a916f3909087dde41c303e8",
    },
}

ELEMENTS = (("C", 6), ("O", 8), ("Si", 14), ("Fe", 26))

# Header of the schema-v1 artifact, reproduced verbatim (it is part of the
# SHA-256 identity; "README_C02.md" is the original package's name for
# tools/chui_data/c02_provenance_pt.md).
HEADER = (
    "# CHUI C02 authentic-source composite, UNQUALIFIED research dataset\n"
    "# Elements C/O/Si/Fe; 58 ionic stages; 54 ionization edges; 189 temperatures 1e4 to 1e8 K.\n"
    "# See README_C02.md for scientific limitations, exact URLs, rights and fit equations.\n"
    "schema chui_metal_ion_rates_v1\n"
    "provenance Gnat-Ferland-2012_cooling + Voronov-1997_CI_threshold + Verner-Ferland-1996_RR"
    " + Shull-VanSteenberg-Arnaud-RR-DR + Arnaud-Raymond-1992_Fe\n"
    "license Underlying-source-publication-and-dataset-redistribution-terms-not-confirmed\n"
    "verification unverified\n"
    "energy_convention collisional_ionization_work_in_cooling\n"
)


def read_verified(path: Path, expected: str) -> str:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"{path}: SHA-256 {actual} differs from the pinned {expected} (upstream changed: re-review)")
    return data.decode("ascii")


def load_gnat_ferland(text: str, z: int) -> tuple[list[str], list[list[str]]]:
    """Temperatures (as published strings) and the Z+1 ionic efficiency columns."""
    temps, columns = [], []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != z + 3 or "e" not in fields[0]:
            continue
        try:
            [float(x) for x in fields]
        except ValueError:
            continue
        temps.append(fields[0])
        columns.append(fields[1:z + 2])  # drop the trailing CIE column
    if len(temps) != 189:
        raise SystemExit(f"Gnat & Ferland Z={z}: expected 189 temperatures, found {len(temps)}")
    return temps, columns


class FitTable(dict):
    """(Z, N) -> fit parameters; a key published more than once is refused on use."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.ambiguous: set[tuple[int, int]] = set()

    def __getitem__(self, key):
        if key in self.ambiguous:
            raise SystemExit(f"{self.name}: several fits published for Z={key[0]} N={key[1]}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


def load_keyed(text: str, n_values: int, name: str) -> FitTable:
    """Rows 'Z N v1..vn' (leading free-text labels and trailing columns are ignored)."""
    out = FitTable(name)
    for line in text.splitlines():
        fields = line.split()
        for start in range(len(fields) - 1):
            if fields[start].isdigit() and fields[start + 1].isdigit():
                break
        else:
            continue
        values = fields[start + 2:start + 2 + n_values]
        if len(values) != n_values:
            continue
        key = (int(fields[start]), int(fields[start + 1]))
        if key in out:
            out.ambiguous.add(key)
        dict.__setitem__(out, key, [float(v) for v in values])
    return out


def fmt(value: float) -> str:
    return "-inf" if value <= 0.0 else f"{math.log10(value):.9f}"


def build(gf_dir: Path, verner_dir: Path) -> bytes:
    gf = {el: load_gnat_ferland(read_verified(gf_dir / f"{el}.txt", UPSTREAM["gnat_ferland"][f"{el}.txt"]), z)
          for el, z in ELEMENTS}
    v = {name: read_verified(verner_dir / name, sha) for name, sha in UPSTREAM["verner"].items()}
    cfit = load_keyed(v["cfit.dat"], 5, "cfit.dat")          # dE P A X K
    vf96 = load_keyed(v["table1.dat"], 4, "table1.dat")        # A B T0 T1
    power_law = load_keyed(v["pl.dat"], 2, "pl.dat")       # A B
    ar_rr = load_keyed(v["ar1.dat"], 3, "ar1.dat")          # Ar a b
    hdr = load_keyed(v["hdr.dat"], 4, "hdr.dat")            # A B T0 T1
    ar_dr = load_keyed(v["ar2.dat"], 8, "ar2.dat")          # E1..E4 c1..c4

    temps_text = gf["C"][0]
    for el, _ in ELEMENTS:
        if gf[el][0] != temps_text:
            raise SystemExit(f"Gnat & Ferland {el}: temperature grid differs from carbon")
    temps = [float(t) for t in temps_text]

    def radiative(z: int, n_r: int, t: float) -> float:
        if n_r <= 3 or n_r == 11:
            a, b, t0, t1 = vf96[(z, n_r)]
            tt = math.sqrt(t / t0)
            return a / (tt * (tt + 1.0) ** (1.0 - b) * (1.0 + math.sqrt(t / t1)) ** (1.0 + b))
        t4 = t * 1.0e-4
        if z == 26 and n_r <= 13:
            a, b, c = ar_rr[(z, n_r)]
            return a / t4 ** (b + c * math.log10(t4))
        a, b = power_law[(z, n_r)]
        return a / t4 ** b

    def dielectronic(z: int, n_r: int, t: float) -> float:
        if n_r == 1:
            return 0.0  # recombination of the bare nucleus has no DR channel
        if z == 26:
            row = ar_dr.get((z, n_r))
            if row is None:
                return 0.0
            kt = K_BOLTZMANN_EV_PER_K * t
            return sum(row[j + 4] * math.exp(-row[j] / kt) for j in range(4)) / t ** 1.5
        row = hdr.get((z, n_r))
        if row is None:
            return 0.0
        a, b, t0, t1 = row
        return a * t ** -1.5 * math.exp(-t0 / t) * (1.0 + b * math.exp(-t1 / t))

    lines = [HEADER, "temperature_grid_log10_k 189 " + " ".join(f"{math.log10(t):.10f}" for t in temps) + "\n"]
    for el, z in ELEMENTS:
        for stage in range(z + 1):
            ci = []
            for t in temps:
                if stage == z:
                    ci.append("-inf")
                    continue
                d_e, p, a, x, k = cfit[(z, z - stage)]
                u = d_e / (K_BOLTZMANN_EV_PER_K * t)
                ci.append("-inf" if u > 80.0 else fmt(a * (1.0 + p * math.sqrt(u)) * u ** k * math.exp(-u) / (x + u)))
            rec = ["-inf"] * len(temps) if stage == 0 else [
                fmt(radiative(z, z - stage + 1, t) + dielectronic(z, z - stage + 1, t)) for t in temps]
            cool = []
            for row in gf[el][1]:
                value = float(row[stage])
                cool.append("-inf" if value <= 0.0 else f"{round(math.log10(value), 3):.9f}")
            lines.append(f"rate {el} {stage} collisional_ionization " + " ".join(ci) + "\n")
            lines.append(f"rate {el} {stage} recombination " + " ".join(rec) + "\n")
            lines.append(f"rate {el} {stage} cooling " + " ".join(cool) + "\n")
            if stage < z:
                lines.append(f"ionization_potential {el} {stage} {cfit[(z, z - stage)][0]:.6f}\n")
    return "".join(lines).encode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gnat-ferland", required=True, type=Path)
    parser.add_argument("--verner", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = build(args.gnat_ferland, args.verner)
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_OUTPUT_SHA256:
        raise SystemExit(f"{BUILDER_ID}: output SHA-256 {digest} != registered {EXPECTED_OUTPUT_SHA256}; not written")
    args.output.write_bytes(data)
    print(f"wrote {args.output} ({len(data)} bytes); sha256 {digest} ({BUILDER_ID}, byte-identical to the registry)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
