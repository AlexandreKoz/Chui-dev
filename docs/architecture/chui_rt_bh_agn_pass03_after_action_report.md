# CHUI RT/BH/AGN + RMHD corrective pass 03 — after-action report

* **Repository:** AlexandreKoz/Chui-dev. **Base:** `95e3c4bc2c8347102947dd21a22f689ad183c734` (origin/main; Pass 02 head `01cb769` is an ancestor).
* **Branch:** `claude/fervent-dirac-bunpej` (platform-mandated isolated branch). Pushed only to that branch; no merge, no pull request.
* **Final SHA and push verification:** recorded in the session's final response, from `git rev-parse HEAD` and `git ls-remote origin claude/fervent-dirac-bunpej` (this file is part of the final commit, so it cannot contain its own hash).
* **Evidence state:** SOURCE ONLY. No configure, compile, syntax check, ctest, simulation or benchmark was run (charter exception to AGENTS.md §10).

## Commands run

* Read-only: `git log/diff/status/ls-files/merge-base`, `grep`, `sed`, `sha256sum`, `pdftotext` (literature PDFs in the session scratchpad).
* Literature fetches (arXiv HTML/PDF) for coefficient provenance.
* `git diff --check` before each commit: clean.
* `git commit`, `git push -u origin claude/fervent-dirac-bunpej`.
* **Not run (charter):** `cmake --preset …`, `cmake --build …`, `ctest …`, `./scripts/ci/check_repo_hygiene.sh`.

## Commits (base..head)

`9354516` preflight · `6a6f706` E01/E02/E03 RT · `0558b1f` AGN staged postimage · `565e69e`, `821d31a` BH atomic withdrawal / seeding / mergers · `e48cf30` E04 + drag fix · `2321fa0` E05 fixture · `fb91b4c` provenance ledger · `f03c8bb` P1 spin / slim / BZ / NR remnant · `fe05475` E06/E07 refinement queue · `f62d929`, `9f9223a`, `0a9a2a6` joint recombination, flags, energy partition · `09cec3f` tests · `0f47578` R08 · `070e370`, `b9e7475` ledgers and docs · this report.

## Files touched

51 files (50 in `git diff --stat 95e3c4b..b9e7475`, plus this report). The
manifest is `git diff --name-only 95e3c4b..HEAD`. It covers: CMakeLists.txt;
15 documents; 13 public headers (1 new); 19 source files (2 new); 2 tests
(1 new). The frozen specifications are unchanged (hashes verified against
the preflight table).

## 36-ID regression table

| ID | Pass 03 | ID | Pass 03 | ID | Pass 03 |
|---|---|---|---|---|---|
| A01 | ALREADY_ADDRESSED | A13 | PARTIAL | D04 | SOURCE_CLOSED_UNVALIDATED |
| A02 | ALREADY_ADDRESSED | A14 | SOURCE_CLOSED_UNVALIDATED | D05 | SOURCE_CLOSED_UNVALIDATED |
| A03 | PARTIAL | A15 | PARTIAL | D06 | ALREADY_ADDRESSED |
| A04 | SOURCE_CLOSED_UNVALIDATED | A16 | PARTIAL | E01 | SOURCE_CLOSED_UNVALIDATED |
| A05 | PARTIAL | N01 | PARTIAL | E02 | SOURCE_CLOSED_UNVALIDATED |
| A06 | ALREADY_ADDRESSED | N02 | ALREADY_ADDRESSED | E03 | PARTIAL |
| A07 | SOURCE_CLOSED_UNVALIDATED | N03 | FAIL_CLOSED | E04 | SOURCE_CLOSED_UNVALIDATED |
| A08 | PARTIAL | N04 | NOT_IMPLEMENTED | E05 | SOURCE_CLOSED_UNVALIDATED |
| A09 | PARTIAL | N05 | PARTIAL | E06 | SOURCE_CLOSED_UNVALIDATED |
| A10 | SOURCE_CLOSED_UNVALIDATED | D01 | ALREADY_ADDRESSED | E07 | SOURCE_CLOSED_UNVALIDATED |
| A11 | ALREADY_ADDRESSED | D02 | SOURCE_CLOSED_UNVALIDATED | E08 | PARTIAL |
| A12 | PARTIAL | D03 | PARTIAL | E09 | PARTIAL |

Every row's verification is NOT_RUN. Details are in
`chui_rt_bh_agn_implementation_pass03_status.md`.

## R01–R10

R01 SOURCE_CLOSED_UNVALIDATED · R02 SOURCE_CLOSED_UNVALIDATED · R03 PARTIAL · R04 PARTIAL (named Lie policy) · R05 PARTIAL · R06 PARTIAL · R07 FAIL_CLOSED · R08 PARTIAL · R09 PARTIAL · R10 PARTIAL.

## P0 / P1 dispositions

P0: see status ledger §4. Closed in source: the distributed RT ledger,
collective failure, RSLA momentum (isolated), AGN atomicity, region-wide
refinement and coefficient provenance. Partial: shared-ownership atomicity,
donor authority, chronology, memory, joint recombination. Refused:
distributed BH seeding, DF and mergers, stellar and cosmological RT.

P1 (status ledger §5): **runtime paths implemented** for the vector disk,
Kerr spin, thin and slim states, spin-powered BZ jets and the NR remnant
(spin and radiated mass). **Refused:** thick state, recoil, resolved inflow,
magnetic jets, nozzle. **Not implemented:** binary lifecycle, alternative
seeds, rays, VET, MC, hard/dust, GPU.

## Admission matrix

Status ledger §6.

## Coefficient provenance status

`chui_rt_bh_agn_coefficient_provenance_pass03_v01.md`. One transcription
error was found and fixed (grey drag, PR-RT-05). A recoil coefficient
discrepancy is recorded (H = 7.3×10³ km/s in the PRL vs 6.9×10³ in
secondary sources); recoil stays refused. Open re-checks: Cenci eq. 8
vector placement, BR2009 eq. 10 text, BMR2012 erratum, and the unreachable
Peters 1964, BPT 1972, HQ11 and KKMB2007.

## Defects found in the base

1. Grey momentum drag used −kF vE/c instead of −(kF−kP) vE/c.
2. `bh_seed_provider.cpp` referenced an undeclared `parameters` (Pass 02),
   so it could not have compiled. That means the Pass 02 code was never
   built; expect further compile issues in the qualification campaign.
3. RT boundary flux terms lacked the 1/a factor.

## Risks

* Nothing has been compiled. Pass 02 and Pass 03 source both need a full
  build before any claim.
* The new collective votes change the communication pattern. Deadlock
  freedom relies on every rank reaching the same stages; this is not
  verified by execution.
* The P1 spin models are unqualified. The LT torque placement must be
  re-checked against the primary text.
* Joint recombination is default-off and inadmissible until the chemistry
  exclusion exists.
