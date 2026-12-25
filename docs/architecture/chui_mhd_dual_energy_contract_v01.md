# CHUI MHD dual-energy contract v01 (PROPOSED, not approved, no code)

Required by `chui_mhd_architecture_specification_v01.md` section 6.3: an entropy or dual-energy tracer may be
introduced only under a separate versioned contract. Nothing here changes behaviour until approved.

## 1. Problem

`cube_mhd_ref_v01` stops at step 2 with `MHD_NONPOSITIVE_STATE` (monofonIC 16^3). Bulk speeds are about 1000 times
the sound speed, so thermal energy is about 1e-6 of total energy E. Failing cells have E below kinetic energy by
about 1e-4 of E; magnetic energy is negligible there. Retries shrink dt and drive the minimum internal energy
towards zero, so more retries do not fix it.

## 2. Proposal

Add one conserved tracer per cell, `rho*s` with `s = p / rho^gamma` (name `MhdEntropyV1`).

- **Transport:** `d(rho s)/dt + div(rho s u) = 0`, advected with the accepted mass flux and upwinded `s`, inside each
  SSPRK2 stage, the same way as metals. Being conservative, it reuses flux registers, reflux, restriction,
  prolongation and MPI exchange.
- **Heating:** non-ideal heating adds `(gamma-1) Q_ni / rho^(gamma-1)` to `rho s` (Q_ni as in section 4.2; Hall adds
  nothing). Cooling and other sources apply their thermal-energy change in the same way. Expansion follows the
  existing comoving factors for `gamma = 5/3`.
- **Selection,** at primitive recovery after every stage. Let `U_E = E - K - M` (M: magnetic energy from faces) and
  `E_max` the largest E over the cell and its face neighbours. Use `U_E` if `U_E > 0`, `U_E >= eta E` and
  `U_E >= eta2 E_max`; then reset `rho s` from it (this is how shocks heat). Otherwise use
  `U_s = rho s rho^(gamma-1) / (gamma-1)`.
- **Authority:** magnetic faces, mass and momentum are unchanged. When `U_s` is selected, set `E = K + M + U_s` and
  record `U_s - U_E` in a dual-energy ledger per patch and rank. E is never changed without a ledger entry.
- **Refusal:** if `U_s` is not finite and positive, fail with `MHD_NONPOSITIVE_STATE` as today. No floor.

## 3. Configuration and persistence

- `mhd.dual_energy = off | entropy_v1`, default `off`. `off` is bit-identical to today and allocates nothing.
  `numerics.hydro_dual_energy` stays refused with MHD. `eta` and `eta2` are new `mhd.` keys.
- The tracer is persisted: new checkpoint schema version, restart refuses a mode mismatch, science output records
  the mode, `eta`, `eta2` and the ledger totals.
- Memory: one lane per cell plus its stage and register copies, admitted by the memory governor.

## 4. Choices for the owner

| # | Choice | Proposed | Alternative and its cost |
|---|---|---|---|
| C1 | Tracer | entropy `rho s` (conservative) | internal energy `rho e` as in hydro: needs a `-p div u` term and new AMR handling |
| C2 | Thresholds | `eta = 1e-2`, `eta2` equal to the hydro neighbour threshold | stricter values lose more shock heating in fast bulk flow |
| C3 | Ledger against gates | reported separately; G04 closes including it; it does not count against the 1e-8 floor-energy limit | counting it as floor energy: cold cosmological decks would probably fail G05 |
| C4 | Certification | REF-I and REF-NI gates run with `off`; a run with `entropy_v1` is labelled as such | certify with it on: all gates must be rerun with it |

C3 changes how an acceptance gate reads, so it needs an explicit yes.

## 5. Acceptance tests (before any certification claim)

1. `cube_mhd_ref_v01` completes its full step count with no fallback beyond the section 6.2 limits.
2. Cold magnetized advection at thermal/E of 1e-6: pressure stays uniform and positive.
3. Colliding streams at bulk speeds 0 to 30 times the stream speed: post-shock heat against the exact value.
4. `B = 0` against hydro with its dual energy on, within expected algorithmic differences.
5. `off`: bit-identical results; `entropy_v1`: smooth-wave second-order convergence (I02) unchanged.
6. Ohmic and ambipolar heating appears in the selected thermal energy; Hall-only adds none (N04).
7. 1 against 2 ranks, AMR reflux and regrid, and restart equivalence.

## 6. Limits and dependencies

- Not tested: that this removes the failure. The diagnosis shows the cause, not this cure.
- With `eta = 1e-2`, shocks whose heat stays below 1 percent of E are not captured. In this deck most cells would use
  the tracer until strongly shocked.
- Solver work waits for approval and for order B2 to be merged (shared MHD files).
