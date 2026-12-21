# CHUI MHD — Pass 19 status: stage-local thermochemistry, molecular weight and composition transport

Date: 2026-12-21. Base: `329e3b4` plus the uncommitted Pass 18C1/18C2/18C3 work.
Scope: M07-09, plus the stage-local and conservation part of M07-10 (R18-09; REF §8.1, §9, N05/N06;
compatibility amendment R5).

Status vocabulary:
- **SOURCE**: implemented in source.
- **PASS / FAIL**: observed in a run.
- **NOT_RUN**: nothing was run that exercises it.
- **OPEN**: work remains.
- **BLOCKED_EXTERNAL_DEPENDENCY**.

Nothing here is a claim of scientific qualification.

Out of scope, and unchanged: chemical networks, EOS, R-UCT/curl/energy (Pass 23), tiles (Pass 21) and the campaign
(Pass 25).

## 1. Summary

| Item | Status |
|---|---|
| Single composition particle closure `physics::CompositionParticleClosure` (M_c, P, mu, electrons) | SOURCE; unit oracle PASS |
| Particle double count in `ThermochemistrySolver::particleDensity` (C+ and CO counted on top of the C/O nuclei) | **confirmed defect**, fixed; closure census PASS. The thermochemistry unit test fails at baseline and still fails, so it is not usable as evidence |
| Cell-local, stage-consistent mu in every MHD coefficient sample (interior, one-layer padded ghosts, same-level local/remote/periodic, coarse/fine, open/reflecting, corners) | SOURCE; stepper oracle PASS (serial and two in-process ranks) |
| Table coefficients + active composition | refusal **lifted** for `fixed_hybrid`/`fixed_detailed` (cell-local lane) and `analytic_reference` (constant 0.59 amu); **kept** for `equilibrium_primordial` |
| Private SSPRK2 composition inside every MHD attempt; commit after acceptance (noexcept); old after-advance stage A/B commit removed | SOURCE; stepper hook/rollback PASS; production bridge path **NOT_RUN** (see §7) |
| Stale mu cache after transport | re-derived from the committed lanes (stored species: M_c/P; analytic: constant; otherwise NaN) |
| `scaleRow` [0,1] contract vs round-off reconciliation (historical `unit_amr_production_regrid` abort) | **confirmed defect**, fixed with a named, bounded `normalizeRowWithinRoundoff`; `unit_amr_production_regrid` **PASS** (aborted at baseline) |
| Memory: closure lanes and private deltas planned and leased before allocation; no change for disabled, constant or no-composition runs | SOURCE; plan/measured stepper check PASS |

## 2. Equation and units audit

There is one closure, used everywhere: `include/cosmosim/physics/composition_particle_closure.hpp`.

**Composition mass.** M_c = Σ element lanes + Σ dust lanes. This is the composition owner's donor-fraction denominator,
reconciled to the hydro cell mass.

**Particle content.** P = Σ_l ν_l M_l, in code mass per amu, so N = P/m_u. The weights are:

| Lanes | Weight ν_l |
|---|---|
| Light species s (HI … HeIII) | (1 + charge_s)/A_s, i.e. the particle plus the electrons it donates (H⁻ gives 0) |
| Metal element lanes e ≥ 2 | 1/A_e, one particle per nucleus |
| Detailed rows, C+ | 1/A_CII. The electron only; the nucleus is in the C lane. Omitted when a C ladder owns it |
| Detailed rows, CO | −1/A_CO. A C nucleus and an O nucleus merge into one particle |
| Ladder stage k of element e | k/A_e |
| Dust lanes, H/He element lanes, SGS lane | 0 |
| Hybrid-tagged rows of an adaptive layout | light weights only |

**Derived quantities.**
- mu_amu = M_c/P.
- n_phys = ρ_phys/(mu_amu m_u).
- T = p_phys/(n_phys k_B) = mu_amu m_u p_phys/(k_B ρ_phys).
- MHD uses mu_mp = mu_amu m_u/m_p in `MhdPhysicalPropertyModel::evaluateWithMeanMolecularWeight`.
- With comoving inputs: ρ_phys = ρ_c/a³, p_phys = p_c/a³, B_phys = B_c/a². No 4π/μ0 outside the property model.

The unit test checks T at a = 1, 0.5 and 0.125 against the independent formula.

**Thermal pressure** is the current stage's: the primitive cache of the stage being evaluated.

**No averaging of mu.** There is no arithmetic average of mu or of 1/mu anywhere. A restricted coarse ghost uses
ΣP/ΣM_c (extensive), which is exact for the union of the fine cells. A prolonged fine ghost uses the coarse centre value
(piecewise constant, no slope).

**No auxiliary transported scalar.** The closure is evaluated from the canonical lanes, transported privately. Linearity
across hybrid and detailed rows is therefore not required.

**Explicit refusal.** No mu is ever defaulted:
- `sample()` returns valid = false for M_c ≤ 0, P ≤ 0, non-finite input, negative electron content or a malformed delta.
- The bridge throws on an invalid sample.
- The coefficient evaluation marks a non-positive or non-finite mu closure-invalid, which is fatal.

**Legacy behaviour** is unchanged:
- composition disabled, or constant coefficients: the model mu (Part-1 reference 0.59 proton masses);
- `MhdPhysicalPropertyModel::evaluate()` is the model-mu special case, bit for bit (tested).

**Double-count defect (confirmed).** `particleDensity` looped over all stored species, including C+ and CO, and *also*
added the C/O nuclei from the element lanes. That overcounted by n_C+ + n_CO particles, so mu and T came out too low in
detailed rows. The species loop now covers `k_hybrid_species_count` only; the CO subtraction is kept. The closure's
census test fails under the old rule. Reproducibility impact: detailed-network runs change their mu/T (bit-level
results change).

## 3. Stage timeline (one MHD interval, composition active)

| Step | Owner | Composition state | Closure sampled by coefficients |
|---|---|---|---|
| bind | bridge | — | stepper built with `particle_closure_lane` iff table + stored species |
| `estimateStableTimeStep` | stepper | sidecar M^n | lanes filled from M^n (`particle_closure_start`) |
| attempt start (every attempt) | stepper | M^n (sidecar untouched) | lanes refilled from M^n |
| forecast, D(dt/2), H(dt/2) | stepper | M^n | M^n (ρ unchanged by D/H) |
| I(dt), SSPRK2 | stepper | — | M^n |
| **post-ideal hook** (all ranks, `collective("post_ideal_stage")`) | bridge → AMR runtime | stage A: D_A from I^(0), donors M^n, validated, **not committed**. Stage B: D_B from I^(1), donors M^(1) = M^n + D_A (local: `setStageBaseDelta`; remote: responses on sidecar + D_A); prepared delta = D_B + ½D_A; strict check against the attempt-end mass ρ_c·V per row; sparse activation admitted | lanes rewritten to the closure of M^n + D_B + ½D_A |
| H(dt/2), D(dt/2) | stepper | prepared, private | post-ideal closure |
| validate / budget / normative divergence | stepper, bridge | prepared, private | — |
| store: gas → **composition commit (noexcept)** → mu cache refresh → temperature refresh | bridge | M^{n+1} = M^n + ½D_A + D_B | — |
| metal mirror resync, report | AMR runtime | — | — |

Rejection, retry or any throw before the store discards the accumulators (`attempt.reset()` at the next `prepare()`
and at scope exit). The sidecar is never written during an attempt.

Collective safety:
- Every hook failure goes through `rethrowCollectivePreparationFailure`.
- The stepper's `collective()` additionally agrees any rank-local failure raised after the hook's last vote.
- A failing hook rejects the attempt with exact rollback. This is tested: the snapshot is bitwise unchanged.

Comparison with Pass 06: the stage-A intermediate commit clipped round-off negatives (> −1e-12·m) before stage-B donors
were taken. The private M^(1) is unclipped, which is exact SSPRK2 algebra. Results differ at round-off level only.

Post-ideal H/D use the post-ideal composition. Because ρ is unchanged by D/H, it equals the final composition.

## 4. Halo, AMR and restart mappings

Halo values per cell: 9 (unchanged), or 10 with the lane. The tenth value is x = P/M_c = 1/mu_amu. The existing halo
item keys, ordinals and phases are unchanged; only `itemValueCount` grows.

| Ghost or sample source | x |
|---|---|
| same-level direct (local, remote, periodic image) | P/M_c of the source cell |
| restricted (fine → coarse ghost) | ΣP/ΣM_c over the 8 fine cells (extensive) |
| coarse → fine prolongation | coarse-centre x (piecewise constant; primitives keep the minmod slopes) |
| open / reflecting physical ghost, corners | x of the mirrored or periodic source cell (sequential axis passes) |
| interior | P/M_c of the patch lanes |

Exact sample-count oracle, `integration_mhd_particle_closure_lane`:
- two-patch periodic: 800 + 200 per patch;
- open/reflecting: 900 + 100;
- two-level: restricted 2·100, coarse 2·500 + 2·18², fine 16·18²;
- two in-process ranks reproduce the serial multiset.

The arithmetic mean of mu (1.75) and the harmonic counterpart (6/7) never appear.

AMR regrid uses the existing extensive restrict/prolong of the composition lanes, which is unchanged. The closure lanes
are *not* state: they are refilled from the sidecar at every interval/attempt start, so a regrid, migration or restart
cannot carry a stale closure.

Restart: no schema change. Lanes are rebuilt from the checkpointed sidecar. The persisted mu cache is derived and is now
refreshed after every MHD composition commit (stale-cache audit, §6).

## 5. Byte and admission table

Notation: per local cell N, per padded slot cell N_p, rows R, lanes L.

| Allocation | Bytes | Class / lease | When | Disabled, constant or no-composition |
|---|---|---|---|---|
| stepper P and M_c lanes | 2·aligned(8·N) per patch | stepper plan `level_resident` (kPhaseResident), admitted before `ensureAllocated` | lane steppers only | 0 |
| slot `inverse_mu_amu` | aligned(8·max N_p) per slot | stepper plan `batch_scratch` | lane steppers only | 0 (zero capacity) |
| tenth sample value | +8·max cell samples per slot | stepper plan | lane steppers only | 0 |
| halo import, remote ghosts | +8 per remote ghost cell | stepper plan (`import_doubles`) | lane steppers only | 0 |
| attempt-end mass | 8·R | bridge `mhd.composition_transport.accepted_mass` (kPhaseResident), leased before reserve | composition transport | 0 |
| stage-A and stage-B accumulators (delta 8·L·R + records ≤ 6·48·R each) | 2 × (8LR + 288R) | `mhd.composition_transport.stage_{a,b}_buffers` (kPhaseResident), leased before building | composition transport; both live until commit, as in Pass 06 | 0 |

`testMemoryPlan` checks that the lane plan equals the lane-free plan plus exactly 4·aligned(8·512) resident (two patches
× two lanes), and that measured ≤ plan.

What is new compared with Pass 06: the two composition delta buffers are now live during the second H/D halves, not
afterwards. This adds to that phase's high-water mark; it is leased.

`integration_mhd_production_lifecycle` fails the MP02 budget at baseline already, so no new MP02 evidence is available.

## 6. `scaleRow` and mu-invalidation audit

`scaleRow` keeps its [0,1] withdrawal contract unchanged.

**New API:**
- `GasCompositionSidecar::roundoffNormalizationAdmissible(f, tol)` (noexcept);
- `normalizeRowWithinRoundoff(row, f, tol)`, which throws `invalid_argument`/`out_of_range` without mutating;
- `k_roundoff_normalization_band = 2e-10` (= `physics::k_composition_normalization_band`, static_assert).

**Historical abort (confirmed).** `unit_amr_production_regrid` aborted with `std::terminate`. The legacy noexcept
`CompositionFluxAccumulator::commit` called `scaleRow(1.0000000000000002)` (gdb: `test_amr_production_regrid.cpp:269` →
`composition_transport.cpp` commit → `scaleRow` throw inside noexcept).

**Fix in `commit`:**
- factor ≤ 1 → `scaleRow`;
- factor within the band → normalize;
- a legacy (non-strict) gain beyond the band (mass created without composition) is **not** fabricated: the row is
  unchanged and the gap is ledgered in `unreconciled_gain_rows`/`unreconciled_gain_mass_code`.

The admissibility test is noexcept and runs before any sidecar call. A legacy prevalidation in `validatePrepared` was
rejected: the legacy hydro validates before its mass is final, as the regrid test shows. Strict mode is unchanged and
still rejects beyond the tolerance before mutation.

`HydroShadowReference` mirrors the same rule. `unit_hydro_shadow_c04_final` now passes the assertion at :258 that fails
at baseline. It then fails at :282, a remote-donor-face count that is computed before reconciliation and is independent
of this change. That is a pre-existing failure masked at baseline (hypothesis; OPEN).

**mu-invalidation audit (stale-cache audit):**

| Writer | Status |
|---|---|
| thermochemistry commit | writes mu |
| supernova feedback | NaN |
| MHD composition commit | now re-derives (this pass) |
| legacy (non-MHD) hydro composition commit | does **not** refresh mu (OPEN: out of the MHD scope; recorded) |

## 7. Evidence

Build: `cmake --build --preset build-mpi-hdf5-fftw-debug` — PASS, full tree.

New tests:

| Test | Result |
|---|---|
| `unit_composition_particle_closure` (hybrid and detailed census oracle, delta, kinds, T(a), normalization ±/reject/zero, scaleRow contract, stage-base donors, accepted-mass strict, legacy gain ledger, round-off gain normalized) | PASS |
| `integration_mhd_particle_closure_lane` (periodic, open, reflecting, coarse/fine counts, frozen-mu negative control, missing-provider and undefined-closure refusals, post-ideal hook sampling and restart from M^n, failing hook with bitwise rollback, memory plan, two in-process ranks) | PASS |

Focused set: 74 tests (MHD, composition, thermochemistry, regrid, shadow, plus the 18C sets). Regex in
`scratchpad/p19_regex.txt`, same set on baseline and patched (see §7.1).

### 7.1 Patched vs baseline

Command, in both trees, with
`OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_rmaps_base_oversubscribe=1` set:

```
ctest -R "<p19 regex>" -j4 --timeout 600
```

The baseline is a clean export of HEAD `329e3b4`. It contains **none** of the uncommitted 18C1/18C2/18C3/19 work, so
the differences below are not attributed to Pass 19 alone.

| | Baseline (HEAD) | Patched (18C + 19) |
|---|---|---|
| tests | 72 | 74 (+2 new Pass 19 tests, both PASS) |
| failed | 20 | 17 |
| fail only in patched | — | **none** |
| fail only in baseline | `unit_amr_production_regrid` (abort; fixed here, §6), `unit_hydro_shadow_c04_chronology` (abort; same scaleRow/normalization path, by inspection), `integration_runtime_app_mpi_snapshot_smoke_2_rank` (most likely the Pass 18C3 collective HDF5 work; not isolated) | — |

The 17 failures common to both builds are pre-existing and were not caused by Pass 19:

- `integration_distributed_gas_cell_migration_mpi_two_rank`
- `integration_hydro_shadow_c04_mpi_{two,four}_rank`
- `integration_hydro_shadow_c04_workflow_strang`
- `integration_mhd_amr_mpi_restarts`
- `integration_mhd_hierarchy_runtime`
- `integration_mhd_ideal_reference`
- `integration_mhd_level_stepper_mpi_1_rank`
- `integration_mhd_nonideal_reference` (600 s timeout in both)
- `integration_mhd_production_lifecycle`
- `unit_amr_history_atomicity`
- `unit_amr_hydro_geometry`
- `unit_composition_transport`
- `unit_hydro_shadow_c04_final`: in the patched build it moves from `:258` to `:282`; see §6
- `unit_mhd_uct_face_consistency`
- `unit_rt_bh_agn_pass03`
- `unit_thermochemistry_backends`

Matching test names is not proof that the failure messages are the same, except for those quoted in §6 and §7.2.

Status: no new failures relative to HEAD `329e3b4` in this focused set only. Nothing broader is claimed.

### 7.2 NOT_RUN / not exercised

- **Production bridge composition hook end to end** (`MhdRuntimeBridge::runPostIdealComposition`, the
  `hydro_amr_runtime` hooks, distributed donor responses on sidecar + D_A, store-time commit, mu refresh): no passing
  fixture reaches it. `integration_mhd_production_lifecycle` aborts at the MP02 budget and
  `integration_mhd_amr_mpi_restarts` aborts at `:138` (prolongation), both identically at baseline. Compile-verified only.
- Real-MPI 1/2/4 of the table + composition production path: NOT_RUN, for the same reason. Two-rank coverage of the
  stepper halo layout is in-process only. The 2/4-rank MPI stepper fixtures pass with the lane disabled.
- A table-provider (HDF5 table) run with composition: NOT_RUN (no table fixture with composition exists).
- Fault/retry through the production hook (retryable rejection after the hook, composition discarded): the stepper-level
  hook throw is tested; the production path is NOT_RUN.

## 8. Config combinations

| Coefficients | Composition backend | Result |
|---|---|---|
| constant / none | any or none | unchanged (no lane, model mu) |
| table | none (legacy cooling) | unchanged (Part-1 reference mu) |
| table | fixed_hybrid / fixed_detailed (dense, adaptive sparse, ladders, dust) | **admitted**: lane, cell-local mu |
| table | analytic_reference | **admitted**: constant 0.59 amu (same as the chemistry commit) |
| table | equilibrium_primordial | **refused**, `MHD_UNSUPPORTED_PHYSICS` (no lane closure of mu(T)) |

## 9. Public interface changes and migration notes

All changes are additive; existing callers compile unchanged.

- `core::GasCompositionSidecar`: adds `roundoffNormalizationAdmissible`, `normalizeRowWithinRoundoff` and
  `k_roundoff_normalization_band`. `scaleRow` is unchanged.
- `physics::CompositionFluxAccumulator`: adds `setStageBaseDelta`, `setAcceptedGasMass`, `preparedDelta` and
  `prepared`.
- `physics::CompositionTransportCommitReport`: adds `unreconciled_gain_mass_code` and `unreconciled_gain_rows`.
  **Behaviour:** a legacy gain beyond the band is ledgered instead of terminating.
- New header `physics/composition_particle_closure.hpp`.
- `mhd::MhdPrimitivePatch`: adds the optional `inverse_mu_amu` lane, `enableParticleClosureLane` and
  `hasParticleClosureLane`.
- `mhd::MhdPhysicalPropertyModel::evaluateWithMeanMolecularWeight`; `MhdNonIdealRateOperator::properties()`.
- `mhd::MhdLevelStepperConfig::particle_closure_lane`.
- `MhdLevelAdvanceOptions`: adds `particle_closure_start` and `post_ideal_stage`.
- `MhdLevelStepper`: adds `particleClosureLane()` and `particleClosureLanes()`.
- Internal `MhdRuntimeBridge`:
  - `advance(..., const CompositionAttemptHooks*)` — required when composition transport is active;
  - `buildCompositionTransfers` is valid only inside the post-ideal hook.

## 10. Blockers and what the following passes need

- **Pass 21 (tiles):** the closure lanes are per patch and per cell. A tile executor must refill them per tile from the
  patch lanes, and charge the slot `inverse_mu_amu` lane per tile slot.
- **Pass 23 (R-UCT, curl, energy):** coefficient sampling now depends on the closure lane. Any new sampling location (an
  edge or face-centred coefficient) must define its closure: an extensive face average ΣP/ΣM_c of the two cells, not a
  mean of mu.
- **Pass 25 (campaign):** qualify table + composition on a real table fixture with real MPI 1/2/4, and with retry and
  fault injection through the production hook. The pre-existing lifecycle and restart fixture failures (MP02 budget;
  `:138`) must be fixed first.

OPEN items:
- the legacy hydro mu refresh;
- `unit_hydro_shadow_c04_final:282`;
- the thermochemistry backend test failure (pre-existing);
- `equilibrium_primordial` + table (needs an implicit T(mu(T)) closure).

## 11. Files

**New:**
- `include/cosmosim/physics/composition_particle_closure.hpp`
- `src/physics/composition_particle_closure.cpp`
- `tests/unit/test_composition_particle_closure.cpp`
- `tests/integration/test_mhd_particle_closure_lane.cpp`
- this ledger

**Modified:**
- `CMakeLists.txt`
- `include/cosmosim/core/gas_composition_sidecar.hpp`, `src/core/gas_composition_sidecar.cpp`
- `include/cosmosim/physics/composition_transport.hpp`, `src/physics/composition_transport.cpp`
- `src/physics/thermochemistry.cpp`
- `src/hydro/hydro_shadow_reference.cpp`
- `include/cosmosim/mhd/mhd_induction.hpp`, `src/mhd/mhd_induction.cpp`
- `include/cosmosim/mhd/mhd_transport.hpp`, `src/mhd/mhd_transport.cpp`
- `src/mhd/mhd_step_operator.cpp`
- `include/cosmosim/mhd/mhd_level_stepper.hpp`, `src/mhd/mhd_level_stepper.cpp`, `src/mhd/mhd_level_topology.cpp`
- `src/workflows/internal/mhd_runtime_bridge.hpp`, `src/workflows/internal/mhd_runtime_bridge.cpp`
- `src/workflows/hydro_amr_runtime.cpp`
- `docs/configuration.md`
- `docs/repair_state_recap.md`, `docs/repair_open_issues.md`
- `tools/ctx/doc_routes.json`
