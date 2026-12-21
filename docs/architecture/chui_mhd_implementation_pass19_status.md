# CHUI MHD — Pass 19 status: stage-local thermochemistry, molecular weight and composition transport

Date: 2026-12-21. Base: `329e3b4`. Passes 18C1–18C3 and 19 were committed together as `0d9f692` (PR #163).
The gap-closure work after the adversarial audit (§12) is uncommitted on top of `0d9f692`.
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
| Table coefficients + active composition | refusal **lifted on a single rank** for `fixed_hybrid`/`fixed_detailed` (cell-local lane) and `analytic_reference` (constant 0.59 amu); **kept** for `equilibrium_primordial`; **added** for multi-rank runs (§12). Production use is still blocked by MP02 (§12) |
| Private SSPRK2 composition inside every MHD attempt; commit after acceptance (noexcept); old after-advance stage A/B commit removed | SOURCE; stepper hook/rollback PASS; production bridge path observed PASS **only with the MP02 admission locally disabled**; the committed test reports BLOCKED (§12) |
| Stale mu cache after transport | re-derived from the committed lanes (stored species: M_c/P; analytic: constant; otherwise NaN) on the MHD path and, since §12, on the legacy hydro paths |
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

`integration_mhd_production_lifecycle` fails the MP02 budget at baseline already. §12 has the MP02 measurements taken since.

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
- a legacy (non-strict) gain beyond the band is **refused in `validatePrepared`, before any mutation** (§12; this
  supersedes the original Pass 19 ledgering of such gains, which accepted them silently).

The original Pass 19 text said a legacy prevalidation was impossible because "the legacy hydro validates before its mass
is final". That was wrong: only the regrid **fixture** validated before its mass update. Production stores the mass
first (fixed-grid: the accepted mass is now handed to the accumulator explicitly). See §12.

`HydroShadowReference` mirrors the same rule. `unit_hydro_shadow_c04_final` now passes the assertion at :258 that fails
at baseline. It then fails at :282, a remote-donor-face count that is computed before reconciliation and is independent
of this change. That is a pre-existing failure masked at baseline (hypothesis; OPEN).

**mu-invalidation audit (stale-cache audit):**

| Writer | Status |
|---|---|
| thermochemistry commit | writes mu |
| supernova feedback | NaN |
| MHD composition commit | now re-derives (this pass) |
| legacy (non-MHD) hydro composition commit | re-derives mu since §12 (fixed-grid also recomputes the temperature mirror) |
| migration unpack, AMR new rows, restart load | NaN (unknown) until the next chemistry commit; documented convention, see §12 |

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
- `physics::CompositionTransportCommitReport`: the `unreconciled_gain_*` fields of `0d9f692` were removed (§12). It adds
  `withdrawn_mass_code`, `roundoff_normalized_mass_code`, `roundoff_normalized_rows` and
  `reconciled_species_mass_code`. **Behaviour:** a legacy gain beyond the band is refused in `validatePrepared`.
- `physics::CompositionParticleClosure::refreshMeanMolecularWeight` (§12).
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

OPEN items (see §12 for the updated list):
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

## 12. Gap closure after the adversarial audit (2026-12-21, uncommitted on top of `0d9f692`)

The audit of `0d9f692` found nine gaps (G1–G9 below). This section records what changed and what was observed. The
status vocabulary is the one at the top of this ledger.

### 12.1 Fail-closed legacy reconciliation (G2)

- **Root cause.** The 1.0016 gain seen in `unit_amr_production_regrid` came from fixture (b), which called
  `validatePrepared` before it updated `cells.mass_code`. In production the mass is stored first. With the fixture in
  production order, the real commit factor is round-off.
- **Change.** `CompositionFluxAccumulator::validatePrepared` (legacy, non-intermediate mode) refuses a row whose accepted
  mass exceeds its transported element+dust mass beyond `k_composition_normalization_band`. It throws before any
  mutation. If `commit` still reaches such a row, the accepted mass changed after validation, which is a contract
  violation, so it calls `std::terminate`. The `unreconciled_gain_*` ledger is removed. `HydroShadowReference` throws
  instead of skipping the row.
- **Fixed-grid hydro.** The accepted mass of owned rows (from the conserved state, before the primitive store) is passed
  to `setAcceptedGasMass` before `prepare`. The 8 B/row array is charged to the existing
  `hydro.composition_transport.delta_buffer` reservation (checked arithmetic).
- **Record of species/charge changes (G7).** One factor per row scales every lane. Species ratios, charge per unit mass
  and the closure mu are therefore invariant. The report now carries `withdrawn_mass_code`,
  `roundoff_normalized_mass_code`/`_rows` and `reconciled_species_mass_code`.
- **Unit evidence (PASS):**
  - a beyond-band gain throws and leaves the sidecar unchanged;
  - a gain of 1 + 2^-52 is normalized;
  - `testReconciliationKeepsSpeciesRatios`: the HII/H ratio, closure mu and electron/mass ratio stay invariant under a
    0.5 withdrawal.

### 12.2 Production MHD composition path (G1, G4)

- **Attempt object.** The per-attempt SSPRK2 composition logic moved from a lambda in `hydro_amr_runtime.cpp` to
  `workflows/internal/mhd_composition_attempt.{hpp,cpp}` (`MhdCompositionAttempt`), so a test can drive the same code.
  - **Defect found and fixed:** when stage B failed, the stage-A lease (1,802,240 B in the fixture) stayed held. `prepare`
    now resets on any failure.
- **New test `integration_mhd_composition_production_path`.** It uses the real `MhdRuntimeBridge`, a synthetic HDF5 table
  with η_ohm ∝ T, the core-element hybrid backend, a 16³ patch and a circular Alfvén field. Cases:
  - `equilibrium_primordial` refusal;
  - contact discontinuity: conservation, strict row closure, mu cache equal to the closure, the T formula, He fraction
    at the interface;
  - uniform-fraction invariance;
  - negative control against the analytic constant mu: y/z flux difference 1.05e-6 against a maximum of 7.6e-4;
  - stage-0 and stage-1 fault injection: bitwise rollback, zero leases, retry bitwise equal to a clean run;
  - composition + **constant** coefficients regression (no lane).
- **Observed.**
  - All six cases PASS with the MP02 admission check locally disabled. That bypass was a temporary edit and has been
    removed from the source.
  - With the check in place, the contact case is refused with `MHD_MEMORY_BUDGET_EXCEEDED` (MP02). The test then prints
    `BLOCKED (MP02, Pass 21)` and exits 77, which CTest reports as Skipped.
  - **This is not a PASS of the production path.**
- **MP02 measurements (resident + external + scratch, B per active cell; limit 512):**

| Configuration | Patch | B/cell |
|---|---|---|
| no composition (lifecycle) | 4³ | 1836 |
| no composition | 16³ | 662 |
| no composition | 32³ | 552 |
| composition + lane | 16³ | 749.5 |
| composition + lane | 32³ | 631 |
| non-ideal, lane off (`integration_mhd_level_stepper_mpi`, 32×24×24) | — | 542.1 (uniform) / 541.7 (mixed) |
| non-ideal, lane on (same) | — | 574.4 / 574.1 |

  Scratch scales as ((n+4)/n)³. Composition adds the face-mass integrals (Pass 06) and the lane adds about 16 B/cell
  resident plus the slot lane. The fitted asymptote with composition is about 536 B/cell, above 512 at **any** whole-patch
  size. Non-ideal MHD at 32×24×24 is already above MP02 without the lane. **BLOCKED on Pass 21 (tiles).** The budget is
  not enlarged: `mhd_scratch_max_bytes_per_active_cell` stays capped at 512.
- **Multi-rank refusal (new).** `MhdRuntimeBridge::setCompositionTransport` refuses table + composition when
  `worldSize() > 1` with `MHD_UNSUPPORTED_PHYSICS`. The distributed stage-consistent completion (remote donors on
  sidecar + D_A) has no fixture that reaches it. Composition + constant coefficients on several ranks stays admitted, as
  before Pass 19. Its new in-attempt staging is unverified (**OPEN**).
- **`integration_mhd_amr_mpi_restarts:138`.** `prolongPatch` reports "prolongation produced a non-positive fine thermal
  energy even with the zero-slope magnetic split". This is CT/energy consistency, identical at baseline: **Pass 23**.
  The test cannot reach the composition hook.

### 12.3 Fixtures (G3, G9)

- **`integration_mhd_level_stepper_mpi` (real MPI), new `testClosureLane` (uniform and mixed coarse/fine rows).** It uses
  an η_ohm ∝ T provider, alternating two-composition closure per patch, and B_y = 0.2 sin 2πx (nonzero current).
  - The lane changes the result against the frozen model mu by 9.3e-7 (uniform) and 1.5e-6 (mixed), which shows the
    check is not vacuous.
  - Distributed owned leaves match the serial lane run within 1e-13.
  - A rank-0 fault at `exchange.halo.consume_later` rejects on all ranks, leaves state bitwise unchanged, and the retry
    succeeds.
  - Lane admission is refused collectively by MP02 (table above), so the comparison runs unadmitted. The refusal is
    asserted to be rank-consistent.
  - np2 **PASS**, np4 **PASS**. np1 fails at the earlier `testBudgets` MP02 admission, which is pre-existing and
    identical since `329e3b4`. `testClosureLane` returns early on one rank by design (the serial run is the reference).
- **`unit_composition_particle_closure`:**
  - `testLadderAndDustWeights`: C,O ladders, k electrons per nucleus, the C+ species electron owned by the ladder, dust
    adding mass without particles; independent census; the no-ladder control donates the C+ electron.
  - `testMeanMolecularWeightRefresh`.
  - PASS.
- **Variable-coefficient manufactured/refinement sequence (N06):** NOT_RUN. No independent manufactured solution with
  variable η and expansion exists in the tree, and the spec's order ≥ 1.8 needs the Pass 23 R-UCT/energy consistency.
  The test sources that cover N05/N06 are registered below. No order is claimed.

### 12.4 mu cache (G6)

- `CompositionParticleClosure::refreshMeanMolecularWeight(sidecar, rows)` is the single re-derivation:
  - stored species: M_c/P, or NaN when the row's closure is invalid;
  - analytic: the constant;
  - other kinds: untouched, returns false.
- `MhdRuntimeBridge` uses it after its store-time commit. The legacy hydro commits use it too: fixed-grid, single-rank
  AMR, and distributed AMR (final stage only).
- The fixed-grid path also recomputes the temperature mirror of owned rows from the refreshed mu.
- **OPEN:** the AMR temperature mirror is written by the scatter/reflux policy before the commit. It lags by one sweep;
  the mu cache itself does not.
- Writers that leave NaN (unknown), by convention: supernova feedback, migration unpack, AMR new rows, restart load. The
  restart payload does not carry mu. Until the next chemistry commit, consumers use their documented fallbacks:
  - temperature refresh: the Part-1 0.59;
  - thermochemistry, dust and SGS: 1.22.
- The MHD coefficient sampling never reads the cache; it uses the closure lane.

### 12.5 Ledger items (G8)

- **Stage scale factor.** Every coefficient evaluation takes the scale factor of its stage:
  - explicit substeps: `sub.scale_factor` (start) and `sub.scale_factor_end`;
  - RKL diffusion: `a_mid`;
  - the property model converts with rho, p ∝ a^-3 and B ∝ a^-2. The unit T(a) check covers a = 1, 0.5 and 0.125.
- **Table coordinates.** The coordinates are log10 ρ_phys [g cm^-3], log10 T [K] and log10 B [G] (B = 0 is a separate
  zero-field branch). Values outside the axes are refused, not extrapolated. The provenance string carries the file
  SHA-256, `composition_id` and `grain_model_id`, and `expected_sha256` is checked at load.
- **N05/N06 source registration:**
  - N05 (variable η table, no extrapolation, hash admission): the table provider unit tests and the new production-path
    test (η ∝ T inside the table axes; out-of-range refusal is covered only by the provider unit tests);
  - N06 (combined D+H+I manufactured order): not registered as runnable (see 12.3).
  - Neither is qualified. Qualification needs Pass 23 (consistency) and Pass 25 (campaign).
- **MP03 (owned-state/communication cap).** The lane adds 8 B per remote ghost cell to the halo import, inside the
  existing round cap (`exchangeStreaming` limits). The real-MPI lane test runs with the 64 KiB small budget. No MP03
  qualification is claimed.

### 12.6 Focused run after the gap closure

Command (MPI/HDF5/FFTW debug preset, root override for Open MPI):

```bash
ctest -R "composition|closure|mhd|hydro_shadow|amr_production_regrid|thermochem|gas_composition|hydro_amr" -j6
```

- Result: 36 tests, 22 PASS, 1 Skipped (`integration_mhd_composition_production_path`, exit 77, MP02), 13 FAIL.
- Every failing test is in the pre-existing list of §7.1.
- Messages checked this round:
  - `unit_composition_transport:129` (hydro face-record count);
  - `unit_hydro_shadow_c04_final:282`;
  - `unit_thermochemistry_backends:145`, identical at `329e3b4`;
  - `integration_mhd_ideal_reference:88`;
  - `unit_mhd_uct_face_consistency` (periodic face planes);
  - `integration_mhd_amr_mpi_restarts:138`;
  - `integration_mhd_level_stepper_mpi_1_rank` (MP02);
  - `integration_mhd_production_lifecycle` (MP02);
  - `integration_hydro_shadow_c04_mpi_{two,four}_rank` (collective snapshot publication abort).
- `integration_mhd_nonideal_reference` and `integration_mhd_hierarchy_runtime` timed out at the 120 s CTest limit
  under `-j6`.
- `integration_hydro_shadow_c04_workflow_strang`:
  - at `329e3b4`: aborts at the `scaleRow` [0,1] throw;
  - at `0d9f692` and with this gap work: fails later, at snapshot validation ("non-positive value in Masses").
  - The same message at `0d9f692` (built separately and run from a clean output directory) shows the gap work did not
    cause it. It is a downstream failure that the baseline abort hid. Root cause not investigated (**OPEN**).
  - Stale `integration_outputs/` from earlier runs gives a different, misleading message ("refusing to overwrite a
    committed science snapshot"); remove the directory first.

### 12.7 Remaining OPEN / BLOCKED

- **BLOCKED (Pass 21):** MP02 for composition MHD and for non-ideal MHD on these fixture patches. Until then the
  production path is verified only with the admission bypassed.
- **OPEN:**
  - multi-rank table + composition (refused) and multi-rank constant + composition (admitted, unverified);
  - AMR temperature-mirror lag (12.4);
  - restart/migration mu = NaN gap (12.4);
  - `unit_hydro_shadow_c04_final:282`;
  - `unit_composition_transport:129`;
  - `unit_thermochemistry_backends:145`;
  - `integration_hydro_shadow_c04_workflow_strang` snapshot Masses validation (exposed after the `scaleRow` fix);
  - `equilibrium_primordial` + table.
- **Pass 23:** `:138` prolongation energy; N06 order.
- **Pass 25:** qualification on a real table with real MPI 1/2/4 once Passes 21 and 23 land.

### 12.8 Files touched by the gap closure

- **New:**
  - `src/workflows/internal/mhd_composition_attempt.{hpp,cpp}`
  - `tests/integration/test_mhd_composition_production_path.cpp`
- **Modified:**
  - `CMakeLists.txt`
  - `include/cosmosim/physics/composition_transport.hpp`, `src/physics/composition_transport.cpp`
  - `include/cosmosim/physics/composition_particle_closure.hpp`, `src/physics/composition_particle_closure.cpp`
  - `src/hydro/hydro_shadow_reference.cpp`
  - `src/workflows/hydro_amr_runtime.cpp`
  - `src/workflows/internal/mhd_runtime_bridge.{hpp,cpp}`
  - `tests/unit/test_composition_particle_closure.cpp`, `tests/unit/test_amr_production_regrid.cpp`
  - `tests/integration/test_mhd_level_stepper_mpi.cpp`
  - `docs/configuration.md`, `docs/repair_state_recap.md`, `docs/repair_open_issues.md`
  - this ledger and the 18C1/18C2/18C3 ledger status lines
