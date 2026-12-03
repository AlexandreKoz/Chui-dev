# CHUI RT/BH/AGN + RMHD — implementation status, corrective pass 03

**Base:** `95e3c4bc2c8347102947dd21a22f689ad183c734` (origin/main, contains Pass 02 head `01cb769`).
**Branch:** `claude/fervent-dirac-bunpej`.
**Evidence state:** SOURCE ONLY. Nothing was configured, compiled, executed,
tested, simulated or benchmarked (user exception to AGENTS.md §10). Every
row's verification column is therefore **NOT_RUN**, and every science
capability is **NOT_QUALIFIED**.

Status vocabulary:

* `SOURCE_CLOSED_UNVALIDATED`: the source change addresses the whole finding;
  nothing was executed.
* `PARTIAL`: the named parts were done; the rest is listed.
* `FAIL_CLOSED`: admission refuses the capability with a named message.
* `NOT_IMPLEMENTED`: no runtime path exists.
* `ALREADY_ADDRESSED`: closed in an earlier pass; unchanged here.
* `EXCLUDED_RESEARCH`: outside the charter's scope.

Coefficient provenance: `chui_rt_bh_agn_coefficient_provenance_pass03_v01.md`.
Compatibility rules: `chui_rt_bh_agn_compatibility_amendment_v03.md`. RMHD:
`chui_rmhd_integration_specification_v02_addendum.md`.

## 1. Pass 02 audit E-series

| ID | Status | Verification | Evidence (source) | Remaining |
|---|---|---|---|---|
| E01 global RT ledger | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `radiation_runtime.cpp` `prepareInterval`: per-cell compensated increments, rank-ordered `allgatherBytesBounded` sums (deterministic), global invariants E_gas+(c/ĉ)ΣE and p_gas+ΣG/ĉ², gate 1e-9 on the **global** residual (isolated grey) | Cosmological RSLA ledger stays refused; photoionization energy channels are tallied but not gated |
| E02 collective protocol | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `bh_neighborhood.hpp` `collectiveStage` + `BhCollectiveFailure` + fault injection; every route/reply decode, RT source plan/fill, refresh, staged RT allocation, BH rounds 1–4 and AGN stats/commit plan stages are guarded (`bh_engine.cpp`, `agn_injection.cpp`, `radiation_sources.cpp`, `rt_bh_agn_bridge.cpp`) | MPI communicator failure itself stays unrecoverable (documented policy) |
| E03 atomic transactions | PARTIAL | NOT_RUN | `ModuleSidecarRegistry::prepare/publish` (noexcept publication). RT: `prepareInterval` → `prepareAgnRadiationReceipts` → one vote → `publishInterval` + `publishAgnRadiationReceipts`. AGN: staged owner postimage + sidecar + refinement queue before the vote. BH: withdrawal batch + owner postimage + DF reactions + sidecar under one vote (`bh_engine.cpp`). Seeding: records and sidecar prepared before the gas commit (`bh_seed_provider.cpp`) | Seeding particle append relies on capacity reserved by `preparePopulationGrowth`. Merger `commitParticleMigration` is the residual fallible step after the merger sidecar is prepared. `SourceTransactionBatch::commit` is post-vote mechanical but not declared noexcept |
| E04 inner grey increments | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `radiation_matter_coupling.cpp`: ΔE=αcG0, Δp=αG, ρΔu=ΔE−(p0·Δp/ρ+\|Δp\|²/2ρ); direct increments returned. **Plus** the vE drag transcription error fixed: (kF−kP) (PR-RT-05) | — |
| E05 RMHD fixture | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `tests/unit/test_rmhd_integration.cpp`: c=100, v≤1, u=1e-8; three face arrays; checks scaled to the exchanged energy; increment identities; equilibrium drag 4/3; positive admission of `configs/rmhd/grey_rmhd_reference.param.txt` | Radiation-modified magnetosonic wave, radiative MHD shock, joint regrid/migration and v28 HDF5 round trip are **not authored** |
| E06 region-wide AGN refinement | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Typed `AgnRefinementRequest` (BH id, interval, stored widths); `agnRefinementLatticeCover` covers every positive-weight recipient of width ≥ 2s; seven-point heuristic retired (`hydro_amr_runtime.cpp`, `agn_refinement_queue.cpp`) | Point budget (4096/request) can limit coverage; budget-limited count is recorded but not exported. Outflow-following refinement not implemented |
| E07 refinement rollback/restart | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Single authority: the `chui_agn_refinement_queue_v1` run-persistent sidecar in SimulationState, published inside the AGN transaction. Restored by whole-step rollback with the state; persisted by native restart | Restart round-trip test not authored |
| E08 bounded routing memory | PARTIAL | NOT_RUN | RT state staging is governed (`buildRadiationState` reservation); AGN thermodynamic touch capacity is reserved before the vote | Query/reply vectors of the support exchange and BH sidecar copies are still outside the governor |
| E09 mandatory donor authority | PARTIAL | NOT_RUN | AGN owner independently checks energy, mass, elements, metals, replay and dynamical mass before the vote. `SourceTransactionBatch::prepare` refuses sparse composition lanes (no allocation at commit) | The donor API is not yet the mandatory path for every production plan (legacy BH callback, stellar feedback) |

## 2. Historical findings (Audit 01 / Pass 01 / Pass 02: A, N, D)

| ID | Pass 03 status | Verification | Note |
|---|---|---|---|
| A01 | ALREADY_ADDRESSED | NOT_RUN | Legacy output guard unchanged; pass-03 keys are dumped only when selected, so existing normalized-config hashes are unchanged |
| A02 | ALREADY_ADDRESSED | NOT_RUN | Photoionization still FAIL_CLOSED (§4 RT-P0-02) |
| A03 | PARTIAL | NOT_RUN | Serial retirement path unchanged; mergers stay rank-local (FAIL_CLOSED for >1 rank) |
| A04 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Seeding sidecar prepared before the gas commit (E03). **Fixed a Pass 02 defect:** the code referenced an undeclared `parameters` instead of `par`, so this translation unit could not have compiled |
| A05 | PARTIAL | NOT_RUN | Atomic publication closed (E03); the overlap policy still defers shared-support momentum channels (no joint solve) |
| A06 | ALREADY_ADDRESSED | NOT_RUN | Boosted-frame fixtures not authored |
| A07 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Receipts prepared before the joint vote, published with RT (E03) |
| A08 | PARTIAL | NOT_RUN | Global gate fixes the MPI defect (E01); cosmological RSLA ledger remains refused |
| A09 | PARTIAL | NOT_RUN | See E09 |
| A10 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Pre-RT refresh is an agreed stage (`rt.pre_refresh`); the fixed-composition temperature-ratio approximation still needs qualification |
| A11 | ALREADY_ADDRESSED | NOT_RUN | Adds a third coherent jet model `spin_bz` (§5) |
| A12 | PARTIAL | NOT_RUN | See E08 |
| A13 | PARTIAL | NOT_RUN | RT remap stays first order |
| A14 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | See E06/E07 |
| A15 | PARTIAL | NOT_RUN | New spin/state flags (bits 9–12) and report counters; science export of the BH catalogue not implemented |
| A16 | PARTIAL | NOT_RUN | Refinement queue persisted. BH science export and restart-equivalence tests are absent |
| N01 | PARTIAL | NOT_RUN | Low-storage RT preserved (4 FP64 per group); joint recombination adds no lanes |
| N02 | ALREADY_ADDRESSED | NOT_RUN | — |
| N03 | FAIL_CLOSED | NOT_RUN | Stellar ionizing RT depends on photoionization admission |
| N04 | NOT_IMPLEMENTED | NOT_RUN | Ray/VET/MC kernels remain disconnected (§6) |
| N05 | PARTIAL | NOT_RUN | Magnetic injection refused; BH diagnostics partial |
| D01 | ALREADY_ADDRESSED | NOT_RUN | — |
| D02 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Routing internals, refresh and receipt paths now guarded (E02) |
| D03 | PARTIAL | NOT_RUN | 2/4-rank equivalence not established |
| D04 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | No allocation after mutation in the AGN/RT receipt stages (E03) |
| D05 | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Global gate (E01) |
| D06 | ALREADY_ADDRESSED | NOT_RUN | Same-ID regrid tests not authored |

## 3. RMHD R01–R10

| ID | Status | Verification | Note |
|---|---|---|---|
| R01 governing equations | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Mixed-frame grey G0/G verified against arXiv:2407.18304; transcription error fixed |
| R02 energy ownership | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Inner solver increments (E04) plus outer increment lanes (Pass 02) |
| R03 radiation force / thermochemistry | PARTIAL | NOT_RUN | Grey force corrected; ionizing RMHD refused (photoionization FAIL_CLOSED) |
| R04 integration | PARTIAL | NOT_RUN | Named policy `lie_end_of_interval` (MHD → BH → AGN → refresh → RT → receipts), first order, documented in the v02 addendum. A symmetric RT½–MHD–RT½ split needs a pre-transport RT stage in the time coordinator: NOT_IMPLEMENTED |
| R05 AMR/CT | PARTIAL | NOT_RUN | AGN refinement closed (E06/E07); first-order RT remap and integrated tests open |
| R06 MPI | PARTIAL | NOT_RUN | E01/E02 blockers closed in source; distributed BH lifecycle still FAIL_CLOSED |
| R07 magnetic AGN | FAIL_CLOSED | NOT_RUN | `physics.agn_magnetic_injection=true` refused; no CT edge-EMF injection |
| R08 persistence | PARTIAL | NOT_RUN | Reverse admission: uniform absence of RT records = authorized fresh initialization; mixed RT/non-RT rank files refused collectively (`output_restart_runtime.cpp`). No v28 round-trip test |
| R09 resources/admission | PARTIAL | NOT_RUN | Positive admission test authored; E08 open |
| R10 verification | PARTIAL | NOT_RUN | Fixture repaired (E05); pass-03 unit inventory authored |

## 4. P0 requirements (remaining after Pass 02)

| ID | Requirement | Status | Verification | Runtime trace / blocker |
|---|---|---|---|---|
| P0-ARCH-01 | Atomic shared ownership across BH/AGN/RT | PARTIAL | NOT_RUN | E03 |
| P0-ARCH-02 | Donor authority | PARTIAL | NOT_RUN | E09 |
| P0-ARCH-03 | Scheduler chronology | PARTIAL | NOT_RUN | R04 Lie policy named, not symmetric |
| P0-ARCH-04 | Restart / memory admission | PARTIAL | NOT_RUN | R08 and E07 closed; E08 open |
| P0-RT-01 | Distributed RT ledger | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | E01 |
| P0-RT-02 | Joint recombination / photoionization | PARTIAL | NOT_RUN | Joint backward-Euler stage with case-A KWH96 rates (`solvePhotochemistryImplicit`, `RadiationRuntimeSettings::joint_recombination`, default off). Admission stays FAIL_CLOSED: the species-evolving chemistry backend would double count recombination until it excludes RT-coupled species (not implemented) |
| P0-RT-03 | Stellar RT admission | FAIL_CLOSED | NOT_RUN | Depends on P0-RT-02 |
| P0-RT-04 | RSLA momentum ledger | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Global momentum invariant (isolated) |
| P0-RT-05 | Collective failure | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | E02 |
| P0-RT-06 | Source routing memory | PARTIAL | NOT_RUN | E08 |
| P0-RT-07 | Higher-order AMR RT remap | NOT_IMPLEMENTED | NOT_RUN | First order |
| P0-RT-08 | Cosmological energy bookkeeping | FAIL_CLOSED | NOT_RUN | Cosmological RSLA refused |
| P0-BH-01 | Distributed halo seeding | FAIL_CLOSED | NOT_RUN | No bounded distributed halo provider |
| P0-BH-02 | Distributed DF | FAIL_CLOSED | NOT_RUN | Local background only |
| P0-BH-03 | Distributed mergers | FAIL_CLOSED | NOT_RUN | Rank-local pair arbitration |
| P0-BH-04 | Donor accounting | PARTIAL | NOT_RUN | Withdrawal atomic (E03) |
| P0-BH-05 | Coefficient calibration/provenance | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Provenance ledger v01 |
| P0-BH-06 | Birth/retirement persistence and science output | PARTIAL | NOT_RUN | Persistence closed; science export absent |
| P0-AGN-01 | End-to-end atomicity | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | E03 (AGN) |
| P0-AGN-02 | Conservation / boosted tests | NOT_IMPLEMENTED | NOT_RUN | Fixtures not authored |
| P0-AGN-03 | Region-wide refinement | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | E06/E07 |
| P0-AGN-04 | Outflow tracking diagnostics | NOT_IMPLEMENTED | NOT_RUN | — |
| P0-PERF-01 | Live allocation staging | PARTIAL | NOT_RUN | Staged RT/AGN; routing open |
| P0-PERF-02 | Patch-parallel OpenMP/SIMD | NOT_IMPLEMENTED | NOT_RUN | No change this pass |
| P0-PERF-03 | Telemetry / load balance / scaling | NOT_IMPLEMENTED | NOT_RUN | — |

## 5. P1 features, one by one (runtime trace)

The trace format is config → typed data → canonical state → scheduler →
numerical update → transaction → rollback/restart → output → tests.

| ID | Feature | Status | Verification | Trace / blocker |
|---|---|---|---|---|
| P1-BH01 | Vector disk angular momentum | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `physics.bh_spin_model=kerr_thin_disk` → `BlackHoleEngineConfig` → `BlackHoleEngineRecord::disk_angular_momentum_code` (schema 2, existing field) → `BlackHoleEngine::advanceInterval` owner update (captured J from withdrawal, drain, LT torque reaction) → BH owner transaction (E03) → sidecar restart/rollback → report counters → `testAlignmentTorqueConservesMagnitude` |
| P1-BH02 | Kerr spin evolution | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `evolveBhSpinInterval` (`bh_spin.cpp`): King alignment, ISCO E/L, LT torque (\|J\| conserving), Thorne cap 0.998 with named saturation. Admission requires `physics.bh_allow_unqualified_p1_models=true`, scalar reservoir, relativistic ledger. Tests: spin-up and counter-aligned spin-down. PR-SP-06 placement must be re-checked |
| P1-BH03a | Thin accretion state | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | Spin-dependent η=1−E_isco; mechanical channels drawn from the binding energy first |
| P1-BH03b | Slim / super-Eddington state | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `physics.bh_accretion_state_model=thin_slim_madau2014`; Madau 2014 fit bounded by the thin remainder, trapped energy advected; flags `kBhFlagSlimState`, clamp counter. Super-Eddington growth follows from the supply (the reference-rate Eddington cap stays a separate key) |
| P1-BH03c | Thick / ADAF state | FAIL_CLOSED | NOT_RUN | `thick_thin_slim` refused: no pinned published thick-regime efficiency |
| P1-BH04a | NR remnant spin + radiated mass | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `barausseRezzollaRemnant` in the bound-pair merger when the spin model is active; GW energy booked in the mass-defect ledger; `kBhFlagNrRemnant`. BMR2012 erratum unchecked (gated) |
| P1-BH04b | Recoil | FAIL_CLOSED | NOT_RUN | CLZM 2007 ξ is not fixed by the primary text; not invented |
| P1-BH05 | Delayed binary lifecycle (pair IDs, hardening, GW inspiral) | NOT_IMPLEMENTED | NOT_RUN | Only Peters/Quinlan helpers exist; no persistent pair state |
| P1-BH06 | Resolved nuclear inflow supply | FAIL_CLOSED | NOT_RUN | `resolved_flux` refused (pre-existing) |
| P1-BH07 | Alternative seeds | NOT_IMPLEMENTED | NOT_RUN | — |
| P1-AGN01 | Magnetic CT jet injection | FAIL_CLOSED | NOT_RUN | R07 |
| P1-AGN02 | Resolved nozzle injection | FAIL_CLOSED | NOT_RUN | `physics.agn_nozzle=true` refused |
| P1-AGN03 | Spin-powered BZ jets | SOURCE_CLOSED_UNVALIDATED | NOT_RUN | `physics.agn_jet_model=spin_bz` + `agn_jet_mad_flux_fraction`, `agn_jet_bz_kappa` → `BlackHoleEngineParameters::bz_*` → `extractBlandfordZnajek` per spin substep (energy and J debited from the BH, area theorem enforced) → `pending_jet_energy_code` → momentum-entrainment jet injection. Test `testBzAreaTheorem` |
| P1-RT01 | Direct adaptive rays | NOT_IMPLEMENTED | NOT_RUN | Reference kernels not connected |
| P1-RT02 | VET closure | NOT_IMPLEMENTED | NOT_RUN | — |
| P1-RT03 | Monte Carlo reference | NOT_IMPLEMENTED | NOT_RUN | — |
| P1-RT04 | Hard UV/X-ray | NOT_IMPLEMENTED | NOT_RUN | No checksummed opacity/SED dataset supplied (none invented) |
| P1-RT05 | Dust/IR | NOT_IMPLEMENTED | NOT_RUN | No dust opacity dataset supplied |
| P1-GPU | Accelerator transport and coupled solve | NOT_IMPLEMENTED | NOT_RUN | — |

## 6. Admission matrix (pass 03)

| Profile | Admission |
|---|---|
| Grey M1 full-c isolated / cosmological (reference opacity) | Admitted, reference, NOT_QUALIFIED |
| Isolated RSLA grey | Admitted, reference |
| Cosmological RSLA | FAIL_CLOSED |
| Grey RMHD ideal_reference | Admitted, reference (positive admission test authored) |
| Photoionization / stellar ionizing RT | FAIL_CLOSED |
| Kerr spin + thin / slim + BZ jet | Admitted with `bh_allow_unqualified_p1_models=true`, NOT_QUALIFIED |
| Thick state, recoil, binaries, magnetic jets, nozzle | FAIL_CLOSED / NOT_IMPLEMENTED |
| Distributed seeding / DF / mergers | FAIL_CLOSED for `mpi_ranks_expected > 1` |
| Non-ideal RMHD, GPU | FAIL_CLOSED / NOT_IMPLEMENTED |

## 7. Deviations from the preflight plan

* The preflight announced BH sidecar schema 3. No new record fields were
  needed: the vector disk and spin state already exist in schema 2, and the
  state flags use previously reserved-zero bits. The schema stays at 2, and
  no compatibility path changes.
* R04 symmetric scheduling, distributed BH lifecycle, binaries, magnetic and
  nozzle injection and RT P1 were not implemented (see rows above).
