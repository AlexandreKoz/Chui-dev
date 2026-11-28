# CHUÍ MHD — implementation ledger, pass 05 (corrective campaign)

**Status vocabulary:** `OPEN`, `IN_PROGRESS`, `IMPLEMENTED_UNVALIDATED`, `PARTIAL`,
`FAIL_CLOSED`, `NOT_APPLICABLE`. No row is `PASSED` or `CERTIFIED`.
**Source-only campaign:** nothing was configured, built, compiled, tested,
simulated or benchmarked; nothing was committed, pushed, reset or stashed.
Every evidence cell is `NOT_RUN`. Compile viability of every edited file is
UNVERIFIED (static reading only). A guard is reported as `FAIL_CLOSED`, never as
the capability it protects. Columns separate: source presence, mathematical
derivation, reachable production dispatch, guarded gap, evidence.

Inputs: REF `chui_mhd_architecture_specification_v01.md`, PERF
`chui_mhd_memory_performance_specification_v01.md`, AMEND
`chui_mhd_dev_branch_compatibility_amendment_v01.md` (v26 restart, v7 snapshot),
pass-04 ledger, audit `chui_mhd_after_action_audit_20261127_pass05.md` (added
from the pass-05 bundle with `agent_prompts/chui_mhd_corrective_pass05_prompt_v01.md`).

## 0. Worktree identity

| Field | Value |
|---|---|
| Repository | `/home/user/Chui-dev` (existing clone) |
| Branch | `claude/nifty-ramanujan-ste2kb` |
| HEAD at start and end | `85ceb53` (merge of pass 04; no commit made) |
| Status at start | clean |
| Status at end | 37 modified tracked files, 5 new files (see §7) |
| Static checks | `git diff --check` (clean); textual inspection only |

## 1. New P0/P1 findings (M05-01..06)

| ID | Status | Paths / symbols | Production caller | Authority / memory lifetime | Regression source | Remaining gap | Evidence |
|---|---|---|---|---|---|---|---|
| M05-01 R-UCT scratch undercount | IMPLEMENTED_UNVALIDATED | `MhdStageWorkspaceLayout`, `mhdStageWorkspaceLayout`, `MhdStageWorkspace::{reserve,borrows_edge_outputs}`, `MhdFaceSignalPatch::k_lanes_per_normal`, `MhdEdgeEmfStorage::reserveLanes`, `MhdLevelStepper::{planMemory,ensureAllocated,measuredCapacity,stage0GasLane}`, `BorrowedEdgeOutputs`, `NonIdealCoefficientLease`, `nonIdealSlotCounts`, `foldCoefficientLanesIntoSignals`; `estimatePatchMemory` on the same descriptor; `MhdNonIdealWorkspace::energy_rate_stage` no longer allocated; plan covers previously allocated families; exchange-scratch plan fixed | `MhdRuntimeBridge::bind` → `admitMemory`; every `advance` | slot lanes allocated once at the planned per-lane max (no replacement coexistence during growth); slot owns no EMF/record lanes; stage-0 gas only with non-ideal | `test_mhd_hierarchy_runtime.cpp::testGovernedLevelAdmissionPositive` (32^3 PPM/PLM ideal, PPM Hall, PLM Ohmic 2 leaves/1 slot, 64x32x16, 4x16^3/2 slots; plan vs independent formula vs measured vs governor), `testGovernedLevelAdmissionTightRefusal` | Formula (not measured): 443.7 / 425.6 / 503.5 B/cell (32^3 PPM ideal / PLM ideal / PPM Hall, one leaf per slot); RKL2 single-leaf slot exceeds 512 and is refused (needs >= 2 leaves per slot). Re-growth of the three donor lanes when non-ideal is first admitted after an ideal allocation is a transient old+new coexistence of 3 lanes (bounded, unaccounted) | NOT_RUN |
| M05-02 retained comm high water | IMPLEMENTED_UNVALIDATED | `MhdLevelStepper::{planExchangeRounds,roundKey,runItems,runItemsRound,exchangeRoundOverheadBytes,exchangeItemModelBytes,communicationCapacityBytes}`, `Item::ordinal`, `ExchangeRounds{boundaries,max_local_round_bytes,max_item_bytes}`, `releaseThenReserveExact`; `m_send_values`/`m_recv_values` removed; `MhdLevelAdvanceResult::communication_peak_bytes`, `MhdRuntimeTelemetry::communication_peak_bytes`, counters `mhd_communication_round_peak_bytes`, `mhd_communication_peak_bytes_run` | every stepper exchange; `admitMemory` reservation | per-peer wire buffers sized exactly per round, released before growth; received payloads freed per round; round model = 2x8xvalues per side (wire + transport round buffer) + per-peer headers/metadata; runtime check against the reservation | `testMultiPeerBoundedCommunication` (4 ranks incl. zero-work, alternating peers), `testLargeDestinationSubdivision`, `testBoundedExchangeRoundsMatchUnsplit` (pass 04), `tests/integration/test_mhd_level_stepper_mpi.cpp` (1/2/4 ranks) | Single item > explicit maximum refused (no value-range split of one item); MPI-library internal buffers belong to `external_runtime_reserve_bytes`; proposal exchange is `O(world x proposals)` and bounded by the budget | NOT_RUN |
| M05-03 collective preparation | IMPLEMENTED_UNVALIDATED | `planExchangeRounds` three agreed seams before exchange/allreduce; packing/receive seams; `injectFault` / `MhdLevelStepperConfig::test_fault_injection`; bridge boundary-budget accumulation agreed before its reduction; composition neighbour/identity seams agreed | `admitMemory`, every exchange, bridge `advance`, bridge `bind` | — | `testOneRankPreparationFailureAgreed` (5 seams, `CheckedTransport` detects mismatched collectives), MPI fault case | Seams outside the MHD stepper/bridge (generic workflow) not audited | NOT_RUN |
| M05-04 pre-admission / lease lifetime | PARTIAL | `TableMhdCoefficientProvider::admissionBytes` + bridge `m_provider_reservation` (declared before the provider); `MhdSnapshotFieldSampler` governed (`kDiagnostic`, lease outlives storage); composition neighbour cache admitted before allocation; stochastic mode table admitted | bridge ctor; snapshot v7 writer; bind | leases live as long as the owners | none new (fault-injection per seam not written for these) | `buildDirectory` local descriptor vector still built before admission; retained remote directory after lease release; topology post-hoc bound not replaced by measured sizing; per-seam fault tests | NOT_RUN |
| M05-05 seed cost | IMPLEMENTED_UNVALIDATED | `stochasticSeedPotential` closed-form sinc integrals over a shared immutable table, `stochasticSeedModeCount/TableBytes/Work`, `k_stochastic_seed_algorithm`; bridge forecast (cap 2^38 mode-edge products/rank) + admission; composite wrapper no longer applied | `seedFreshField` | table: `kScratchArena` for the seeding scope | `testCompositeStochasticSeedAndShock` | Cap value is an engineering bound, not measured; provenance id is not yet written into snapshot/restart attributes | NOT_RUN |
| M05-06 neutrino journal scope | IMPLEMENTED_UNVALIDATED (MHD + linear_response FAIL_CLOSED) | `NeutrinoSpectralSource` ctor reserves journal rows for every method (+ reservation for transfer_ratio), `beginTransaction` capacity precheck, two-pass `restore` (`Reader::skipVec/vecInto`); `GravityRuntimeImpl::beginCycleTransaction` opens the neutrino journal before marking the cycle open | gravity cycle transaction | live history + sidecar + journal; no restore temporaries | `test_neutrino_methods.cpp::testTransactionScopeAllMethodsAndSafeRestore` | Workflow-level injected rejection after PM refresh; multi-rank; combined MHD retry run | NOT_RUN |

## 2. Previous findings (M03-01..15, M04-01..05)

| ID | Status | Pass-05 change (paths / symbols) | Remaining gap | Evidence |
|---|---|---|---|---|
| M03-01 global epoch | IMPLEMENTED_UNVALIDATED | unchanged; real-MPI stale-epoch case added (`test_mhd_level_stepper_mpi.cpp`) | production-bridge MPI test | NOT_RUN |
| M03-02 composition transport | IMPLEMENTED_UNVALIDATED (sources FAIL_CLOSED) | `MhdLevelAdvanceOptions::produce_face_mass_integrals`, `PatchRuntime::mass_integral`, `MhdFaceMassIntegralTarget` + `evaluateIdealStage(..., mass_integral)`, `MhdLevelStepper::{faceMassIntegral,boundaryFaceNeighbours}`, `MhdBoundaryFaceNeighbour`; `CompositionFluxAccumulator::recordResolvedTransfer/ResolvedSide`; `MhdRuntimeBridge::{setCompositionTransport,resolveCompositionNeighbours,buildCompositionTransfers}`; `HydroAmrRuntimeImpl` magnetized kHydroUpdate commits composition (single rank: prepare/commit; MPI: `completeDistributedCompositionTransport`); pass-04 runtime refusal replaced; capability guard re-scoped to Part-2 SOURCES | SSPRK2 stage-0 donor fractions (first-order donor, the Part-2 law; per-stage donors not adopted, D-MHD-05-COMPOSITION); Part-2 thermochemistry sources under MHD have no verified total-energy closure, so `part2ThermochemistrySelected` stays refused; since a sidecar is created only under a Part-2 backend (and refused under legacy_cooling), the wired transport is NOT reachable from any admitted configuration - it is production source behind the source guard, exercised only by its test sources; no end-to-end workflow test | NOT_RUN |
| M03-03 run-wide checkpoint | IMPLEMENTED_UNVALIDATED | unchanged | distributed empty-rank restart | NOT_RUN |
| M03-04 pre-admission | PARTIAL | see M05-04 | see M05-04 | NOT_RUN |
| M03-05 bounded staging | IMPLEMENTED_UNVALIDATED | superseded by M05-02 item rounds | see M05-02 | NOT_RUN |
| M03-06 peak coexistence | PARTIAL | slot EMF/record duplicates removed; ideal stage-0 gas aliased; coefficient lanes shared | global retry copy + stepper rollback + bridge gas staging still coexist; no measured reconciliation (plateau harness written) | NOT_RUN |
| M03-07 regrid / migration | FAIL_CLOSED | none (kernels `MhdAmrSynchronizer::{prolongPatch,restrictPatch}` exist but are not integrated) | governed refine/coarsen + magnetic migration transaction on `amr_production_regrid` / rebalance; G07/I08 production tests | NOT_RUN |
| M03-08 R-UCT | IMPLEMENTED_UNVALIDATED (candidate) | decision record D-MHD-05-R-UCT (exact 1-D reduction for every face-solver path); oblique convergence, shared-edge, low-beta tests | magnetic-energy consistency, discontinuities (I06), coarse/fine edge behaviour | NOT_RUN |
| M03-09 AMR transfer math | PARTIAL | none | Tóth–Roe equivalence, random-curl cycles, production integration | NOT_RUN |
| M03-10 seeds / IC | PARTIAL | closed-form seeds; `magnetized_shock` (`MhdInitialFieldSeedConfigMode::kMagnetizedShock`, parse/serialize/validate, bridge); two-level stochastic test | imported certified face-flux HDF5 IC not implemented (no key) | NOT_RUN |
| M03-11 stage domains / init | IMPLEMENTED_UNVALIDATED | unchanged | hierarchical segment path | NOT_RUN |
| M03-12 boundary budgets / output | PARTIAL | boundary accumulation agreed before reduction | `/MHD/FaceFlux` typed request; v7 readback/complete-marker test; conservation report integration | NOT_RUN |
| M03-13 geometry / sampler | IMPLEMENTED_UNVALIDATED | sampler governed (M05-04) | — | NOT_RUN |
| M03-14 telemetry | PARTIAL | communication round peak, measured capacity breakdown, plateau harness (RSS/PSS, accounting delta) | per-peer MPI waits, per-phase/per-class HWM within an interval, OpenMP determinism audit | NOT_RUN |
| M03-15 CMake / labels | IMPLEMENTED_UNVALIDATED | `integration_mhd_level_stepper_mpi_{1,2,4}_rank` (labels `mhd;mpi;integration`), `bench_mhd_allocation_plateau` | — | NOT_RUN |
| M04-01 neutrino retry | IMPLEMENTED_UNVALIDATED (combined path FAIL_CLOSED) | see M05-06 | combined MHD retry | NOT_RUN |
| M04-02 species observables | FAIL_CLOSED | transport dependency closed in source (M03-02) | observables publication lifecycle (M04-03) | NOT_RUN |
| M04-03 observable lifecycle | FAIL_CLOSED | none | accepted-boundary publication | NOT_RUN |
| M04-04 CR/RT/AGN magnetic | NOT_APPLICABLE (refusals preserved) | none | — | NOT_RUN |
| M04-05 cosmology seam | IMPLEMENTED_UNVALIDATED (verification source) | none | I10 coupled test | NOT_RUN |

## 3. REF gates (all NOT_RUN; thresholds unchanged)

| ID | Status | Test source (pass 05 additions in bold) | Remaining |
|---|---|---|---|
| G01 | PARTIAL | `testZeroFieldLimit` | order study |
| G02 | PARTIAL | discrete complex, R-UCT divergence | MPI/AMR topologies |
| G03 | PARTIAL | per-step checks | 1000 steps with dynamic AMR+MPI (regrid refused) |
| G04 | PARTIAL | two-level conservation, **face-mass integral bookkeeping** | open-boundary budget closure |
| G05 | PARTIAL | fallback assertions, **low-beta R-UCT** | certified smooth problems |
| G06 | PARTIAL | in-process ranks, **real MPI 1/2/4 (`test_mhd_level_stepper_mpi.cpp`)** | production-bridge MPI |
| G07 | OPEN (FAIL_CLOSED) | transfer helpers | production regrid |
| G08 | PARTIAL | v26 roundtrips | v7 readback |
| G09 | PARTIAL | **governed positive admission**, plateau harness | long run |
| I01 | PARTIAL | `testAlfvenConvergence` | — |
| I02 | PARTIAL | **`testObliqueAlfvenConvergenceRuct`** | full eigenmode suite |
| I03 | PARTIAL | `testBrioWu` | high-res reference |
| I04/I05 | PARTIAL | unchanged | campaigns |
| I06 | OPEN | — | blast/rotor/current sheet |
| I07 | OPEN | — | dynamo |
| I08 | OPEN (FAIL_CLOSED) | — | dynamic crossing |
| I09 | IMPLEMENTED_UNVALIDATED | expansion tests | production run |
| I10 | OPEN | — | coupled cosmological waves/gravity |
| N01/N03/N04/N05/N07 | PARTIAL | unchanged | campaigns |
| N02/N06/N08 | OPEN | — | C-shock, expanding MMS, collapse |

## 4. PERF gates (all NOT_RUN)

| ID | Status | Note |
|---|---|---|
| MP01 | IMPLEMENTED_UNVALIDATED | plan == measured by family (test source) |
| MP02 | IMPLEMENTED_UNVALIDATED | cap 512 B/cell unchanged; corrected formula values in §1 |
| MP03 | IMPLEMENTED_UNVALIDATED | round high water incl. transport buffers; 64/128 MiB unchanged |
| MP04 | OPEN | no host-envelope measurement |
| MP05 | PARTIAL | plateau harness source (`bench_mhd_allocation_plateau`) |
| MP06 | PARTIAL | new seams admitted; regrid refused |
| MP07 | PARTIAL | MHD-off paths: only additive members/defaults touched; composition owner gains one method; neutrino transfer_ratio gains a small reservation (behaviour change for governed non-MHD runs: +6 x k_bins doubles charged) |
| MP08/MP09/MP11 | PARTIAL | unchanged |
| MP10 | NOT_APPLICABLE | GPU refused |
| MP12 | PARTIAL | round peak counters, RSS/PSS in harness; per-peer waits missing |
| BP01–BP10 | PARTIAL | unchanged; not comparative evidence |

## 5. Derivations (source-based)

* **Scratch (M05-01).** Per patch of `n` cells: slot lanes = 9 (n+2g)^3 + Σ_a (n_a+1)(n_t1+4)(n_t2+4) + 4 Σ_a (n_a+1)(n_t1+2)(n_t2+2) (three x-normal donors at max(signal, (n+2)^3) with non-ideal) + 6 boundary-energy planes (non-ideal) + samples; resident = rollback (gas6 + faces3) + stage-0 faces3 + increment gas6 + EMF edges3 + records + import (+ stage-0 gas6, rate, energy records with non-ideal; RKL2 and integral families as before; + faces3 for mass integrals).
* **Mass integral (M03-02).** Stage 1 `I = dt F0/a0`; stage 2 `I = I/2 + (dt/2) F1/a1`, equal to the SSPRK2 gas mass update `rho^{n+1} - rho^n = -(1/dx) Δ(dt/2)(F0/a0 + F1/a1)`; boundary faces use the reconciled records, so shared faces carry one value and coarse faces the fine sum.
* **Rounds (M05-02).** Each rank's list is a subsequence of a rank-invariant total order; the union of boundary proposals refines every rank's own partition, so each rank's round fits its own budget and the application order is the unsplit order.
* **Seeds (M05-05).** `∫_0^L sin(k·x0 + k_d t) dt = L sinc(k_d L/2) sin(k·x0 + k_d L/2)` (cos analogous); `sinc(u) = 1 - u²/6 + u⁴/120` for `|u| < 1e-4`.
* **R-UCT (M03-08).** See decision log D-MHD-05-R-UCT.

## 6. Runtime modes

Entering source paths (UNVALIDATED): synchronized static leaf AMR, serial and
MPI, ideal and constant/table non-ideal, legacy cooling sources, gravity +
cosmology, background_only/transfer_ratio neutrinos, v26/v7 IO, composition
transport for an existing sidecar. Refused (FAIL_CLOSED): Part-2
thermochemistry sources, observables/instruments, linear-response neutrinos,
regrid, multi-rank rebalance, subcycling, chemistry provider, GPU, hydro
shadow, effective EOS/dual energy, RT+MHD, CR, AGN magnetic injection,
`output_divergence_diagnostics=false`.

## 7. Files touched

Build: `CMakeLists.txt`. Core: `include/cosmosim/core/config.hpp`, `src/core/config.cpp`.
MHD: `include/cosmosim/mhd/{mhd_geometry,mhd_induction,mhd_initial_conditions,mhd_level_stepper,mhd_memory,mhd_step_operator,mhd_transport}.hpp`, `src/mhd/{mhd_geometry,mhd_initial_conditions,mhd_level_stepper,mhd_level_topology,mhd_memory,mhd_step_operator,mhd_transport}.cpp`.
Physics: `include/cosmosim/physics/composition_transport.hpp`, `src/physics/composition_transport.cpp`.
IO: `src/io/snapshot_hdf5.cpp`. Neutrinos: `src/neutrinos/neutrino_linear_response.cpp`.
Workflows: `src/workflows/{gravity_runtime,hydro_amr_runtime,runtime_capabilities}.cpp`, `src/workflows/internal/mhd_runtime_bridge.{hpp,cpp}`.
Tests: `tests/integration/{test_mhd_hierarchy_runtime,test_mhd_ideal_reference}.cpp`, `tests/unit/{test_composition_transport,test_neutrino_methods}.cpp`, new `tests/integration/test_mhd_level_stepper_mpi.cpp`.
Bench: new `bench/mhd/bench_mhd_allocation_plateau.cpp`.
Docs: `docs/{configuration,profiling,repair_open_issues,repair_state_recap,validation_plan}.md`, `docs/architecture/{decision_log,runtime_truth_map}.md`, this ledger, the pass-05 audit, the pass-05 prompt.
No snapshot/restart schema change (v26/v7 unchanged; no v27 collision).

## 8. Continuation (in order)

1. Owner compile cycle (not executed here): `cmake --preset cpu-only-debug`, `cmake --build --preset build-cpu-debug`; fix compile errors; `ctest --preset test-cpu-debug -L mhd --output-on-failure`; `ctest --preset test-cpu-debug -R "composition_transport|neutrino_methods|restart_checkpoint_roundtrip"`; MPI preset for `integration_mhd_level_stepper_mpi_*`; run `bench_mhd_allocation_plateau`.
2. M03-07/M03-09: magnetic regrid/coarsen transaction on `amr_production_regrid` using `MhdAmrSynchronizer::{prolongPatch,restrictPatch}` (old/new topology coexistence, gas thermal reallocation, epoch bump, rollback on any rank's failure), then magnetic face payloads in rebalance migration; G07/I08 production tests; lift `amr_regrid_mode`/rebalance guards only after.
3. Part-2 source closure under MHD (thermal/magnetic split in thermochemistry, dust, chemistry), then lift `part2ThermochemistrySelected` refusal; workflow-level composition test with MHD (single rank and MPI).
4. Imported certified face-flux IC (typed key, schema, certification), `/MHD/FaceFlux` typed request, v7 readback test; seed provenance attribute (`stochastic_fourier_closed_form_v2`).
5. M05-04 remaining seams (descriptor vector, remote directory lifetime, measured topology sizing) with per-seam fault tests; per-peer MPI waits; OpenMP determinism audit.
6. I06/I07/I10/N02/N06/N08 test source; MHD + linear_response combined retry run before lifting that guard.
