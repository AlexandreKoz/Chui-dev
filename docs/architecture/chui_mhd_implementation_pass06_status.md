# CHUÍ MHD — requirements-closure ledger, pass 06 (closure directive)

Status vocabulary: `IMPLEMENTED_UNVALIDATED` (state 2: source + production
caller exist, nothing executed), `PARTIAL`, `OPEN` (state 1: missing),
`EXCLUDED` (outside the reference tier by REF/amendment). Nothing was
configured, compiled, tested or run; every evidence cell is `NOT_RUN`.
Pass-05 rows not listed here keep their pass-05 status
(`chui_mhd_implementation_pass05_status.md`).

## Work packages

| Req. | Status | Implementation / production caller | Ownership, memory | Verification source |
|---|---|---|---|---|
| A Dynamic magnetic AMR (refine/derefine, prolongation, restriction, energy reconciliation, positivity, transaction, rebind/epoch/plans) | IMPLEMENTED_UNVALIDATED | `MhdRuntimeBridge::applyMagnetizedRegridPlan` called by `HydroAmrRuntimeImpl::runAutomaticAmrRegrid` (MHD branch of `kHydroUpdate`, after gas store + composition); `replaceMagneticFacePatches`; `latticeGeneration`; capability guard removed | magnetic layout candidate + 9 patch-face scratch admitted (`kCanonicalPersistent` / `kScratchArena`) before allocation; commit by noexcept move; next bind rebuilds directory/epoch/topology/rounds | `test_mhd_production_lifecycle.cpp::testMagnetizedRegridThroughBridge` (G07/I08 single rank) |
| A Local subcycling tier | EXCLUDED | synchronized tier is the mandatory reference (REF, amendment R2); `mhd_amr.distributed_subcycling=false` kept | — | — |
| A Magnetic reflux-curl at regrid | NOT_APPLICABLE | synchronized stepper reconciles every stage (no pending registers at the regrid boundary; quiescence checked by the AMR owner) | — | — |
| B Magnetic MPI migration / rebalance | IMPLEMENTED_UNVALIDATED | `AmrPatchMigrationRecord::{has_magnetic_faces,magnetic_*}`, `packAmrPatchMigrationRecords`, `commitAmrPatchMigration` (same commit point), wire v6 encode/decode + wire/heap admission estimates; rebalance guard removed | inbound validation before commit; provider SHA inherited by zero-work ranks | `testMagneticPatchMigrationCommit`; real-MPI rebalance end-to-end test `OPEN` |
| C Stage-consistent composition (stage donors, flow reversal, AMR/MPI) | IMPLEMENTED_UNVALIDATED | per-stage `mass_integral[stage]`; `buildCompositionTransfers(..., stage)`; two-stage transaction in the MHD branch (single rank and `completeDistributedCompositionTransport` with intermediate commit + `addScaledDelta`) | delta + retained stage-A delta admitted (`kPhaseResident`) | `testStageConsistentCompositionWithFlowReversal`, `testFaceMassIntegralsMatchGasUpdate`, `testResolvedTransfersFromMhdProducer` |
| C Part-2 thermochemistry with MHD | IMPLEMENTED_UNVALIDATED | refusal removed; sources act on thermal `u` (magnetic energy face-owned, `E_c` rebuilt at load) | global-step retry restores gas, composition, faces | admission test updated; workflow-level MHD+Part-2 test `OPEN` |
| C composition-dependent mu in non-ideal coefficient temperature | OPEN | provider still uses Part-1 reference mu | — | — |
| D Certified face-flux IC import | IMPLEMENTED_UNVALIDATED | `io::{probe,read}MhdFaceFluxInitialConditions`; seed `imported_face_flux`, key `mhd_io.initial_field_path`; bridge `seedFreshField` (geometry/epoch/SHA/divergence; strict shared-face check at bind) | table + local faces admitted before reading; 8 MiB hyperslabs | `testCertifiedFaceFluxImportAndFaceFluxOutput` |
| D Seeds (uniform, analytic, stochastic, shock, composite) | IMPLEMENTED_UNVALIDATED | pass 05 | pass 05 | pass 05 |
| E Numerics (SSPRK2, PLM/PPM, HLLD/HLLE, UCT/R-UCT, non-ideal, RKL2, Hall) | PARTIAL | unchanged this pass; R-UCT kept (exact 1-D reduction, D-MHD-05-R-UCT); multidimensional energy consistency and Tóth–Roe equivalence not derived | — | pass 05 gates (NOT_RUN) |
| F Single-patch RKL2 512 B/cell | IMPLEMENTED_UNVALIDATED | stage-0 energy-only lane; RKL2 L(Y0) EMF lent from slot signal lanes (`lendRklEmf`/`returnRklEmf`, `signals_lent`); planner mirrors both | 504.3 B/cell formula (32^3 PPM, Ohmic) | `testGovernedLevelAdmissionPositive` (new single-patch Ohmic case) |
| F Tile splitting of oversized patches | OPEN | — | — | — |
| F Per-peer MPI waits, per-phase HWM, OpenMP determinism audit | OPEN | — | — | — |
| G Optional `/MHD/FaceFlux` output (typed request) | IMPLEMENTED_UNVALIDATED | `mhd_io.output_face_flux`; snapshot v7 writer; group-path writer/reader | streamed 8 MiB hyperslabs | `testCertifiedFaceFluxImportAndFaceFluxOutput` (group readback) |
| G Full v7 snapshot readback test | OPEN | — | — | — |
| G Observables / CR / RT-MHD / AGN-magnetic / GPU / linear-response neutrinos | EXCLUDED (guards kept) | outside the MHD reference tier | — | — |

## Files touched in pass 06

`CMakeLists.txt`; `include/cosmosim/core/{config,simulation_state}.hpp`;
`include/cosmosim/io/mhd_restart_state.hpp`;
`include/cosmosim/mhd/{mhd_geometry,mhd_level_stepper,mhd_runtime_adapter,mhd_step_operator}.hpp`;
`include/cosmosim/physics/composition_transport.hpp`;
`src/core/{config,simulation_state_species}.cpp`; `src/io/{mhd_restart_state,snapshot_hdf5}.cpp`;
`src/mhd/{mhd_level_stepper,mhd_runtime_adapter,mhd_step_operator}.cpp`;
`src/physics/composition_transport.cpp`;
`src/workflows/{hydro_amr_runtime,runtime_capabilities}.cpp`;
`src/workflows/internal/{mhd_runtime_bridge,migration_wire}.{hpp,cpp}`;
tests `tests/integration/{test_mhd_amr_mpi_restarts,test_mhd_hierarchy_runtime}.cpp`,
`tests/unit/test_composition_transport.cpp`, new
`tests/integration/test_mhd_production_lifecycle.cpp`; docs
`docs/{configuration,output_schema}.md`, `docs/architecture/decision_log.md`,
this ledger.

## Exact remaining source changes

1. Real-MPI end-to-end rebalance + regrid test through `TimeCoordinator` (2/4 ranks).
2. Composition-dependent mu for non-ideal coefficient temperatures.
3. Tile splitting of patches whose single-slot plan exceeds 512 B/cell.
4. Per-peer MPI wait timers, per-phase/per-class HWM, OpenMP determinism test.
5. Full v7 snapshot writer→reader test including `/MHD/FaceFlux`.
6. I06/I07/I10/N02/N06/N08 test sources (pass-05 list).


## Cross-campaign note (extended physics corrective pass 04, 2026-11-30)

Audit 03 findings A03-01..A03-06 against this pass were addressed in source by the extended-physics
corrective pass 04 (`chui_extended_physics_corrective_pass04_state.md`): real-governor lifecycle
fixture, magnetic regrid baseline handoff, stage-A composition lease lifetime, table coefficients +
composition fail-closed, collective regrid pre-image rollback, inbound magnetic record physical
validation, refreshed refusal reasons. All NOT_RUN / NOT_QUALIFIED.
