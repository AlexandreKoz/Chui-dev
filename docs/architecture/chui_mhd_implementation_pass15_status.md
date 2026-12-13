# CHUÍ MHD implementation Pass 15

Source-only overlay, 11 December 2026. All new execution **NOT_RUN** and all new qualification **NOT_QUALIFIED**. The comparison tree is the exact Pass 13B merge described below. No numerical or configuration defaults, governing caps, restart schemas, or existing test thresholds were changed.

## Findings

| Finding | Disposition | Production mechanism and remaining work |
|---|---|---|
| M07-01 | PARTIAL | `HydroAmrRuntime` → `runCandidateRegridTransaction` → `MhdRuntimeBridge::applyMagnetizedRegridPlan` / `acceptMagnetizedRegrid`. Only the candidate receives constrained refinement, fallback, gas and radiation remap, and single shared-face authority checks. Leaf-tiling, normative divergence, and global mass and thermal/kinetic/magnetic energy are checked before installation. The two/four-rank bridge fixture covers nonuniform gas and a remote fine neighbour. Mixed refine/coarsen, multiple distributed constrained parents, and every radiation coupling still need production-path tests. |
| M07-02 | PARTIAL | Regrid source state and private topology lanes coexist under admission. Per-operation hydro, radiation and face replacement hold their own leases through baseline transfer. All constrained planes and coverage are leased across the plan. Complete portability of STL capacity estimates and all directory, registry and assurance allocations remains open. |
| M07-06 | PARTIAL | The level stepper and regrid authority use bounded fragments and consume directly into admitted destination data. Migration fragments MPI packets but retains entire logical encoded and native records. |
| M07-11 | PARTIAL | `MigrationBalanceRuntime::rebalance` → `applyMeasuredRuntimeRebalancePlan` stages state and both schedulers, checks exact provider identity before transfer, validates the private candidate, then votes on admission before replacing authority. This applies to measured magnetized runtime migration. A field-streaming native decoder, exact global gas-ID/plan coverage proof, complete residency audit, and a two/four-rank combined migration/rollback fixture remain open. Fresh startup placement/compaction is a separate in-place path. Restart startup bypasses that path. Reuse for an initially magnetized input remains open. |
| M08-02 | IMPLEMENTED_UNVALIDATED | The controller block is prepared on every rank, including controller-only passes, and installed only after final accounting and acceptance. Failures discard the private block/lanes. A rejected insertion can still change hash bucket capacity inside the live registry, without changing its blocks or controller epoch. |
| M10-01 | PARTIAL | `planCompositeRefinement` replaces request, reply and demotion populations with one elected fixed rectangle, one in-place reply buffer, and fixed notice words. Consumption tracks the four subfaces of each coarse face, rejects duplicate or partial authority, and writes directly into the final plane constraints. Retained application vectors and older binding-directory arrays still have conventional capacity models. |
| M10-02 | PARTIAL | Regrid separates apply, local radiation remap, global tiling, magnetic consistency, conservation, local radiation validation and final controller/accounting. The bridge and migration packet paths agree fallible preparation before the affected collectives. The legacy startup planner, diagnostic call paths, directed AMR validation and exhaustive fault-seam coverage are still outside full closure. |
| M10-05 | PARTIAL | Production stepper checks the aggregate level-stepper envelope. Composite regrid removes replicated logical communications. Runtime migration includes retained records and full wire images in its cap model and budgets for smaller rounds. Conventional vector growth and legacy directed AMR acceptance traffic remain outside a proven aggregate MP03 envelope. |
| M10-09 | IMPLEMENTED_UNVALIDATED | Prepared tokens own the final publication proof for candidate regrid and magnetized runtime migration. Hydro, face and radiation subtransactions transfer retained growth from existing leases. The legacy rollback fixture helper and nonmagnetic measured reconciliation retain their previous interfaces. |
| M12-02 | PARTIAL | Regrid replies split by contiguous word ranges of one rectangle and never assemble a whole logical reply. Migration transfer remains bounded only at the packet layer and may reject a valid oversized record. That rejection is an unresolved capability gap. |
| M12-03 | PARTIAL | The candidate transactions and affected transport paths use explicit votes around fallible stages. Regrid preserves bridge epoch and generation on rejection and drops the derived stepper binding. Migration validates scheduler-aligned candidates and drained registers/history. Planner and validation legacy paths, full seam coverage, and MPI faults are still open. |
| M12-06 | PARTIAL | `MemoryGovernor::prepareBaselineCommit` and `prepareBaselineTransfer` check a held committed lease, safety-adjusted process limits and actual node pool fit. The critical converted publication paths avoid force-acquiring growth. Preflight bounds for all rebuilt migration internals, controller registry overhead, and accounts still using measured reconciliation remain incomplete. |
| M14B-01 | IMPLEMENTED_UNVALIDATED | Governed count/layout arrays and full result byte span/table storage use checked exact-size allocations. The legacy vector wrapper still uses its original materialized ownership interface. |
| M14B-02 | IMPLEMENTED_UNVALIDATED | The stepper packs immutable sends once into a flat allocation. Direct spans use bounded request storage and MPI receive/send/wait with no second explicit CHUÍ send packing copy. The receive round streams to the existing admitted ordering/decoder staging. Internal MPI storage remains opaque. |
| M14B-03 | IMPLEMENTED_UNVALIDATED | Actual held admissions decide the common round. Advisory credit can select the protocol minimum, which is tried under a real reservation. Larger refused rounds are halved collectively before any transfer. Attempt telemetry retains the achieved lease-backed high water on a later rejection. The shared-window node contention fixture and failed consumer fixture are source only. |
| M14B-04 | IMPLEMENTED_UNVALIDATED | The strict borrowed-span path validates the descriptor minimum, unique disjoint backing extents, outgoing span containment and committed reservations for the same governor/class. It prevents reusing the transport token for caller staging. Generic transport-only callers can still opt into the documented caller-owned contract, with explicit admission for the whole-host fixture. |

M07-04/05 and M08-01/03/04 retain the existing transfer, decoder and identity contracts. Newly checked decoder counts are bounded by remaining wire bytes before reserve. The exact provider vote preserves byte equality, including on zero-work ranks. M14B-03 high water describes acquired leases/explicit storage, while failed reservations contribute to the existing governor rejection count. It is not resident-set measurement. No MPI process-loss or communicator-error recovery is implemented.

## Live sets, publication and failure boundaries

- **Level stepper.** With `W` ranks, transport metadata is `2W sizeof(size_t) + 2W [2 sizeof(int) + sizeof(size_t)]`, or `48W` on the supported 64-bit ABI. Direct send adds `2W sizeof(MPI_Request)` plus one bounded receive array. Caller bytes include retained communication metadata, the send span table, one exact packed send allocation, and ordered/decoder storage. Those bytes are checked against the caller's held leases and counted once against the configured aggregate cap. Requests complete before the backing may change. Post-count failures and consumer failures use matched agreements. The latter run the remaining transfer schedule before voting. Other exchange APIs that materialize results additionally hold the result lease through byte and span-table destruction.
- **Regrid.** The process holds the live baseline, a private copy of affected cell, gas, identity, patch, composition, magnetic, radiation, and synchronization lanes, the largest one-operation image/layout and temporary energy work, all-plan constraint and metadata allocations, relevant proof buffers, and the controller stage. The constraint payload is `Σ constrained planes n₁n₂ (4×8 + 1 + 1)` bytes for fluxes, prescribed masks and coverage. Metadata includes entries, leaf descriptors and six coverage vector headers per refining entry. These constraints are used by the prolongation application after transfer. Communication owns one governed reply allocation up to 32 KiB and fixed stack frames of at most nine words. The gas, face and radiation subtransaction growth changes the provisional physical baseline without granting authority. World agreement comes after private application, local remap, tiling, magnetic consistency/divergence, mass/energy, radiation checks, and controller/final baseline preparation. The final baseline is `before - old_lanes + candidate_lanes - old_controller + prepared_controller`. Failure disposes of the candidate before retiring its charge. Success retires replaced lanes and publishes the held token without a release/reacquire gap. RT remap now admits lookup/record staging and shares the report's accounting for the spectral edge capacity.
- **Migration.** The original state and schedulers remain live while the separately leased clone, replacement state/scheduler build, planned native records, per-peer encoded and assembled records, remap/index tables and packet buffers coexist. The current analytical communication envelope is `native_record_bytes + Σ (max_outgoing_encoded + max_incoming_encoded) + peer_tables + sizing_control + 4 × packet_round_limit`. Sizing no longer builds a gas-patch population just to count wire bytes. Patch/particle sizing includes relevant composition, RT and magnetic data. Packets use peer count and ordered sequence/offset checks. Ownership/routing and scheduler rebuild, candidate radiation and thermal checks, candidate tiling and the same bridge shared-face/divergence checks all precede publication. Global gas mass and total energy are compared at the agreed scheduler scale factor. The final held token replaces the measured attributable state/scheduler bytes after the final vote. Unknown allocator/map overhead, gas scheduler staging, complete rebuilt-state capacity and cross-rank bijection of all stable IDs require further work. The older directed AMR payload validator can still materialize its own communications outside this packet envelope.
- **Governor.** A prepared token verifies `new_baseline ≤ old_baseline + held_capacity` and checks the existing simultaneous raw admission with safety margin and the attached node pool. Owned tokens retire the corresponding committed hold on publish. Borrowed tokens transfer only growth, leaving scratch covered until its owner is destroyed. The pool releases only the net decrease. Already-resident memory observation retains its separate reconciliation path. Conventional container metadata, allocator internals and MPI/backend bytes have the existing conservative/opaque accounting limits. The 48 GiB profile, 42 GiB safe level, 36 GiB nominal level, and default/approved 64/128 MiB communication budgets are unchanged.

## Fixture source and qualification gaps

- The existing registered `integration_collective_regrid_transaction_mpi_np{2,4}` target exercises controller final-accounting rejection and same-runtime retry; with HDF5 support it also seeds two distributed magnetic leaves and applies two real refinement transactions through the bridge with a matchable late authority-chunk failure, generation/epoch preservation, exact provider mismatch, and conservation/authority checks. Two of four ranks are idle in the four-rank case. This calls the production transaction helper and bridge, with fixture-supplied plans and no full workflow driver.
- The existing governed all-to-all fixture tests real shared-node window contention where available, exact caller-plus-transport admission, disjoint backing and token mismatch, bounded direct sends, late callback rejection and lease retirement. The exact limit is exercised on ranks without a shared-node peer. MPI assertions between exchanges are matched. The stepper fixture keeps existing numerical thresholds. The governor unit source checks prospective node/process coverage and rejection without publishing. The migration wire unit source checks v8 radiation sizing against the encoder.
- Still needed are mixed refinement/derefinement and multiple constrained parents in one distributed workflow plan, corrupt/missing fragments in that workflow, all rank-asymmetric and node-limited transaction seams, full particle/gas/scheduler/sidecar rollback and retry, and the joint MHD/radiation/RMHD production workflow regressions. No runtime test results are inferred from the source.
- Historical reports remain separate. Stabilization recorded MP02 fixture/cap failures and corrected several MP02/MP03 fixture shapes without raising the cap. Campaign II still recorded the Hall dispersion failure in Release and Debug timeout, the MHD AMR MPI restart failure, missing `/MHD/FaceFlux` in collective restart tests, and the AMR temporal history atomicity failure. Pass 15 did not rerun or resolve those results.
- Passes 17 (HDF5/restart), 19 (thermochemistry), 21 (tile solver), 23 (anisotropic curl derivation), and 25 (full validation, benchmarks and detailed telemetry) are **DEFERRED_OUT_OF_SCOPE**. The next action is independent source audit of this overlay.

## Input and overlay inventory

| Input | SHA-256 |
|---|---|
| `Chui-dev-main(7)(4)(1).zip` | `314d1fcd83bcdc132be085fb4578021cd03da746e12663b2fcbdd8f6b687299a` |
| `chui_mhd_pass13b_patch(1).zip` | `7c898fb4a84fe3d8fb504c0fde8791f08fefc4b226c448298469b950e2cd6ea1` |

Apply Pass 13B first at the repository root, then this overlay at that same root. Existing MPI and unit targets are extended in place. No deletions, renames, or new registrations are required.

29 complete files (28 modified, 1 new).

- `docs/architecture/chui_mhd_implementation_pass15_status.md`
- `include/cosmosim/core/memory_accounting.hpp`
- `include/cosmosim/core/memory_governor.hpp`
- `include/cosmosim/core/simulation_state.hpp`
- `include/cosmosim/mhd/mhd_level_stepper.hpp`
- `include/cosmosim/parallel/distributed_memory.hpp`
- `include/cosmosim/workflows/migration_balance_runtime.hpp`
- `src/amr/amr_hydro_orchestrator.cpp`
- `src/core/memory_accounting.cpp`
- `src/core/memory_governor.cpp`
- `src/core/simulation_state_species.cpp`
- `src/mhd/mhd_level_stepper.cpp`
- `src/parallel/distributed_memory_mpi.cpp`
- `src/parallel/distributed_memory_transport.cpp`
- `src/radiation/radiation_runtime.cpp`
- `src/workflows/hydro_amr_runtime.cpp`
- `src/workflows/internal/collective_regrid_transaction.cpp`
- `src/workflows/internal/collective_regrid_transaction.hpp`
- `src/workflows/internal/mhd_runtime_bridge.cpp`
- `src/workflows/internal/mhd_runtime_bridge.hpp`
- `src/workflows/internal/migration_wire.cpp`
- `src/workflows/migration_balance_runtime.cpp`
- `src/workflows/time_coordinator.cpp`
- `tests/integration/test_collective_regrid_transaction_mpi.cpp`
- `tests/integration/test_governed_alltoall_mpi.cpp`
- `tests/integration/test_mhd_level_stepper_mpi.cpp`
- `tests/unit/test_memory_governor.cpp`
- `tests/unit/test_migration_wire.cpp`
- `tests/unit/test_parallel_distributed_memory.cpp`
