# CHUI MHD — Pass 17A2 status: bounded migration stream, exact pure-migration proof, governed directed proof, measured cost hooks

**Date:** 2026-12-21. **Mode:** feature/repair, owner-authorized CMake configure, build and
CPU Debug CTest only. No simulations, benchmarks, dependency installation, commit or push.
**Base:** `257017c1ffa44e1c78a8b4ecd1c6397ae1555d96` plus the uncommitted Pass 17A1 worktree
(`chui_mhd_implementation_pass17a1_status.md`). Branch: `claude/trusting-planck-vkt1xg`.
**Reference audit:** `chui_mhd_independent_audit_20261220_pass16r.md` (M16-02, M16-03, M16-04,
the remaining M16-06, and the source hooks for M16-07).

What did not change:
- solver mathematics and numerical tolerances;
- configuration keys and resource caps;
- snapshot, restart and science schema versions (v25/v26/v27/v28, science v6/v7).

The only wire version bump is the transient in-flight migration fragment format
(`k_fragment_wire_version` 1 → 2). It is never persisted.

**Overall status: PARTIAL.**

| Item | Status | Validation |
|---|---|---|
| M16-02 sender side | IMPLEMENTED | CPU unit evidence; MPI round loop compile-checked only |
| M16-02 receiver into candidate lanes | OPEN | — |
| M16-03 directed-proof governance | IMPLEMENTED_UNVALIDATED (MPI) | — |
| M16-03 full live-set preadmission | OPEN | — |
| M16-04 pure-migration exact proof | IMPLEMENTED | CPU unit evidence; MPI path unvalidated |
| M16-04 regrid G07 / parent boundary flux | OPEN | — |
| M16-07 hooks | IMPLEMENTED | Calibration remains Pass 25 |
| Real-driver 2/4-rank migration and regrid fault fixtures | NOT ADDED | No MPI here to validate them |

Distributed MHD remains NOT_QUALIFIED.

## 1. Execution evidence (this container)

MPI and HDF5 are absent (`mpicc`, `mpiexec`, `mpi.h`, `hdf5.h`). No installation was
authorized. **Every MPI preset and MPI test is BLOCKED (missing dependency).**

| Step | Command | Outcome |
|---|---|---|
| Configure | `cmake --preset cpu-only-debug` | PASS |
| Build (all targets) | `cmake --build --preset build-cpu-debug -j4` | PASS (exit 0, no warnings in changed units) |
| New unit test | `./build/cpu-only-debug/test_unit_migration_stream` (also `ctest -R unit_migration_stream`) | PASS (asserts enabled: `-UNDEBUG`) |
| Existing wire test | `ctest -R unit_migration_wire` | PASS |
| Full suite | `ctest --preset test-cpu-debug -j4 --timeout 600` | 240 tests, 28 failed, 4 skipped. All failures are baseline (§8). |
| MPI branches, compile only | `-fsyntax-only` of `migration_balance_runtime.cpp`, `hydro_amr_runtime.cpp`, `time_coordinator.cpp`, `distributed_memory.cpp`, `distributed_memory_mpi.cpp`, `collective_regrid_transaction.cpp`, `runtime_services.cpp`, `migration_exact_proof.cpp` against a scratch `mpi.h` stub with `COSMOSIM_ENABLE_MPI 1` | PASS. This is **not** an MPI build. |

## 2. B1 / M16-02 — bounded record stream

### Implemented

**Single wire definition.** `migration_wire.cpp` has one `WireWriter`, used in three modes:

| Mode | What it does |
|---|---|
| owning | Legacy whole-record encode. |
| digest | Counts the record's logical length and folds FNV-1a-64 without storing any byte. |
| window | Stores only the bytes inside `[offset, offset+len)` into caller-owned bounded storage. |

The record layouts (`writeParticleRecord`, `writeAmrPatchRecord`, `writeDmoParticleRecord`) are traversed once per mode. The layout therefore has a single definition, and the encoded bytes are unchanged (the wire test still passes).

**Range producers:**
- `digest{Particle,AmrPatch,DmoParticle}MigrationRecord` give the exact logical length and digest.
- `encode*MigrationRecordRange(record, offset, out)` writes an exact sub-range. It throws `std::out_of_range` outside the record.

**Fragment wire v2.** Every fragment carries the whole-record digest (`k_fragment_header_bytes` grows by 8). `prepareFragment` writes the header into the one per-peer wire buffer and returns the payload region, which the range producer fills in place.

**`OutboundRecordStream` (sender, per peer).** State is only the record index, offset and digest. No per-peer encoded record image exists any more (the audit's "per-peer encoded record images" item). The per-peer wire buffer's capacity is reserved once at `planPacketCapacity().per_peer_packet_bytes`, and the unit test asserts that it never reallocates. A record above the agreed outbound extent is refused before any byte is emitted.

**`InboundRecordAssembler` (receiver, per peer).** Before any decode it rejects:
- a duplicated, reordered or foreign record sequence;
- a missing leading fragment;
- a gap, overlap or duplicate fragment offset;
- a changed extent or digest within a record (a spliced stream);
- an empty payload;
- an extent above the agreed per-peer bound (overlong record);
- a record beyond the agreed count;
- a digest mismatch over the complete coverage (corrupt section);
- an incomplete stream at the end (`requireComplete`).

`exchangeRuntimeMigrationPayloads` now uses both classes. It keeps the matched staging: local prep → vote → one collective → local → vote. It adds test fault points `migration_stream_send` and `migration_stream_receive` (fired through `COSMOSIM_MPI_TEST_FAULT`). The compact-DMO exchange also sends and verifies the record digest.

**Cost.** CPU work is one digest traversal per record plus one window traversal per fragment, so O(record × fragments) logical byte steps. That is deterministic, with O(fragment) memory. Recorded here as a known CPU/memory trade.

### Open (named; not closed)

- The receiver still assembles one logical record per peer (bounded by the agreed `max_inbound_record`) and decodes it into a native `core::*MigrationRecord`.
- The native outbound record population (`outbound_records_by_rank`), the inbound native records and `commit*Migration` into `working_state` are unchanged.
- Section decoding directly into preadmitted candidate SoA lanes is **not implemented**. It needs per-section commit APIs on `SimulationState`, a dedicated rewrite of `applyMeasuredRuntimeRebalancePlan`.
- A patch whose logical record exceeds what one rank can hold in native form, next to its candidate copy, is therefore still refused fail-closed rather than streamed.
- Admission (`buildMigrationAdmissionPlan`) still budgets an encoded outbound image per peer, which no longer exists. This is a conservative over-reservation, not an undercharge. Tightening it belongs with the candidate-lane decoder.

## 3. B2 / M16-03 — directed AMR validation and live set

### Implemented

- `exchangeAndValidateAmrPatchPayloads` now passes the memory governor into `parallel::executeBlockingDirectedAmrPatchPayloadExchange`. It previously passed none.
  - With round limit 0, the exchange sizes its cell-payload rounds from the governor's remaining aggregate headroom.
  - All of its control, index, plan, patch-payload and receive staging allocations are admitted against the same governor.
- The growth lease for remote boundary-cell keys is now `MemoryClass::kCommunication`. It was `kDiagnostic`, which the audit flagged as hiding communication storage.

### Open

- **Full preadmission of the physical live set is not done.** That covers old state, candidate, growth, scratch, wire and controller, admitted together through the real node pool, with no forced growth after the final vote.
- The clone and candidate rebuild still use conventional STL growth inside the existing migration reservation.
- Geometry-assurance root gather and directory bounding: unchanged.
- No new evidence of combined capacity.

## 4. B3 / M16-04 — exact pure-migration proof

### Implemented

New `src/workflows/internal/migration_exact_proof.{hpp,cpp}` adds `provePureMigrationExact(before, after, mpi, governor, caller)`. It is mandatory for the magnetized runtime migration candidate, independent of `parallel.decomposition_debug_exact_ownership_audit`. It runs after the existing shared-face/divergence acceptance and the 1e-8 mass/energy inventory, and before final accounting and publication.

It covers four record families. For each it runs two exact global multiset comparisons through the bounded-workspace `parallel::validateExactGlobalOwnershipPartition` (allreduced verdict):

| Family | Records compared | Field key covers |
|---|---|---|
| particles | owned (`particleOwningRank == rank`) | position, velocity, mass |
| gas cells | rows of owned patches; all rows when there are no patches | center, mass, cell velocity, density, internal energy, metal mass |
| AMR patches | owned | level, parent, Morton key, cell count, origin, extent, dimensions |
| magnetic face records | all authoritative records | generation, level, dimensions, origin, width, every x/y/z face flux in lane order |

1. **Stable-ID coverage.** Exact global ID/plan bijection, with no duplicate, missing or extra owner. This is not a hash.
2. **Field coverage.** Keys mix the stable ID with the IEEE-754 bit patterns of every relocation-invariant field (third column above). Pressure, temperature and sound speed are excluded because they are refreshed caches by contract.

Provider identity: where a rank holds magnetic records both before and after, the magnetic coefficient-table SHA and contract string must be unchanged. The verdict is voted.

Key scratch is admitted as `kScratchArena` before allocation and released between families. The peak is two key lanes of the largest local family plus the validator's fixed workspace.

Honest limits:
- Field coverage is a 64-bit mixing fingerprint, so the per-record collision probability is 2^-64. Identity coverage does not depend on it.
- Scheduler-lane identity (the `HierarchicalTimeBinScheduler`) and radiation moments are not included.
- Species/element composition budgets are not included.
- Non-magnetized migrations keep the debug-gated particle-only check. That preserves the existing non-MHD cost and behaviour.

Unit evidence (serial `MpiContext`):
- a row permutation is accepted with exact counts;
- rejected: a 1e-12 velocity tamper, a duplicate ID, a foreign owner, a gas internal-energy tamper, a missing magnetic record, a changed provider SHA;
- a flux sign flip with equal magnetic energy is rejected (field identity, not an energy budget);
- zero-work (empty) states prove trivially.

### Open

- **Regrid.** Parent boundary flux preservation and an REF G07 ≤1e-9 energy closure, kept separate from the G06 1e-8 migration scale. Not implemented in this pass. The regrid path still uses the existing acceptance.
- **D20-05.** The proof geometry still uses `config.cosmology.box_size_*_mpc_comoving`. There is no canonical code-length box owner, so this is **BLOCKED on the owner unit decision**, unchanged.

## 5. B4 / M16-07 — measured work hooks

### Implemented

- `parallel::DecompositionCostCalibration` (`kUncalibratedColdStart`, `kMeasured`) is stored on `DecompositionMhdWorkModel::calibration`.
- New measured lanes on `DecompositionRuntimeMeasurements`: `mhd_accepted_intervals_recent`, `mhd_ideal_stage_evaluations_recent`, `mhd_rkl_stages_recent`, `mhd_hall_subcycles_recent`, `mhd_faces_solved_recent`, `mhd_fallback_faces_recent`, and `has_mhd_measurements`.
- **Producer.** `HydroAmrRuntime::contributeMhdWorkMeasurements` is a new virtual with a no-op default. The production runtime publishes the actual attempted counts of the last accepted MHD interval from `MhdLevelAdvanceResult`. `TimeCoordinator` calls it before `rebalance`.
- **Consumer.** `parallel::resolveMeasuredMhdWorkModel`:
  - It replaces the ideal and non-ideal stage factors with measured stage counts per accepted interval (RKL stages plus Hall subcycles for non-ideal).
  - It applies only when the frame has at least one accepted interval with ideal stage evaluations. Otherwise the config heuristic stays in force, labelled `kUncalibratedColdStart`.
  - The communication factor keeps its cold-start value.
- **Rank agreement.** `agreeMeasuredMhdWorkModel` reduces the measured frame lane-wise with MIN, using one `allreduceMinUint64sInPlace`. It runs only for MHD runs, at the top of `applyMeasuredRuntimeRebalancePlan`, where every rank enters. Every rank therefore resolves the identical model.
- **Provenance counters.** `decomposition_mhd_cost_model_measured`, `decomposition_mhd_ideal_cell_factor_bits` and `decomposition_mhd_nonideal_stage_factor_bits`. They are non-authoritative; a failure increments `dropped_event_count`.

### Open

- No smoothing or learned model.
- No wall-time weights.
- Fallback faces and boundary traffic are recorded but not weighted.
- No calibration and no speedup claim (Pass 25).
- Initial top-domain seeding stays on the cold start (no measurements exist there).

## 6. Public interface changes and migration notes

- `include/cosmosim/parallel/distributed_memory.hpp`: these additions are source-compatible for aggregate users because every new field has a default.
  - New enum `DecompositionCostCalibration`.
  - New field `DecompositionMhdWorkModel::calibration`, defaulting to `kUncalibratedColdStart`.
  - Seven new `DecompositionRuntimeMeasurements` fields, defaulting to zero/false.
  - New function `resolveMeasuredMhdWorkModel`.
- `include/cosmosim/workflows/hydro_amr_runtime.hpp`: the new virtual `contributeMhdWorkMeasurements` has a no-op default, so existing implementations and test doubles need no change.
- `src/workflows/internal/migration_wire.hpp` (internal):
  - new: `FragmentView::record_digest`, `RecordWireDigest`, `fnv1a64`, the digest and range producers, `prepareFragment`, `OutboundRecordStream`, `InboundRecordAssembler`;
  - `encodeFragment` gained a defaulted digest parameter;
  - fragment wire v2. Mixed v1/v2 ranks reject each other's fragments; all ranks run one binary.
- Reproducibility impact:
  - Migration wire bytes and fragment counts change (the header grows by 8 bytes).
  - Relocated state is unchanged, bit for bit.
  - Decomposition costs for MHD runs with measured frames change deterministically: rank-agreed and recorded in counters.
  - Non-MHD decomposition is unchanged.

## 7. Files touched (17A2)

- `src/workflows/internal/migration_wire.{hpp,cpp}`: writer modes, range producers, fragment v2, stream classes.
- `src/workflows/internal/migration_exact_proof.{hpp,cpp}` (new): exact pure-migration proof.
- `src/workflows/migration_balance_runtime.cpp`:
  - streaming exchange;
  - compact-DMO digest;
  - governed directed proof and the `kCommunication` key class;
  - mandatory exact proof for magnetized candidates;
  - agreed measured MHD cost model.
- `include/cosmosim/parallel/distributed_memory.hpp`, `src/parallel/distributed_memory.cpp`: calibration provenance, measured MHD lanes, resolver.
- `include/cosmosim/workflows/hydro_amr_runtime.hpp`, `src/workflows/hydro_amr_runtime.cpp`, `src/workflows/time_coordinator.cpp`: measured MHD work producer.
- `tests/unit/test_migration_stream.cpp` (new) and its `CMakeLists.txt` registration (`unit_migration_stream`), plus the new library source.
- Docs: this ledger, `docs/repair_open_issues.md`, `docs/repair_state_recap.md`, `docs/profiling.md`.

## 8. Full-suite result

`ctest --preset test-cpu-debug -j4 --timeout 600` on the final 17A2 tree gives **240 tests, 28
failed, 4 skipped**. The 17A1 tree gave 239 / 29 / 4. Every failure is in the known baseline set
(listed in the 17A1 ledger). The new `unit_migration_stream` and the existing
`unit_migration_wire`, `unit_parallel_distributed_memory` and `unit_runtime_services` pass.

The two load-dependent entries passed in this run: `integration_pm_in_place_fft_layout` and
`integration_configure_presets`. `integration_source_package_completeness` still fails because
`rsync` is absent.
