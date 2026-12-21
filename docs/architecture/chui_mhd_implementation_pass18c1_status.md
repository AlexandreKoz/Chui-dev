# CHUI MHD — Pass 18C1 status: distributed failure boundaries and transactional registry memory

**Date:** 2026-12-21. Branch `claude/pensive-knuth-eech0b`; base `329e3b4`. Written as an uncommitted worktree
change; later committed with 18C2/18C3/19 as `0d9f692` (PR #163) at the owner's request.

**Scope:** R18-01 and R18-02 from the independent Pass 18 audit, plus the residual IDs M16-01/05/06,
M07-01/02/08/11, M10-01/02/03/09 and M12-03/06, as far as they concern failure boundaries and
registry/controller memory.

**Not in scope:**
- A1's fixed control lanes and A2's sender/proof are preserved, not reimplemented.
- The A2 decoder and proof redesign is 18C2; HDF5 is 18C3.
- Numerics, tolerances, caps, config keys and persisted schema versions are unchanged.

**Overall: PARTIAL. Distributed MHD remains NOT_QUALIFIED.** This ledger reports source state and
observed test outcomes; it makes no scientific qualification claim.

Status vocabulary:
- `SOURCE`: implemented in source.
- `PASS` / `FAIL`: observed in this pass.
- `NOT_RUN`.
- `OPEN`.
- `P`: partial, including where only post-allocation checks remain.
- `BLOCKED_EXTERNAL_DEPENDENCY`.

## 1. Finding disposition

| ID | 18C1 status | Basis |
|---|---|---|
| R18-02 / M16-06 | SOURCE + PASS; P for generic payloads | Registry structure is allocator-enforced and private until publish (§3). The production V02 record is allocation-free and bounded at compile time. A generic controller payload is still checked only after allocation (§3.4). |
| R18-01 / M16-01 / M16-05 | SOURCE + PASS; P | Seams in §2 fixed. Legacy in-place post-publication accounting no longer throws. Startup filtering is fail-closed with an exact pre-mutation replication check and a post-placement partition check. Magnetized migration driver faults: OPEN (§5). |
| M07-01 | P | Regrid controller stage and registry rollback are exact (fixture-observed). Curl proof, R18-04 and R18-06 belong to 18C2 and Pass 23. |
| M07-02 | P | Candidate and controller coexist under one admitted envelope. The live registry is not grown before the vote. R18-04 combined cap: 18C2. |
| M07-08 | P | Diagnostic drop is no-throw (`recordNonAuthoritativeEvent`) in startup placement and the post-commit fallback. Registry accounting is exact. Plateau and telemetry remain open. |
| M07-11 | P | Startup partition identity check added. The exact owner/field bijection (R18-05) is 18C2. |
| M10-01 | P | MHD directory/row-map reservations now commit before their vote (§2). Other metadata and assurance capacities remain (R18-04). |
| M10-02 / M10-03 | P | Typed terminal MPI faults from the byte helpers; nested votes audited (§2). R18-03/04: 18C2. |
| M10-09 | C (preserved) | Final accounting order is unchanged. The controller stage adds no allocation or correction after the final vote. |
| M12-03 | P | A1 control seam preserved; generic-path stream send/receive faults are now fixture-reached. Outbound windows: 18C2. |
| M12-06 | P | Prepared-commit token and borrowed pin preserved. The regrid controller no longer uses a borrowed transfer (single owned lease). Universal preadmission (R18-04): 18C2. |

## 2. Collective seams

| Seam | Before 18C1 | After 18C1 | Fault case | Outcome | Evidence |
|---|---|---|---|---|---|
| `collectiveStage` (`collective_regrid_transaction.cpp`) | Ran its vote and rollback even after a communicator fault | `MpiCommunicatorFault` is rethrown before any further collective | terminal | not fault-injected (no safe in-process communicator-failure injection) | source |
| Byte helpers `gatherBytesToRoot`, `broadcastBytesFromRoot`, `allgatherBytesBounded`; vector Allreduce; Exscan (`distributed_memory_mpi.cpp`) | MPI return-code failure raised a plain `std::runtime_error`, indistinguishable from a recoverable local error | Raises `MpiCommunicatorFault` (terminal, derives from `std::runtime_error`) | terminal | source only | source |
| `MhdRuntimeBridge::buildDirectory` | `directory_reservation.commit()` and `row_map_reservation.commit()` ran between the vote and `allgatherBytesBounded` | Both commits run inside the try, before the "MHD directory and row-map admission" vote | recovered | the existing MHD regrid fixture passes | PASS (np2/np4) |
| AMR geometry assurance (`amr_geometry_assurance.cpp`) | Labels were built after local work (allocations between votes); the verdict was a heap string built at root after the vote | Labels are built inside the voted try. The verdict uses a fixed 2 KiB buffer with noexcept copy. An empty non-exact verdict is now rejected (previously accepted silently: fail-open) | recovered | `unit_amr_geometry_coverage` | PASS |
| Regrid controller stage (`runCandidateRegridTransaction`) | Live registry `prepare()` could grow buckets before the vote; a refused retained-growth transfer left that growth uncharged | §3: private replacement, enforced limit, single lease, no growth before the vote | recovered | 5 phases × {rank 0, last} × {absent, present}, plus 3 real refusals | PASS (np1/2/4) |
| Legacy generic migration post-commit reconcile | `reconcileBaselineOwnedAndRelease` failure after the in-place commit was thrown as a migration failure, so the published migration was reported as rejected | Noexcept `reconcilePublishedMigrationAccounting`: on failure the committed lease is retained in the baseline (conservative) and a non-authoritative fallback event is recorded; no throw | not an error | `migration_postcommit_reconcile` on rank 0 and the last rank, both representations | PASS (np2/np4) |
| Compact-DMO post-commit reconcile | same | same helper | not an error | same | PASS |
| Startup ownership filtering (`applyInitialGravityAwareDecomposition`) | No pre-mutation replication check; profiler calls in placement could throw asymmetrically; no partition check | Pre-mutation min/max agreement of 7 identity lanes (replicated input required). Profiling is non-authoritative. Post-placement partition check (xor + sums of the identity lanes). Mismatch: "initialization abandoned unpublished" | pre-mutation: recovered (input untouched); mid-placement: terminal for init (fail-closed, unpublished) | `startup_planner_admission` and `startup_placement_local` on rank 0 and the last rank; non-replicated input | PASS (np2/np4) |
| Legacy in-place post-commit validation (patch payload, local acceptance) | agreed, terminal | unchanged (legacy semantics preserved; DMO is not forced onto the magnetic proof) | terminal for run | — | documented |
| Nested callbacks: `planCompositeRefinement`, `acceptMagnetizedRegrid`, `runWideReferenceField`, `admitMemory`, `resolveCompositionNeighbours`, `validateMagnetizedTopologyConservation`, gather/broadcast helpers | — | audited: each votes before its collective | — | — | source audit |
| `source_runtime.cpp` star-formation `report_reservation.commit()` after its vote | — | OPEN (outside the MHD 18C1 paths) | — | — | §5 |

**Final publication.** The regrid publish (`publishAmrRegridCandidate`, `sidecars.publish`, governor
`PreparedBaselineCommit::publish`) and migration publication remain free of allocation, callbacks
and collectives. The registry `publish()` relinks nodes into a pre-sized private table. A bucket
count change would be an invariant violation and terminates.

**A1 preserved:**
- no-throw dropped-event telemetry;
- the borrowed-reservation pin (`prepareBaselineTransfer`). `retainInBaselineAfterPublication()`
  terminates if called on a pinned lease, so a pinned lease can never be silently relabelled.

## 3. Memory and lifetime invariants (C2)

### 3.1 Registry structure: true bounded allocator
- `ModuleSidecarRegistry` stores its map nodes, bucket arrays and keys through
  `detail::ModuleSidecarRegistryAllocator`. While a `StructuralGrowthLimit` is active on the
  thread:
  - each allocation is checked against the admitted remainder **before** `operator new`;
  - an excess throws `MemoryAdmissionError` with nothing allocated;
  - charges are monotone (frees never refund), so the bound covers peak transient allocation.
- Nested limits are refused (`std::logic_error`).

### 3.2 Private replacement, never live growth before the vote
- For a new module, `prepare(block, admitted)`:
  - builds a private table pre-sized to `max(live buckets, ceil((n+1)/mlf))` under the limit;
  - emplaces the staged node there and extracts it.
- The live table is untouched until the noexcept `publish()`. That relinks every live node and the
  staged node into the replacement and swaps.
- The old bucket array is freed with the `PreparedBlock`. The new array was charged by the prepared
  bytes (`structuralBytesOnPublish`) and stays charged in the published baseline.
- A rejected prepare frees only private storage, and the live structure, addresses and report stay
  byte-identical.

### 3.3 Regrid controller stage order (single owned lease)
1. Reserve and commit a lease of 16 KiB record work + candidate insertion bound + live insertion
   bound, before any controller allocation.
2. Run the controller callback under `StructuralGrowthLimit(candidate bound)`.
3. `take()` moves the record out of the private candidate (no second payload copy).
4. `prepare(record, live bound)`: private replacement.
5. Compute the final baseline; `prepareBaselineCommit(final, lease)`; then the final vote.
6. After the vote: noexcept publication only.

There is no allocation or quota correction after the final vote. On rejection, `controller_block`
(the private table) and the candidate are destroyed **before** the lease is released, and the
candidate baseline charge is retired, so the exact old state, epoch, scheduler and controller bytes
are preserved.

### 3.4 Controller record bytes
- **Production V02 record** (`chui_v02_joint_error_resource_control_v1`):
  - formatted with `std::to_chars` into a fixed `std::array<char,1024>`, then copied once into the
    payload; the formatter performs no heap allocation;
  - the payload heap is bounded by `k_v02_control_record_heap_bound_bytes`, and a `static_assert`
    proves it fits the 16 KiB envelope;
  - the text is byte-identical to the previous `ostringstream` precision-17 form, unit-tested
    including the widest values. This matters because the record is persisted in restarts.
- **Generic controller callbacks** (tests, future modules): the payload `std::vector<std::byte>`
  still uses the default allocator, so its size is checked **after** allocation against the 16 KiB
  envelope (`MemoryAdmissionError` on excess, then exact rollback). Status: **P**. The
  allocation is transient and inside the admitted envelope only when it is within bounds.

### 3.5 Governor
- **New `MemoryReservation::retainInBaselineAfterPublication() noexcept`.** For a committed lease,
  the bytes are relabelled committed → baseline (accounted bytes unchanged; owner bytes released;
  node pool unchanged). A pending or invalid lease is released. It terminates on a pinned lease or a
  pending baseline commit.
- **Use.** Only after an irreversible publication whose exact reconcile failed. The result is
  conservative over-accounting (baseline ≥ measured), never uncharged capacity. The next successful
  reconcile restores exactness.

## 4. Fixtures and observed evidence (C3)

Environment and builds:
- MPI tests run as root with `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
  OMPI_MCA_rmaps_base_oversubscribe=1`.
- Dependencies installed under owner authorization: `libopenmpi-dev openmpi-bin
  libhdf5-openmpi-dev libhdf5-dev libfftw3-dev libfftw3-mpi-dev`.
- Compiler: g++ 13.3.0.
- Baseline is `329e3b4` (exported with `git archive`), built separately with the same preset.

### 4.1 `test_migration_failure_boundaries_mpi` (np2, np4)

The existing compact-DMO cases are retained. Additions:
- Reachability: the injected diagnostic must surface on some rank.
- Generic legacy representation, forced by a run-level module sidecar on every rank. Faults
  `migration_control_local_sizing`, `migration_control_after_exchange`, `migration_stream_send` and
  `migration_stream_receive`, each on rank 0 (populated) and on the last rank (empty). Each must
  leave exact IDs, generations, baseline, scheduler population and the sidecar intact, with no
  lease. The same-runtime retry must equal an independent fault-free canonical run (exact
  per-rank ID sets), with no dropped events.
- `migration_postcommit_reconcile` on rank 0 and the last rank, in both representations:
  - no rank reports failure;
  - ownership equals the canonical run;
  - no live lease;
  - the faulted rank has baseline ≥ measured and the fallback event; peers are exact with no event;
  - a follow-up rebalance succeeds.
- Startup via `MigrationBalanceRuntime::initializeOwnership` on a replicated state:
  - exact partition;
  - `startup_planner_admission` on rank 0 and the last rank: agreed, reached, input untouched;
  - non-replicated input refused everywhere, untouched;
  - `startup_placement_local` on rank 0 and the last rank: agreed fail-closed abort.

Result: np2 exit 0, np4 exit 0 (**PASS**).

### 4.2 `test_collective_regrid_transaction_mpi` (np1, np2, np4)

Additions:
- **Fault matrix.** Phases `regrid_candidate_admission`, `regrid_controller_prepare`,
  `regrid_controller_record`, `regrid_registry_prepare` and `regrid_final_accounting`, each on
  rank 0 and on the last rank (zero-work), with the controller absent and present.
  - Checks after rejection: reached; exact lanes and generation; exact controller payload bytes;
    exact `structuralOwnedBytes` and module count; baseline equal to its pre-value **and** to the
    measured report; no lease.
  - Then the same state retries and must equal a fault-free canonical transaction.
- **Real (non-injected) refusals** on the last rank, controller absent and present:
  - a 32 KiB record (above the 16 KiB envelope);
  - a callback inserting 64 extra modules (refused by the enforced structural limit before
    allocation);
  - a skewed hard limit that admits the candidate but not the controller lease.
- **Magnetized controller-only transaction (HDF5 builds).** `regrid_controller_record` and
  `regrid_registry_prepare` on rank 0 and the last rank. Checks: exact baseline, the bridge's own
  committed hierarchy leases unchanged, generation, hierarchy epoch, patch count, registry
  structure, face-lane address and controller bytes; then retry.
- The comment on `runControllerInsertionGrowthCase` is updated (no retained growth exists any
  more).

Result: np1, np2, np4 exit 0 (**PASS**).

A first run of the magnetized addition failed because the fixture expected zero committed bytes.
The MHD bridge legitimately holds its own committed hierarchy lease (about 27 MB). The fixture now
checks that this value is unchanged; no source change was involved.

### 4.3 Unit tests
- `unit_simulation_state` **PASS**:
  - enforced growth limit, refusal before allocation, address preservation, `take`, nested-limit
    refusal;
  - V02 byte identity against the `ostringstream` reference, round trip, heap bound, small-buffer
    refusal.
- `unit_memory_governor` **PASS**: `retainInBaselineAfterPublication` for committed, pending and
  empty leases.

### 4.4 Focused regression comparison (`mpi-hdf5-fftw-debug`, same regexes on baseline and patched)

| Set | Baseline `329e3b4` | Patched | NEW failures | Signatures |
|---|---|---|---|---|
| Focused set 1 (30 tests) | 23 PASS / 7 FAIL | 23 PASS / 7 FAIL | none | identical (below) |
| Focused set 2 (18 tests) | 14 PASS / 4 FAIL | 14 PASS / 4 FAIL | none | identical |

Set 1 regex: the suggested 18C1 tests plus related migration/AMR/MHD MPI tests.

Set 1 includes:
- `integration_collective_regrid_transaction_mpi_np2/np4`, `integration_migration_failure_boundaries_mpi_np2/np4`;
- `unit_simulation_state`, `unit_profiling`, `unit_memory_governor(_best_effort)`;
- `integration_mhd_level_stepper_mpi_2_rank/4_rank`;
- `integration_reference_workflow_distributed_hydro_mpi_two_rank`;
- species/gas-cell/AMR-patch migration tests, `distributed_sfc_rebalance` two/four rank;
- `integration_runtime_app_smoke` (non-magnetic runtime smoke).

Set 1 known failures, unchanged and pre-existing:

| Test | Failure | Owner |
|---|---|---|
| `integration_hydro_shadow_c04_mpi_two_rank` | snapshot completion/publication peer failure | 18C3 I/O |
| `integration_runtime_app_mpi_snapshot_smoke_2_rank` | expected "path exists but is not a directory", got "Not a directory"; only the first-aborting rank differs between runs (MPI_ABORT race) | 18C3 I/O |
| `unit_amr_production_regrid` | `GasCompositionSidecar::scaleRow` | M07-10 |
| `integration_mhd_amr_mpi_restarts:138` | — | Pass 23 |
| `unit_amr_history_atomicity:133` | hydro negative-density capture | not a failure-boundary item |
| `unit_rt_bh_agn_pass03:168` | disk-torque reaction | its registry part passes before that line |
| `integration_distributed_gas_cell_migration_mpi_two_rank` | AMR lattice representability: extent 0.85 | — |

Set 2 regex: governed all-to-all np1/2/4, MHD hierarchy/lifecycle, geometry coverage/hydro geometry,
decomposition structure, DMO first-light and empty-rank np4, MHD level stepper 1-rank, and the
18C1 fixtures.

Set 2 known failures, unchanged and pre-existing:
- `integration_mhd_level_stepper_mpi_1_rank`;
- `integration_mhd_production_lifecycle` (MP02 budget);
- `unit_amr_hydro_geometry` (`mass_density_comoving > 0`);
- `integration_mhd_hierarchy_runtime:1470` (`b_cell` tolerance).

Logs are in the session scratchpad (`base_focused*.log`, `patch_focused*.log`, `crt3_np*.log`,
`mfb_np*.log`); they are not tracked.

What was not run:
- the full 441-test suite (not authorized as indiscriminate);
- the `cpu-only-debug` preset (only the MPI/HDF5/FFTW preset was built).

The Pass 17B statement "no new failures" applies only relative to `6d8d28e`. The statement above
applies only to the listed focused sets relative to `329e3b4`.

## 5. Outstanding

**18C1 residual (OPEN):**
- Magnetized **migration** driver faults (`migration_candidate_build`,
  `migration_final_accounting`) are not reached by any fixture. That needs a magnetized multi-rank
  migration fixture; its stream/decoder path is being redesigned in 18C2.
- Generic controller payload: allocation-enforced bounding (§3.4, P).
- `source_runtime.cpp` star-formation report reservation committed after its vote.
- Terminal communicator-fault paths are source-only (no safe in-process injection).
- The startup partition check uses xor and wrapping sum/sum-of-squares identity lanes. That is
  a strong but not exact bijection proof; the exact (family, ID, owner) proof is R18-05/18C2.

**18C2:** R18-03 (end-to-end receiver streaming), R18-04 (one combined live cap, proof/geometry
streaming, lease-before-allocation in `migration_exact_proof.cpp`), R18-05 (exact owner/field
bijection), R18-06 (regrid acceptance/workload model).

**18C3:** R18-07/08 (snapshot metadata/file lifecycle agreement; the two I/O failures in §4.4).

## 6. Changed files

| File | Change |
|---|---|
| `include/cosmosim/core/simulation_state.hpp` | registry allocator, `StructuralGrowthLimit`, private replacement in `PreparedBlock`, two-arg `prepare`, `take`, `structuralAdmissionBytes` |
| `src/core/simulation_state_metadata.cpp` | implementation of the above |
| `include/cosmosim/core/adaptive_resource_control.hpp` | allocation-free fixed-capacity V02 formatter (byte-identical text) |
| `include/cosmosim/core/memory_governor.hpp`, `src/core/memory_governor.cpp` | `retainInBaselineAfterPublication` |
| `src/workflows/internal/collective_regrid_transaction.cpp` | controller stage (§3.3); terminal fault skip in `collectiveStage` |
| `src/workflows/migration_balance_runtime.cpp` | noexcept post-commit accounting; startup replication/partition checks; non-authoritative startup telemetry |
| `src/workflows/internal/amr_geometry_assurance.cpp` | labels in voted try; fixed verdict buffer; fail-closed empty verdict |
| `src/workflows/internal/mhd_runtime_bridge.cpp` | reservation commits before the directory vote |
| `src/parallel/distributed_memory_mpi.cpp` | `MpiCommunicatorFault` typing for MPI return-code failures |
| `tests/integration/test_migration_failure_boundaries_mpi.cpp`, `tests/integration/test_collective_regrid_transaction_mpi.cpp`, `tests/unit/test_simulation_state.cpp`, `tests/unit/test_memory_governor.cpp` | §4 |
| `docs/architecture/chui_mhd_implementation_pass17_status.md` | appended erratum (fixture inventory); historical text kept |
| `docs/memory_governance.md`, `docs/state_model_memory_layout.md`, `docs/repair_state_recap.md`, `docs/repair_open_issues.md` | contract and ledger entries |

## 7. Public interface changes and migration notes

All changes are additive, except that one source-compatible behaviour is narrowed.

- **`ModuleSidecarRegistry`:**
  - New public: `StructuralGrowthLimit`, `prepare(block, admitted_structural_bytes)`,
    `take(name)`, `structuralAdmissionBytes(block)`.
  - `PreparedBlock` keeps its API, and `prepare(block)` (unbounded) remains.
  - Internal key/map types now use the registry allocator. Callers that only use `find`/`upsert`/
    `erase`/iteration through `std::string_view` are unaffected.
  - Code that named the old private map type must use the registry API.
  - **Behaviour:** a new-module `prepare()` no longer grows the live table. `structuralBytesOnPublish()`
    now reports the replacement table delta plus node plus key.
- **`MemoryReservation::retainInBaselineAfterPublication()`:** new, noexcept. Use it only after an
  irreversible publication.
- **`formatV02ControlRecord`, `validateV02ControlState`, `k_v02_control_record_capacity_bytes`,
  `k_v02_control_record_heap_bound_bytes`:** new. `storeV02ControlState` output is byte-identical
  (restart record unchanged; no schema change).
- **Byte-collective helpers:** they throw `MpiCommunicatorFault` (a `std::runtime_error` subtype) on
  MPI failure. Existing `catch (std::runtime_error&)` still matches; callers that vote after a
  failure must check `isMpiCommunicatorFault` first.

**Reproducibility impact:** none intended.
- Migration and regrid outcomes are unchanged on success, and are byte-identical where fixtures
  compare them to a canonical run.
- The startup path adds two agreements (min/max and sum/xor reductions). They do not change
  placement.

## 8. Pass dependencies

- Depends on A1 (17A1) control lanes and pin, and on A2 (17A2) stream and proof, both unchanged.
- 18C2 should build on the §3 registry/controller contract; it must not re-grow the live registry
  before a vote.
- 18C3 owns the two I/O fixture failures.
