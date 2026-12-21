# CHUI MHD — Pass 17A1 status: collective transaction safety and authority publication

**Date:** 2026-12-21. **Mode:** repair (owner-authorized CMake configure, build and
focused CTest; no simulations, benchmarks, dependency installation, commit or push).
**Base:** `257017c1ffa44e1c78a8b4ecd1c6397ae1555d96` on branch
`claude/trusting-planck-vkt1xg`, clean worktree at start (no owner edits to preserve).
**Reference audit:** `chui_mhd_independent_audit_20261220_pass16r.md` (M16-01, M16-05,
M16-06 transaction-ownership portion). The three MHD specifications are unchanged; no
solver mathematics, schema version, configuration key or resource cap was changed.

Overall: **M16-01 IMPLEMENTED_UNVALIDATED (MPI), M16-05 PARTIAL, M16-06 (control /
registry / borrowed-reservation scope) IMPLEMENTED_UNVALIDATED with a CPU-executed
subset.** Distributed MHD remains PARTIAL / NOT_QUALIFIED. Do not claim distributed
compliance before 17A2 (migration wire, exact proofs) and 17B (HDF5).

## 1. Execution evidence (this container)

MPI and HDF5 are not installed (`mpicc`, `mpiexec`, `mpi.h`, `hdf5.h` absent), and no
installation was authorized, so **every MPI preset and every MPI test is BLOCKED (missing
dependency)**. The CPU evidence is:

| Step | Command | Outcome |
|---|---|---|
| Baseline configure/build (unmodified tree) | `cmake --preset cpu-only-debug`; `cmake --build --preset build-cpu-debug -j4` | PASS (exit 0) |
| Baseline suite (unmodified tree) | `ctest --preset test-cpu-debug -j4 --timeout 600` | 238 tests, 30 failed, 4 skipped |
| Patched suite | same command | 238 tests, 28 failed, 4 skipped; every failure is in the baseline set |
| Final tree (new registrations) | reconfigure, build, same command | 239 tests, 29 failed, 4 skipped; every failure is in the baseline set (`integration_pm_in_place_fft_layout` timeout varies with load) |
| Targeted | `ctest -R "^(unit_memory_governor\|unit_profiling\|unit_simulation_state\|unit_parallel_distributed_memory\|unit_runtime_services\|integration_collective_regrid_transaction_serial)$"` | 6/6 PASS |
| MPI branches, compile only | `-fsyntax-only` of the five changed MPI-guarded translation units against a scratch `mpi.h` stub with `COSMOSIM_ENABLE_MPI 1` | PASS. This is **not** an MPI build; the real headers and link are untested. |

Baseline-versus-reported difference: the repository's 2026-12-20 entry reports 28 failed
and 2 skipped. In this container, two extra failures are environmental:
`integration_source_package_completeness` (`rsync` is not installed) and
`integration_configure_presets`, which passes when run alone and fails only under `-j4`
load. One timeout, `integration_pm_in_place_fft_layout`, also varies with load. The two
extra skips are Python fixtures without their optional dependencies. No new failure was
introduced.

## 2. M16-01 — matched preparation/control phases

**Defect (PRE-EXISTING).** `buildMigrationAdmissionPlan` ran seven
`exchangeMigrationControlU64` collectives. Between them it made an allocating vector copy
(`plan.inbound_particle_count_by_rank = recv_particle_counts`), and each exchange contained
its own `MPI_INT` vote, while the caller's coordinator votes with a `uint64` sum. So one
rank-local throw after the first exchange sent that rank to the outer coordinator while its
peers entered the next exchange's vote: a mismatched collective. The compact-DMO plan had
the same defect in two places: local intent validation came before its count exchange, and
the population check came after it but before the SFC reductions.

**Fix and production call sites.** Both run inside `applyMeasuredRuntimeRebalancePlan`'s
"migration packet sizing" coordinator:
- `exchangeMigrationControlLanes` (`src/workflows/migration_balance_runtime.cpp`) is one
  `MPI_Alltoall` of `lane_count` u64 lanes per peer into a caller-preallocated span. It
  neither allocates nor does any rank-dependent fallible work. An MPI error raises
  `parallel::MpiCommunicatorFault`.
- Generic plan stage map:
  1. Local physical sizing, plus allocation of the packed 7-lane send/receive buffers and
     every unpacked receive lane.
  2. One matched vote (`rethrowCollectivePreparationFailure`).
  3. **One** control `MPI_Alltoall`.
  4. Local unpacking and checked arithmetic.
  5. The outer coordinator, which every rank enters after the same single collective.

  The copy at the old line 1603 is gone (the receive lane is written in place). The span
  assignments `packet_bounds.max_*` were confirmed non-allocating and left as they were.
- Compact-DMO plan stage map:
  1. Local intent validation, lane allocation and local SFC flags.
  2. Vote.
  3. Count exchange, then sum, min and max SFC reductions. These are pure collectives. The
     min/max pair is now issued unconditionally, so every rank runs the same sequence.
  4. Local population and arithmetic checks.
  5. The outer coordinator.
- Communicator faults (`include/cosmosim/parallel/distributed_memory.hpp`):
  `MpiCommunicatorFault` / `isMpiCommunicatorFault`.
  `MpiContext::rethrowCollectivePreparationFailure` and
  `FailureCoordinator::rethrowCollectiveFailure` rethrow a local communicator fault
  **without** entering an agreement. Failures of the agreement collectives themselves raise
  `MpiCommunicatorFault`. CHUI claims no MPI process-loss recovery: such a fault ends the
  run.
- Startup placement (`applyInitialGravityAwareDecomposition`): everything after its
  admission vote is rank-local, mutates ownership in place, and previously had no
  agreement. A local throw there left peers waiting in the next startup vote. It is now one
  local preparation followed by one matched agreement ("startup placement and owner
  compaction"). A failed startup is abandoned on every rank together.

**Seams traced and left unchanged (already matched):**
- `exchangeRuntimeMigrationPayloads`: vote, allocating exchange with an internal vote, then
  vote. Its MPI error is reclassified as a communicator fault.
- `agreeMagneticMigrationIdentity`: throws only on globally agreed values.
- `AmrGeometryAssurance::assure`: throws on globally agreed values, and a root-side failure
  becomes the broadcast verdict.
- The migration MHD cap/credit code and the scale-factor, conservation and final-accounting
  stages: these are local work between agreed votes.

**Not audited line by line (residual, PARTIAL):** the internal stage contracts of
`MhdRuntimeBridge::acceptMagnetizedRegrid`, `applyMagnetizedRegridPlan`, radiation remap,
RMHD integration and `exchangeAndValidateAmrPatchPayloads` / directed boundary validation.
These are callbacks with internal collectives inside an outer try/vote, and they depend on
their own matched failure handling (`collective_regrid_transaction.hpp`: "a distributed
stage must protect its own internal collective transitions"). The geometry-assurance root
gather (`gatherBytesToRoot`, root `verdict_text` allocation) still has an
allocation-failure seam on the root. Bounding it belongs with 17A2 (M16-03).

**Tests:** `tests/integration/test_migration_failure_boundaries_mpi.cpp` (new):
- Driver-level entry through `MigrationBalanceRuntime::rebalance`, with a real governor.
- Rank 0 populated; every other rank is a zero-work rank.
- Faults at `migration_control_local_sizing` and `migration_control_after_exchange`, each on
  the zero-work rank and on rank 0.
- Asserts:
  - a rank-matched rejection (every rank reaches the agreement reduction);
  - unchanged IDs, ownership generations, scheduler population and baseline;
  - no surviving lease;
  - then a same-runtime retry that preserves the global count, ID sum and leases.

Registration: `integration_migration_failure_boundaries_mpi_np{2,4}`. It is compiled in
every build (it compiles cleanly in CPU Debug) and executed only with MPI. **NOT_RUN
(BLOCKED: no MPI).**

## 3. M16-05 — candidate-only publication, startup and diagnostics

- **Hydro regrid postcommit (`hydro_amr_runtime.cpp`, after
  `runCandidateRegridTransaction`)** has an explicit accepted-state boundary. After it come
  `invalidateHierarchyBinding()` (noexcept), `m_geometry_assurance.invalidate()`
  (noexcept), and the summary copy (now covered by
  `static_assert(is_nothrow_copy_assignable)`). The profiler event is built and recorded
  through `core::recordNonAuthoritativeEvent`. A failure is counted, and is neither thrown
  nor voted on, so it cannot report a published regrid as rejected or change the collective
  order.
- **Migration postcommit (`applyMeasuredRuntimeRebalancePlan`).** The silent `catch (...)`
  on the magnetized path is replaced. The non-magnetic path is also fixed: it used to run
  the commit event through a collective `voteLocal` after the in-place commit, which could
  report a committed migration as failed. Both paths now use non-authoritative recording
  with the dropped counter. The compact-DMO commit event and both decision records
  (including the no-rebalance branch, where a local throw desynchronized ranks) are guarded
  the same way.
- **MP12 dropped-event truth.** `ProfilerSession::noteDroppedEvent()` is a saturating,
  lock-free, noexcept counter. It is read with `droppedEventCount()`, cleared by
  `reset()`, and emitted as `summary.dropped_event_count` in `operational_report.json`
  (additive field; the report keeps `schema_version` 2). Event retention is still the
  existing bounded ring of 4096.
- **Rejected-candidate restoration.** The private topology candidate leaves live lanes,
  generations, scheduler and sidecar identity untouched until the final vote.
  The registry is the exception, because `prepare()` reserves its buckets on the live
  table. That retained growth is now measured and accounted (§4), and the
  MHD binding is restored by the existing `discardRegridBinding`. The fixture asserts the
  restored state: lanes, generation, controller absent or original, baseline equal to the
  measured report, zero leases, then a retry.
- **Startup.** Fresh startup placement filters a replicated initial state. No magnetic
  authority moves between ranks, so it is **not applicable** to the candidate migration
  transaction. Restart startup does not remigrate. The only defect, the unmatched local
  failure seam, is fixed (§2). If a future startup path moves existing magnetic authority
  between ranks, it must use the measured-runtime candidate transaction. A feasible
  oversized startup migration would depend on 17A2 streaming.
- **Remaining (PARTIAL):**
  - The non-magnetic migration path still calls the observational
    `reconcileBaselineOwnedAndRelease` after its in-place commit. This is legacy, it is
    preserved, and a throw there is still possible.
  - The regrid stage callbacks listed in §2 are not individually re-audited.
  - The private full topology copy on unmagnetized regrid still needs its MP07
    comparison.

## 4. M16-06 — prepared token, registry and borrowed reservation (transaction scope)

- **Borrowed transfer lifetime (`memory_governor.{hpp,cpp}`).**
  - `prepareBaselineTransfer` pins the borrowed `MemoryReservation`. A second borrow is
    refused (`std::logic_error`), and so is `reconcileBaselineOwnedAndRelease` on a pinned
    lease.
  - Moving from or into, releasing, or destroying a pinned lease terminates: these
    operations are noexcept, and a silent release would let the token publish against freed
    accounting.
  - `publishPreparedCommit` unpins the lease.
  - Cancellation (`~PreparedBaselineCommit` → `cancelPreparedCommit(token)`) unpins it,
    returns no bytes, and leaves the lease intact until the protected storage and the lease
    die.
  - The three production borrowers were checked: `commitMagneticCandidate`, the RT regrid
    and the AMR hydro orchestrator. In each, the lease is declared before the token.
- **Registry growth (`simulation_state.hpp`, `simulation_state_metadata.cpp`,
  `memory_accounting.cpp`).**
  - `ModuleSidecarRegistry::structuralOwnedBytes()` measures the bucket array exactly when
    it is heap-allocated (an empty single-bucket table stays 0), plus one node per block
    modelled as value_type plus two links, plus heap node keys. It is reported as
    `module_sidecar.registry_structure`.
  - `insertionStructuralBoundBytes()` is a pre-admission bound: old plus new bucket arrays
    (3x the needed count plus 16), the staged node, and names.
  - `checkPreparedStructuralGrowth()` enforces that bound.
  - `PreparedBlock::structuralBytesOnPublish()` gives the node cost of publication.
- **Controller preparation (`runCandidateRegridTransaction`).** The unsupported fixed
  16 KiB lease is replaced by an enforced envelope with three parts:
  - a one-record formatting bound;
  - the live-registry insertion bound;
  - the candidate-registry insertion bound.

  The measured record must fit a quarter of the formatting bound. The growth of the live
  bucket table is moved into the baseline immediately with a borrowed transfer from the
  controller lease, and it is then checked against its bound. A rejection retires the
  baseline to `baseline_before + retained growth`. The final baseline includes the
  publication node, and reconciliation now expects `before + candidate + growth`. The
  legacy `runCollectiveRegridTransaction` controller delta now also includes registry
  structure. No `setBaselineOwnedBytes` call or force-acquire is used as prospective
  authorization. Final publication remains noexcept, and no fallible authoritative growth
  happens after the final vote.
- **Memory equation (controller stage).** The lease covers
  `16 KiB + I_live + I_cand`, where
  `I = buckets_old*8 + (3*max(buckets, ceil((n+1)/mlf)) + 16)*8 + node + 2*(name heap)`.
  - Retained after rejection: `growth_live <= I_live`, moved into the baseline.
  - Retained after acceptance:
    `baseline' = baseline + candidate + growth - old_lanes - old_payload + new_payload + node`.
  - Lease lifetime: from before `controller()` to `prepareBaselineCommit` (owned by the
    token). The token is declared before the candidate, so on rejection the candidate dies
    first.
- **INTRODUCED and fixed during this pass.** The first structure model also counted the
  mapped block's `module_name` heap. That value changes when an existing block is swapped,
  which left an 8-byte baseline drift. The single-rank execution of
  `integration_collective_regrid_transaction_serial` caught it, and the measure now counts
  only the node and the key.
- **Tests:**
  - `unit_memory_governor`: `testBorrowedTransferPinsLeaseLifetime`.
  - `unit_simulation_state`: `testModuleSidecarRegistryStructuralAccounting`.
  - `unit_profiling`: `testNonAuthoritativeEventDropsAreCounted`.
  - `integration_collective_regrid_transaction_*`: `runControllerInsertionGrowthCase` (new
    controller insertion, rejection at final accounting on the last rank, truthful baseline
    including the retained bucket growth, zero leases, retry). It is newly also registered
    as `integration_collective_regrid_transaction_serial` in builds without MPI.

  All of these were **PASS** on CPU Debug, the serial case on one rank. The np2/np4
  variants are NOT_RUN (no MPI).
- **Left to 17A2 (tracked):** the large migration record and proof capacity estimates
  (`MigrationAdmissionPlan` fixed per-peer tables, `k_unordered_node_overhead`
  index-map estimates, the clone lease equal to the transaction baseline), the directed-AMR
  communication class (M16-03), and the conventional STL copies in the migration
  candidate.

## 5. Shared unit blocker D20-05

The touched migration geometry proof still passes `config.cosmology.box_size_*_mpc_comoving`
as `periodic_box_extent_comoving`, exactly as the production hydro regrid proof does. No
canonical domain/code-length owner exists in the runtime to substitute safely.
**BLOCKED (owner unit policy)**; no conversion was invented, and cosmological
qualification remains open.

## 6. Inherited mechanisms

| ID | Disposition after 17A1 |
|---|---|
| M10-02 / M12-03 (nested control seams) | Corrected for the migration admission control (generic and compact-DMO) and startup placement; stage callbacks with internal collectives remain PARTIAL by contract (§2) |
| M10-09 (final accounting order) | Preserved; registry growth now inside the agreed controller stage |
| M12-06 (universal preadmission) | Controller/registry envelope enforced; migration records/proofs remain (17A2) |
| M08-02 (controller publication / registry accounting) | Registry accounting and rejection/retry tests added; CPU single-rank PASS, MPI NOT_RUN |

## 7. Public interface changes (migration notes)

All additive; existing callers compile unchanged.

- `core::MemoryReservation::pinnedByPreparedTransfer()`. Behaviour change: misuse of a
  pinned lease terminates. Borrow only a lease that outlives the token.
- `core::ProfilerSession::noteDroppedEvent()` and `droppedEventCount()`;
  `core::recordNonAuthoritativeEvent(session, make)`.
- `core::ModuleSidecarRegistry::structuralOwnedBytes()`,
  `insertionStructuralBoundBytes()`, `checkPreparedStructuralGrowth()`; and
  `PreparedBlock::structuralBytesOnPublish()`. `collectSimulationMemoryReport` gains the
  `module_sidecar.registry_structure` entry for non-empty registries, so baselines measured
  from reports now include registry structure.
- `parallel::MpiCommunicatorFault` and `parallel::isMpiCommunicatorFault()`.
- `operational_report.json` `summary.dropped_event_count` (additive).

## 8. Open work handed to 17A2 / 17B

- **17A2:**
  - record-streamed migration wire (M16-02);
  - the directed-proof aggregate cap and communication class (M16-03);
  - exact stable-ID, plan and field preservation (M16-04);
  - the remaining M16-06 capacity estimates;
  - measured load inputs (M16-07 hooks);
  - full 2/4-rank automatic migration and regrid faults with retry, including oversized
    records.
- **17B:** collective HDF5 (M16-08) and the face-flux fixture race (M16-09).
- **Execution:**
  - every MPI and HDF5 registration listed above;
  - `integration_governed_alltoall_mpi_np{1,2,4}`;
  - `integration_mhd_level_stepper_mpi_{1,2,4}_rank`.
