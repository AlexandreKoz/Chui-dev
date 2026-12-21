# CHUI MHD — Pass 18C3 status: production collective HDF5 safety, staging and provenance

**Date:** 2026-12-21. Branch `claude/pensive-knuth-eech0b`; base `329e3b4`, plus the uncommitted 18C1
and 18C2 worktree (`chui_mhd_implementation_pass18c1_status.md`, `..._pass18c2_status.md`).
Committed with 18C1/18C2/19 as `0d9f692` (PR #163) at the owner's request.

**Scope requested:** R18-07, R18-08; the remaining M16-08/M16-09, M07-03, M10-04, M12-04/M12-05 and
the G08/MP08 source items.

**Overall: PARTIAL. M16-08 and M16-09 are NOT closed.**
- The production collective science-snapshot writer (`io::writeScienceSnapshotHdf5`,
  `collective_single_file = true`, driven by `output_restart_runtime`) now runs a full
  preflight -> prepare/call/vote protocol on every shared-file operation, checked closes, a typed
  terminal divergence path and file-global provenance metrics. It is exercised by a new production
  fixture at 1/2/4 ranks (PASS).
- Still open: an MHD (v7) production snapshot through the same fixture with face output on/off
  (only the helper fixture covers `/MHD/FaceFlux`); full runtime lifecycle workflows with MHD
  (blocked by the pre-existing MP02 budget and Pass 23 failures); per-rank restart publication
  before agreement; cross-rank node-pressure coordination. See §7.

Nothing in this ledger is a scientific qualification claim. The 17B "no new failures" statement
still applies only relative to `6d8d28e`; it is not extended here.

**Status vocabulary:** `SOURCE` (implemented in source), `PASS`/`FAIL` (observed in this pass),
`NOT_RUN`, `OPEN`, `P` (partial), `BLOCKED_EXTERNAL_DEPENDENCY`.

## 1. Old-ID map

| ID | 18C3 status | Basis |
|---|---|---|
| R18-07 / M16-08 (snapshot part) / M12-04 / M07-03 (lifecycle) | SOURCE + PASS (production DM fixture np1/2/4); P overall | §2. Preflight before the first collective; every metadata op prepared, called, voted; checked deterministic close; typed terminal divergence; file-global CHUI metrics. MHD v7 production case through this fixture: NOT_RUN (§7). |
| R18-08 / M16-09 / M12-05 / MP08 | SOURCE + PASS (helper fixture np2/4, production staging fixture np1/2/4); P overall | §3. Face-flux probe lease trimmed in place to 2 x agreed piece (equality now asserted). Particle chunk staging governed and adaptive (halves to one row; irreducible refusal agreed). Node-pressure coordination across ranks: OPEN. |
| M10-04 (SHA / provider identity) | Preserved from 17B (SOURCE); no new fixture | §4. The run-agreed real provider SHA is written whether or not face output is on, and enters the 18C3 preflight digest. A production v7 SHA on/off fixture: NOT_RUN. |
| M07-03 (face science vs restart authority) | Preserved (SOURCE) | §4. `/state/mhd` in the checkpoint is the restart authority; `/MHD/FaceFlux` stays optional science output. |
| G08 (schemas, markers) | Preserved; no version change | §4. v25/v26/v27/v28 checkpoints, v6/v7 science, marker v2/v3 unchanged. Legacy/compat tests PASS (§6). |

## 2. Stage / operation agreement table (production collective snapshot)

Protocol (`src/io/internal/collective_hdf5_protocol.hpp`, `src/io/collective_hdf5_protocol.cpp`):

- **Vote:** one `MPI_Allreduce` (MIN, 4 x u64): `[ok, failed, descriptor, ~descriptor]`. This yields
  any-failed, all-failed and descriptor-mismatch in one call. The descriptor is an FNV-1a hash of the
  operation kind, name, metadata and value, mixed with the operation index. No allocation happens
  between an HDF5 return and its vote. An MPI failure of the vote is `MpiCommunicatorFault`.
- **prepare(point):** local work only (copies, dataspaces, property lists, capacity checks), then vote.
  A local failure or a mismatch is a symmetric, non-terminal refusal on every rank.
- **call(point):** the HDF5 call, then vote. All ranks failed: symmetric rejection, handles close
  normally. Mixed statuses or a post-call mismatch: **divergence**. Every rank sets the thread-local
  abandon flag (scoped by `CollectiveHdf5Scope` depth), its HDF5 handles are dropped without another
  collective, and `CollectiveHdf5DivergenceFault` (`COLLECTIVE_HDF5_DIVERGED`, derived from
  `parallel::MpiCommunicatorFault`) is thrown. That fault is terminal: `FailureCoordinator` rethrows it
  without another agreement. Recovery from process loss is not claimed.
- **agree(point):** agreement of a deferred local failure (independent raw-data phases).

| Stage | Operations | Kind | Fault point(s) | Fixture result |
|---|---|---|---|---|
| Caller provenance | root build + serialize, broadcast, deserialize, payload copies | `FailureCoordinator` phases + `broadcastBytesFromRoot` | — | runtime smokes PASS |
| Caller namespace | root path checks (non-directory refusal before `create_directories`), collision, stale `.partial` | `FailureCoordinator` | — | `runtime_app_mpi_snapshot_smoke_2/3_rank` PASS |
| Preflight | ID validation, sidecar lookup arenas, MHD sampler, EOS table, conversions, path text; collective refusal of RT moments; face layout check | agree + structure digest | `snapshot_preflight` | PASS (r0, empty rank) |
| File | access properties; `H5Fcreate` | prepare; call | `snapshot_file_access_preparation`, `snapshot_file_create` | PASS |
| Header | derived values (provenance text, dialect, MPI u32s) | prepare | `snapshot_header_preparation` | PASS |
| Attributes | create, write, close | prepare; 3 calls | `snapshot_attribute_preparation`; `snapshot_attribute_create/write/close` | prepare PASS; `divergence_snapshot_attribute_create` -> typed fault PASS |
| Groups | create | prepare; call | `snapshot_group_preparation`, `snapshot_group_create` | PASS |
| Datasets | dataspace, dcpl, capacity; create | prepare; call | `snapshot_dataset_preparation`, `snapshot_dataset_create` | PASS |
| Particle staging | governed adaptive staging, hyperslab writes (independent transfer) | agree per `/PartTypeN` | `snapshot_particle_staging` | PASS (r0, empty rank) |
| Alias links | hard link | prepare; call | `snapshot_link_preparation`, `snapshot_link_create` | NOT_RUN (alias groups off in fixture) |
| Object close | reverse creation order | prepare; call | `snapshot_close_preparation`, `snapshot_object_close` | PASS |
| `/MHD/FaceFlux` | the helper's own per-step agreement (17B), now inside the outer abandon scope | helper `agreedStep`/`agreedCall` | `mhd_io_*` | helper fixture np2/4 PASS |
| Global metrics | MAX peak, SUM bytes/chunks; three `uint64` attributes | `MPI_Allreduce` + metadata ops | — | PASS (exact vs serial reference) |
| Flush | `H5Fflush` | prepare; call | `snapshot_flush_preparation`, `snapshot_file_flush` | PASS |
| File close | `H5Fclose` (checked) | prepare; call | `snapshot_file_close_preparation`, `snapshot_file_close` | PASS |
| Verify | per-rank partition readback (serial local open) | caller agreement | — | PASS |
| Publish + marker | rank 0 rename + `.complete` after agreement | caller | — | runtime smokes PASS |

Zero-row ranks run the same sequence with empty selections (fixture: last rank empty at np2/np4).

## 3. Staging admission and lifetime math

**Particle chunk staging (production snapshot):**
- Bytes per row: base `22*8 + 3*4 + 3*1 + 4 = 195` B. Gas with composition adds `max(lanes) * 8`;
  stars add `(6 + k_chemical_element_count) * 8`.
- `rows0 = min(policy.chunk_particle_count, local rows)`. Reserve `kDiagnostic`
  `io.snapshot.chunk_staging` = rows x bytes_per_row, commit, before the buffers. On refusal halve
  rows down to 1; a refused single row is a local failure, agreed at `snapshot_particle_staging`.
- The lease is declared before the buffers (outlives them). HDF5 dataset chunking is unchanged.
- Observed (np4, ranks 1/2/3/0 rows): unconstrained peak 585 B = 3 x 195; with budget
  `arena + 195` the 3-row rank stages one row, file peak 195 B; with `arena + 194` every rank refuses
  (`owner=io.snapshot.chunk_staging requested_bytes=195`), non-terminal, governor idle afterwards.

**Face-flux collective staging (helper, M16-09/MP08):**
- Local probe: largest power-of-two shrink of 4 MiB per buffer whose 2 x candidate lease is admitted
  (`kCommunication`), floor 24 B (one row). Agreed piece = MIN over ranks; 0 -> agreed refusal before
  any metadata.
- 18C3: `MemoryReservation::shrinkTo(2 * agreed_piece)` before allocation. The unused balance returns
  to the governor in place (no release/reacquire gap). Capacity <= lease checked. Fixture now asserts
  reserved == 2 x agreed piece on every rank (PASS np2/4).
- Aggregate cap: two buffers, <= 8 MiB, or less under the governor. The particle staging lease and the
  face-flux lease are not held at the same time (section-scoped leases).

## 4. Schema, provenance and marker contract

- No layout, name or version change. Science v6/v7, set markers v2/v3, checkpoints
  v25/v26/v27/v28 unchanged.
- `CHUIPeakStagingBytes` = MAX over ranks of the per-rank measured staging peak.
  `CHUILogicalBytesWritten` = SUM of payload bytes written into disjoint `/PartTypeN` hyperslabs.
  `CHUIChunkWriteCount` = SUM of per-dataset hyperslab writes. Serial/member files: own values.
  Observed np4: collective bytes 384 = serial reference 384; chunks 12 = 4 datasets x 3 non-empty
  ranks; peak 585 vs serial 1170.
- Collective metadata is identical on every rank (root provenance broadcast by the caller; the
  preflight digest rejects any rank drift before `H5Fcreate`; fixture: drifted normalized config on the
  last rank -> "differs across ranks" on all ranks, PASS).
- Collective single file + RT moments: refused at preflight (rank-local codec). Use `sharded`.
  Fail-closed behaviour change, documented in `docs/output_schema.md`.
- Restart authority: checkpoint `/state/mhd`. `/MHD/FaceFlux` remains optional science.
  Provider SHA: run-agreed whether or not face output is enabled (17B, preserved; digest member).
- Close -> verify -> publish order preserved. A failed attempt never publishes the final name; an
  earlier complete marker is untouched; same-runtime retry PASS after every fault case.

## 5. Fault / legacy matrix (observed)

Production fixture `integration_snapshot_collective_protocol_mpi_np{1,2,4}` (new):

| Case | Ranks | Result |
|---|---|---|
| Success, uneven rows, empty last rank, exact root readback, metrics vs serial | 1, 2, 4 | PASS |
| One-rank local fault at 10 prepare/agree points (list in §2), on rank 0 and on the empty last rank; all ranks throw non-terminal; governor idle; final path absent; same-runtime retry writes and verifies | 1 (rank 0 only), 2, 4 | PASS (20 cases at np2/np4, 10 at np1) |
| Cross-rank metadata mismatch at preflight | 2, 4 | PASS |
| Low staging budget below the fixed chunk (rows halve to 1) | 1, 2, 4 | PASS |
| Irreducible staging refusal (agreed) | 1, 2, 4 | PASS |
| Post-call divergence `divergence_snapshot_attribute_create:<last>` -> `CollectiveHdf5DivergenceFault` on all ranks, abandon flag cleared, communicator usable | 2, 4 | PASS |
| Faults at `snapshot_link_preparation`, call-point divergence other than attribute create, flush/close call divergence | — | NOT_RUN |
| Corruption: hash, schema, offset, shape, config | — | existing schema/roundtrip/face-flux tests PASS; no new corruption cases this pass |
| MHD v7 production snapshot, face on/off with non-empty provider, exact f64 face readback | — | NOT_RUN in the production fixture (helper fixture PASS) |
| MHD disabled -> no MHD datasets/allocations | — | covered by existing `unit_mhd_state_allocation` PASS; not re-asserted in the new fixture |

Simulated divergence only flips a reported status after a successful call; it does not reproduce a
real asymmetric HDF5 failure.

## 6. Commands and results

All in `build/mpi-hdf5-fftw-debug` unless noted; MPI runs as root with
`OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_rmaps_base_oversubscribe=1`.

| Command | Result |
|---|---|
| `cmake --build --preset build-mpi-hdf5-fftw-debug -j4` | rc=0 |
| `ctest -R 'unit_memory_governor\|snapshot_collective_protocol'` | 5/5 PASS (new `testShrinkHeldLeaseInPlace`; fixture np1/2/4) |
| `ctest -R 'integration_mhd_face_flux_collective_mpi_np'` | 2/2 PASS (with the new reserved == 2 x piece check) |
| I/O focused set (25 tests + fixture np1/2/4 = 28) | 24 PASS / 4 FAIL. Failures identical (test and message) to baseline `329e3b4`: `integration_mhd_amr_mpi_restarts` (`:138 result.ok`, Pass 23), `integration_mhd_hierarchy_runtime` (`:1470` B tolerance), `integration_mhd_production_lifecycle` (MP02 budget), `integration_runtime_app_mpi_restart_smoke_two_rank` (missing `restart_001_rank000.hdf5`, cadence) |
| 18C2 focused set 1 (30) | 24 PASS / 6 FAIL. Same tests and messages as baseline, minus `integration_runtime_app_mpi_snapshot_smoke_2_rank`, which now PASSES |
| 18C2 focused set 2 (18) | 14 PASS / 4 FAIL, same as baseline |
| `cmake --preset hdf5-debug` + build of 5 targets; `ctest` on them (serial HDF5, no MPI) | 5/5 PASS |
| `./scripts/ci/check_repo_hygiene.sh` (source-only copy of the worktree) | rc=0 PASS |

`integration_runtime_app_mpi_snapshot_smoke_2/3_rank` were failing at baseline because the caller
created directories over a file before the expected refusal. 18C3 adds the root non-directory check
before `create_directories`. `integration_hydro_shadow_c04_mpi_two_rank` fails at snapshot validation
("non-positive value in Masses"); this is pre-existing, identical at baseline, and comes from upstream
physics, not the writer.

## 7. OPEN items and remaining qualification tasks

1. **MHD v7 production snapshot fixture** with face output on/off (non-empty provider), exact f64
   face readback, SHA on/off and reload/config-mismatch rejection through the production caller.
   Needs a reusable magnetized-state builder for the collective writer. Blocks closing M16-08/M10-04.
2. **Full MHD runtime lifecycle** (snapshot + restart + reload) at 1/2/4 ranks: blocked by the
   pre-existing MP02 budget failure (`integration_mhd_production_lifecycle`) and the Pass 23
   prolongation failure (`integration_mhd_amr_mpi_restarts`).
3. **Checkpoint path:** per-rank serial files, write + streaming verify agreed by
   `FailureCoordinator`. Each rank publishes its own step-indexed file before the agreement, so an
   asymmetric failure can leave a partial set for that step (earlier steps are untouched). Set-level
   rejection on reload was not re-verified this pass.
4. **Restart smoke cadence:** the off-cadence endpoint commits a snapshot but no checkpoint
   (`checkpoint_due` only on snapshot step/time events). Pre-existing, not I/O; out of scope.
5. **Collective RT moments:** refused (fail-closed). A collective codec is future work.
6. **Node pressure:** governors are process-local; the face-flux MIN agreement and per-rank halving
   are deterministic, but there is no shared-node budget negotiation across ranks.
7. Fault points not exercised: alias hard link, divergence at create/write calls other than attribute
   create, flush/close call divergence. Real asymmetric HDF5 failure: not reproducible here.
8. MP02-blocked lifecycle tests are reported as FAIL (pre-existing), not as I/O results.

## 8. Files

- New: `src/io/internal/collective_hdf5_protocol.hpp`, `src/io/collective_hdf5_protocol.cpp`,
  `tests/integration/test_snapshot_collective_protocol_mpi.cpp`, this ledger.
- Modified: `src/io/snapshot_hdf5.cpp`, `src/io/mhd_restart_state.cpp`,
  `src/workflows/output_restart_runtime.cpp`, `include/cosmosim/core/memory_governor.hpp`,
  `src/core/memory_governor.cpp`, `CMakeLists.txt`, `tests/unit/test_memory_governor.cpp`,
  `tests/integration/test_mhd_face_flux_collective_mpi.cpp`, `docs/output_schema.md`,
  `docs/snapshot_hdf5_io.md`, `docs/memory_governance.md`, `docs/repair_state_recap.md`,
  `docs/repair_open_issues.md`.

Reproducibility impact: snapshot payload bytes and field values are unchanged. The three CHUI metric
attributes change value (now measured and file-global). Collective RT snapshots are now refused. The
operation order on the shared file is unchanged apart from the added votes.
