# CHUI MHD — Pass 20C status: restart set as a transaction, magnetized I/O through the runtime

Date: 2026-12-23. Base: `24b379a` (Pass 20B). Branch `claude/quirky-edison-n2qg8a`, awaiting
review. Scope: audit finding R20-07 (M07-03, M10-04, M12-04/05, M16-08/09, G08, MP08). Checkpoint schemas v25-v28,
science schemas v6/v7, `.param.txt` keys, MP02 and MP03 are unchanged.

Status vocabulary: **SOURCE** (implemented), **PASS / FAIL** (observed in a run), **NOT_RUN**, **OPEN**, **BLOCKED**,
**NOT_QUALIFIED**. No statement below is a scientific qualification.

## 1. Result per item

| Item | Source | Evidence (np) | What stays open |
|---|---|---|---|
| C1 restart set accepted only as a whole (M12-04/05, M16-09) | SOURCE | PASS 1/2/4 | Terminal communicator fault inside the commit, process death, node-local storage: NOT_RUN |
| C2 production caller writes magnetized v7 and v26/v28 (M07-03, G08) | SOURCE | PASS 1/2/4, sharded on parallel and serial HDF5, single file on parallel HDF5 | Evolving table run and continuation: 21A/21B |
| C2 bounded staging and node admission (M10-04, M16-08, MP08) | SOURCE | PASS 1/2/4; node-pool shrink and refusal at 2/4 | Multi-node run; RSS not measured |
| C3 fault and regression evidence | SOURCE | PASS, §6 | §7 |

The state written in every fixture is **hand-built**: admissible, exactly solenoidal per patch, never advanced by the
stepper. MP02 is neither lifted nor exercised. The production MHD writer works; an evolving magnetized table run through
it has not happened.

## 2. Two defects found by driving the real caller (pre-existing at `24b379a`)

1. **Every magnetized production snapshot was refused.** `verifySnapshotRoundtrip` (full readback) and the structural
   branch of `maybeWriteOutputs` compared the file against the v6 schema name and version while the writer emits
   `chui_science_snapshot_v7`. Both now select by `mhd.enabled`. Files:
   `src/workflows/snapshot_verification.cpp`, `src/workflows/output_restart_runtime.cpp`.
2. **Chunk staging had no byte cap.** `writeScienceSnapshotHdf5` staged `chunk_particle_count` rows whatever their
   width; composition lanes or star sidecars pass 8 MiB at 32768 rows. Rows are now also limited by
   `8 MiB / bytes_per_row` (`src/io/snapshot_hdf5.cpp`). Dataset chunking and file bytes are unchanged.

## 3. C1: the transaction

Authority: the marker `<shared run directory>/<restart_stem>_<step>.complete` (`chui_restart_set_v1`). Full contract:
`docs/restart_checkpointing.md`; decision: ADR-RESTART-SET-001.

`preflight → stage <final>.staged + stream verify → agree member set → rename → rank 0 marker → every rank accepts`

| File | Function | Change and rationale |
|---|---|---|
| `include/cosmosim/io/restart_set.hpp`, `src/io/restart_set.cpp` | new | Declaration, generation id, marker write (transactional, self-digest), member acceptance, staged publication |
| `include/cosmosim/io/restart_checkpoint.hpp`, `src/io/restart_checkpoint.cpp` | `readRestartCheckpointHdf5`, `inspectRestartSetDeclaration` | A declaring member is refused unless accepted; receipt `restart_set`; `require_accepted_set` for inspection |
| `src/workflows/internal/restart_set_commit.{hpp,cpp}` | `commitRestartCheckpoint` | Collective order above; removes only its own files, marker first |
| `src/workflows/output_restart_runtime.cpp` | checkpoint block, resume validation, `writeRuntimeOutputs` | Uses the commit; all ranks must hold the same set; test-callable entry to the production path |

Invariants: (I1) a marker exists only after every listed member verified and published; (I2) an accepted marker and its
members are never rewritten; (I3) a declaring file without a matching marker is not readable for resume; (I4) every
failure before acceptance leaves earlier sets byte-identical.

Persistence: rank files gain five `restart_set.*` lines inside `derived_runtime_state`, covered by the existing payload
SHA-256. No dataset, attribute or schema version changes. State bytes are unchanged.

## 4. Ownership and memory

- The commit owns no state. It borrows the `RestartWritePayload` and appends the declaration to its provenance copy.
- Extra bytes are metadata: one declaration string, one member record per rank (gathered through
  `allgatherBytesBounded`), the marker text. None scales with particles or cells; none is separately leased.
- Writer and streaming verifier keep their existing governed staging. No second state population is materialized.
- **Physical storage** is not the logical staging figure: during a commit a rank holds its new staged file beside the
  previous checkpoint files. Marker ordering means disk use is old sets + one staged set.
- Chunk staging is ≤ 8 MiB per rank per section (measured 8388510 B for 60000 rows of 195 B). Collective
  `/MHD/FaceFlux` staging keeps the 18C3 negotiation: 2 × 4 MiB, agreed MIN across ranks, shrunk in place. Ranks on one
  node draw from one `NodeSharedMemoryPool`, which also holds communication leases.

## 5. Behaviour changes and compatibility

- Multi-rank checkpoints need a filesystem all ranks can read. Node-local storage fails at acceptance.
- Re-reaching an accepted step in the same run directory stops with an error.
- A complete pre-contract multi-rank checkpoint at a member's final name is not overwritten.
- Serial checkpoints: same files and overwrite rule, now staged and verified before replacing.
- A streaming verification that reports a mismatch now stops the checkpoint (nothing is published). Before, the file
  kept its final name and the run continued with a warning. Topology and file-name warnings are unchanged.
- Multi-rank checkpoints written before this pass load as before. Older executables ignore the declaration.
- Public additions: `io/restart_set.hpp`; `RestartReadPolicy::require_accepted_set`, `RestartReadResult::restart_set`,
  `inspectRestartSetDeclaration` (source compatible).

## 6. Tests and verification runs

`tests/integration/test_mhd_output_set_mpi.cpp` (`integration_mhd_output_set_mpi_np{1,2,4}`; patch counts 2 at np1,
(1,0) at np2, (1,2,3,0) at np4):

| Area | Cases |
|---|---|
| Output | sharded face on/off; single file face on/off (parallel HDF5); MHD off → v6/v25; ideal RMHD → v28 (the only admissible combined profile, so no table) |
| Exactness | face lanes bitwise f64 in `/MHD/FaceFlux` and `/state/mhd`; synthetic table SHA-256 in `/Header`, also with face output off |
| Admission | ample pool without refusal; tight pool shrinks (np2/4); exhausted pool refuses, nothing published |
| Commit faults | 4 phases at np1, 8 at np2/4, on rank 0 and on the empty last rank; earlier set byte-identical; same-runtime retry |
| Set refusals | overwrite; stale `.staged`; pre-contract file; missing, duplicated, foreign member; missing, edited, truncated marker |
| Resume | mixed receipts, duplicated member index, other world size, other set digest, other configuration |
| Corruption | `/state/mhd` flux value, offset table, dataset shape, coefficient-table identity |

`integration_snapshot_collective_protocol_mpi` gains `snapshot_link_preparation` and status divergence on attribute
create, dataset create, link create, file flush and file close (18C3 §7).

Real Open MPI runs on one 4-core machine, `OMP_NUM_THREADS=1`, oversubscription allowed.

| Preset | Selection | Result |
|---|---|---|
| `mpi-hdf5-fftw-debug`, unmodified `24b379a` | 39 I/O and restart tests | 39/39, 1 Skipped (`python_treepm_snapshot_tools`) |
| `mpi-hdf5-fftw-debug` | 101 tests: MHD, restart, snapshot, output, checkpoint, radiation, resume workflows | 0 failed, 2 Skipped (`integration_mhd_composition_production_path`, exit 77 MP02; `python_treepm_snapshot_tools`) |
| `mpi-hdf5-fftw-debug`, after the last edit to the commit and test | 33: output set, restart, snapshot collective/set, runtime-app MPI | 33/33 |
| `mpi-serial-hdf5-fftw-debug` | `integration_mhd_output_set_mpi_np{1,2,4}` | 3/3 |
| `cpu-only-debug` (no HDF5) | 28: restart, snapshot, MHD, output, reference workflow, checkpoint | 0 failed, 4 Skipped (three need HDF5, one Python) |
| `cpu-only-debug`, after the last edit | rebuild + restart/snapshot schema, two-rank restart | 3/3 |
| repository hygiene | clean export of tracked and new files | PASS |

No other preset was built or run. New failures: none observed.

Note: CTest reports absent optional dependencies as **Skipped**, not PASS. The full suite was not run (owner
instruction).

## 7. Limitations and next prerequisite

- **OPEN (21A/21B).** No MHD interval, no evolving table coefficients, no continued evolution after restart.
- **OPEN.** Runtime snapshot verification does not compare `/MHD/FaceFlux` or the derived `MagneticField` with the live
  lanes; only the fixture does.
- **OPEN.** The collective radiation-moment export is still refused; RT runs use the sharded layout.
- **OPEN.** No discovery of the newest accepted set; resume takes member files from the caller.
- **OPEN.** A member checks other members by presence and size; their digests are checked by the ranks that read them.
- **NOT_RUN.** Terminal communicator fault inside the commit; real HDF5 or rename failure; process death; node-local or
  parallel network filesystem; multi-node node pools.
- **NOT_QUALIFIED.** All of it, scientifically.

Next actual prerequisite: an MHD interval with table coefficients admitted under MP02 (21A), then output and restart of
that evolved state (21B).
