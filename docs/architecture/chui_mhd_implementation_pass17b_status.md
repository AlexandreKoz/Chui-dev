# CHUI MHD — Pass 17B status: collective HDF5 failure boundaries, adaptive face-flux staging, always-agreed provider identity, race-free collective fixture

**Date:** 2026-12-21. **Mode:** repair, owner-authorized: install HDF5/MPI/FFTW packages, full
builds and CTest. No benchmarks, simulations, other installs, commit or push.
**Base:** `6d8d28e` (Pass 17A1+17A2 committed) on branch `claude/trusting-planck-vkt1xg`.
All Pass 17B changes are uncommitted worktree changes.
**Reference:** `chui_mhd_independent_audit_20261220_pass16r.md` (M16-08, M16-09). That file
is not present in this repository; this pass follows the prompt's citations of it.

What did not change:
- solver mathematics and numerical tolerances;
- configuration keys and resource caps;
- snapshot, restart and science schema versions (v25/v26/v27/v28 checkpoint dispatch, science v6/v7);
- HDF5 group and dataset names.

The only semantic change to published data: the collective science header's
`CoefficientTableSha256` is now always the run-agreed provider identity. Before this pass it
was set only when `output_face_flux=true`.

**Overall status: PARTIAL.**
- Done: the magnetic face-flux collective writer and the collective snapshot file lifecycle.
- OPEN: per-operation agreement for the collective snapshot's header and particle sections, and
  the production-workflow fixture matrix.

| Item | Status | Execution |
|---|---|---|
| M16-08 C1, face-flux writer per-operation agreement | IMPLEMENTED | PASS (np1–np4 fault matrix) |
| M16-08 C1, collective snapshot file lifecycle (fapl, create, flush, close) | IMPLEMENTED_UNVALIDATED | PASS indirectly (runtime_app MPI smokes unchanged); no fault fixture |
| M16-08 C1, collective snapshot header/particle metadata per-operation agreement | OPEN | — |
| M16-08 C2, adaptive staging | IMPLEMENTED | PASS (shrink and irreducible cases) |
| M16-08 C3, always-agreed provider SHA | IMPLEMENTED_UNVALIDATED | Compiled; no production fixture with face flux off |
| M16-09 C4, helper fixture race | FIXED | PASS np1/np2/np3/np4, 10× stress, concurrent |
| M16-09, `mhd_amr_mpi_restarts:138` | NOT I/O; deferred to Pass 23 | FAIL (PRE-EXISTING) |
| M16-09, `mhd_production_lifecycle` | NOT I/O; MP02 memory budget | FAIL (PRE-EXISTING) |
| Production fixtures: v26/v25/v27/v28 and v7 face on/off at 1/2/4 ranks | NOT ADDED (OPEN) | — |

Distributed MHD remains NOT_QUALIFIED. This ledger is not self-certification; the
independent Pass 18 audit follows.

## 1. Execution evidence (this container)

Installed with owner authorization:
`apt-get install openmpi-bin libopenmpi-dev libhdf5-dev libhdf5-openmpi-dev libfftw3-dev libfftw3-mpi-dev`
(OpenMPI 4/PRTE, HDF5 1.10.10 serial and parallel, FFTW3 with MPI).

OpenMPI ran as root with oversubscription:
`OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe`.

The baseline is an unmodified worktree of `6d8d28e`, built with the same presets.

| Step | Command | Baseline | Patched |
|---|---|---|---|
| HDF5 configure + build | `cmake --preset hdf5-debug`; `cmake --build --preset build-hdf5-debug` | PASS | PASS |
| HDF5 CTest | `ctest --preset test-hdf5-debug -j4 --timeout 600` | 257 tests, 30 failed | 257 tests, 30 failed; **NEW: none** |
| MPI+HDF5+FFTW configure + build | `cmake --preset mpi-hdf5-fftw-debug`; `cmake --build --preset build-mpi-hdf5-fftw-debug -j4` | PASS | PASS |
| MPI+HDF5+FFTW CTest | `ctest --preset test-mpi-hdf5-fftw-debug -j2 --timeout 900` | 441 tests, 50 failed | 441 tests, 48 failed; **NEW: none; FIXED: face_flux_collective np2/np4** |
| Focused | `ctest --preset test-mpi-hdf5-fftw-debug -R face_flux_collective` | np2 FAIL, np4 FAIL | np2 PASS, np4 PASS |
| Stress | `mpiexec -n 4 test_integration_mhd_face_flux_collective_mpi`, 10× in sequence | — | 10/10 PASS |
| Concurrent | np4 and np2 invocations running at the same time | — | both PASS |
| Other world sizes | `mpiexec -n 1`, `mpiexec -n 3` | — | PASS |

### 1.1 Full patched MPI suite

Each patched failure appears in the baseline failure list, compared by normalized test
names. The 48 remaining failures are PRE-EXISTING. They include:
- MPI workflow smokes: `runtime_app_mpi_snapshot_smoke_2/3_rank` (a `path-is-file` preflight
  wording check) and `runtime_app_mpi_restart_smoke_two_rank`;
- `star_formation_*_mpi_two_rank`, `hydro_shadow_c04_mpi_*`,
  `distributed_element_diffusion_mpi_np2/np4`, `validation_phase2_mpi_gravity_eight_rank`;
- the serial physics aborts also seen in CPU Debug.

The Pass 17A1/17A2 MPI-guarded code now compiles and links against real OpenMPI for the first
time. No MPI test regressed against the `6d8d28e` baseline. That is build evidence, not
qualification of 17A's MPI paths: no 17A-specific MPI fixture exists.

A separate CPU-only Debug run was not repeated. `hdf5-debug` inherits `cpu-only-debug` and
builds the same targets, plus HDF5.

### 1.2 Baseline failure of the helper fixture (the M16-09 race, observed)

At `6d8d28e`, `integration_mhd_face_flux_collective_mpi_np2` aborted on rank 0:
- `H5Fopen(): unable to open file ... can't retrieve stat info for file`, followed by
- `MHD_RESTART_SCHEMA_MISMATCH: file lacks the authoritative magnetic face-flux group /MHD/FaceFlux`.

This is the confirmed helper race. Non-root ranks removed the shared fixed path while rank 0
was still opening it. The exception then bypassed `MPI_Finalize`, which caused the abort.

The rewritten fixture passes at every world size tested. The historical "missing group"
signature in this helper is therefore attributed to the race. It is **not** claimed as the
root cause of any full-workflow failure: no full-workflow failure in this container shows that
signature.

## 2. C1: collective stage and cleanup map

### 2.1 What is collective

- **Collective (parallel HDF5):** the single-file science snapshot only. `snapshot_hdf5.cpp`
  sets `H5Pset_fapl_mpio(MPI_COMM_WORLD)` with collective metadata reads and writes.
  - Every attribute, group or dataset create, every attribute write and every object close on
    that file is a collective metadata operation.
  - Face-flux dataset writes and reads use collective transfer (`H5FD_MPIO_COLLECTIVE`).
- **Not collective:** restart checkpoints (`restart_checkpoint.cpp`, `/state/mhd`) are
  rank-local serial HDF5 files.
  - Rank coordination of checkpoints happens in the workflow
    (`output_restart_runtime.cpp`, `FailureCoordinator::rethrowCollectiveFailure`), not in
    HDF5.
  - Mismatched HDF5 metadata cannot occur on those files. They were inspected and left
    unchanged.

### 2.2 Writer protocol

`writeMhdFaceFluxGroupCollective` (`src/io/mhd_restart_state.cpp`). Each matched step is:
local preparation → one collective HDF5 call → status agreed by `MPI_Allreduce(MAX)` of the
failure flag. This repeats until the group is fully written and closed. Any failure throws on
every rank after the same agreement.

| # | Step | Local preparation (fault point) | Collective call | Agreed status |
|---|---|---|---|---|
| 1 | validation + staging admission | layout checks, adaptive reservation (`mhd_io_local_preparation`) | — | yes |
| 2 | piece agreement | — | `MPI_Allreduce(MIN)` of the admitted piece | yes (min < 24 B rejects on all ranks) |
| 3 | staging allocation | two buffers of `piece_bytes` | — | yes |
| 4 | parent probe | `H5Lexists`; **negative means failure, not missing** | — | yes; `MIN==MAX` required (branch agreement) |
| 5 | parent create (only if every rank agreed it is missing) | — | `H5Gcreate2` | yes, then an agreed close |
| 6 | group create | — | `H5Gcreate2` | yes |
| 7 | metadata boundary | (`mhd_io_between_metadata`) | — | yes |
| 8 | each string attribute | `H5Tcopy` / `H5Tset_size` / `H5Tset_strpad`, scalar space, padded value, all checked (`mhd_io_attribute_preparation`) | `H5Acreate2`, then `H5Awrite`, then checked `H5Aclose` | yes, after each of the three calls |
| 9 | each scalar attribute | scalar space | same three calls | yes, after each |
| 10 | each dataset | `H5Screate_simple` (`mhd_io_dataset_preparation`) | `H5Dcreate2` | yes |
| 11 | each piece | row selection or select-none on empty ranks; stage fill (`mhd_io_piece_preparation`) | `H5Dwrite` (collective transfer) | yes |
| 12 | each piece readback | — | `H5Dread`, then exact comparison (`mhd_io_readback_verification`) | yes |
| 13 | close | — | 12 datasets in a fixed order, then the group, each a checked `close()` | yes, after each |

- **Cleanup.** After an agreed failure, every rank unwinds the same RAII handle set, because
  failures are only ever raised at agreed points. A rank-only early exit cannot leave a
  mismatched metadata close.
- **Diagnostics.** Exception messages are built after the agreement, so building an error
  cannot break the collective sequence.
- **Empty ranks** take part in every step and select none (`H5Sselect_none`) for each piece.
  There is no rank-only bypass.

### 2.3 Snapshot file lifecycle (`writeScienceSnapshotHdf5`, `src/io/snapshot_hdf5.cpp`)

The `agree_collective_boundary` lambda agrees only when `payload.collective_single_file`.
Serial and rank-local files keep their local failure behaviour. It covers:

- file-access property preparation (`H5Pcreate`, `H5Pset_fapl_mpio`, metadata flags), agreed
  before `H5Fcreate`;
- `H5Fcreate` status;
- `H5Fflush` status;
- deterministic close: the provenance, units, parameters, config and header groups are reset
  in that order, then `H5Fclose` runs and its status is agreed (`Hdf5Handle::closeFileChecked`).

**OPEN:** the header and particle attribute/dataset operations between create and flush have
no per-operation agreement yet. A local failure in that window can still leave ranks
mismatched in collective metadata. That is a hang or abort in MPI, not silent corruption.
This is the remaining G08 work.

### 2.4 Publication (production caller, `src/workflows/output_restart_runtime.cpp`)

No change was needed; the existing protocol was inspected and found correct:
- The writer targets `<final>.partial`.
- `rethrowCollectiveFailure("science snapshot write")` follows the write, then a collective
  readback agreement.
- Only after that does rank 0 publish: rename, then write the `.complete` marker, then
  independent validation.
- If completion or validation fails, rank 0 removes the final file and the marker before the
  agreed rethrow.

A rejected write therefore never publishes a final-named file or a `.complete` marker, and
the previously accepted output is untouched. The rejected `.partial` stays behind as
evidence, as before.

MPI process loss (a rank dying) is **not** recoverable by this protocol, and no such claim is
made. The agreements assume every rank reaches them.

## 3. C2: adaptive staging budget

| | Before | After |
|---|---|---|
| Stage + readback buffers | 2 × 4 MiB, fixed | 2 × `piece_bytes`, with `piece_bytes = min over ranks(c_r)` |
| Local candidate `c_r` | — | starts at 4 MiB and halves until the governor admits `2·c_r` (`kCommunication`, owner `io.mhd_face_flux_collective_staging`) |
| Floor | — | `c_r ≥ 24 B` (one 3×f64 typed row); below that `c_r = 0` and every rank rejects at step 2, before any `/MHD` metadata |
| Held lease | 8 MiB | `2·c_r` for the whole writer call (RAII); allocated `2·piece_bytes ≤ 2·c_r` |
| Maximum | 8 MiB/rank | 8 MiB/rank (`mhdFaceFluxCollectiveStagingBytes()` now documented as the MAXIMUM; no production caller uses it as an estimate) |

- **Over-charge (truthful, OPEN to tighten).** A rank whose own candidate exceeds the agreed
  minimum holds `2·(c_r − piece_bytes)` of lease it does not allocate. That is at most
  8 MiB − 48 B. It is conservative, never an under-charge. Shrinking the held lease after
  agreement is left for a later pass.
- **Not charged here:** derived cell-B rows (none are staged by this writer), metadata
  strings (bounded, tiny), and the MPI/HDF5 library working set. The library working set is
  opaque and is reserve/telemetry, not counted as CHUI buffers.
- **Report.** `MhdFaceFluxCollectiveWriteReport{piece_bytes, staging_capacity_bytes,
  staging_reserved_bytes}` reports actual values per call.
- **High-water.** Observed in the fixture: a rank under a 200-byte governor drives an agreed
  piece in [24, 100] B on every rank, and the multi-piece write verifies exactly. The
  production high-water is NOT_RUN (no science run).
- **Unchanged.** Rank-local, serial and restart readback paths still use
  `k_mhd_restart_chunk_bytes` hyperslabs.

## 4. C3: provider identity and schema variants

`output_restart_runtime.cpp`: under `config.mhd.enabled` and `collective_single_file`, every
rank (empty ranks included) calls `agreeMagneticMigrationIdentity`, whether or not
`output_face_flux` is set.

| Output | `/MHD/FaceFlux` | Header `CoefficientTableSha256` |
|---|---|---|
| science v7 collective, face flux ON | present (not exact restart authority) | run-agreed SHA |
| science v7 collective, face flux OFF (default) | absent | run-agreed SHA (**was empty before 17B**) |
| science v7, constant/no-table provider | per flag | the agreed empty identity |
| science v6 non-MHD | absent | unchanged |
| checkpoint v26 MHD | `/state/mhd` authoritative | unchanged |
| checkpoint v25 / v27 / v28 | unchanged dispatch | unchanged |

There is no layout or version change; see `docs/output_schema.md`, "Pass 17B". The exact
restart is never reconstructed from science cell B.

## 5. C4: fixture

`tests/integration/test_mhd_face_flux_collective_mpi.cpp` (registered as
`integration_mhd_face_flux_collective_mpi_np2`/`_np4`, `CMakeLists.txt:1194–1205`). Its
fixture inputs are original, generated and synthetic: the provider table is written by the
test, its real SHA-256 is computed with `physics::sha256FileHex`, the table is deleted, and the
SHA is broadcast.

- **Unique paths.** Rank 0 builds a collision-resistant path (pid, steady clock,
  `random_device`) and broadcasts it.
- **Status checks.** Every `H5Pcreate`/`H5Pset_fapl_mpio`/`H5Fcreate`/`H5Fclose` status is
  agreed.
- **Exact verification.** Rank 0 verifies every metadata field, every global offset and every
  flux value against an independent regeneration of each rank's faces. The verdict is
  broadcast, and rank 0 alone unlinks the file only after agreement.
- **Finalize.** Failures are agreed before a matched `MPI_Finalize`.
- **Layout.** Uneven ownership: rank r owns r+1 patches, and the last rank of a multi-rank
  world owns none, which exercises empty-rank select-none and the terminal offset.

Cases:
- refusal path;
- 4 roundtrips;
- NaN corruption, which must be rejected;
- provider-mismatch rejection;
- 6 injected fault phases (`COSMOSIM_MPI_TEST_FAULT=<phase>:<rank>`, compiled only under
  `COSMOSIM_ENABLE_TESTS`); each must be rejected on all ranks, followed by a matched close,
  no leaked reservation, and a successful same-runtime retry with exact readback;
- the adaptive shrink case;
- the irreducible rejection case: no `/MHD` group is published, then a retry succeeds.

## 6. Other M16-09 failures (diagnosed, not I/O)

- **`integration_mhd_amr_mpi_restarts:138`.** `CHUI_REQUIRE(result.ok)` fails after
  `MhdAmrSynchronizer::prolongPatch`. It is a serial numerical prolongation failure (it also
  fails in CPU builds). It belongs to Pass 23. PRE-EXISTING, not changed.
- **`integration_mhd_production_lifecycle`.** It fails with `MHD_MEMORY_BUDGET_EXCEEDED
  [mhd_level_stepper] ... requested_bytes=117504 ... safe_limit_bytes=32768`, an MP02 phase and
  scratch budget, before any output. PRE-EXISTING, not I/O.
- **AMR history atomicity.** No I/O-attributable defect was demonstrated in this container.
  It is not changed.

## 7. Dispositions

| ID | Disposition |
|---|---|
| M16-08 | PARTIAL. The face-flux writer is fully per-operation agreed with adaptive staging. The snapshot file lifecycle is agreed. The header/particle metadata window is OPEN. |
| M16-09 | Helper race FIXED and validated. The full-workflow failures are diagnosed as non-I/O (Pass 23 numerics, MP02 memory). |
| M07-03 | Collective output failure agreement: now per operation for face flux. Snapshot header/particle sections still OPEN. |
| M10-03 | Superseded by the Pass 17B step map (§2.2). The scalar and string attribute defects and the dataset-create readiness gap are fixed. |
| M10-04 | The fixed 2 × 4 MiB staging is replaced by agreed adaptive staging (§3). The SHA is now always agreed (§4). |
| M12-04 / M12-05 | Not found under these IDs in repository documents. Treated by this pass only as far as they concern collective output agreement and provenance (§2–§4). UNKNOWN beyond that. |
| G08 | The production-writer fault fixture exists for the face-flux writer. Snapshot header/particle fault injection is OPEN. |
| MP08 | ≤ 8 MiB per rank, adaptive, governor-held, one-row minimum, coherent irreducible rejection. |

## 8. Open work (explicit)

1. Per-operation agreement and fault injection for the collective snapshot header and particle
   metadata and datasets (`snapshot_hdf5.cpp`, between `H5Fcreate` and `H5Fflush`).
2. Production-workflow fixtures:
   - 1/2/4 ranks, v26/v25 (dual energy)/v27/v28 checkpoints, v7 face flux on and off, v6;
   - fail-closed cases: misconfigured schema, missing or corrupt dataset, bad normalized
     config/hash, invalid offset;
   - marker preservation through `maybeWriteOutputs`.
3. A fault fixture for the snapshot file lifecycle agreements (fapl, create, flush, close).
4. Shrink the held staging lease to the agreed piece after step 2.
5. The inherited numerical and memory failures (§6) remain with Passes 23 and MP02.
