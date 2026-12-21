# CHUI MHD — Pass 18C2 status: exact ownership/state proof, bounded proof stream, cap plumbing

**Date:** 2026-12-21. Branch `claude/pensive-knuth-eech0b`; base `329e3b4`, plus the uncommitted 18C1
worktree (see `chui_mhd_implementation_pass18c1_status.md`). Committed with 18C1/18C3/19 as `0d9f692` (PR #163) at the owner's request
(not committed or pushed).

**Scope requested:**
- R18-03, R18-04 and R18-05.
- The transactional part of R18-06.
- M16-02/03/04/06, M07-01/02/06/11, M10-01/02/05, M12-02/06.
- The wider M14/M14B cap (PERF §8–9; MP03/06).

**Overall: PARTIAL. Distributed MHD remains NOT_QUALIFIED.**
- R18-05 (exact proof) is implemented and fixture-observed.
- R18-04 is narrowed but not closed.
- R18-03 (direct canonical-to-candidate decode) is **OPEN**: the full native and encoded record populations
  are still present in the production migration path.
- The regrid flux acceptance of R18-06 is **OPEN** (Pass 23 dependency).

Nothing in this ledger is a scientific qualification claim.

**Status vocabulary:**
- `SOURCE`: implemented in source.
- `PASS` / `FAIL`: observed in this pass.
- `NOT_RUN`.
- `OPEN`.
- `P`: partial.
- `BLOCKED_EXTERNAL_DEPENDENCY`.

## 1. Finding disposition

| ID | 18C2 status | Basis |
|---|---|---|
| R18-05 / M07-11 | SOURCE + PASS (helper fixture np1/2/4); driver fixture OPEN | §3. Exact (family, stable id, destination owner) bijection against the explicit plan; bit-exact comparison of all authoritative words; no digest. |
| R18-04 / M07-02 / M10-01 / M12-06 | P | §4. Proof metadata and chunk leases are reserved before their vectors and sized from the explicit MHD cap. Directed AMR validation now receives the MHD cap. Still open: the geometry-assurance root gather, the fixed 64 MiB validator envelope (debug audit only) and the conservative outbound-image admission. |
| R18-03 / M16-02 / M16-03 / M12-02 | P (sender cursor); OPEN (receiver direct decode) | §5. Window serialization skips out-of-window fields in O(1). The per-peer `outbound_records_by_rank` native population, the inbound native records and `InboundRecordAssembler` remain. |
| R18-06 (transactional) / M07-01 / M07-06 | P | The collective regrid transaction and rollback are preserved from 18C1 (PASS). Per-parent exterior-face flux acceptance, shared-boundary cover and mixed refine/derefine acceptance: OPEN, Pass 23 numerical dependency (§6). |
| M16-04 / M10-05 | SOURCE (P) | §6.2. Measured-work agreement no longer takes the MIN over ranks (idle ranks forced the minimum). It is a SUM over contributing ranks with a contributor count, and deterministic cold-start behaviour is preserved. Calibration is Pass 25. No dedicated fixture: NOT_RUN as a direct test. |
| M16-06 / M10-02 | P (preserved from 18C1) | The proof stream uses the collective vote and fault discipline (§3.5). Fault plus retry is observed at the proof stream seam. |
| M14 / M14B (PERF §8–9; MP03/06) | P | One cap value (`mhd_comm_budget_mib_per_rank`, default 64 MiB; no 128 MiB change) is passed to both the proof and directed validation. Lower test caps are honoured (4096 B and 512 B fixtures). The aggregate over every comm-induced store is not yet one lease (§4.3). |

## 2. What changed (source)

| File | Change |
|---|---|
| `src/workflows/internal/migration_exact_proof.hpp/.cpp` | Rewritten exact proof. Plan-aware entry `provePureMigrationExact(before, after, plan, schedulers, options, mpi, governor, caller)`, plus the old 5-argument signature as an identity-plan compatibility overload. |
| `src/workflows/migration_balance_runtime.cpp` | Builds the destination plan (`proof_plan_lease` reserved before the two destination vectors). Passes the plan, both schedulers, the MHD cap and the agreed magnetic provider SHA to the proof. Measured-work SUM aggregation. Directed AMR validation gets an agreed capped transport round limit. |
| `src/workflows/internal/migration_wire.cpp` | `WireWriter::skipWindow`: O(1) advance for fields wholly outside the window. The wire image is byte-identical. |
| `tests/integration/test_migration_exact_proof_mpi.cpp`, `CMakeLists.txt` | New fixture `integration_migration_exact_proof_mpi_np1/np2/np4` (serial name `integration_migration_exact_proof_serial` without MPI). |

No public header under `include/cosmosim/**` changed in 18C2. No config keys changed. No persisted schema
changed. Reproducibility: the proof is read-only; directed validation round sizes change only when a
cap smaller than the transport default is configured, and the round size is agreed by all-reduce MIN,
so every rank uses the same value.

## 3. Exact owner/field proof (R18-05)

### 3.1 Plan and ownership

- **The plan** is explicit: `particle_destination[row]` and `patch_destination[row]` over BEFORE rows,
  taken from the same outbound target tables that drive the commit.
  - An empty plan means "stay" (the compatibility overload).
  - Gas cells follow their owning patch (checked `patch_index`), or their parent particle when there
    are no patches.
  - Magnetic face records and radiation moment records follow the patch with the same id. A missing
    patch is an error.
- **AFTER ownership:**
  - particles by `particleOwningRank`;
  - patches by `owning_rank`;
  - gas = cells of owned patches (all cells when there are no patches);
  - magnetic/radiation = all records on the rank.
- **Coverage.** Each family keeps a sorted (stable id, after row) table over owned AFTER rows.
  - A duplicate id is rejected up front.
  - Each delivered record is `claim`ed: a record with no matching AFTER row fails with "missing or
    wrong owner"; a second delivery fails as a duplicate.
  - After the final round, any unclaimed AFTER row fails with "extra or unplanned row".
- The result is a **bijection** between planned (family, id, destination) and owned AFTER rows. A
  wrong rank with an unchanged global id set is detected: the record arrives at the planned rank,
  which does not own it.

### 3.2 Compared fields (bit-exact, 64-bit words; doubles by bit pattern)

- **Particle:**
  - position, velocity, mass, SFC key, species, flags, drift time/scale factor;
  - softening mask and value;
  - **particle scheduler** bin / next activation tick / pending bin;
  - star lanes (28);
  - BH (host gas id + 8 lanes);
  - tracer (parent, injection, host gas id + 3 lanes);
  - every particle-indexed module sidecar block: name bytes, schema version, stride and payload bytes.
- **Gas cell:**
  - centre, mass, owning patch id, parent id, velocity, density, internal energy, metal mass;
  - identity-map parent and owning patch;
  - **gas scheduler** bin / next / pending;
  - composition: gas id, metadata lanes and all lane values (species, dust, elements).
  - Pressure, temperature and sound speed are excluded **only** because they are derived caches.
- **Patch:** all patch descriptor words.
- **Magnetic:** f64 face slices (checked extents).
- **Radiation:** moment records.
- **Provider identity** is agreed run-wide (§3.4).

A G06 conservation check (1e-8 relative) is unchanged. The proof is additional to it, not a
replacement.

### 3.3 Stream schema and cursor

- A record is 4 header words `[family, stable id, destination rank, body words]` followed by the body
  words.
- The sender holds a `RowView` with a scalar buffer of 384 words and 96 segments (kinds kWords /
  kDoubles / kBytes / kComposition). It is a sequential `Cursor{segment, element}`, so each word is
  produced once.
- **Complexity:** O(total words) per proof, O(1) per word; no re-walk per chunk.
- The receiver checks:
  - offset continuity per source;
  - 8-byte word assembly through a carry;
  - header family and `dest == rank`;
  - the claim;
  - word count, then **every body word against its own AFTER row**: "changed a field bit in flight or
    at its destination".
- Self-destination records are compared locally ("changed a field bit (word N)") under a collective
  vote. They are never sent.
- There is **no digest or hash anywhere in the decision**, so no collision assumption.

### 3.4 Provider identity

- Exact string lanes (length + 16 words, ≤ 128 bytes) for:
  - the magnetic contract and SHA;
  - the radiation contract, profile, SHA, group count and edge count.
- Holders contribute value and complement lanes; non-holders contribute neutral lanes. One
  `allreduceMinUint64sInPlace` then detects any disagreement, **including empty and newly populated
  ranks**.
- The local before≠after check and the agreed configured SHA are also enforced.

### 3.5 Votes and faults

- Votes, in order: provider agreement, preparation (leases + indices), local compare, chunk sizing,
  chunk lease, per-round streaming (consumer exceptions are agreed collectively by the transport), and
  completion.
- Test fault point `migration_proof_stream`. Observed: a fault on rank 0 and on the last rank fails
  every rank collectively; a retry in the same runtime then passes; all leases are released.

## 4. Memory: equations and lease lifetimes

### 4.1 Proof live set (per rank)

```
P              = communicator size
meta_bytes     = 8·N_before_records + 8·(P+1)
               + 17·N_after_records                       (sizeof(KeyRow)=16 + 1 claim byte)
               + lookup_bytes(before) + lookup_bytes(after) (sorted star/BH/tracer/module row maps)
               + 16·N_before_patches   (only if face/moment records exist)
               + 16·N_before_particles (only for patchless gas)
               + P·(sizeof(SendCursor) + sizeof(ReceiveCursor))
chunk          = floor8( min( round_limit / P , (cap − meta_bytes) / (4·P) ) ),  agreed MIN, ≥ 64 B
chunk_lease    = P·chunk + P·sizeof(std::vector<uint8_t>)
transport      ≤ cap − meta_bytes − chunk_lease  (coexisting = meta_bytes is passed to the governed all-to-all)
```

- When `meta_bytes ≥ cap`, or `chunk < 64`, the result is `MemoryAdmissionError`, voted collectively
  before any stream allocation. Observed with the 512 B fixture.
- The live set is independent of record size and of the total moved bytes: O(records) metadata plus
  O(P·chunk) stream.
- No full encoded population is built by the proof.

### 4.2 Lease lifetimes

| Lease | Class | Reserved | Released |
|---|---|---|---|
| `parallel.migration.proof_plan` | kPhaseResident | before the destination vectors, in record preparation | with the vectors at the end of the migration attempt (RAII) |
| `migration.exact_proof.metadata` | kCommunication | exact size, before indices and entries | on proof exit, after the vectors are destroyed (declared first) |
| `migration.exact_proof.send_chunks` | kCommunication | after the agreed chunk size, before `reserve()` | on proof exit |
| transport storage | governed all-to-all | per round, inside the cap | per round |

### 4.3 Still OPEN for R18-04

- **Geometry-assurance root gather.** It still gathers to root; it is not removed.
- **Validator envelope.** `validateExactGlobalOwnershipPartition` keeps its fixed 64 MiB kDiagnostic
  envelope. It is **no longer used by the magnetized proof**; it remains for the debug ownership audit.
- **Outbound encoded image.** Admission is still the conservative pre-existing estimate. It is not
  tightened, but it is an over-reservation, not an under-reservation.
- **One aggregate lease.** The 64 MiB cap is not yet held as a single aggregate lease over the native
  population + encoded windows + proof + directed validation. Each stage is capped individually, and
  they do not all coexist.

## 5. Direct streaming (R18-03)

- **Sender:**
  - `WireWriter` window mode now advances in O(1) over every field wholly outside the window.
  - Complexity per fragment: O(fields in record) + O(window bytes), rather than O(record bytes).
  - Total: O(fields × fragments + bytes), where it was O(record bytes × fragments).
  - The wire image is unchanged; `unit_migration_wire` PASS.
- **OPEN:**
  - Typed sections and the incremental checked decoder into preadmitted candidate lanes are not
    implemented.
  - The production path still holds per-peer native records (`outbound_records_by_rank`), inbound
    native records and `InboundRecordAssembler` full-record assembly
    (`migration_balance_runtime.cpp`).
  - Per the exit rule, R18-03 / M16-02 / M16-03 are **not closed**.
- **Design for the follow-up** (not implemented):
  - Sections `[header | particle core | scheduler | sidecar blocks | gas | composition | faces |
    moments]`, each with an explicit length.
  - Candidate lanes preadmitted from an agreed per-peer count/byte manifest.
  - A per-source decoder state machine consuming fragments, writing into the reserved rows and
    validating version, offsets, sequence, overlap/gaps, extent and completion as today.

## 6. Regrid acceptance and measured work

### 6.1 Regrid acceptance

- Preserved from 18C1:
  - the transactional collective regrid with exact rollback;
  - the 1e-8 G06 topology conservation.
- **OPEN (Pass 23 dependency):**
  - per-parent exterior face flux acceptance;
  - shared-boundary cover;
  - mixed refine/derefine acceptance.
  The existing divergence and conservation checks fail closed. No new acceptance method was added,
  and no CT redesign.

### 6.2 Measured work

- `agreeMeasuredMhdWorkModel` sums the measured terms over contributing ranks (has measurements,
  intervals > 0, ideal > 0, every count < 2^40) and agrees on the contributor count.
- Idle ranks no longer drive the model to MIN.
- With zero contributors, the deterministic cold-start model is used.
- Calibration constants: Pass 25.

## 7. Tests and evidence

Environment: preset `mpi-hdf5-fftw-debug`, with OpenMPI running as root
(`OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_rmaps_base_oversubscribe=1`).

| Command | Outcome |
|---|---|
| `cmake --preset mpi-hdf5-fftw-debug` | PASS (configure) |
| `cmake --build --preset build-mpi-hdf5-fftw-debug -j4` | PASS (full tree) |
| `ctest -R '^(integration_migration_exact_proof_mpi_np[124]\|unit_migration_wire\|unit_migration_stream\|integration_governed_alltoall_mpi_np[124]\|integration_mhd_level_stepper_mpi_[124]_rank)$'` | 8/9 PASS. `integration_mhd_level_stepper_mpi_1_rank` FAIL, which is pre-existing: it fails identically at `329e3b4` and in 18C1. |
| Focused set 1 (30 tests: 18C1 set plus migration/regrid/colocation) | 23 PASS / 7 FAIL. The same 7 tests and the same failure messages as baseline `329e3b4` and 18C1. |
| Focused set 2 (18 MHD tests) | 14 PASS / 4 FAIL. The same 4 tests and messages as baseline and 18C1. |

Fixture cases in `integration_migration_exact_proof_mpi` (np1/np2/np4, all PASS):

- Accepted migration under a 64 KiB cap with a governor: global counts are checked, all leases are
  released, and rounds ≥ 1.
- A 4096 B cap forces more than one round.
- A 512 B cap is refused (`MemoryAdmissionError`, collective).
- Tamper cases, each rejected:
  - magnetic flux sign flip (equal energy);
  - wrong owner (destination shifted by 2, same global id set);
  - particle scheduler bin;
  - gas scheduler bin;
  - particle module sidecar byte;
  - gas internal energy +1e-13 (below any tolerance);
  - missing row (`owning_rank = 99`);
  - duplicate stay id;
  - provider SHA change.
- `migration_proof_stream` fault on rank 0 / the last rank, then retry: PASS.
- Skew is included: the last rank sends 0 records, and per-source counts differ.

`unit_migration_stream` keeps the old proof tests, which now run through the compatibility overload
(PASS).

**NOT_RUN or OPEN:**
- **Driver-level magnetized migration fixture** (`applyMeasuredRuntimeRebalancePlan` with
  `mhd.enabled` over 2/4 ranks with the real driver): OPEN. No existing test drives this path, so the
  production plan wiring, the cap plumbing to directed validation and the SUM work model are compiled
  and reached only through the indirect focused tests.
- Shared-node pressure fixtures and the default-cap (64 MiB) multi-rank stress run: NOT_RUN. No large
  runs were authorized.
- Star/BH/tracer/composition tamper cases are covered by the code path but have no dedicated fixture
  case. NOT_RUN as individual cases.

## 8. Old-ID map

| Old ID | Now |
|---|---|
| R18-03, M16-02, M16-03, M12-02 | P / OPEN (§5) |
| R18-04, M07-02, M10-01, M12-06, M14/M14B | P (§4) |
| R18-05, M07-11 | SOURCE + PASS (helper); driver fixture OPEN |
| R18-06 (transactional), M07-01, M07-06 | P; flux acceptance → Pass 23 |
| M16-04, M10-05 | SOURCE (SUM model); calibration → Pass 25 |
| M16-06, M10-02 | P (votes and faults preserved and extended to the proof stream) |

**Dependencies:**
- **Pass 23:** CT and regrid numerical acceptance (per-parent flux, shared boundary cover, mixed
  refine/derefine).
- **Pass 25:** work-model calibration.
- **Pass 21:** tiling (untouched).
