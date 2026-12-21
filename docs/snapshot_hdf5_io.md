# CHUÍ science snapshots and AREPO/GADGET HDF5 interoperability

## Scope

Science snapshots are analysis/interchange products. They are deliberately separate from
restart checkpoints and from canonical IC bundles. The active native schema is
`chui_science_snapshot_v6` (version 6).

The public I/O contract separates four concepts:

- CHUÍ-authored science snapshots (`readCosmoSimScienceSnapshotHdf5`);
- AREPO Format-3 export semantics (`SnapshotDialect::kArepoFormat3`);
- GADGET-4 HDF5 export/import semantics where the same field contract is unambiguous
  (`SnapshotDialect::kGadget4Hdf5`);
- explicit external import (`importExternalSnapshotHdf5`), which requires a dialect and
  rejects ambiguous populated PartType2/PartType3 unless the caller supplies a species map.

The legacy `writeGadgetArepoSnapshotHdf5`/`readGadgetArepoSnapshotHdf5` names remain as
compatibility entry points, but they delegate to the versioned CHUÍ science-snapshot
implementation. They no longer define a fictional merged GADGET/AREPO dialect.

## HDF5 shape

Canonical groups are:

- `/Header`
- `/Config`
- `/Parameters`
- `/Provenance`
- `/Units`
- `/PartType0..5` when populated

Canonical phase-space datasets retain external spellings: `Coordinates`, `Velocities`,
`Masses`, and `ParticleIDs`. Optional `/ParticleTypeN` hard-link aliases may be emitted by
policy, but `/PartTypeN` is the native science layout.

The header records `NumPart_ThisFile`, 64-bit logical totals through
`NumPart_Total`/`NumPart_Total_HighWord`, `NumFilesPerSnapshot`, epoch/cosmology, schema,
dialect, generation/member identity, naming-rule versions, and the explicit local-index
policy. CHUÍ currently uses 32-bit dense local particle/cell indices, so one member is capped
at `UINT32_MAX` rows per PartType; logical multifile totals remain 64-bit.

## Cosmological storage semantics

For comoving production runs the default export dialect is AREPO Format 3. Conversion is
centralized in `src/io/snapshot_conversion.cpp`; solver code does not scatter `a`/`h`
conversions.

For the current code-unit convention the stored external values are:

| Quantity | CHUÍ internal semantic | AREPO/GADGET-family stored semantic |
|---|---|---|
| Coordinates | comoving code coordinate | internal coordinate multiplied by `h` |
| Velocities | physical peculiar code velocity | peculiar velocity divided by `sqrt(a)` |
| Masses | code mass | internal mass multiplied by `h` |
| Density | CHUÍ comoving code density | internal density divided by `h^2` |
| Pressure | CHUÍ comoving code pressure | internal pressure divided by `h^2` |
| InternalEnergy | specific internal energy in configured velocity-squared code units | same numerical code-unit value |
| GravitySofteningComoving | comoving code length | same conversion as Coordinates |

The inverse conversion is applied by the reader. The `/Units` and `/Header` metadata record
the selected dialect and configured unit names so a CHUÍ-authored file is self-describing.
Isolated physical-coordinate runs default to `chui_native` rather than pretending to be an
AREPO cosmological snapshot.

## Distributed science snapshots

Science snapshots and restart/checkpoint topology are deliberately independent. The default `output.snapshot_layout = auto` policy produces one ordinary analysis-ready HDF5 file for serial runs and for MPI runs whose build is linked against MPI-enabled **Parallel HDF5**. In that qualified MPI path every rank participates in file creation and writes only its owned, non-overlapping hyperslabs into global `/PartTypeN` datasets:

```text
<shared_run>/snapshots/
  snap_042.hdf5
  snap_042.complete
```

There is no full-state gather onto rank zero and no global duplicate particle array. Per-PartType rank offsets are derived with distributed prefix scans; zero-row ranks still participate in collective file/dataset topology. `NumFilesPerSnapshot = 1`, `NumPart_ThisFile` contains the complete file counts, and the ordinary HDF5 file can be opened directly without CHUÍ-specific shard reconstruction.

Construction uses a non-final `snap_042.hdf5.partial` path. After all ranks complete their writes, every rank performs exact bounded readback of the partition it contributed. Distributed failure agreement must succeed before rank zero atomically publishes the final `snap_042.hdf5` name and writes the completion marker. The Parallel-HDF5 path uses `chui_snapshot_set_v3`; its integrity record attests the completed distributed scientific readback instead of forcing rank zero to reread and SHA-256 the entire global HDF5 file. Legacy sharded sets retain the v2 per-member SHA-256 contract. Readers accept both completion versions.

Before any rank enters collective HDF5 creation, rank zero establishes and validates the shared `snapshots/` directory and the existing failure coordinator distributes that preflight result. A missing directory is created by the publication layer; a non-directory path or filesystem error fails collectively before `H5Fcreate`/MPI-IO. Only after namespace preflight succeeds does the existing committed-output collision check and stale `.partial` recovery run. A committed final snapshot remains fail-closed and is never treated as stale scratch.

`output.snapshot_layout = sharded` explicitly retains the compatibility topology:

```text
snap_042.0.hdf5
snap_042.1.hdf5
...
snap_042.complete
```

It is no longer the implicit normal MPI science-product topology. `output.snapshot_layout = aggregated` and `output.snapshot_num_files` reserve the public/configuration contract for a future fixed-count large-rank backend; that backend is not yet qualified and currently fails closed. This keeps science-file topology decoupled from compute-rank topology without advertising a hollow implementation. Legacy `snapdir_###/<generation>.complete` layouts remain explicit read-compatible input.

The HDF5 science schema remains `chui_science_snapshot_v6`; changing the publication/file topology does not reinterpret fields or restart state.

### Collective writer protocol (Pass 18C3)

`io::writeScienceSnapshotHdf5` with `collective_single_file = true` follows a
prepare -> call -> vote protocol (`src/io/internal/collective_hdf5_protocol.hpp`):

1. **Preflight.** All local validation, allocation and lookups (ID validation,
   sidecar lookup arenas, MHD field sampler, EOS table, conversions, path text)
   complete before the first collective. One agreement carries a structure digest
   (path, normalized config and hash, generation, global counts, MHD and face-flux
   switches, coefficient SHA, radiation flag, softening flags, chunk count, optional
   pressure, alias groups, dialect, composition descriptor). A digest mismatch
   (`... differs across ranks ...`) or a local failure is a symmetric, non-terminal
   refusal on every rank before `H5Fcreate`.
2. **Per-operation agreement.** Every metadata operation on the shared file
   (file create, group/dataset/attribute create, attribute write, hard link,
   object close, flush, file close) is prepared locally first (name and value
   copies, dataspaces, property lists, capacity checks), then executed, then voted.
   The vote is a single `MPI_Allreduce` (MIN over four 64-bit lanes) of the status
   and of a descriptor hash of the operation kind, name, metadata and value, mixed
   with the operation index. No allocation happens between an HDF5 return and its
   vote.
3. **Outcomes.** A prepare failure or descriptor mismatch is a symmetric refusal.
   A call that fails on every rank is a symmetric rejection; handles close
   normally with checked status. A call whose status differs across ranks (or a
   post-call descriptor mismatch) is **divergence**: every rank abandons its HDF5
   handles without entering another collective and throws the typed terminal
   `CollectiveHdf5DivergenceFault` (`COLLECTIVE_HDF5_DIVERGED: ...`, a
   `parallel::MpiCommunicatorFault`). Recovery from process loss is not claimed.
4. **Raw data.** Particle hyperslabs use independent transfers; each `/PartTypeN`
   staging section ends with an agreement of any deferred local failure before
   the hard link and the reverse-order closes. Zero-row ranks run the same
   operation sequence with empty selections.
5. **Close -> verify -> publish.** File flush and close are agreed; then each rank
   reads back its partition, the caller agrees, and only rank zero publishes and
   writes the marker. A failed attempt never publishes; an earlier complete marker
   is untouched; a same-runtime retry is supported.

Test-only fault injection (`COSMOSIM_ENABLE_TESTS` builds):
`COSMOSIM_MPI_TEST_FAULT=<point>:<rank>` fails a local prepare/agree point and
`divergence_<point>:<rank>` reports a failed status after a successful call (once
per protocol instance). The production fixture is
`integration_snapshot_collective_protocol_mpi_np{1,2,4}`.

## Scientific fields

PartType0 is emitted from authoritative dense gas-cell state. Stable gas identity is preserved
through `GasCellIDs`, optional parent lineage, validity masks, and owning-patch identity.
Current science fields include InternalEnergy, Density, Pressure, Metallicity,
StarFormationRate/effective-ISM diagnostics where applicable, plus CHUÍ temperature and
sound-speed diagnostics.

PartType4 includes formation time, metallicity, birth mass, immutable birth identity, and
current CHUÍ stellar-evolution cumulative diagnostics.

PartType5 now preserves the current black-hole science sidecar. Established phase-space names
remain canonical; model-specific quantities use explicit `CHUI_` extension names such as
`CHUI_BHSubgridMass`, accretion rate, Eddington ratio, feedback/cumulative energy, duty-cycle
accounting, and host-cell relation. They are not mislabeled as canonical AREPO fields when
CHUÍ semantics are project-specific.

PartType3 is CHUÍ tracer state only for CHUÍ-authored files. Arbitrary external PartType2/3
semantics are not guessed.

## Missing-field and hostile-input policy

External imports use `SnapshotMissingFieldPolicy`. The default is fail-closed `Reject`.
`MarkUnavailable` returns analysis-only state with availability reporting; generated/default
values require explicit policy and cannot silently masquerade as evolution-ready state.
`SnapshotReadResult::requireEvolutionReady()` enforces this boundary.

Read budgets bound particle count, materialized bytes, individual dataset bytes, and attribute
bytes. Dataset rank/dimensions/types are checked before allocation. Imported state is checked
for finite phase space, nonzero IDs, mass/species invariants, and CHUÍ gas constraints.

## Transaction and storage policy

Snapshot members use the shared transactional-file layer: unique same-directory temporary,
HDF5 completion/close, optional durable file sync, atomic publish/replace, and directory sync
where the platform provides it. The writer never deletes the previous valid final file before
publishing the replacement.

Producer-side staging is bounded by `SnapshotIoPolicy::chunk_particle_count` and HDF5
hyperslab streaming; HDF5 chunking is not confused with full-species in-memory staging.
When a memory governor is supplied, the staging set is admitted before allocation and the
staged row count halves under pressure down to one row (Pass 18C3).
Reports record measured peak staging bytes, logical bytes written, chunk writes (file-global
in a collective file, see `docs/output_schema.md`), and storage properties
actually inspected from the HDF5 datasets. Compression/chunk values are never fabricated as
zero merely because the reader did not look.

## Validation boundary

The production workflow preserves its CHUÍ writer-to-reader scientific roundtrip, but this is
not treated as proof of external semantics. Snapshot-set inspection independently checks HDF5
structure/counts/epoch/set completeness without reconstructing the full simulation state.
MPI and Windows runtime acceptance remain dependency/platform-specific and must not be
claimed when those environments were not executed.
