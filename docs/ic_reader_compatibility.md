# Initial-condition ingestion, conversion, and compatibility

The external-IC path is an explicit scientific contract shared by typed
configuration, the runtime reader, the compiled converter, and
`chui_ic_audit_manifest` schema version 4. A GADGET/AREPO-looking filename never
supplies implicit units, coordinate frame, velocity convention, Hubble scaling,
scale-factor powers, species mapping, or missing-field defaults.

Authoritative interfaces:

- `include/cosmosim/io/ic_reader.hpp`
- `src/io/ic_manifest.cpp`
- `src/io/ic_conversion_catalog.cpp`
- `src/io/ic_canonical_bundle.cpp`
- `src/io/ic_reader_session.cpp`
- `src/io/ic_file_set_manifest.cpp`
- `src/io/ic_stream_ingestion.cpp`
- `src/io/ic_serial_ingestion.cpp`
- `src/io/ic_failure_protocol.cpp`
- `src/io/ic_distributed_audit.cpp`
- `src/io/ic_distributed_ingestion.cpp`
- `src/io/internal/ic_file_set_common.hpp`
- `src/io/ic_byte_codec.cpp`
- `src/io/ic_record_codec.cpp`
- `src/io/ic_sha256.cpp`
- `tools/convert_ic.cpp`
- `src/workflows/initial_condition_runtime.cpp`

## Typed convention and source authority

`mode.ic_convention` is one of `generated`, `chui_canonical_v1`,
`gadget_arepo_bridge_v1`, or `manifest_v1`.

The import report records exactly one `provenance_authority` value:
`supplied_manifest_v1`, `canonical_embedded_manifest_v2`,
`runtime_config_and_inspected_source`, or `generated_runtime_config`.

A direct bridge requires explicit source length, mass, and velocity SI-per-code
factors, source coordinate frame, source velocity convention, all relevant
Hubble and scale-factor exponents, and PartType2/3 policies. Zero or unspecified
scientific values are fail-closed sentinels.

Manifest mode requires only `mode.ic_manifest_file`; source files and their order
are derived from the manifest. A separately supplied non-generated
`mode.ic_file` is accepted only when it resolves to the same first source member,
otherwise runtime startup rejects conflicting provenance. Species mappings,
field paths/aliases, conversion contracts, and normalized missing-field
policies/replacement values are taken from the supplied manifest. Current
runtime configuration policies are not re-applied during source inspection.
The source is inspected only to verify hashes, metadata, schema, and the
manifest's scientific contracts against reality.

At the public serial, streaming, and distributed C++ entry points, every non-null
`IcImportOptions::manifest` is validated immediately. Authority is never inferred
from a non-empty SHA vector or another partial-field heuristic: an incomplete or
invalid supplied manifest is rejected before scientific ingestion. In the MPI
reader that validation participates in the rank-consistent failure protocol.

For distributed inspection, a validated supplied manifest also selects the
scientific dialect. `chui_canonical_v1` supplied manifests execute the complete
canonical bundle verifier (embedded manifest bytes, HDF5 digest, sidecar, marker,
exact byte agreement, source identity, and source SHA-256); bridge manifests use
bridge inspection. A canonical source paired with a bridge manifest, or a bridge
source paired with a canonical manifest, fails explicitly rather than silently
changing dialect.

## Real AREPO header integer compatibility

`NumPart_ThisFile` and `NumFilesPerSnapshot` accept signed or unsigned HDF5
integer storage up to 64 bits. Reads use a wide intermediate and reject:

- negative signed values;
- overflow beyond the destination range;
- floating-point or other non-integer types;
- malformed rank or extent.

The manifest preserves the actual source scalar class, byte width, signedness,
byte order, rank, and dimensions. `NumPart_Total` accepts both the classic
GADGET low-word plus optional `NumPart_Total_HighWord` representation and a
direct nonnegative unsigned 64-bit total. When both interpretations carry
information they must agree; no value is truncated. Logical scalar header
attributes accept HDF5 rank 0 or rank 1 with extent `[1]` and reject larger or
higher-rank shapes. These structural normalizations are recorded in manifest
warnings rather than weakening scientific header checks.

## Mode-aware geometry and external identity normalization

Cosmological periodic ingestion requires the epoch/cosmology/box metadata that
defines the science contract. Finite external coordinates are normalized by true
axis-aware modulo into `[0,L)`, and the aggregate number of wrapped coordinate
components is recorded. Isolated/open ingestion does not require cosmological
placeholder fields and does not periodically wrap legitimate negative positions.

CHUÍ keeps zero reserved in its internal particle-ID domain. External GADGET/AREPO/MONOFONIC identity is audited independently of row ordering across the complete file set. If any external particle ID is zero, the import applies one deterministic mapping to the entire external identity domain: `internal_id = external_id + 1`. A shuffled unique zero-based set is therefore valid; contiguity in storage order is not required. The mapping is rejected if any source ID is `UINT64_MAX`, because `+1` would overflow, and the existing exact distributed duplicate-ID audit still rejects collisions. Tracer parent IDs follow the same mapping.

The semantic authority is the typed `IcExternalIdMapping` value carried by the inspected source-set state and exposed by `IcImportReport::external_id_mapping`. For distributed ingestion, each file fragment transports only the source-local zero/`UINT64_MAX` observations; rank zero selects one source-set policy, serializes that typed policy beside the manifest, and broadcasts it before chunk conversion. `warnings[]` may still include `source_particle_id_mapping=zero_present_plus_one_v1` for human-readable provenance, but warning text is never parsed as runtime truth. This internal distributed metadata carrier deliberately leaves the versioned public `IcManifest` schema unchanged.

The mapping is performed with checked `internal_id = source_id + 1`; uniqueness and overflow are verified without an O(N) remap table. Arbitrary or ambiguous ID domains still fail closed rather than recycling IDs.

## Deterministic multifile discovery and source identity

`NumFilesPerSnapshot` determines an exact ordered sequence such as
`snapshot.0.hdf5` through `snapshot.(N-1).hdf5`; directory iteration is never
used as authority. Every member must agree on cosmology, box, epoch,
`MassTable`, file count, reconstructed 64-bit totals, populated families, and
field schema. Per-file counts must match dataset extents and sum to declared
totals.

Discovery records path, size, header metadata, and SHA-256. Payload ingestion
then opens one persistent reader session on the deterministic owner of each
source file, revalidates path identity and size, hashes before payload reads,
keeps the HDF5 file and opened dataset handles stable across all batches for
that file, and revalidates identity plus SHA-256 at session completion. On POSIX
systems the identity token includes device and inode; portable fallback evidence
uses size and last-write time. The current HDF5 abstraction does not claim that
SHA-256 is computed through the HDF5 library's exact open descriptor. Instead,
pre/post path identities must match the open-session identity, and any detected
replacement, truncation, timestamp change, or content mutation fails closed.

## Audit manifest schema v4

Schema v4 records:

- ordered source files, sizes, SHA-256 values, original headers, and source
  integer storage metadata;
- actual dataset datatype, byte order, rank, dimensions, and selected alias;
- a field-specific conversion contract with dimensional powers, Hubble and
  scale-factor exponents, frame contribution, and velocity-convention power;
- explicit species policies and typed missing-field contracts;
- converted, preserved, defaulted, dropped, or rejected disposition;
- canonical-bundle verification status and verified manifest digest;
- converter version, warnings, diagnostics, and normalized provenance.

Version 3 is rejected because its prior semantics permitted the velocity-storage
convention to leak into non-velocity fields and did not encode the new
missing-field and verified-bundle contracts.

## Field-specific conversion catalog

Runtime ingestion and `cosmosim_convert_ic` use one C++ conversion equation:

```text
target = stored
       * base_unit_to_si
       * h^hubble_exponent
       * a^(scale_factor_exponent + frame_scale_factor_exponent)
       * velocity_convention_multiplier^velocity_convention_power
       / target_si_per_code(L^length_power M^mass_power T^time_power)
```

The catalog is field-specific:

- `Coordinates`: length units, explicit Hubble/scale-factor behavior, and an
  explicit physical-to-comoving frame transform;
- `Velocities`: velocity units plus the selected AREPO snapshot velocity-storage
  convention;
- `Masses`: mass units and configured Hubble/scale-factor exponents only;
- `Density`: independent `M/L^3` dimensional and cosmological exponents;
- `InternalEnergy`: independent `L^2/T^2` units with velocity-convention power
  zero;
- `BH_Mdot`: independent `M/T` units with velocity-convention power zero;
- IDs and indices: exact unsigned identity values with no physical conversion.

Changing the selected velocity convention therefore changes `Velocities` only;
it does not change `InternalEnergy` or `BH_Mdot`. Golden tests use independent
hand-calculated values at nontrivial `a`, `h`, and source units and compare
direct, manifest-driven, canonical, and converter paths against that truth.

## Explicit missing-field policy

Supported policy values are `reject`, `reconstruct`, `use_config_value`,
`dialect_defined_default`, and `preserve_unavailable`. This build implements
`reject`, validated `use_config_value`, and narrowly defined dialect defaults;
it rejects `reconstruct` and `preserve_unavailable` until their scientific
storage/reconstruction paths exist.

Production defaults are fail-closed:

- missing gas `InternalEnergy`: reject;
- missing gas `Density`: reject;
- missing stellar formation time, initial mass, or metallicity: reject;
- missing `BH_Mdot`: reject unless an explicit recorded default/value is chosen.

Every non-reject resolution is recorded in normalized configuration, manifest,
conversion audit, runtime provenance, and diagnostics. Numerical floors are not
used to disguise absent source physics. Negative stellar formation times are
rejected with an AREPO wind-particle diagnostic. The standalone canonical
converter rejects tracer mapping during CLI validation because canonical schema
v2 has no tracer output family. Direct converter mode exposes the same typed
policy/value pairs through `--gas-internal-energy-policy`,
`--gas-density-policy`, `--star-formation-time-policy`,
`--star-initial-mass-policy`, `--star-metallicity-policy`, and
`--bh-mdot-policy`, together with their matching `--*-value` arguments for
`use_config_value`; it does not have a separate implicit-default path.

## Canonical bundle verification and finalization

Canonical HDF5 uses header schema name `chui_canonical_v1`, schema version 2.
The normalized schema-v4 manifest JSON is embedded in
`/Provenance/ConversionManifestJson`, written as a sidecar, and bound by
`ConversionManifestSha256`. Runtime import:

1. reads the embedded manifest;
2. recomputes its SHA-256;
3. reads and hashes the named sidecar;
4. requires embedded and sidecar JSON to agree exactly;
5. validates the completion marker binding canonical filename, sidecar filename,
   and digest;
6. records `manifest_verified=true` and the verified digest.

A syntactically valid 64-character string is not sufficient. Absence, mismatch,
or tampering fails closed.

The converter writes HDF5, manifest, and completion-marker `.part` files,
validates their binding, and finalizes the three-member bundle with rollback of
partial or already-renamed members on any failure. Fault-injection tests cover
HDF5 write, manifest write, digest mismatch, and every rename/finalization seam.

## Genuinely streaming canonical conversion

`cosmosim_convert_ic` follows:

```text
source chunk -> inspect/validate -> convert -> append canonical hyperslab
             -> bounded ID/count/statistics audit
```

It pre-creates final datasets from validated manifest counts, keeps output
handles open, and appends each converted chunk directly. It does not construct a
complete converted `SimulationState`. Exact duplicate-ID validation uses bounded
sorted runs and a fixed-fan-in external merge. Header counters record chunk
capacity, peak batch records, reader staging bytes, flow identity, and
`ChuiConverterFullStateMaterialized=0`.

Canonical output is currently a single HDF5 file. Because
`NumPart_ThisFile` has no high-word companion in the GADGET/AREPO header
contract, conversion rejects any family count above `UINT32_MAX` before the
output file is created. `NumPart_Total` and `NumPart_Total_HighWord` remain
64-bit-safe for accepted outputs. No truncated or finalized artifact is left on
this format-limit failure.

## Distributed runtime status

The distributed reader assigns file `i` to reader rank `i % world_size`; every
batch for that file remains on that rank, so files remain distributed without
rotating one file through every reader. One payload HDF5 session is opened per
nonempty source file. Default `kVerifiedIdentity` ingestion performs one authoritative
inspection SHA-256 pass and validates stable source-file identity around ingestion without a
second whole-file completion scan. Explicit `kStrictFullRehash` performs one additional
completion SHA-256 pass. Both modes are independent of chunk or routing-batch count.
Several deterministic chunks are accumulated into bounded per-peer buffers up
to `mode.ic_staging_particle_count`, then one main exchange is performed per
routing batch. Exact source-to-final and global duplicate-ID audit exchanges are
separately counted. The exact distributed ID-audit path remains mandatory. Source-file integrity mode is explicit:
`kVerifiedIdentity` is the production default and `kStrictFullRehash` opts into the extra
content rehash; metadata identity is not mislabeled as cryptographic integrity. Global/species counts, mass
totals, ownership completeness, route loss/duplication detection, and duplicate
ID rejection remain mandatory. Initial x-slab ownership is ingestion ownership;
it is not a claim of final work balance.

The source and MPI test matrix are present, but this capability remains
`provisional` because the Campaign B completion environment had no `MPI_CXX`
wrapper and could not execute the one-, two-, and four-rank acceptance matrix.
No MPI, FFTW, FFTW-MPI, or parallel-HDF5 pass is claimed.

The distributed report distinguishes logical failure-consensus phases from
actual MPI calls. Production IC collectives are routed through one instrumented
wrapper layer and reported as total, routing/non-routing, and per-operation
(`Allreduce`, `Bcast`, `Gather`, `Gatherv`, `Alltoall`, `Alltoallv`) counts. A
successful routing batch has a protocol-derived cost of exactly 19 actual MPI
collective calls in version 3. The non-routing identity is
`40 + runtime_cosmology_vote + source_file_count +
10 * distributed_id_audit_round_count + mpi_bcast_call_count`, where the Bcast
term remains explicit for chunked metadata. Runtime validation of both formulas
remains part of the dependency-complete np1/np2/np4 acceptance matrix.

## Box comparison and derived gas state

- The header `BoxSize` and `cosmology.box_size` are compared in comoving, h-free Mpc. The header value uses the
  declared source length unit, Hubble exponent and frame (divide by a when the source is physical).
- After an external IC is loaded, pressure, temperature and sound speed are computed from density and internal
  energy before the first timestep is chosen. Before 2026-12-22 they were zero at that point, so the first step of an
  external-gas run now differs. Restarts are unaffected: they carry the derived state.

## Memory admission

`IcImportOptions::memory_governor` (optional, default null) is the run's memory governor. When set, the readers
reserve staging buffers and every growth of the returned state before allocating them, and leave the state's bytes in
the governor baseline. A refusal throws `core::MemoryAdmissionError`; in a distributed read every rank throws. The
workflow passes its own governor, so a process budget that is too small now stops a run while it loads. Callers that
leave the field null see no change. Snapshot and restart schemas and results are unchanged.

After loading, the workflow also reserves the copy of a restart or caller-supplied state and the per-species softening
lane. `workflows::initializeGravityState` takes an optional `core::MemoryGovernor*` (default null) for the latter;
existing callers compile and behave as before. The `memory.startup_snapshot` event now reports
`admitted_baseline_bytes` and `measured_state_bytes`. A run does not fail when the two differ.

A `--resume` run also reserves the checkpoint it read (`workflow.resumed_checkpoint`) until startup ends and the copy is
dropped, so a budget that only fits the live state now refuses the resume. The same event reports
`resumed_checkpoint_bytes` and `resumed_checkpoint_reserved_bytes` (both zero without `--resume`).
