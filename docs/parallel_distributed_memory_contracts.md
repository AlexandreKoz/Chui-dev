# Parallel distributed-memory contracts (repair scope)

This document captures the current **reviewable distributed-memory contract** used by the
Phase 2 TreePM implementation.
Phase 2 TreePM-specific ownership/message terminology is frozen in
`docs/treepm_phase2_distributed_contract.md` and must be used consistently with this file.

## 1) Gravity-aware decomposition contract

`buildMortonSfcDecomposition(...)` uses Morton ordering plus a weighted gravity-cost model.
Rank-range cuts are contiguous in SFC order and now use nearest-target boundary selection when a
prefix crosses each rank load target. This keeps ownership deterministic while reducing clustered
load overshoot compared with a first-crossing-only split.

Runtime MPI rebalancing uses the source-view overload of
`buildCompactDistributedRuntimeRebalancePlan(...)` rather than the exact
`DecompositionItem` planner. The production workflow constructs a concrete
canonical source view over particle and AMR-patch spans. The compact planner
performs the existing feedback normalization in a streaming pass, recomputes
one entity's work components transiently while appending ≤64-byte
`CompactRuntimeDecompositionRecord` entries, performs one in-place total-order
`std::sort` on `(sfc_key, entity_id, local_index)`, exchanges bounded compact
cut samples (`key`, `entity_id`, represented load; ≤256 samples/rank), and
all-reduces exact per-rank balance/movement counters. The accepted owner of
each entity is the rank selected by the agreed SFC cut. Migration intents are
reserved exactly after cut construction and emitted only when
`old_owner != new_owner`; their worst-case storage is admitted with the plan.
Compact cut samples, planner records, and reduced metrics are control metadata
only; they are never authoritative copies of particle, gas-cell, or AMR state.
The production compact path leaves `target_decomposition.owning_rank_by_item`
and `sorted_indices` empty. Telemetry distinguishes the local peak from the
local entity denominator and includes known source, prefix, intent, and other
scratch terms. The legacy rich-item APIs remain reference/debug wrappers over
the same compact core; neither runtime rebalance nor startup initial placement
materializes `vector<DecompositionItem>[N]`.

Startup initial placement (`applyInitialGravityAwareDecomposition`) streams
`CompactRuntimeDecompositionRecord` entries (≤64 bytes: precomputed SFC key,
entity ID, dense `local_index`, kind, load, memory; no stored coordinates or
`DecompositionWorkComponents`) and plans with the shared
`buildMortonSfcDecompositionFromCompact` core. Work components are recomputed
transiently in a second pass and accumulated into profiler component metrics;
ownership write-back maps plan owners onto particle and patch rows via the
records' `local_index`. The compact planner core enforces `{local_index}` as a
permutation of `[0, N)` (range check, duplicate rejection against an `-1`
sentinel owner that cannot be a valid MPI rank, and full-coverage
verification), so a missing index can never appear as rank-0 ownership.
`buildMortonSfcDecomposition` remains the rich reference/test adapter: it
validates config, builds records inline, and calls the same core, so both
paths share config validation, the total-order `std::sort` on
`(sfc_key, entity_id, local_index)`, the dense-index contract, and the hard
rank memory ceiling check whenever a ceiling is configured. Cut sample
behavior differs by path and must not be described as shared: distributed
runtime rebalance sorts the local compact population and exchanges bounded
distributed cut samples (≤256 per rank), while the local initial startup
planner sorts its complete local compact population and performs local
deterministic cut construction with no distributed sampling. Before any
startup planner population is allocated, the workflow reserves the shared
`parallel::estimateCompactStartupPlannerTransientBytes` transient live set
(compact records, worst-case memory groups, owner and sorted-index vectors,
occupancy grids, patch mapping, rank-scaled plan lanes, per-entity lookup
scratch) through the single `MemoryGovernor`; the reservation spans every
planner temporary through ownership write-back and is released when those
temporaries are destroyed. This planner-safety admission is additional to,
not a replacement for, cut feasibility checks; startup applies no
`max_rank_memory_bytes` ceiling. `startupParticleMemoryBytes` remains the
distinct startup per-entity weighting capacity authority
(`estimateParticleMemoryBytesForDecomposition` is the source-view species
table used by storage admissions, not the startup weight authority).

Authoritative top-domain seed leaves use the direct
`buildAuthoritativeTopDomainLeavesFromSource(...)` path: a minimal sortable
record (`sfc_key`, entity ID, local index, kind), one in-place total-order sort,
grouping into `≤ max_leaves_per_rank` leaves, and streaming AABB/work recovery
from canonical particle positions and complete AMR patch cell bounds. Seed
identity is deterministic across all three seed builders and includes the
owner rank, stable within-rank leaf ordinal, and SFC interval. The ordinal is
required because tied Morton keys may legitimately place multiple leaf groups
on the same `[sfc_key_begin, sfc_key_end]` interval; geometry-only refits retain
the seed identity unchanged. Seed owner/epoch/SFC interval semantics otherwise
match the prior builder; the committed
phase reservation spans construction and installation into the gravity owner's
seed/published vectors; `refitAuthoritativeTopDomainLeaves` is unchanged.

The final decision performs the actionable-migration rank vote unconditionally
on every rank. It is not guarded by a local `has_migrations` short circuit: a
rank with outbound work and a rank with no payload must enter the same
all-reduce before either can advance to migration. The np2/np3/np4 integration
matrix includes a deterministic four-rank mixed-actionability case.

The exact full-item path remains available for small tests and debug evidence through
`gatherDecompositionItemsAcrossRanks(...)` plus `buildRuntimeRebalancePlan(...)`. Production
workflow exact ownership validation after runtime migration is opt-in via
`parallel.decomposition_debug_exact_ownership_audit = true`; the audit data is read-only and must
not be used as decomposition truth.

Per-item weighted load is:

```
weighted_load_i =
  owned_particle_weight * I(item.kind == particle)
  + active_target_weight * active_target_count_recent_i
  + remote_tree_interaction_weight * remote_tree_interactions_recent_i
  + work_weight * max(work_units_i, 0)
  + memory_weight * memory_bytes_i
```

Where:

- `active_target_count_recent` is the recent active-target pressure attributed to the entity.
- `remote_tree_interactions_recent` is recent remote tree export/import interaction pressure.
- `memory_bytes` keeps decomposition memory-aware.

`LoadBalanceMetrics` now also records per-rank decomposition components:

- `owned_particles_by_rank`
- `active_targets_by_rank`
- `remote_tree_interactions_by_rank`
- `memory_bytes_by_rank`
- `weighted_load_by_rank`

This preserves auditable decomposition inputs while still using one deterministic SFC ordering.

Runtime rebalance diagnostics additionally report:

- whether distributed SFC cuts or the serial/exact path were used,
- pre-cut and post-cut weighted/memory imbalance,
- local/global entities and bytes moved,
- `planner_record_bytes`, bounded local/global sample bytes, 256-record
  prefix bytes, exact migration-intent capacity bytes, and known other scratch,
- `planner_peak_temporary_bytes` as a local rank live-set estimate and
  `planner_bytes_per_entity` as local peak bytes divided by
  `planner_local_entity_count` (the compatibility name
  `planner_bytes_per_entity` has the same local scope),
- cut count and moved-entity fraction as a locality/cut-displacement proxy.

The direct production plan accounts for the compact record vector, active mask,
gas-particle/patch incidence and offset scratch (offsets are allocated only when
gas incidence exists; gas-empty/DMO states use empty offset/index spans and
represent zero associated gas patches), patch cell counts taken from canonical
`state.patches.cell_count` (no derived count vector is owned or charged),
bounded sample all-gather storage, 256-record prefix storage, cut/control
metadata, and the conservative full particle-plus-patch migration-intent bound.
The rich `DecompositionItem` footprint is not charged on this path.

Runtime rebalance admission and top-domain seed admission share one
authoritative source-view memory estimate:
`parallel::estimateRuntimeDecompositionSourceStorage(state,
active_particle_indices)`. The estimator uses checked arithmetic and a single
gas-incidence condition (`runtimeDecompositionHasGasIncidenceSource`:
non-empty gas-cell identity records together with non-empty cell rows), so DMO
states admit zero gas allocation/estimate bytes. Component terms are: an
active particle mask only when the active index span is non-empty; the compact
patch index at `patches.size() * sizeof(uint32_t)`; gas list offsets
`(particles + 1) * sizeof(uint32_t)`, gas indices `cells * sizeof(uint32_t)`,
and gas construction scratch `cells * 2 * sizeof(uint64_t)` only under the
gas-incidence condition; and the fixed `5 * sizeof(uint64_t)` species table.
The rebalance admission adds the compact-record term; the top-domain seed
admission adds caller-specific seed-record and leaf-memory terms instead of
duplicated cell/patch terms. The unit suite asserts estimate-versus-storage
consistency (scratch components cover `source_scratch_bytes`, total covers
scratch plus other source-owned bytes, DMO gas fields are zero, and repeated
estimates are identical).

Particle migrations are emitted only for locally owned particles whose accepted cut owner differs
from the current owner. AMR patches use `AmrPatchOwnershipUpdate` and the H2/H3 patch/gas-cell
migration payload contracts; gas cells follow patch identity and stable `gas_cell_id` migration
records rather than a particle-only route.

## 2) Ownership + transfer lifecycle contract (scaffold-level)

`parallel::LocalGhostDescriptor` encodes local-index residency explicitly:

- `residency = kOwned`: the local index is rank-owned and `owning_rank` must equal `world_rank`.
- `residency = kGhost`: the local index is ghost-state and `owning_rank` must be a remote rank.

`buildGhostExchangePlan(world_rank, span<LocalGhostDescriptor>, bytes_per_ghost)` rejects mismatched ownership combinations and builds send/recv index maps by remote owner rank.

`parallel::GhostTransferDescriptor` now makes lifecycle intent and post-transfer expectation explicit:

- `role = kOutboundSend`: send-side payload descriptor for a neighbor rank.
- `role = kInboundReceive`: receive-side payload descriptor for a neighbor rank.
- `intent`:
  - `kGhostRefreshRequest` (outbound): request side of ghost refresh.
  - `kGhostRefreshReceiveStaging` (inbound): receive staging side of ghost refresh response.
  - `kOwnershipMigrationSend` / `kOwnershipMigrationReceiveStaging`: reserved typed intents for future migration wiring (not produced by current scaffold builder).
- `peer_rank`: remote rank for this payload contract.
- `neighbor_slot`: canonical slot in `neighbor_ranks`.
- `expected_post_transfer_residency`: explicit post-transfer local residency expectation (`kGhost` for current ghost-refresh scaffold).
- `local_indices`: local indices participating in this transfer payload.

`GhostExchangePlan` now publishes both legacy index vectors and typed transfer-role lists:

- `outbound_transfers` (`kOutboundSend` only)
- `inbound_transfers` (`kInboundReceive` only)

`validateGhostExchangePlan()` enforces role/intent/container consistency, peer-rank + slot consistency, and exact descriptor-index equality with canonical per-neighbor vectors.

In this repair scope, the builder only emits ghost-import slots and ghost-refresh intents. `recv_local_indices_by_neighbor` identifies local ghost rows that expect refreshed data, while `send_local_indices_by_neighbor` intentionally remains empty for the descriptor-only planner because peer-owned export rows are not derivable from local ghost placeholders alone. Full migration scheduling and migration ownership commit remain out of scope.

## 3) Migration/pack/unpack invariants

Ghost packet invariants remain:

- SoA lanes must be shape-consistent before pack/unpack.
- Packed local indices must be in range.
- `bytes_per_ghost` must be strictly positive at plan-construction time.
- Decode enforces payload-shape consistency (`encoded_count` must match exact byte payload shape).
- Decode must consume exactly the buffer payload (no trailing bytes).

Current scaffolding behavior keeps only the receive-side ghost staging indices in the descriptor-only plan. Export/send row selection requires a future owned-boundary planner.

For particle ownership migration in `core::SimulationState`:

- `ParticleMigrationRecord` is a schema-like identity-preserving transform contract. A record carries the persistent hot lanes (`position_*`, `velocity_*`, `mass_code`, `time_bin`), common cold metadata (`particle_id`, `sfc_key`, `species_tag`, `particle_flags`, `owning_rank`), materialized gravity-softening values plus the authoritative override mask, and the complete star, black-hole, or tracer sidecar payload required by the record species.
- `packParticleMigrationRecords(local_indices)` packs authoritative hot fields and sidecar metadata for requested local rows, including species-specific sidecar payloads when the species tag requires them. Missing required sidecar rows are hard errors, because silently migrating only hot lanes would corrupt `{particle_id -> sidecar payload}` identity.
- `commitParticleMigration(...)` is the explicit ownership synchronization point:
  - outbound-owned rows are removed,
  - stale ghost/import rows are removed only when their local `owning_rank` is remote from `world_rank`; duplicate stale-ghost indices are rejected,
  - inbound authoritative rows are appended with `owning_rank == world_rank`,
  - final local particle IDs are checked for uniqueness across kept plus inbound rows,
  - species sidecars are rebuilt from the post-commit `species_tag` ledger with remapped particle indices,
  - species counts and `ParticleSpeciesIndex` are rebuilt from `species_tag`,
  - the particle-index generation counter is bumped once for the index-space mutation.
- Black-hole and tracer host links (ADR-SIDECAR-HOST-001). `host_cell_index` is a rank-local dense gas-cell row and never crosses ranks:
  - a hosted particle moves with its host cell's patch. Runtime rebalance and startup placement override the particle planner for hosted particles (`enforceSidecarHostColocation`); hostless sidecar rows follow the planner as before;
  - the particle record carries the host as `host_gas_cell_id` (0: hostless; particle record wire version 4). `commitParticleMigration(...)` resolves it to the destination row and refuses, without mutation, a host that is not resident. Cell payloads must therefore be committed before the particles that use them;
  - `commitAmrPatchMigration(...)` takes `departing_particle_indices`, the rows the same migration removes afterwards. Their host links are dropped; any other hosted particle whose host cell leaves is still an error.
  - Migration note: `BlackHoleParticleMigrationFields::host_cell_index` and `TracerParticleMigrationFields::host_cell_index` were replaced by `host_gas_cell_id`. Sidecar, restart and snapshot schemas are unchanged.
- Gas-cell state is not keyed by old local particle positions during ownership compaction. Particle migration may carry one compatibility gas-cell payload only when a migrating gas particle has a single attached gas-cell row. Parentless cells and split/merged cells with non-unique parent lineage must move through `GasCellMigrationRecord`, keyed by stable nonzero `gas_cell_id`.
- `GasCellMigrationRecord` carries the gas identity record, parent-lineage presence bit, owning patch identity, destination row hint, hydro conserved/persistent sidecar fields, cell timestep mirror, and ghost generation/epoch metadata. `commitGasCellMigration(...)` removes outbound/stale local rows, rejects stale ghosts whose `{gas_cell_id, gas_cell_identity_generation, ghost_hydro_epoch}` do not match the commit boundary, appends inbound authoritative rows, rebuilds `SimulationState::gas_cell_identity`, remaps host-cell sidecars by old row to new `gas_cell_id`, and bumps the cell-index generation once.
- `AmrPatchMigrationRecord` is the AMR ownership-transfer payload for patch-aware hydro. It carries the patch descriptor (`patch_id`, owner rank, level, parent patch, Morton key, origin, extent, cell dimensions) plus every authoritative `GasCellMigrationRecord` in that patch. `commitAmrPatchMigration(...)` removes outbound patch descriptors and their gas-cell rows in the same commit boundary, appends inbound patch descriptors and gas-cell sidecars atomically, rewrites local `cells.patch_index` to the rebuilt dense patch table, rejects stale gas ghosts by generation/epoch, rebuilds `SimulationState::gas_cell_identity`, and bumps the cell-index generation once. A parent particle referenced by a migrated gas cell is lineage metadata unless that particle also migrates through `ParticleMigrationRecord`; patch ownership is the gas-cell authority, so no authoritative gas cell may remain on the old rank after an outbound patch commit.
- Imported gas ghosts are read-only boundary state. They may be discarded by stale-ghost records or restored after solver use, but they must not mutate authoritative hydro truth unless routed through an explicit owner-side conservative correction path. The fixed-grid workflow path uses `HydroGhostCellRequest` and `HydroGhostCellPayloadRecord` for the live boundary exchange: requests carry neighbor rank, stable `gas_cell_id`, face key, hydro sync epoch, decomposition epoch, axis, and side; payloads carry only the conserved hydro stage fields required before reconstruction. Payload validation rejects stale epoch/generation, duplicate face keys, missing owner IDs, same-rank ghosts, wrong owner, and non-finite state. Rank-aware diagnostics report imported/requested/received ghosts, interface faces, stale payload drops, request/payload bytes, correction record counts, and conservation residuals through profiler events.
- The production directed AMR hydro exchange is interface-scoped. Candidate ranks first exchange compact `AmrPatchPayloadRecord` descriptors, derive actual face-sharing patch pairs, and stream only the union of requested boundary planes through `DirectedAmrPatchCellPayloadProvider`. The complete logical cell payload is never required as one send or receive vector.
- Directed AMR POD transport is structurally classic-MPI-count safe: logical record counts are 64-bit, physical payload traffic is split into deterministic record-aligned bounded rounds (16 MiB default, never above `INT_MAX`), and admission/producer/consumer readiness is exchanged before advancing each corresponding payload stage. Round planning itself is constant-space: production keeps only `{logical_record_count, records_per_round, round_count}` for each direction and derives each round arithmetically rather than retaining one metadata entry per logical round. Rejecting a legal production payload merely because its total byte count exceeds one classic MPI `int`, or allocating O(round-count) planner metadata when the governor shrinks the transport window, is not an accepted protocol.
- Received hydro patch-cell records are consumed immediately into compact per-patch sparse boundary stores keyed by patch-local offset. Remote ghost-only patches do not allocate full-volume gas-ID, conserved-state, availability, internal-face, or solver-geometry arrays. Missing required sparse cells are deterministic errors rather than zero/default state.
- Directed AMR diagnostics distinguish traffic from residency. `patch_descriptor_bytes` and `patch_cell_payload_bytes` are transferred-byte counters. `patch_cell_send_capacity_high_water_bytes`, `patch_cell_receive_capacity_high_water_bytes`, and `communication_workspace_high_water_bytes` report physical reusable transport capacity. Hydro runtime accounting separately reports sparse ghost cell capacity and O(remote-patch) metadata; the aggregate communication high-water must cover their simultaneous live set rather than summing traffic volume.
- Hydro remote-ghost transport and sparse-store growth are admitted through the existing `MemoryGovernor`. A bounded MPI round without bounded/governed physical residency is not sufficient for this contract.
- Ownership is never committed mid-walk/mid-exchange by this contract; commit must run at a phase boundary so stale active/kernel views are invalidated before further scatter.

## 3) Deterministic reduction contract

`deterministicRankOrderedSum()` provides a deterministic reference aggregation in rank order.
`compareReductionAgreement()` reports:

- deterministic baseline sum (`deterministic_baseline_sum`)
- measured reduction under test (`measured_sum`)
- baseline-vs-measured absolute error
- baseline-vs-measured relative error

`ReductionAgreementPolicy` now includes explicit `mode`:

- `kAbsoluteOnly`
- `kRelativeOnly`
- `kAbsoluteAndRelative`
- `kAbsoluteOrRelative`

`satisfiesReductionAgreement()` uses this explicit mode instead of implicit boolean logic. The pseudo-multi-rank infrastructure tests currently default to `kAbsoluteOrRelative` to preserve scaffold tolerance behavior while making the policy auditable.

This enables explicit reproducibility checks in environment-independent pseudo-multi-rank tests without claiming real MPI collective determinism for all hardware/network stacks.

## 6) Remaining scope limits (post-Phase 2 closeout)

- PM decomposition mode supports:
  - `slab`: baseline x-slab distributed ownership,
  - `pencil`: transposed FFT mode with explicit real-space x-slab ownership and intermediate y-owned transposed spectral ownership.
- Restart continuation of PM long-range field values is policy-limited to `deterministic_rebuild`
  (metadata is serialized; cached field arrays are rebuilt after resume).
- Descriptor-only ghost-plan builder still does not infer owned export rows from ghost-only local
  metadata; explicit owned-boundary export planning remains future work.

## 5) Config-freeze consensus contract across ranks

`evaluateRankConfigConsensus()` compares per-rank digests for:

- normalized config hash identity
- `mpi_ranks_expected` agreement
- `deterministic_reduction` agreement

Mismatch reporting is explicit by rank ID to avoid silent config drift.
Consensus now also records machine-readable mismatch rows (`property`, `baseline_rank`, `rank`, `baseline_value`, `rank_value`) for CI/debug artifacts.

## Migration notes

- Preferred API for ghost planning is now the typed descriptor overload:
  - `buildGhostExchangePlan(int, std::span<const LocalGhostDescriptor>, std::size_t)`.
- The legacy owner-rank vector overload remains, but it is an adapter that infers residency from `owner_rank == world_rank`.
- Callers that already track owned/ghost state explicitly should migrate to `LocalGhostDescriptor` to avoid implicit residency assumptions.
- Transfer-payload role auditing should prefer `GhostExchangePlan::outbound_transfers` / `inbound_transfers` over ad-hoc interpretation of raw send/recv index vectors.

## Phase 2 distributed gravity vocabulary alignment

For upcoming distributed TreePM work:

- `particle owner`: rank that owns and updates a particle's authoritative state.
- `slab owner`: rank that owns a PM x-slab when `treepm_pm_decomposition_mode=slab`.
- `distributed execution topology`: the explicit runtime tuple `(world_size, world_rank, pm_slab, device_assignment)` derived from MPI world state plus validated GPU request state.
- `tree export/import`: bounded payload exchange for short-range tree source support, capped by `treepm_tree_exchange_batch_bytes`.

These names are contractual. They prevent pseudo-distributed ambiguity where all ranks hold replicated state but are described as distributed.

Tree pseudo-hierarchy exchange is an all-rank `MPI_COMM_WORLD` protocol. The
caller-supplied `MpiContext` must match the actual communicator rank and size.
Before ranks advance to the packet-count gather, hierarchy-payload gather, or
return to their caller, they reduce a failure vote for every local phase that
can throw: buffer allocation, count/displacement and overflow planning, wire
encoding, receive allocation, and received-wire decoding/validation. A local
failure therefore makes every participating rank leave the same protocol phase
with an exception instead of allowing peers to block in the next collective.
This changes failure behavior only; hierarchy bytes, ownership, force values,
restart state, and deterministic ordering are unchanged. The two-rank
`integration_tree_pseudo_hierarchy_exchange_mpi_two_rank` test covers a valid
round trip, one-rank communicator metadata rejection, and post-gather mixed
epoch rejection.

MPI communicator lifetime follows the same explicit-ownership rule. Cached sparse graph
communicators and cached FFTW-MPI PM plans are released through
`TreePmCoordinator::shutdownMpiResources()` while the MPI session is active; the reference production
workflow calls this on the normal-success path before returning control to its MPI-session owner.
Exception unwinding destroys the runtime while that session is still active. Destructors keep noexcept
emergency containment for process teardown, but an MPI-owned communicator or FFT plan reaching that
path outside an active MPI session emits a lifetime error and is not treated as normal cleanup.

The owning `TreePmCoordinator` applies the same rule before entering that
protocol: periodic coordinate unwrapping and local tree construction are
caught locally, failure-voted on the actual MPI world, and only then may ranks
enter residual exchange. PM halo-cache commit, compact active/PM/zoom target
preparation, and worst-case residual traversal-stack reservation are also
failure-voted before ranks advance. Constructor-local PM-layout/context mismatch is
deferred to the solve-entry consensus instead of throwing on one rank while
peers proceed. Its reusable exchange workspace owns count/displacement,
payload, remote-acceleration, and response-coverage lanes; any capacity growth
that can throw occurs inside a coordinated preflight/preparation phase and is
included in transient MPI-buffer memory accounting.

## PM slab layout ownership contract (new explicit type)

`parallel::PmSlabLayout` defines the auditable PM real-space ownership mapping used by gravity storage:

- decomposition axis: x only,
- slab range representation: half-open `[begin_x, end_x)`,
- per-rank slab rule for `global_nx` and `world_size`:
  - `block = ceil(global_nx / world_size)`,
  - `begin_x = min(r * block, global_nx)`,
  - `end_x = min(begin_x + block, global_nx)`,
  - trailing ranks may own empty slabs when `world_size > global_nx`.

  This fixed-block/truncated-tail rule is the FFTW-MPI input ownership rule.
  CHUI uses it as the single PM ownership authority so density assignment,
  spectral plans, force routing, halo exchange, and restart metadata agree for
  every supported rank count; no implicit balanced-to-backend redistribution
  is performed.

Contracted helpers:

- `pmOwnedXRangeForRank(...)`: deterministic per-rank slab bounds,
- `pmOwnerRankForGlobalX(...)` / `pmOwnerRankForGlobalCell(...)`: ownership lookup,
- `PmSlabLayout::{localXFromGlobal, globalXFromLocal, localLinearIndex}`:
  centralized global/local conversions with range validation.

Single-rank mapping is the same abstraction, not a special case:

- `world_size = 1`, `world_rank = 0`, owned slab `[0, global_nx)`, and local storage equals full mesh.

The blocking PM halo helper validates the actual active communicator before
using distributed metadata, but remains a legal serial call in an MPI-enabled
library before `MPI_Init`. For a multi-rank call, local layout/field/allocation
failure is voted before point-to-point traffic and a collective identity check
binds global shape, requested depth, periodic mode, sequence, and communicator
size. Logical peers are global-plane owners, so zero-width tail ranks do not
break adjacency; receive-first nonblocking traffic handles the two-rank
same-peer case.

This contract is intentionally storage/ownership-centric. Distributed PM communication covers both
owner-routed deposition and reverse interpolation delivery:

- particle owners compute global stencil contributions,
- destination slab owner is resolved by `pmOwnerRankForGlobalX(...)`,
- contributions are batched per destination and exchanged with collective messaging,
- only slab owners accumulate into local PM density arrays after ownership/range validation,
- slab owners compute interpolation contributions for owned stencil cells and return force/potential
  contributions back to particle owners via reverse communication.

### PM reverse-interpolation message integrity

Reverse interpolation has a strict owner-local message contract. Every request
and force/potential response contains `origin_rank`, `origin_particle_index`,
`request_sequence`, and a solver-generated 64-bit `exchange_epoch`.
`origin_particle_index` is an opaque origin-local token: it is never valid for
receiver-local particle-array access on a slab owner. Slab evaluation validates
the MPI sender segment, current exchange epoch, finite weight, grid bounds,
slab ownership, and local mesh values; it echoes routing identity unchanged.

At the particle-owner origin, `request_sequence` indexes an exchange-local
registry containing the expected origin slot, expected slab sender, and epoch.
A response must match all of those fields, be finite, and remain within the
origin rank's local particle span before it can mutate a particle result. The
origin records explicit response state for every emitted request, rejects
duplicates before accumulation, and rejects a missing response after the
exchange. Ordered `MPI_Alltoallv` collectives provide normal transport ordering,
but epoch plus sequence detect stale, malformed, and cross-batch records at the
protocol boundary.

All PM `MPI_Alltoallv(..., MPI_BYTE, ...)` exchanges for density contributions,
interpolation requests, force responses, and potential responses convert record
counts/displacements through one checked internal routine. It validates matching
array sizes, non-negative inputs, representable record size, per-rank byte
counts/displacements, and cumulative byte span before calling MPI. This is a
transport safety contract, not a change to PM numerics or ownership layout.

## Distributed TreePM restart/debug continuation contract

`parallel::DistributedRestartState` (schema_version `2`) now defines the serialized distributed
continuation contract used by restart checkpoints:

- decomposition ownership: `decomposition_epoch`, `world_size`, `owning_rank_by_item`
- PM layout contract: `pm_grid_nx/ny/nz`, `pm_decomposition_mode`, slab ownership vectors
  `pm_slab_begin_x_by_rank` / `pm_slab_end_x_by_rank`
- cadence/field metadata: `gravity_kick_opportunity`, `pm_update_cadence_steps`,
  `long_range_field_version`, `last_long_range_refresh_opportunity`,
  `long_range_field_built_step_index`, `long_range_field_built_scale_factor`
- long-range continuation policy: `long_range_restart_policy`

Current policy is explicitly fixed to `deterministic_rebuild`:

- cached PM long-range arrays are not serialized;
- restart resumes with deterministic rebuild at the first authorized
  production force-refresh;
- this policy is versioned and validated during deserialize + restart hashing.

`evaluateDistributedRestartCompatibility(...)` compares restart metadata against current
`DistributedExecutionTopology` and returns typed booleans + mismatch messages for:

- world size mismatch,
- PM grid-shape mismatch,
- PM decomposition-mode mismatch,
- per-rank local slab ownership mismatch,
- invalid PM cadence metadata (the low-level payload requires
  `pm_update_cadence_steps >= 1`; production config/restart compatibility
  additionally requires the value to equal `1`).

This reporting is used for continuation debugging and avoids opaque restart failures when
rank layout/config drifts between write and resume.

## Distributed ownership identity reductions (P1 correctness floor)

Distributed workflow tests must prove partitioned ownership rather than accepting replicated state.
Each rank now emits a local ownership identity summary over the rank-local authoritative particle-ID
lane:

- `local_owned_count`: number of locally owned particle rows after compaction/restart.
- `local_particle_id_sum`: unsigned sum of local authoritative particle IDs.
- `local_particle_id_xor`: bitwise XOR of local authoritative particle IDs.
- `local_particle_ids_unique`: local duplicate-ID rejection signal.

MPI tests reduce these summaries with `SUM` for counts and ID sums and `BXOR` for ID XORs, then
compare the reduced tuple with the generated initial-condition identity tuple. A two-rank test is
not considered distributed-correct if all ranks hold the full generated data set: replicated ranks
would over-count `local_owned_count` and `local_particle_id_sum`, and even-count replication would
zero or otherwise alter the XOR. The local duplicate flag is reduced across ranks before report-level
identity status is marked green.

These reductions are correctness checks only. They do not introduce mature load balancing, pencil FFT,
or performance-tuned migration scheduling. They harden identity and ownership determinism for the
current slab/TreePM path while preserving the long-range restart policy of deterministic rebuild.

## Reproducibility impact of this repair

The repair does not alter solver numerics, force kernels, PM decomposition policy, or restart payload
schema version. It adds auditable report fields and reduced identity checks around the existing
rank-local compacted state:

- restart long-range PM continuation remains `deterministic_rebuild`;
- restart metadata still carries `owning_rank_by_item` and PM slab ownership tables;
- rank-local particle IDs are summarized deterministically using integer count/sum/xor reductions;
- partition-vs-replication detection is a test/report invariant, not a scheduling or load-balancing
  behavior change.

## Ghost refresh payloads are not ownership migration records

`GhostExchangeBuffer` carries the narrow ghost-refresh payload shape only: entity ID plus the small hydro-style ghost fields used by the current exchange path. It is not an ownership-transfer schema. Descriptor-aware `packFrom()` and `unpackAppendTo()` calls therefore reject `kOwnershipMigrationSend` and `kOwnershipMigrationReceiveStaging` intents.

Persistent ownership migration must continue to use `core::ParticleMigrationRecord`, because that record carries authoritative runtime-truth lanes: particle hot state, particle identity metadata, softening value/mask, species tag, owning rank, and species-specific sidecar payloads. Any future distributed ownership packet must either be exactly this schema or a versioned superset with tests proving sidecar, softening, restart, and gas-cell identity preservation.

Partition correctness checks now use count, particle-ID sum, particle-ID square sum, particle-ID XOR, and local uniqueness. The reference workflow compares reduced rank-local identity against the generated pre-partition IC identity. Passing by comparing a rank-reduced partition summary to itself is forbidden because it cannot detect replicated-state success.

---

## H2 gas-cell scheduler migration boundary

Gas-cell scheduling is independent of particle scheduling. Any future rank-to-rank gas-cell
migration must transfer or reconstruct scheduler records by stable `gas_cell_id`, including
`bin_index`, `next_activation_tick`, active state, and pending-bin state. Copying a parent
particle time bin is not an acceptable continuation mechanism because a cell may be parentless
or several cells may share one parent.

The repository has single-process `GasCellMigrationRecord` and stable-ID remap coverage. It does
not yet have executed multi-rank evidence for this contract in the current repair environment.
A distributed acceptance test must move a parentless cell and two shared-parent cells between
ranks, compact/reorder dense rows, rebuild the local gas-cell scheduler by `gas_cell_id`, write
and reload a restart, and compare the continuation by stable identity.

---

## MPI P1 bounded-count and participant-readiness contract (2026-08-30)

Classic MPI `int` count/displacement ranges are transport limits, not logical-work
limits. Distributed byte/record exchanges repaired by the MPI P1 campaign now
plan logical counts and prefixes in checked `std::size_t` arithmetic and split
payloads into bounded classic-MPI rounds. Every round has independently
representable peer counts and displacements; the default internal transport
round budget is 16 MiB and is not a user-facing scientific configuration
surface.

`parallel::planBoundedMpiTransferRounds(...)` is the shared planning seam.
`MpiContext::allgatherBytesBounded(...)` and the bounded all-to-all byte helper
use the plan to preserve source-rank and in-rank ordering while allowing the
logical result to exceed one classic `MPI_*v` displacement domain. Migration,
decomposition/debug ownership exchange, hydro advertisements/auxiliary record
gathers, TreePM zoom field gathering, and sharded source-runtime exchange reuse
this checked/bounded contract where applicable.

Control metadata never authorizes a payload phase by itself. Any rank-local
allocation, framing check, checked-size conversion, packing preparation, or
other potentially throwing preparation that occurs after a control exchange is
captured and followed by participant readiness agreement before payload
communication. `MpiContext::rethrowCollectivePreparationFailure(...)` provides
the lower-layer collective agreement without introducing a dependency on
`workflows::FailureCoordinator`.

Pairwise ghost refresh follows the corresponding peer contract:

```text
metadata Sendrecv
  -> local preparation
  -> readiness Sendrecv
  -> payload Sendrecv only when both peers are ready
  -> post-payload validation readiness
```

A failed peer interaction is remembered while the rank continues the
deterministic metadata/readiness schedule for later peers, so a later peer is
not stranded waiting for a rank that already abandoned the protocol.

Sparse ownership does not remove a rank from MPI-world protocol completion.
After the descriptor/request phase has established the payload plan, an
MPI-enabled rank with zero local payload neighbors skips the peer payload loop
but still enters the final world-wide failure agreement. A local empty plan is
therefore not a legal reason to return between world-level preparation and
completion collectives. The non-MPI empty-plan fast path remains local because
no distributed protocol exists in that case.

Test-only environment seams compiled under `COSMOSIM_ENABLE_TESTS` can force a
small transport ceiling and deterministic preparation rejection. They do not
change production configuration, restart state, scientific fields, ownership
semantics, or numerical methods.

## P6 bounded spatial work feedback

SOURCE-IMPLEMENTED / VALIDATION PENDING. `decomposition_spatial_work_enabled`
is false by default and currently limited to fixed periodic `cosmo_cube`.
The six high bits of the existing 30-bit decomposition Morton key identify
64 deterministic 4x4x4 SFC regions. This key is distinct from tree Morton order.
Each owned-target solve contributes integer `node visits + actual direct pairs`
to its region, plus activation count. Joined worker counts are MPI-SUM reduced;
two fixed arrays decay as `H_new=0.5*H_old+0.5*current`. Regional rate is decayed
work / decayed activation count (zero without history).

Compact records consume this rate through the existing measured-tree-pair
coefficient. Local pair feedback is replaced by the regional rate; incoming
source-service pairs, communication and rank timing remain rank-total terms,
preventing pair double counting. This is a documented policy unit, not seconds
or a calibrated operation-cost model. Existing weights remain reference when
the switch is false. Key and components are streamed/recomputed with unchanged
compact records and dense-local-index contract; no per-particle history/map or
N-by-rank array is created.

Hierarchy aggregates rank work over the completed coarse block before legal
rebalance, using bounded counters; spatial history reflects fine target solves.
Spatial feedback is derived and cold after restart. It may alter subsequent
cuts and floating accumulation order; exact work-aware decomposition restart
replay is not promised without a future versioned history contract. Migration
remains forbidden inside open hierarchical intervals.

TreePM owner discovery still queries each target twice: graph adjacency requires
whole-active-set discovery before bounded request batches are encoded. Retaining
all query results would require population-scale variable peer lists; changing
the graph per batch needs a protocol/scheduling qualification. P6 preserves
reusable QueryScratch, sparse routing and the bounded arena and leaves this
control-path cost as explicit debt.

## Timing and ownership (order A34)

With `parallel.deterministic_reduction = true` (the default), runtime rebalance ignores every wall-clock and
device-time measurement (tree, PM, AMR and hydro wall milliseconds, GPU kernel milliseconds), whatever
`parallel.decomposition_measured_wall_ms_weight` says. Domain cuts then follow work counters, memory and positions
only. Timing moved the cuts, so particles changed rank differently in each run, sums were taken in a different order
and a resumed run differed from a direct run by round-off. With `deterministic_reduction = false` timing counts as
before, and two runs of one deck need not agree bit for bit. Covered by `integration_rebalance_timing_mpi_np{2,4}`.
