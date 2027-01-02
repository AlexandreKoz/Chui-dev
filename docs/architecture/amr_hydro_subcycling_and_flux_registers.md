# AMR Hydro Subcycling and Pending Flux Registers

Date: 2026-06-17

## Scope

This document describes the post-H3 local AMR hydro subcycling and persistent pending flux-register implementation. The implementation is a credibility step for local AMR hydro. It is not a full distributed Berger-Colella AMR scheduler.

## Sweep modes

The production AMR hydro orchestrator supports two modes:

1. **Synchronized sweep**: preserves the H3 behavior. All active local AMR patches are advanced with the same hydro timestep and complete reflux records are applied immediately.
2. **Local subcycled sweep**: advances explicit AMR levels recursively. For a refinement ratio `r`, a finer level advances with `dt_fine = dt_coarse / r` and is stepped `r` times before the parent level synchronization point applies completed reflux.

The current subcycling path is local and orchestrator-scoped. The global scheduler does not yet persist AMR level timelines, and MPI-distributed subcycling remains out of scope.

## Scale factor in recorded fluxes

The cell update applies `dt/(a V) sum A F` (`docs/hydro_numerics.md`). The solver therefore records each register
flux as `F/a`, with the `a` of the (sub)step that produced it, and `dt_code` stays a time. Accumulators, rank
payloads, pending registers and reflux use the recorded value unchanged, so synchronized and subcycled reflux
conserve mass, momentum, total energy and metals for `a != 1`. The restart layout does not change. A checkpoint
written by an older build with an incomplete pending register at `a != 1` holds fluxes without the `1/a`.

## Persistent pending-register owner

Pending flux-register state lives in `core::SimulationState::pending_flux_registers`. This keeps deferred reflux state in restart-authoritative state rather than transient solver scratch.

A pending record includes stable metadata for validation:

- register key;
- coarse patch id;
- coarse gas-cell id;
- coarse patch-local cell index;
- AMR level pair metadata;
- face axis and side;
- expected/coarse/fine area coverage;
- timestep interval and coarse timestep;
- expected/completed fine substeps and coverage mask;
- coarse/fine face counts;
- gas-cell identity generation;
- patch geometry generation;
- flux-integrated mass, momentum, and total-energy contributions.

## Merge and apply policy

Hydro remains geometry-agnostic. Solver-emitted face fluxes are accumulated into AMR flux-register entries. In synchronized mode, complete entries may be applied immediately. In persistent mode, entries are merged into the pending store.

A pending register can mutate state only after it is complete and validated. Apply-time validation resolves the coarse target by stable `coarse_gas_cell_id`, checks patch ownership and patch-local mapping, verifies area and substep coverage, and rejects stale or missing targets.

Incomplete or invalid records are not silently applied.

## Restart path

HDF5 restart schema v17 introduced pending-register serialization; current schema v19 retains and serializes pending registers under `/state/amr_pending_flux_registers`. Legacy restart files without the group load with an empty pending store. Current v19 restart validation requires the group so pending deferred reflux state cannot be omitted from new checkpoints.

The restart-equivalence test `integration_restart_equivalence_amr_flux_registers` writes an incomplete pending record before restart, reloads it, completes the missing fine contribution, applies reflux, and compares final direct-vs-restart state.

## Remaining limitations

- The global production scheduler does not own subcycled AMR timelines.
- Coarse/fine ghost timing is still local and simplified.
- MPI-distributed synchronized AMR patch execution now has a bounded production path: owner ranks exchange
  explicit patch geometry plus gas-cell conserved state, build transient read-only remote patch ghosts only
  for actual adjacency, and route coarse-fine flux-register entries back to the authoritative coarse owner
  before reflux. The old all-gathered patch/cell payload summaries remain validation/debug metadata.
- MPI-distributed AMR subcycling and remote temporal ghost interpolation are not implemented. Distributed
  callers that request local subcycling or temporal coarse-to-fine interpolation fail rather than reusing
  the local temporal-history model across ranks.
- Restart after true MPI AMR migration is limited to the existing migrated patch/gas/scheduler payload and
  owner-local pending flux-register state. Rank-count-changing restart remains out of scope.
- Validation remains CI/regression scale, not cross-code science validation.

## Temporal coarse-to-fine ghost histories (v18)

The local two-level subcycling path now records a restart-authoritative temporal boundary interval in
`core::SimulationState::amr_temporal_boundary_history`. Before the coarse level advances, the
orchestrator captures coarse conserved state at `t_start_code`. After the coarse level advances through
its complete coarse step, it captures the corresponding `t_end_code` state. Fine ghost fills request the
physical start time of the particular fine update. This matches the current hydro staging: ghost values are
consumed before MUSCL-Hancock reconstruction; the predictor itself constructs face-stage states.

For `t_fill` inside `[t_start, t_end]`, the AMR layer linearly interpolates **conserved** density,
momentum, and total energy, then validates and recovers primitives through the hydro EOS conversion.
Endpoint requests use the stored endpoint exactly. Requests outside the interval, non-positive/infinite
intervals, identity generation changes, and geometry fingerprint changes are rejected rather than
silently clamped or copied from the coarse end state.

The history records stable gas-cell IDs and patch-local cell indices, plus a patch geometry fingerprint and
identity generation. Dense-row order is never a temporal-history key. Refinement and derefinement are
prohibited while an active history exists. M2B-1 additionally requires all pending flux registers to be
drained before production regrid, because the current pending record does not encode every fine-contributor
topology identity needed to prove an intersection-local regrid safe. This is a safe local lifecycle policy, not a migration/remap
implementation.

HDF5 restart schema v19 retains these records under:

```text
/state/amr_temporal_boundary_history
```

`integration_restart_equivalence_amr_temporal_ghosts` checkpoints with both an active temporal history
and an incomplete pending flux register, reloads, consumes the midpoint temporal ghost, completes the
remaining fine contribution, refluxes, and compares direct and restarted continuation.

## Current boundary

This is a **local, two-level** temporal boundary model. It does not implement remote MPI history exchange,
three-or-more nested active temporal intervals, arbitrary scheduler-owned AMR time bins, AMR patch
migration while a history is live, or temporal fine-to-coarse restriction. Fine-to-coarse use at a
non-synchronization time is rejected.


## MPI AMR directed exchange and reflux ownership update

Live distributed AMR hydro must treat patch/cell payloads as read-only remote
ghosts. The production path now uses a bounded fixed-size rank-envelope control
plane to discover candidate peers, then exchanges patch descriptors and cell
payloads only with those peers. Full per-patch, per-cell, or per-flux global
inventory gathers are not a production AMR transport mechanism.

Remote flux-register entries carry source rank, owner rank, register key, coarse
patch and gas-cell identity, gas-cell identity generation, patch-geometry
generation, face orientation, area, timestep, and all five conserved flux
components. They are routed to the authoritative owner rank and applied at most
once per stable register key/epoch contract. Consumer-side remote patches remain
read-only; distributed AMR subcycling and remote temporal interpolation remain
unsupported until implemented with a separate validation contract.

## M2B-1 production regrid authority boundary (2026-09-05)

The production `core::SimulationState` regrid path no longer creates a full
`SimulationState` snapshot. It prepares an AMR-only candidate containing cell
state, gas sidecars, patch state, and stable gas-cell identity, under one
process-governor reservation computed before candidate allocation. Successful
validation commits those AMR authorities together; failed admission or
preparation leaves the live state unchanged. The scientific prolongation,
restriction, EOS, and reflux formulae are unchanged.

Restart-authoritative AMR synchronization containers and gas identity are now
part of the canonical memory report by allocated capacity. Production regrid
requires pending reflux and temporal history to be quiescent before topology
identity retirement.

The prior CTest label `integration_star_formation_amr_migration_mpi_two_rank`
was removed because its executable did not perform AMR migration. The genuine
directed two-rank AMR boundary/reflux test remains the current distributed AMR
runtime test. A true two-rank patch-migration test carrying pending reflux and
temporal history through destination commit and restart remains an explicit
MPI-capable follow-up validation item; no test name claims that coverage until
it exists.

## Black-hole and tracer host rows across a regrid (2026-12-24)

`black_holes.host_cell_index` and `tracers.host_cell_index` are gas-cell rows, which every refine or derefine
renumbers. They are replanned while the old and new cells both exist and published with the new topology
(`cosmosim/amr/amr_sidecar_host_remap.hpp`, ADR-SIDECAR-HOST-001): a surviving host cell is followed by
`gas_cell_id`; a split or merged host becomes the new cell containing the particle position limited to the old host
cell. The copy-and-publish regrid transaction plans this against its candidate, which holds no particles; direct
refine/derefine plans it in the same commit; the pre-image transaction restores the rows on rejection. A hosted
particle with no replacement cell rejects the regrid before anything changes.

## Active gas cells after a regrid (2026-12-24)

A regrid runs inside the hydro stage, so the gas-cell scheduler and the step's active set still describe the old
rows. When a stage changes `cellIndexGeneration`, `TimeCoordinator` replaces the scheduler's elements with the new
rows (`HierarchicalTimeBinScheduler::replaceRungZeroElements`) and points the active set at them, before the next
stage. The closing gravity kick then reaches every new cell, and the time-bin update and checkpoint see one element
per cell. This relies on gas runs being global-step only (`hierarchical_max_rung=0`), where no element has per-rung
history to carry over; gas with hierarchical rungs needs an identity-keyed remap first.

## M2D fixed-key reflux workspace

`FluxRegisterAccumulator` retains its default dynamically keyed compatibility constructor and `entries()` interface. Production synchronized hydro may instead construct it with a PMR resource and call `prepareFixedKeys(sorted_unique_keys)` before advancing a patch. Valid records use a fixed sorted lookup and preallocated accumulator slots, preserving each key’s contribution order; an unknown key is rejected. `fixedWorkspaceBytes(key_count)` provides a checked retained-capacity bound including alignment slack. The caller must keep the resource alive until the accumulator is destroyed and separately admit key-collection scratch and materialized result vectors. No restart format or scientific solver contract changes. This additive interface does not certify all AMR phase allocations.

### Step-start ghost snapshot ownership

The synchronized production path admits one contiguous PhaseResident ghost snapshot arena before preparing patches. It stores `G` conserved shell states and `P+1` immutable offsets, with checked bound `G*sizeof(HydroConservedState)+(P+1)*sizeof(size_t)+256`. Only patches requiring ghost fill contribute to G. No full-patch snapshot is added. The arena remains live through the numerical sweep and is released after its final use. The public `amrPreparedGhostWorkspaceBytes` helper exposes this exact implementation bound for testing/admission; it does not include local source SoAs, ghost-fill temporary searches, or solver scratch. Fixed-key flux preparation is transactional and reuses existing vector capacity after clear; a failed fresh allocation is retried with a fresh admitted arena.

## Periodic tiling check in distributed level sweeps

A patch face on a periodic axis must touch a neighbour patch, or the step is refused. A distributed level sweep
exchanges only the neighbours of the levels it advances, so the recursive driver checks every local patch once, against
the all-level neighbours, before any level advances. Its level sweeps set
`DistributedAmrHydroExchange::remote_patches_cover_swept_levels_only` and check only patches with active cells. Every
other sweep checks every local patch. A caller that sets the flag must do the full check itself.

## Sweep geometry memory

`AmrHydroPatchGeometry::faces` (one `AmrHydroFaceDescriptor` per face of `geometry.faces`) is a descriptive record that
no sweep reads. The synchronized sweep builds its patch geometries with `AmrHydroGeometryOptions::face_descriptors =
false`, and admits them with the matching `amrHydroGeometryCapacity(..., false)` bound. All other geometry arrays, and
the numerics, are unchanged. Migration note: both the option and the capacity argument default to `true`, so other
callers keep the previous behaviour; a new caller that turns the option off must not read `faces` or call
`internalFaceIndices()`, which would then be empty.

## Magnetized derefinement without positive thermal energy

Restricting face fluxes can leave a parent with more magnetic energy than its eight children held. Total energy is
conserved, so the difference comes out of the parent's thermal energy. `MhdRuntimeBridge::applyMagnetizedRegridPlan`
checks this before changing anything. If any parent cell would end with internal energy at or below zero, that one
derefinement is not applied: the eight children stay, the rest of the plan runs, and no energy is added. The decision
uses only the owning rank's data. A later derefinement pass may plan the same group again.

`ProductionAmrRegridSummary::skipped_nonpositive_derefinements` counts the skips (rank-local), and the
`hydro.amr_automatic_regrid` event reports it under the same name. Migration note: the new field defaults to zero;
gas-only regrids never set it.
