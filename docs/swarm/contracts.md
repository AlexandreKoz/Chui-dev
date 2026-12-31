# Shared contracts

What the code does at `906f810` (plus the phase 0 guards), and what each order may change. Read from the source; a
line marked **(audit)** comes from the 23 December audits and was not re-checked. An order that needs to change a
contract it is not listed against asks the lead first.

## 1. Cell identity after regridding

**Now**

- The stable key of a gas cell is `gas_cell_id`. A local row index is valid only for one
  `SimulationState::cellIndexGeneration()`.
- A production regrid (`applyProductionAmrRegridPlan`, or `MhdRuntimeBridge::applyMagnetizedRegridPlan`) runs inside a
  stage. Both refinement and derefinement give the resulting cells **new** IDs; no surviving-parent ID is restored.
- Each rank takes new IDs from its own stripe of a window that starts above the largest ID still live on any rank
  (`rankStripedAmrRegridIdWindow`). IDs are therefore unique among live cells. An ID retired at the top of the range
  can be issued again. No test covers that reuse.
- When a stage changes the generation, `TimeCoordinator::refreshGasCellActiveSet` rebuilds the gas scheduler
  (`replaceRungZeroElements`) and the step's active set. All gas cells are on rung zero and all are active.
- Black-hole and tracer host links are stored by `gas_cell_id` and remapped by the regrid transaction
  (ADR-SIDECAR-HOST-001). Tracer mass on a split or merged host is an open owner decision.

**Rules for every order**

- Keep identity across a regrid, restart or migration by ID, never by row. Do not treat an unchanged cell count as an
  unchanged layout.
- Never remove or bypass the range check `gas KDK fresh-force cell index is outside the active slot map`.

**May change:** A1 (active set, force slots, scheduler refresh). C4 and B4 use regridding but do not change identity.

## 2. Step acceptance and retry

**Now**

- With `numerics.global_step_max_retries = 0` (default) a rejected step ends the run.
- Above zero, `TimeCoordinator` captures before each step: the whole `SimulationState`, integrator state, both
  schedulers, the pending-output latch, the source controller's checkpoint and, when reusable, the gravity force
  endpoint. The state and scheduler copies are reserved with the memory governor first.
- A rejection of kind `kNumericalRetry` or `kPeerRejected` on any rank restores all of it on every rank and retries
  with half the interval. Any other kind is fatal.
- Only the gas-free hierarchical driver has a force endpoint. **A run with gas cannot retry**, including MHD runs,
  which are required to set retries to at least 1.
- Output is written only after an accepted step.

**Rules:** no event, birth, feedback or output happens twice; every rank takes the same accept or reject branch; a
stage-local rollback (MHD SSPRK2) is not a whole-step rollback.

**May change:** A2 (gas rollback). B8 and C10 build on A2's result.

## 3. Source transactions

**Now**

- BH accretion, seeding and mergers, AGN injection and RT matter exchange use `physics::SourceTransaction`:
  plan, prepare (scratch image, no state change), validate (ledger closure), authorize (unanimous vote), commit in
  ascending `gas_cell_id` order without allocation.
- A plan is checked against the cell index generation; a stale one is rejected.
- Since A4, `validate()` refuses a plan that neither declares a `DonorImage` nor sets `owner_gated`. An
  `owner_gated` producer checks the source owner's staged postimage itself before the vote
  (`bhAccretionOwnerCloses`, the AGN owner gate). Seeding declares an image. A new producer must do one of the two.
- Module sidecar blocks that must appear together go through `ModuleSidecarRegistry::prepareGroup`. A caller reserves
  its own result lists with `preparedRowCount()` before the vote; BH withdrawal and the RT commit allocate nothing
  after it. Since C6, black hole mergers and halo seeding also stage everything before the vote: particle tables
  through `SimulationState::prepareParticleMigration` / `publishParticleMigration`, the scheduler through
  `HierarchicalTimeBinScheduler::publishStaged` (keeps the open step's active-set storage).
- A `RadiationIntervalCandidate` is sealed against the geometry, moments and gas it was solved from. Callers agree on
  `RadiationRuntime::candidateIsCurrent` before their vote; `publishInterval` terminates on a stale candidate.
- Star formation, stellar feedback and thermochemistry have their own commit paths in `SourceRuntime`.
  Source-controller counters and ledgers outside `SimulationState` are covered by `captureRollbackCheckpoint`.
- Replay protection is by persisted per-source, per-channel cursors.

**Rules:** validate everything before the first canonical write; after authorization nothing may fail for a state
reason; magnetic face flux is never changed by a gas transaction.

**May change:** A4 (one shared transaction and group publication). C2, C3, C5 and C6 use it and send A4's owner a hook
request for changes.

## 4. Memory leases

**Now**

- `MemoryGovernor::reserve(class, bytes, owner)` admits before allocation and throws if refused. A reservation is
  pending, then `commit()`, then released, shrunk, or moved into the retained baseline.
- Collective transactions publish in two steps: `prepareBaselineCommit` or `prepareBaselineTransfer` (may fail), then
  a publication that cannot throw.
- `reserveBestEffort` is for optional work and must stay below the amber threshold. A node pool, when attached, also
  holds every governed byte. The eligibility check and the node acquisition are not one atomic step **(audit,
  `BAR-B05`)**.
- First creation and restart restore of gas composition are not admitted before allocation **(audit, `BAR-B04`)**.
- MHD is limited to 512 B per active real cell; composition with MHD exceeds it on most shapes.

**Rules:** reserve before allocating; a lease outlives the storage it covers; a refusal on one rank is agreed by all
before anything is published; never raise a limit to pass a test.

**May change:** A3 (admission and node memory), B1 (MHD tile and phase leases), B2 (donor caps).

## 5. Restart and schema numbers

**Now**

| Format | Number | Used when |
| --- | --- | --- |
| Restart `cosmosim_restart_v25` | 25 | no magnetic field, no radiation |
| Restart `cosmosim_restart_v26` | 26 | magnetic faces |
| Restart `cosmosim_restart_v27` | 27 | radiation |
| Restart `cosmosim_restart_v28` | 28 | magnetic faces and radiation |
| `/state/mhd` group, `/state/radiation` group | 1, 2 | inside the above; radiation v1 loads with a zero remainder |
| Science snapshot | 6, or 7 with MHD | |
| IC audit manifest | 4 | |
| Migration wire: particle, DMO particle, AMR patch, fragment | 4, 1, 9, 2 | in flight only |
| Composition exchange wire | 2 | in flight only |

Restart sets add a completion marker written by rank zero after every member is published; the marker is written
before the final collective acceptance **(audit, `MHD-C20-01`)**.

**Reserved:** restart 29 (`cosmosim_restart_v29`) for D3, cosmic-ray state (30 December 2026).

**Rules:** only the lead assigns a new number (the next free restart number is 30); an existing layout and its digest do not
change; every new number comes with read compatibility, a test and an update to `docs/restart_checkpointing.md` or
`docs/output_schema.md`.

**May change:** C1 (commit order and recovery, no new schema), C2 (BH state, new number from the lead), A10 (shared
schemas and collective radiation output), D3 (cosmic-ray state).

## 6. Time stepping

The rules shared by every solver that advances state are in [clock_contract.md](clock_contract.md).
