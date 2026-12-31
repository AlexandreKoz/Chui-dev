# A12 design: finer time steps for gas runs

Owner decisions of 31 December 2026 are folded in. No solver code is written yet. The code was read at `3b83b35e`;
nothing was built or run for this document. The clock rules that B8, C7 and C10 share are in
[clock_contract.md](clock_contract.md).

## What the code does today

- With `numerics.amr_time_stepping = recursive_subcycling`, level L takes 2^(L-Lmin) hydro steps per coarse step,
  with time-interpolated ghosts, reflux and smooth sources per level (`src/amr/amr_hydro_orchestrator.cpp`).
- Gravity and expansion kicks happen only at the two ends of the coarse step, on fine levels too.
- Only the hydro CFL limit is relaxed by level. The most demanding gravity, expansion, star formation or diffusion
  limit of any element sets the coarse step for everyone.
- `hierarchical_max_rung` is a separate dark-matter-only driver. Gas, stars, black holes and tracers are refused.
- Retry with gas works for the global step (A2). It copies the whole state once per coarse step.

## Scheme

1. **Levels set gas steps.** At the start of a coarse step each level gets a substep count: a power of two, at least
   twice its parent's, larger when its most demanding cell needs it. The count is fixed for that coarse step. One
   parent step may hold at most 64 child steps, the width of the flux register coverage mask.
2. **Particles keep their own steps.** Dark matter, stars and black holes take power-of-two rungs from their gravity
   criteria on the same clock, including rungs finer than the deepest gas level. Black hole seeding, accretion,
   mergers and feedback happen at coarse ends, and the accretion limit bounds the coarse step. Tracers are attached to
   a host cell and take that cell's step; no workflow moves them on their own today.
3. **Kicks.** Each active cell or particle gets half a tree kick at the start and end of its own interval. The mesh
   (PM) force is kicked at the coarse ends only. A level's closing kick runs after its children finish and reflux is
   applied, at the existing post-children synchronization point. Momentum uses the velocity kick and is only
   approximately conserved across unequal steps.
4. **Gravity work uses the gas update's mass flux.** For a cell on a fixed mesh the energy added over an interval is
   sum over faces of (mass through the face) x g . (x_face - x_cell), with g the mean of the interval's start and end
   values (AREPO, [Springel 2010](https://arxiv.org/abs/0901.4107), eq. 94). The velocity kick changes kinetic
   energy; the internal energy takes the difference between this work and that change. Cooling, heating and expansion
   keep their present owners. Coarse-fine faces use the time-integrated register fluxes, so both sides see the same
   mass.
5. **Exchanges.** Mass, metals, species and every gas flux cross levels through time-integrated registers and stay at
   round-off.
6. **Force sources.** Particles are drifted to the current tick. Cells do not move; their mass is interpolated from
   the start and end states already kept for temporal ghosts. The stored coarse end state also needs the parent's
   closing half-kick for the fine ghosts.
7. **Neighbours.** Cells on one level share a step. Because a level may now take more than two child steps, cells
   across a coarse-fine face can differ by more than a factor of 2. If any cell breaks its limit mid-step, the whole
   coarse step is rejected and retried at half length, so rung runs require `global_step_max_retries >= 1`. This
   does not yet meet work step 4 of the order; see the open questions.
8. **Synchronization.** Regrid, rebalance, restart, output and every event (stars, feedback, black hole seeds and
   mergers) happen at coarse step ends only. Interior restart stays refused.
9. **Coarse step cap.** While star-forming gas, young stars or active black holes exist on any rank, the coarse step
   is at most `dt_max` = 1 Myr, set in the deck. Cooling, chemistry and heating stay on each level's own step.
10. **Ranks.** Reuse the per-level ghost exchange. A rank with nothing active still joins every collective.

The work is built into the global-step loop, not the dark-matter block driver, so retry, output and regrid stay as
they are.

### Readings to correct if wrong

- Decision 4 applies to the global step as well as to rungs, so that a one-rung run still matches the global step
  bit for bit. This changes present global-step results with gravity. Reference values will be reported, not edited
  to pass.
- "Young stars" means stars whose core-collapse supernovae or pre-supernova winds are still to come, by the yield
  table and `ssp_cc_mass_min_msun`. "Active black hole" means a non-zero accretion rate or unreleased AGN energy.
- Work from mass flux changes internal energy by a truncation-level amount, which Springel notes can drift the gas
  temperature. The dual-energy switch stays as it is. If a test goes negative in internal energy, work stops and the
  owner is asked.

## Open questions for the owner

1. **Neighbour limit and wake-up rule.** Work step 4 of the order requires a limit on neighbouring rung differences with
   a wake-up rule. Proposed in its place: adjacent levels' steps differ by at most 4 times (the factor
   [SWIFT](https://swift.strw.leidenuniv.nl/docs/TimeStepping/timestep_limiter.html) uses between neighbouring
   particles), and a broken limit rejects the coarse step instead of waking cells. Particles get no neighbour limit.
   Until answered, the order's requirement stands.
2. **MHD ratio.** MHD specification section 7.4 requires ratio-two subcycling. The clock contract keeps MHD at 2, so
   extra substeps would not apply to MHD runs in B8 unless the specification is amended.

## Memory and rollback

A cell's rung is its level and both schedulers already exist. New arrays, to be admitted before allocation (planned
counts, not measured):

| Bytes | Kept for the run | Extra in the rollback copy |
| --- | --- | --- |
| Per gas cell: tree and PM force, stamp | 56 | 48 |
| Per gas cell: mass-flux moment for the work term, own interval and coarse interval | 48 | 0 (zero at coarse ends) |
| Per particle: tree and PM force, nearest pair, stamp | 64 | 56 |

For 10 million cells and 10 million particles: 1.68 GB kept and 1.04 GB more during a coarse step. A rejected step
repeats all its substeps. Gas rung runs need `hierarchical_max_rung > 0` for particle rungs together with retries,
which `config.cpp` refuses today; A12 has to lift that refusal (lead-owned).
Restart needs the cell force saved, so a new schema number (the next free one is 30, assigned by the lead).

## Tests and limits, set before any run

The main comparison runs with random star formation off.

- **Fine run:** a global step equal to the rung run's smallest step, same deck and ranks.
- **Momentum drift:** |P(t) - P(0)| / sum(m a |u|), with P = sum(m a u) over gas and particles and the denominator
  taken from the fine run at the same time.
- **Energy drift:** the residual of the expanding-universe (Layzer-Irvine) energy balance, with radiative and feedback
  terms from the source ledgers, divided by K + U + |W| of the fine run at the same time. No potential energy
  diagnostic was found in the code, so one has to be written for the test.
- **Limit:** |drift(rung)| <= 1.01 x |drift(fine)| for both; the energy residual can have either sign. This is the stricter reading of "at most 1% above". The looser
  one, one percentage point of the scale above, is used only if the owner chooses it.
- **Convergence:** drift(rung) must shrink when every step is halved.
- **One rung:** matches the global step bit for bit.
- **Cap:** runs with `dt_max` of 0.5, 1 and 2 Myr and several random seeds. If stellar mass changes by more than 5%
  beyond the seed-to-seed scatter, stop and show the owner.

## Gate before solver code

In RUN 0, measure: which limit sets the global step, the share of cells needing each step size, and the predicted
speed-up. If nearly every cell is refined, explain why first. If the predicted speed-up is below 2x, stop and show the
owner. Measuring uses a throwaway diagnostic that is not committed.

## Order of work after the gate

Each step starts from a failing test; refusals are removed last.

1. One-rung bit-for-bit test, the mass-flux work term, then cells in the force solve and level kicks on one rank.
2. Flexible substep counts and particle rungs.
3. Conservation across rung and coarse-fine boundaries; linear growth and blast wave against the fine run.
4. The coarse step cap, then sources and events one module at a time.
5. Regrid, retry, restart, 1, 2 and 4 ranks.
6. Remove refusals, then time a run at equal error.

B8 follows directly after A12. Shared files: `time_coordinator.cpp`, `gravity_runtime.cpp`, `hydro_amr_runtime.cpp`,
`source_runtime.cpp`, `amr_hydro_orchestrator.cpp`. The deck key and schema number are lead-owned.
