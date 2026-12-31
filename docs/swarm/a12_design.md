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

1. **Levels set gas steps.** At the start of a coarse step each level gets a substep count: a power of two, 2 to 4 times
   its parent's, larger when its most demanding cell needs it. The count is fixed for that coarse step and recomputed
   for the next one, after that step's events. The root level takes the coarse step itself. If a level needs more than 4 times its
   parent's count, the coarser levels or the coarse step shorten until it fits.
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
7. **Neighbours.** Cells on one level share a step, and adjacent levels differ by at most 4 times. There is no mid-step
   wake-up: if any cell breaks its limit, the whole coarse step is rejected and retried at half length, so rung runs
   require `global_step_max_retries >= 1`. If more than 5% of coarse steps are retried, show the owner. Particles get
   no neighbour limit.
8. **Synchronization.** Regrid, rebalance, restart, output and every event (stars, feedback, black hole seeds and
   mergers) happen at coarse step ends only. Interior restart stays refused.
9. **Coarse step cap.** While any rank holds star-forming gas, young stars, or AGN energy waiting to be released, the
   coarse step is at most `dt_max` = 1 Myr, set in the deck. An accreting black hole bounds the step through its
   accretion limit. Cooling, chemistry and heating stay on each level's own step.
10. **Ranks.** Reuse the per-level ghost exchange. A rank with nothing active still joins every collective.

The work is built into the global-step loop, not the dark-matter block driver, so retry, output and regrid stay as
they are.

### Definitions and first delivery

- **Gravity work ships first,** as its own pull request before the rest of A12, for hydro only and for global steps too.
  The old method stays behind a switch until the owner has seen before and after: energy drift, cold-gas temperature
  and RUN 0. MHD changes with B8.
- "Young stars" are stars whose core-collapse supernovae or pre-supernova winds are still to come, by the yield table
  and `ssp_cc_mass_min_msun`.
- Work from mass flux changes internal energy by a truncation-level amount, which Springel notes can drift the gas
  temperature. The dual-energy switch stays as it is. If a test goes negative in internal energy, work stops and the
  owner is asked.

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
- **Limits:** |energy drift(rung)| <= |energy drift(fine)| + 0.01 and |momentum drift(rung)| <= |momentum drift(fine)| +
  0.001, on the scales above.
- **Convergence:** drift(rung) must shrink when every step is halved.
- **One rung:** matches the global step bit for bit.
- **Cap:** runs with `dt_max` of 0.5, 1 and 2 Myr and several random seeds. If stellar mass changes by more than 5%
  beyond the seed-to-seed scatter, stop and show the owner.

## Gate before solver code

In RUN 0, measure: which limit sets the global step, the share of cells needing each step size, and the predicted
speed-up. If nearly every cell is refined, explain why first. If the predicted speed-up is below 2x, stop and show the
owner. Measuring uses a throwaway diagnostic that is not committed.

## Gate result, 31 December

**Not passed:** the predicted speed-up is 1.0x, below the owner's 2x.

RUN 0 inputs (64^3 gas and dark matter, 10 Mpc/h, z = 24), `swarm/integration` at `3b83b35e`,
`mpi-hdf5-fftw-checked`, 1 rank and thread, four global steps, per-element limits dumped by an uncommitted diagnostic.

- **What sets the step:** the gravity limit of gas cells, 3.2e-7 code time. Other minima before refinement: particle
  gravity 6.9e-7, expansion 2.1e-6, hydro CFL 2.9e-5.
- **Refinement:** the first regrid (step 4) refined every cell, 262,144 to 2,097,152, and the step took 1,073 s against
  147 s. Estimate, not measured: the Jeans length at 12 K is about 25 kpc comoving, so four cells per Jeans length
  needs cells near 6 kpc against 231 kpc at the root. Mandatory refinement bypasses the operation budget. Measured
  afterwards: the Jeans rule triggers all 262,144 root cells (0.06 to 0.18 cells per Jeans length against 4 asked),
  the jump indicator 9,061.
- **Cells by step size at step 4** (multiples of the smallest): 1x 0.02%, 2x 0.2%, 4x 2.0%, 8x 73.5%, 16x 24.2%,
  32x and more 0.09%. Particles: 4x 0.04%, 8x 71%, 16x and more 29%.
- **Predicted speed-up: 1.0x.** All gas sits on one level, so it takes the smallest cell's step, and particles cannot
  take a longer step than the coarse one. Individual cell bins would give at most about 4x fewer cell updates: the
  shares alone would allow about 9x, but the expansion limit (2.1e-6) caps the coarse step at 6.6x the smallest one.
- **A cause outside A12:** the gas cell gravity limit uses the 3 kpc particle softening for cells 115 kpc wide. With
  the cell width in that limit, and accelerations unchanged, the particle limit would set the step at 1.5e-6, 4.6x
  longer.

**Owner's choice after the gate:** soften gas by cell size, AREPO's way. With `gravity_softening_gas_cell_factor = 2.5`
(floor 3 kpc, cap 0.20 r_s) the measured step before refinement is 2.1e-6, 6.6x longer and set by the expansion
limit; wall time per step goes from 147 s to 175 s (2 steps).

Only z = 24 was measured. Later collapse gives more levels and could change the answer.

## Order of work after the gate

Each step starts from a failing test; refusals are removed last.

1. One-rung bit-for-bit test, the mass-flux work term, then cells in the force solve and level kicks on one rank.
2. Flexible substep counts and particle rungs.
3. Conservation across rung and coarse-fine boundaries; linear growth and blast wave against the fine run.
4. The coarse step cap, then sources and events one module at a time.
5. Regrid, retry, restart, 1, 2 and 4 ranks.
6. Remove refusals, then time a run at equal error.

A12 comes first, then B11, then B8. Shared files: `time_coordinator.cpp`, `gravity_runtime.cpp`, `hydro_amr_runtime.cpp`,
`source_runtime.cpp`, `amr_hydro_orchestrator.cpp`. The deck key and schema number are lead-owned.
