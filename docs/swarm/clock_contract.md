# Shared clock contract

For A12, B8, C7, C10 and any order that advances state in time (owner, 31 December 2026). It states the rules to code
against. A12 implements the hydro, gravity and source parts; the MHD, radiation and cosmic ray places are reserved,
not implemented, and those runs stay refused with rungs until their orders land.

## Clock

1. One clock per coarse step `[t, t + dt]`, counted in integer ticks. Every interval is a power-of-two span of ticks,
   aligned to its own length.
2. Physical time, scale factor and kick and drift factors come from one `CosmologicalTimeline`. No module computes
   its own.
3. A gas level takes `N_L` substeps: `N_L` is a power of two, `N_(L+1) / N_L` is between the refinement ratio (2) and
   4. Counts are fixed for the coarse step, recomputed for the next one after its events (a level that needs more shortens
   the coarser intervals), and agreed by all ranks, including empty ones. A participant may require a
   fixed ratio. MHD uses exactly 2 (MHD specification section 7.4; owner, 31 December).
4. Particles take their own power-of-two rungs on the same ticks.

## What each solver declares

Every time-step limit is exactly one of:

| Kind | Effect | Examples |
| --- | --- | --- |
| Coarse bound | Limits `dt` itself | PM displacement, expansion, output times, the star-forming cap |
| Level bound | Raises `N_L` | hydro CFL, cell gravity, fast magnetosonic speed |
| Internal subcycle | The solver subdivides its own interval; the clock does not | stiff chemistry and cooling, super time stepping, reduced-speed light, cosmic ray diffusion |

## Interval rules

1. Order inside a level interval: opening kick, source half, transport, source half, children, reflux and other
   interface corrections, closing kick and gravity work.
2. Every quantity crossing a level boundary is accumulated time-integrated in a register and applied once, at the
   parent's synchronization point. No register or temporal history is open at a coarse step end.
3. Gravity work uses the mass flux of the gas update.
4. Each cell and particle receives each source exactly once per tick of its own time.
5. Events, regrid, rebalance, restart and output happen at coarse step ends only. Events are ordered by tick, then by
   stable ID, so results do not depend on rank count.
6. Any participant may reject. A rejection on any rank rejects the whole coarse step, restores every registered state
   and ledger, and retries with `dt / 2`. State that must survive a retry is registered with the step transaction.
7. Per-element storage is admitted before allocation.

## Reserved places

| Solver | Level bound | Internal subcycle | Time-integrated register | Order |
| --- | --- | --- | --- | --- |
| Ideal MHD | fast magnetosonic CFL | none | edge EMF at coarse-fine boundaries, so face flux stays divergence free; magnetic energy inside total energy | B8 |
| Non-ideal MHD | limits not handled by subcycling | resistive and ambipolar super time stepping, Hall substeps | the non-ideal part of the edge EMF and energy flux | B8, C10 |
| Radiation and RMHD | transport limit if not subcycled | reduced-speed-of-light substeps | radiation energy and momentum flux; matter exchange once per interval | C7, C10 |
| Cosmic rays | transport speed coupled to MHD | diffusion and streaming substeps | cosmic ray energy and flux | after B8 |

An order that needs to change a rule here asks the owner first. Adding a participant does not change the rules.
