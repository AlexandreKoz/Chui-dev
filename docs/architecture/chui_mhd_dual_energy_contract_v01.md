# CHUI MHD dual-energy contract v01 (APPROVED with conditions, condition 1 settled, no code yet)

Required by `chui_mhd_architecture_specification_v01.md` section 6.3: an entropy or dual-energy tracer may be
introduced only under a separate versioned contract. The owner approved choices C1 to C4 with the conditions in
section 7 (2026-12-25). Nothing here changes behaviour yet.

## 1. Problem

`cube_mhd_ref_v01` stops at step 2 with `MHD_NONPOSITIVE_STATE` (monofonIC 16^3). Bulk speeds are about 1000 times
the sound speed, so thermal energy is about 1e-6 of total energy E. Failing cells have E below kinetic energy by
about 1e-4 of E; magnetic energy is negligible there. Retries shrink dt and drive the minimum internal energy
towards zero, so more retries do not fix it.

## 2. Proposal

Add one conserved tracer per cell, `rho*s` with `s = p / rho^gamma` (name `MhdEntropyV1`).

- **Transport:** `d(rho s)/dt + div(rho s u) = 0`, advected with the accepted mass flux and upwinded `s`, inside each
  SSPRK2 stage, the same way as metals. Being conservative, it reuses flux registers, reflux, restriction,
  prolongation and MPI exchange.
- **Heating:** non-ideal heating adds `(gamma-1) Q_ni / rho^(gamma-1)` to `rho s` (Q_ni as in section 4.2; Hall adds
  nothing). Cooling and other sources apply their thermal-energy change in the same way. Expansion follows the
  existing comoving factors for `gamma = 5/3`.
- **Selection,** at primitive recovery after every stage. Let `U_E = E - K - M` (M: magnetic energy from faces) and
  `E_max` the largest E over the cell and its face neighbours. Use `U_E` if `U_E > 0`, `U_E >= eta E` and
  `U_E >= eta2 E_max`; then reset `rho s` from it (this is how shocks heat). Otherwise use
  `U_s = rho s rho^(gamma-1) / (gamma-1)`. `E_max` includes the cell itself, so when `eta2 >= eta` the local check
  `U_E >= eta E` is redundant; it matters only for `eta2 < eta`.
- **Authority:** magnetic faces, mass and momentum are unchanged. When `U_s` is selected, set `E = K + M + U_s` and
  record `U_s - U_E` in a dual-energy ledger per patch and rank. E is never changed without a ledger entry.
- **Ledger report:** signed and absolute totals, each as a fraction of total energy and of thermal energy, split
  into kinetic-dominated and magnetic-dominated cells (by the larger of K and M). The raw G04 drift, without the
  ledger, is always reported next to the closed one. Real floors still count against the 1e-8 limit.
- **Refusal:** if `U_s` is not finite and positive, fail with `MHD_NONPOSITIVE_STATE` as today. No floor.

## 3. Configuration and persistence

- `mhd.dual_energy = off | entropy_v1 | entropy_shock_v1` (section 8), default `off`. `off` is bit-identical to today and allocates nothing.
  `numerics.hydro_dual_energy` stays refused with MHD. `eta` and `eta2` are new `mhd.` keys.
- As implemented (B10; approved by the owner, 2026-12-28): the tracer is not a second stored quantity. `rho s` is an exact function of the persisted
  density and specific internal energy (`p = (gamma-1) rho u`), so it is rebuilt from them at the start of every
  interval and `u` is published from it. The checkpoint schema is unchanged. Restart refuses a mode or threshold
  mismatch through the normalized configuration, which names the three keys when the mode is on. The cumulative
  ledger is the module sidecar `mhd_dual_energy_ledger` (schema 1), saved in checkpoints with the mode label, `eta`,
  `eta2`, signed and absolute totals by kinetic and magnetic dominance, their fractions of total and thermal energy,
  and the raw and closed energy change. The per-interval ledger is also exported as profiler counters
  (IEEE-754 bit patterns, `mhd_dual_energy_*`).
- A run that combines `entropy_v1`, non-ideal MHD and AMR is labelled `unqualified` (ledger sidecar and a startup
  warning) until order B11 is merged.
- Memory: one lane per cell plus its stage and register copies, admitted by the memory governor.

## 4. Owner choices (approved as proposed)

| # | Choice | Proposed | Alternative and its cost |
|---|---|---|---|
| C1 | Tracer | entropy `rho s` (conservative) | internal energy `rho e` as in hydro: needs a `-p div u` term and new AMR handling |
| C2 | Thresholds | `eta = 1e-2`, `eta2` equal to the hydro neighbour threshold (default 0.003, owner, 2026-12-28; configurable) | stricter values lose more shock heating in fast bulk flow |
| C3 | Ledger against gates | reported separately; G04 closes including it; it does not count against the 1e-8 floor-energy limit | counting it as floor energy: cold cosmological decks would probably fail G05 |
| C4 | Certification | REF-I and REF-NI gates run with `off`; `entropy_v1` runs are labelled and have their own gate set | certify with it on: all gates must be rerun with it |

Amendment to C2 (owner, 2026-12-29): `eta = eta2 = 1e-3`. With `1e-2` and `3e-3` the selection removed the heat of each
step before it could add up: two streams colliding in a box moving at 10 times their speed kept none of the post-shock
heat, and `cube_mhd_ref_v01` lost 34% of its final total energy. With both at `3e-4` or below, cold flow at 8 cells per
wave with thermal/E about 1e-6 fails: truncation error passes the test and the pressure is wrong by a factor of about
1e4. At `1e-3` that case is as before (7%), the streams give 0.99 of the exact post-shock pressure up to bulk speed 10,
and the deck loses 9%. Two limits remain: bulk speed 30 is refused (`MHD_NONPOSITIVE_STATE`), and the margin to the
failing cold case is only about 3, so finer or different problems may need the values raised again.

Review findings at these thresholds (2026-12-29), open when B10 merged as partial with the mode off by default. Not for
science runs.

- Shock heat depends on the time step. Colliding streams at bulk speed 10 keep 0.99, 0.92 and 0.00 of the exact
  post-shock pressure at step factors 0.3, 0.1 and 0.03: each step's heat is below `eta` and is dropped.
- Cold flow on a cubic grid is wrong by a factor of thousands at 8 to 12 cells per wave (under 1% at 16).
- A cold smooth compressing flow with no shock (`u = sin 2 pi x`, `p0 = 1e-6`, half the caustic time) is heated
  falsely: mean `p / (p0 rho^gamma) - 1` is 160, 21 and 2.6 at 32, 64 and 128 cells (mode off refuses the run).
- One composition plus non-ideal setup with `24^3` patches is refused at startup with the mode on and accepted with it
  off.

## 5. Acceptance tests (before any certification claim)

1. `cube_mhd_ref_v01` completes its full step count with no fallback beyond the section 6.2 limits.
2. Cold magnetized advection at thermal/E of 1e-6: pressure stays uniform and positive.
3. Colliding streams at bulk speeds 0 to 30 times the stream speed: post-shock heat against the exact value.
4. `B = 0` against hydro with its dual energy on, within expected algorithmic differences.
5. `off`: bit-identical results; `entropy_v1`: smooth-wave second-order convergence (I02) unchanged.
6. Ohmic and ambipolar heating appears in the selected thermal energy; Hall-only adds none (N04).
7. 1 against 2 ranks, AMR reflux and regrid, and restart equivalence.
8. Adiabatic expansion: temperature falls as `a^-2`.
9. Low-beta case: how much magnetic dissipation heat is lost.

A separate gate set for `entropy_v1`, containing these tests, is required before publishing cosmological MHD results.

## 6. Limits and dependencies

- Not tested: that this removes the failure. The diagnosis shows the cause, not this cure.
- Shocks whose heat stays below `eta` of E (now 1e-3) are not captured, and neither is heat that stays below that in
  each step.
- Order B2 is merged and condition 1 of section 7 is settled. Solver code waits until orders B3 and A9 are merged,
  because they change files this work needs.

## 7. Owner conditions before solver code

1. Find where the 1e-4 energy deficit comes from: run the failing case with gravity off, with expansion off, and at
   two resolutions. If it does not shrink with resolution, or one source term causes it, stop and show the owner.

Result (2026-12-25): gravity off and expansion off do not change the error. The worst deficit grows from 16 to 32
to 64 cells per side (1.4e-6, 4.5e-6, 3.6e-5 of E at equal time), so the condition's stop rule applies and solver work
waits for the owner. The finer initial conditions also add small-scale structure.

Follow-up chosen by the owner, one fixed smooth flow sampled at all three resolutions (a = 0.040003; error is
`(u - u_exact) / E` per cell):

| cells per side | 16 | 32 | 64 |
|---|---|---|---|
| rms error | 5.9e-9 | 4.5e-9 | 1.9e-9 |
| worst deficit in one cell | 2.2e-7 | 2.6e-7 | 6.0e-7 |
| `u` range (exact about 0.1218) | 0.1215 to 0.1222 | 0.1217 to 0.1218 | 0.1217 to 0.1218 |

Trace of the rising worst cell (same flow, gravity off, same time): the rise comes from the denominator of
`(u - u_exact) / E`, not from the solver. The worst cell sits where the flow is nearly at rest, and a finer grid samples
closer to that point, so its `E = u + v^2/2` shrinks faster than its error. The error relative to `u` itself falls at
about second order.

| cells per side | 16 | 32 | 64 |
|---|---|---|---|
| speed in the worst cell (km/s) | 44 | 21 | 4.8 |
| largest `abs(u - u_exact) / u` in any cell | 3.2e-3 | 6.7e-4 | 1.7e-4 |
| rms of `(u - u_exact) / u` | 1.0e-3 | 2.3e-4 | 5.7e-5 |
| worst deficit `/E`, cells faster than 50 km/s only | 9.0e-8 | 4.3e-8 | 1.3e-8 |

This does not bear on the thresholds: here `u / E` is far below `eta`, so those cells use the entropy value either way.
It does not show that the deficit with cosmological initial conditions converges, because each finer set of those adds
new structure at the grid scale. No cell was rejected.

Condition 1 is not settled. The owner first accepted it and then withdrew that (2026-12-28), asking where the worst cell
is and whether it follows one patch, half the time step or unlimited reconstruction. If it follows velocity extrema or
the limiter, solver work may start. If it follows an edge, it stops.

Where the worst cell is (2026-12-28; gravity off, a = 0.040003, one root patch at every size, cell indices from 0):

| cells per side | 16 | 32 | 64 |
|---|---|---|---|
| cell with the worst deficit `/E` | (0,12,9) | (1,24,19) | (4,57,16) |
| cells to the nearest box face | 0 | 1 | 4 |
| cells to the nearest velocity extremum | 0.1 | 0.3 | 2.1 |
| tiles in the run | 8 of 8^3 | none | none |
| worst deficit `/E` | 2.2e-7 | 2.6e-7 | 6.6e-7 |
| same, half the time step | 2.2e-7 | 2.6e-7 | 6.6e-7 |
| same, PPM limiting off | 2.3e-7 | 2.6e-7 | 6.6e-7 |

- Edges: the same flow translated by (5,3,7)/16 of the box gives the same errors translated with it, to 5e-11 in
  `du/u`. At 32, tiles of 8, tiles of 16 and no tiles agree to 5e-12. The error follows no box, patch or tile edge.
- Extrema: of the largest 0.1 percent of `abs(du)`, 9 percent at 32 and 1 percent at 64 are within one cell of a
  velocity extremum (all cells: 68 and 43 percent).
- Limiter: turning it off changes the largest `abs(du/u)` from 0.32 to 0.27 percent at 16 and not at 32 or 64.

So the error follows neither an edge nor, beyond a small effect at 16, extrema or the limiter. It is the smooth
truncation error, and `/E` is largest where the flow is nearly at rest. The owner's two cases did not cover this, and
they settled condition 1 on that evidence (2026-12-28).

## 8. `entropy_shock_v1` (owner, 2027-01-01; opt-in, not for science runs)

`mhd.dual_energy=entropy_shock_v1` is `entropy_v1` with one more rule, so that shocks in cold supersonic gas keep their
heat at small time steps. `entropy_v1` itself is unchanged. The thresholds `eta` and `eta2` are the same keys.

**Rule.** After each ideal SSPRK2 stage, a flagged cell with `U_E > 0` and `U_E > U_s` keeps `E` and resets `rho s`
from `U_E`. Every other cell follows section 2. The non-ideal stages do not use the sensor. With `d` the axis of the
most negative `du_d/dx_d`, `h_d` its cell width, `c_s` the sound speed of the entropy value and offsets in cells along
an axis, a cell is flagged when all of these hold:

1. `-div u h_d > c_s` and `-div u > |curl u|` (central differences).
2. `w = u_d(-3) - u_d(+3) > 0` and `n = u_d(-1) - u_d(+1) > R / 2`, where `R` is the largest `max - min` of any
   velocity component over offsets -3 to +3 along any axis (so `n > w / 2` too).
3. `max(rho(-2), rho(+2)) > 1.5 min(rho(-2), rho(+2))` along `d`. The ratio 1.5 is fixed (owner, 2027-01-01).

A stencil that reaches beyond a wall or open face is never flagged. The mode needs `mhd.reconstruction=ppm` (three
ghost layers). It adds four doubles per face ghost cell of the largest patch to each batch slot, and no stored state:
restart and output are as for `entropy_v1`, and a restart under the other mode is refused.

**Measured.** Straight strong shock, bulk speed 10, step factor 0.03: 0.99 of the exact post-shock pressure
(`entropy_v1`: 0.00). Cold smooth flow: the same result as `entropy_v1`.

**Limits.**

- **Sensitive to round-off in fast cold flow.** The flag is all or nothing. In the shock above at bulk speed 10 and
  step factor 0.03, a relative change of 1e-12 in the initial velocity moves `rho s` by up to 10% in the worst cell (3%
  mean) by t = 6, and two patch layouts differ by up to 3.5%. At step factor 0.3, or at bulk speed 0, both stay at or
  below 1e-8. Runs with the same patch layout on different rank counts do the same arithmetic in principle, but this
  has not been shown for a full run, and tiling follows available memory.
- It still heats cold compressing gas with no shock in the cosmological probe: after 3 steps at 32^3, 0.6% of cells
  were over twice as hot as under `entropy_v1`.
- Shocks weaker than the density ratio are not flagged. Magnetized shocks keep part of their excess heat only at
  small step factors (1.14 to 0.68 of exact at 0.1 to 0.03). Bulk speed 30 is still refused.
