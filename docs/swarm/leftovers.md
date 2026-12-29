# Leftovers from merged pull requests

Built on 28 December 2026 from the bodies and reviews of every pull request merged into `swarm/integration` up to
`97023f5c` (#234). Every item has a named order. A startup refusal counts as a leftover. New orders (`A14` to `A17`,
`B9`, `B10`, `D9`, `A21`, `A22`, `A23`, `B11`) are described in [plan.md](plan.md#follow-up-orders). Naming an order here does not issue it.

"Data" marks an item that also waits for a table or reference that is not in the repository. "Choice" marks one that
also waits for the owner's physics choice.

The PR #188 review also reported a refined run with composition that stopped at its first step ("accepted gas mass of
row 82 exceeds ..."), with the cause not found. It is not a leftover: #193 fixes it. Checked on 28 December with the
review's one-rank probe on `01cb8f61`: it completes, with mixed and with uniform cell regimes, and with #193's two
source files reverted the mixed case stops again with the same message.

`A14` rows that its issued order file excludes or does not list (ID maps, row maps, radiation exchange and topology
tables, controller callbacks, composition face records, the restart-set marker, the equilibrium closure's copy, the
multiphase table) stay with `A14`. The order file for that remaining part is not written yet.

## Leftovers by order

| Leftover | From | Order |
| --- | --- | --- |
| A rejected step cannot be retried with `treepm_pm_reuse_policy = stale_within_cadence` (refusal) | #187 | A23 |
| No registered retry test for black holes, AGN, radiation, tracers or cooling; module sidecars not compared | #202 | A23 |
| No test makes the governor refuse the rollback reservation; ledgers and diagnostics are not all compared on retry | #187 | A23 |
| A fresh radiation state is moved into place before the commit vote | #214 | C5 |
| The accretion owner check cannot see a reply lost between ranks; the radiation seal's hashing cost is unmeasured | #214 review | C5 |
| `total.horizon_mass_increment_code` in `bh_engine.cpp` reads zero | #214 | A15 |
| The radiation-bridge row reservation has no allocation test | #214 | A23 |
| Restart after particle migration is equal only to round-off (also on 5 and 8 ranks) | #220, #223 | A23 |
| Refine-and-merge results depend on rank count (about 1e-5) when the step is above the gravity limit; cause unknown | #177 review | A23 |
| The flux-register check accepts a negative area on a side with no faces | #177 review | A15 |
| Gas parent particles of separated cells are stale inside a step | #195 | A23 |
| Single-file multi-rank snapshot verification does not check ID uniqueness; written snapshots are not repaired | #205 | A15 |
| Particle IDs next to 2^63 push new cell IDs into the reserved half without error; old duplicated IDs resume silently | #205 review | A15 |
| Entries of newly created parent directories are not synced; no test on a real multi-node filesystem | #171 | A23 |
| No registered test runs a whole TreePM solve with a rank without mesh planes | #223 review | A23 |
| Generated-IC hybrid chemistry deck stops with "gas mass exceeds the element+dust mass"; cause unknown | #173 | A16 |
| A rank with particles and no gas builds the particle ID map with no reservation | #195 review | A14 |
| The equilibrium closure's own data and solver copy are not counted by the governor | #222 review | A14 |
| `EXP-I04`: radiation exchange tables are not admitted | #210, #217 | A14 |
| No run refuses at a small limit for the AGN gather buffer, and no one-rank refusal test on several ranks for the donor list or the 21 cm table | #241 | A14 |
| Composition face records on the non-MHD AMR path and the restart-set marker read at restart load are not admitted | #241 | A14 |
| The generic controller's non-production donor callbacks have no pre-allocation bound | audit C20-02, #224 review | A14 |
| Time-step row maps (8 B per cell) are outside the governor | #186 review | A14 |
| Each closing kick reserves 96 B per particle even when no map is built | #195 review | A14 |
| Topology reservations are not admitted (`EXP-A06-07`); the 21 cm collision table is, by #241 | #172, #179 | A14 |
| No committed test for a one-rank refusal of the restart composition image | #217 | A14 |
| Composition transport still gets one child ID for a mixed ISM ghost | #188 | A16 |
| MHD with `legacy_cooling` is refused at startup (refusal; the owner decided to refuse it) | #170 | A16 |
| Older cooling code cools neutral gas far below 1e4 K and reads neutral temperature about half | #204 | A16 |
| H2 critical density with exactly zero helium fraction goes through 0/0 | #204 | A16 |
| The dual-energy neighbour switch can lose shock heat in fast bulk flows; about 1% of cells still differ. Choice | #204, #215 | A16 |
| At AMR reflux the neighbour test sees only the coarse cell's own patch | #215 | A16 |
| No committed test drives the two composition call sites of the workflow with a fresh cosmological start | #238 | A16 |
| C II and O I losses of metal-ion ladder datasets and element cooling tables get no CMB term | #238 | A16 |
| The thermochemistry energy ledger takes end-of-substep rates, so the energy budget can be off by a few percent at the default tolerance of 1e-4. Predates A18 | #238 | A16 |
| Shadow replay of mixed ISM ghosts keeps the step-start pressure | #188 | A6 |
| Hot long-step cells still run out of chemistry substeps | #211 | A7 |
| No real metal-ion rate table was tested. Data | #211 | A7 |
| AGN refinement balance buffers: cost grows with patch count, not profiled | #185 | A7 |
| Unequal masses are tested only with synthetic tables; the CLASS P(k) 1% comparison was not run. Data | #172, #221 | A17 |
| Zoom runs with neutrinos are refused. Choice | #221 | A17 |
| MHD with `linear_response` is untested on refined grids and face values are not compared | #221 | A17 |
| No registered test runs `transfer_ratio` with species spectra | #221 | A17 |
| `stale_within_cadence` with moving particles rejects the neutrino run; not investigated | #221 | A17 |
| `d_ncdm[i]` column order cannot be verified against `ncdm_masses_ev` | #221 | A17 |
| Neutrino phase sampling of the initial conditions (`EXP-N02`). Choice | #172, #221, #232 | A22 |
| Particle and delta-f neutrinos are refused with zoom, isolated boundaries, hierarchical steps, MHD, GPU or generated initial conditions (refusal) | #232 | A21 |
| No neutrino particle run with AMR gas or a rejected step with gas; admission of every new buffer not shown | #232 | A21 |
| No comparison of particle, delta-f and linear response; free streaming not checked through a run | #232 | A21 |
| Real neutrino initial conditions and reference comparisons not run. Data; CUDA not run | #232 | A21 |
| The delta-f event list grows with the number of steps | #232 review | A21 |
| Derefinement with composition on several ranks is untested | #222 | B9 |
| Dust, molecules and electron particle counts under MHD; feedback coupling | #222 | B9 |
| No real MHD coefficient table. Data | #222 | B9 |
| Face fluxes differ by round-off after restart with refinement and rebalance (cause unknown); rank comparison of fluxes uses sums only | #222 | B9 |
| The equilibrium closure is a single-threaded root solve per cell and is slow | #222 | B9 |
| Open-boundary 16^3 non-ideal admission, and wall and multi-patch tiling, have no committed test | #178 | B9 |
| MHD composition path not run with z-fastest rows or open boundaries | #200, #203 | B9 |
| Mixed refine and coarsen of magnetic fields is untested | #191 | B11 |
| A linear field picks up a false current at patch edges when the parent patch is alone | #191 | B10 |
| Gravity and cooling work terms of the MHD energy budget; expansion work is not exported | #189, #192 | B11 |
| Coarse-fine EMF authority | #189 | B11 |
| `cube_mhd_ref_v01` stops with `MHD_NONPOSITIVE_STATE`. Choice: the dual-energy contract in draft #212 | #198, #204 | B10 |
| `integration_mhd_output_set_mpi_np4` failed once in a combined-tree run; cause not found | #232 review | A14 |
| No registered test runs mechanical feedback on several ranks, including retry and restart | #229 | A23 |
| No registered test has AMR gas with the gravity limit binding, for retry and restart. #243 (open) adds one | #239 | A15 |
| With one mesh cell per particle spacing and split radius 1.25, a long wave grows 1.6% too fast | #239 review | Lead |
| The multiphase table uses the primordial rates the thermochemistry module still gates as unqualified; TNG parameters are not offered | #237 | Lead |
| `MHD-N06` manufactured solution needs a forcing interface | #192 | B7 |
| The MHD communication budget counts a fixed label list; governor label-pool overflow is untested | #213 | B7 |
| Recombination light and the representation term are not independently checked; a mismatch under the round-off floor is not detected | #181 | C5 |
| UV background and stellar and AGN source wiring; `photoionization` is still refused (refusal) | #175, #218 | C5 |
| Stellar and AGN sources together with spectrum tables stay refused; no spectral table. Data | #218 | C5 |
| Joint solve untested on 2 and 4 ranks, empty rank, expansion with Compton and mid-run restart | #218 review | C5 |
| He III factor 2 not checked against Hummer 1994; He+ fit used outside its range | #218 | C5 |
| No momentum gate on the photoionization path; long exponential-tail runs are refused | #182, #184 | C5 |
| Grey thermal path has no row-order test | #194 | C7 |
| Multi-rank single-file radiation output is refused (refusal) | #170 | A10 |
| GPU and CUDA presets never built or run (blocked: no GPU) | #170, #184 | C9 |
| No HDF5 round trip with a populated vector-disk or Kerr-spin block | #174 | C8 |
| The distributed halo finder was never run under a small memory limit | #220 review | C8 |
| Black hole gas drag, friction limiting the timestep, recoil, delayed binaries | #220 | C8 |
| Merger local tidal context has no formula. Choice | #220 | C8 |
| Merger drops the absorbed hole's feedback-energy and duty-cycle counters | #220 review | C8 |
| Bondi and torque supply have no dedicated torque rank test | #220 | C8 |
| Low accretion is not flagged with the spin model off; `held_inflow_mass_code` counts held mass again each interval | #174 | C8 |
| Refined AGN support: no restart test, no split-gas rank test, a source with no pending budget drops its request | #185 | C8 |
| Downstream AGN refinement (`RBA-K30`) needs thresholds. Choice | #185 | C8 |
| A domain far from the origin can be refused with a ray gap. A looser tolerance needs the owner. Choice | #183 review | D6 |
| MHD observables are refused (refusal); Ly-alpha coupling fixed at zero | #173 | D6 |
| Polarized HI is zero; `traceStraightRay` and `traceOwnedRay` differ for rays lying in a face | #173, #183 | D7 |
| OSKAR itself was never run on the export | #183 | D8 |
| Lightcone with hierarchical steps is refused (refusal): D9 excludes it and the A12 order does not mention it. A12 is proposed to finish it; its scope is the owner's choice | #216, #231 | A12 (proposed) |
| MHD lightcone with AMR regrid not run through the workflow | #231 review | D9 |
| HEALPix maps lack the HISTORY lines of the square maps, including the `NOT_QUALIFIED` marker | #236 review | D9 |
| The lightcone refuses every thermochemistry backend except `fixed_hybrid` and `fixed_detailed` (refusal) | #216 | D9 |
| Cosmic-ray electron losses take the CMB energy density with no runtime caller | #179 | D3 |
| Cosmic ray force: 7.1% error with reflecting walls at 32 cells; 24 B per cell outside admission | #228 review | D3 |
| No baryonic test deck shows an unresolved supernova receiving the final momentum and no heat from a `.param.txt` run | #229 | A11 |
| The new effective multiphase table has no real `.param.txt` run, and AMR, retry and output are not exercised with it | #237 | A11 |
| The effective multiphase table (256 rows) is outside memory admission | #237 | A14 |
| New public fields of mechanical feedback have no documentation; one code comment states the wrong tested density range | #229 review | Lead |
| CMB primary data and atomic constants. Data | #172 | D6 |
| RMHD decks need 3D initial conditions with a seed; zoom RMHD initial conditions are missing | #180 | Lead |
| Zoom and isolated initial conditions; final cube decks need the SSP yield table. Data | #198, #204 | Lead |
| One `asan-debug` test runs past the 1800 s limit under ctest | #170 | Lead |
| The `[lightcone]` HEALPix text in `docs/configuration.md` (#236) and the `docs/output_schema.md` paragraphs for lightcone summary version 2 and HEALPix (#231, #236) are not added | #231, #236 | Lead |

## Physics audit findings (not leftovers of a merged pull request)

From the [CHUI physics correctness audit](https://claude.ai/artifact/FyRjYNYeP94nqFCn1Zmo5y) at `6f2d9b07`. Kept
separate because they were not listed by any merged pull request. Their plans are approved. `D10` and `A19` are merged (#228, #229).

| # | Finding | Order |
| --- | --- | --- |
| 1 | Star-forming equation of state is almost flat | `A13` (reserved) |
| 2 | Cosmological gas starts fully neutral | `A18` |
| 3 | Default cooling backend is a one-line power law | `A16` |
| 4 | Unresolved supernovae use the shell-formation momentum | `A19` |
| 5 | Unresolved supernovae also deposit leftover energy as heat | `A19` |
| 6 | C II and O I cooling ignore the CMB | `A18` |
| 7 | Cosmic-ray pressure force is wrong for an oblique field | `D10` |

Two items from the gravity and time stepping audit go to `A20`: the first global step ignores the gravity
timestep limit, and the growth tests would pass with gravity 30% wrong.
