# Leftovers from merged pull requests

Built on 28 December 2026 from the bodies and reviews of every pull request merged into `swarm/integration` up to
`4a918c89` (#254 to #273). Every item has a named order. A startup refusal counts as a leftover. New orders (`A14` to `A17`,
`B9`, `B10`, `C11`, `C12`, `D9`, `A21`, `A22`, `A23`, `B11`, `B12`, `C13`, `A24`, `A25`) are described in [plan.md](plan.md#follow-up-orders). Naming an order here does not issue it.

"Data" marks an item that also waits for a table or reference that is not in the repository. "Choice" marks one that
also waits for the owner's physics choice.

The PR #188 review also reported a refined run with composition that stopped at its first step ("accepted gas mass of
row 82 exceeds ..."), with the cause not found. It is not a leftover: #193 fixes it. Checked on 28 December with the
review's one-rank probe on `01cb8f61`: it completes, with mixed and with uniform cell regimes, and with #193's two
source files reverted the mixed case stops again with the same message.

`A14` rows that its issued order file excludes or does not list (ID maps, row maps, radiation exchange and topology
tables, controller callbacks, composition face records, the restart-set marker, the equilibrium closure's copy, the
multiphase table) stay with `A14`. The order file for that remaining part is not written yet.

What `A17` (#248) leaves open also stays under `A17`. The register placed it there; the owner has not approved that
placement.

## Leftovers by order

| Leftover | From | Order |
| --- | --- | --- |
| A rejected step cannot be retried with `treepm_pm_reuse_policy = stale_within_cadence` (refusal) | #187 | A23 |
| No registered retry test for black holes, AGN, radiation, tracers or cooling; module sidecars not compared | #202 | A23 |
| No test makes the governor refuse the rollback reservation; ledgers and diagnostics are not all compared on retry | #187 | A23 |
| A fresh radiation state is moved into place before the commit vote | #214 | C13 (placed here by the register) |
| The accretion owner check cannot see a reply lost between ranks; the radiation seal's hashing cost is unmeasured | #214 review | C13 (placed here by the register) |
| The radiation-bridge row reservation has no allocation test | #214 | A23 |
| Restart after particle migration is equal only to round-off (also on 5 and 8 ranks) | #220, #223 | A23 |
| Refine-and-merge results depend on rank count (about 1e-5) when the step is above the gravity limit; cause unknown | #177 review | A23 |
| Gas parent particles of separated cells are stale inside a step | #195 | A23 |
| Snapshots already written with a repeated ID are not repaired (the check itself was added by #243) | #205, #243 | Lead |
| Entries of newly created parent directories are not synced; no test on a real multi-node filesystem | #171 | A23 |
| No registered test runs a whole TreePM solve with a rank without mesh planes | #223 review | A23 |
| A rank with particles and no gas builds the particle ID map with no reservation | #195 review | A14 |
| `EXP-I04`: radiation exchange tables are not admitted | #210, #217 | A14 |
| No run refuses at a small limit for the AGN gather buffer, and no one-rank refusal test on several ranks for the donor list or the 21 cm table | #241 | A14 |
| Time-step row maps (8 B per cell) are outside the governor | #186 review | A14 |
| Each closing kick reserves 96 B per particle even when no map is built | #195 review | A14 |
| Topology reservations are not admitted (`EXP-A06-07`); the 21 cm collision table is, by #241 | #172, #179 | A14 |
| No committed test for a one-rank refusal of the restart composition image | #217 | A14 |
| MHD with `legacy_cooling` is refused at startup (refusal; the owner decided to refuse it) | #170 | Lead |
| Older cooling code cools neutral gas far below 1e4 K and reads neutral temperature about half | #204 | Lead (the owner kept it unchanged) |
| The dual-energy neighbour switch can lose shock heat in fast bulk flows; about 1% of cells still differ. Choice | #204, #215 | A23 |
| At AMR reflux the neighbour test sees only the coarse cell's own patch; needs a new exchange between ranks. Moved here by the owner on 29 December | #215 | A23 |
| C II and O I losses of the metal-ion ladder data get no CMB term; checked by #251: element tables already include the CMB, and the ladder term matters only at high redshift | #238, #251 | Lead |
| The thermochemistry ledger's transported photoionization counts use end-of-substep states; #251 did not change them | #251 | A7 |
| Restart reads with pending flux registers or temporal history, and on several ranks, are not measured; the state kept during a resume startup is reserved after the read; active views and CFL metadata unconfirmed; the state handover check fails only in tests; per-step reservation not measured with several levels, MHD or star formation | #267, #286, #292 | A24 |
| The multi-rank `chui --resume` command line is not run end to end for every row | #264 | Closing lane |
| The startup layout sort scratch (8 B and one bit per cell) is not admitted | #268 | Closing lane |
| The caller's deferred and outbound flux register lists are not admitted | #269 | Closing lane |
| The magnetic runtime's own composition face records are not admitted | #270 | Closing lane |
| AGN injection and engine vectors, variable-size black hole exchanges and the rank box list are not admitted | #271 | Closing lane |
| No registered multi-rank black hole or AGN run from a parameter file | #271 | Closing lane |
| Snapshot readback does not load the species sidecar; forest, HI and lightcone products are not run through the lifecycle; other ray memory is not admitted | #273, #276 | Closing lane |
| Lifecycle harness: regrid conservation omits magnetic and radiation fields, readback omits HDF5 attributes, no MHD or radiation deck tried, no example of the `phase:rank` refusal (composition is compared since #274) | #261 | Closing lane (placed here by the register) |
| No test fails if the operator applies the C+ electron rule under a carbon ladder | #293 review | No order (A25 is merged) |
| The chemistry solver step control amplifies round-off in very hot dense gas, giving rank differences up to 0.3% | #293 | No order; lead |
| No registered test compares a command-line resume with an uninterrupted run | #264 review | Closing lane |
| Black hole exchange leases add up across rounds and account far more than is live | #271 review | Closing lane |
| Ray segment admission charges once per ray while up to three lists can be held (found by reading) | #273 review | Closing lane |
| `BAR-H01`: CTU is a simplified two-solve transport; the HLLE fallback is not exercised by the lifecycle cases | #275 | Closing lane |
| `BAR-H01`: a parameter-file run at `amr_max_level = 2` differs between 1 and 2 ranks; a one-digit velocity change on one rank gives a change of the same size | #287, #288 | Closing lane |
| Refined-grid snapshot readback runs on one rank and not from a parameter file; ranks, retry, resume and face flux off not shown on a refined grid | #283 | Closing lane |
| The black hole record store copy, friction and merger exchanges, round replies, sidecar blocks and rank boxes are not reserved one by one; they rest on the safety reserve and none is measured at size | #284, #289, #366 | A24 |
| No test shows the bridge's governor reaches the black hole engine; its refusal is tested on one rank | #289 | Closing lane |
| AGN output is one total per evaluation, not per-source history; the report keeps the last 4096 events; the flagged ID list is not reserved | #294 | Closing lane |
| `report.budgets`, the friction sample arrays of the kick and sample stages, and the velocity and mass overlays are not reserved | #289 review | Closing lane |
| Patch load and store, `packPrimitive` and prolongation drop `cr_gamma_pressure_comoving`, so filling it is not enough | #285 review | D3 |
| The jet tracer is in the AGN history (#350), but tracer conservation is not asserted and there is no one-rank deck run or snapshot readback of it | #350, #356, #358 | C14 |
| Gas kicks after refinement are reduced, not removed: the softening is capped at 0.20 r_s; the registered test has one level, no particles, one rank | #325 | A12 |
| The 1% own-memory threshold for `MHD-C20-02` was judged from how arrays scale, not measured | #322 review | A24 |
| Halo catalogue: a run resumed into another directory has no links; 1024 bytes per gathered member is an estimate; fast one-sided unbound material can strip real members | #323 | P-04 |
| One bad first-order update remains at a strong field (strength 30), cause not traced; B16 settled the double-star states with a wave-speed check, not a thermal one, and order file `b16.md` still describes the thermal check | #341 | B16 |
| Gas cell IDs depend on the rank count, so halo catalogue gas members do too | #321, #323 | A29 |
| The MHD crash with a growing stellar population is not shown fixed end to end; the stellar evolution path publishes no memory growth; star insertion is quadratic when many stars form in one step | #357, #359 | A24 |
| The safety reserve is built, but nothing shows 256 MiB covers the unreserved arrays, its "not covered" branch has no test, and not every array above 1% of peak is reserved | #334 | A24 |
| Very cold gas without dual energy still stops after about 44 steps on two levels; with a magnetic field, a cosmic-ray wave in very cold gas across levels is refused; `stageVelocity` allocates per patch or tile | #307 | D3 |
| A checkpoint without the source interval count resumes but not bit-identically; resume of radiation emission and seeding is not tested on its own | #303 | Closing lane |
| Readback of star, black hole, tracer and magnetic payloads not measured; the zoom correction solve not covered; retained tree nodes beyond the model shrink the phase reservation of later solves; tree ordering scratch not re-measured; no test fails if the tree node release is removed | #304, #313 | A24 |
| `mhd_level_stepper_dual_nonideal_mpi_1_rank` and `_2_rank` pass directly but hit the 300 s limit under ctest on some runs | #295, #301 | No order; lead |
| Grey cosmic rays: `-P div u` beyond the ideal stage, diffusion, streaming, injection, losses, `SimulationState`, restart number 29, output and deck reach; runs still refused | #278, #295, #301 | D3 |
| 16^3 on 4 ranks with `entropy_v1` is still refused (521 B per cell, limit 512), and so are 8-cell root blocks on several ranks (refusal) | #331 | B15 |
| Mass-flux gravity work stops at step 1 on the RUN 0 cold-gas setting; one rank only; MHD and the shadow reference refused (refusal) | #338 | A12 |
| Root blocks: a jump on a block face is not flagged; composition-carrying and generated ICs refused (refusal); 16^3 MHD with 8-cell blocks is over the memory limit | #342 | A33 |
| Joint error control with blocks: a patch refused by a rank ceiling is not replaced; no registered end-to-end test | #346 | A33 |
| Chemistry: in the hardest random states the solver misses a tight reference by up to 2% (older behaviour); the slow steps are faster, not gone | #337 review | A32 |
| Black hole seeding still takes 13 s per event at 224^3 on 4 ranks (author's figure); 256^3 does not fit on this machine | #340, #352 | A31 |
| The `rt_distributed_halo` AGN resume case aborts if run by hand on one rank: one rank writes a single file and the test looks for a set marker (registered on 2 and 4 ranks only) | #340 review | No order |
| The RUN 0 and RUN 1 decks use hysteresis 0.125 (owner, 1 January; #360); the default and other decks keep 0.5, where a cell between 1 and 4 times the mass threshold still refines and coarsens on alternate regrids; MHD internal energy differs between ranks by up to 3e-7; patch-face cells of the whole run are held on every rank | #355, #360 | A33 |
| `entropy_shock_v1`: a 1e-12 change in starting velocity moves fast cold shocked gas by up to 10%, it heats cold compressing gas without a shock, and restart on 2 ranks is not at round-off | #367 | B14 |
| A three-level derefinement is not shown to give the same hierarchy on every rank count | #365 | A29 |
| Late collapse, shocks and AGN jets are untested with mass-only refinement | #344 | A33 |
| On 4 ranks, one-cell root patches with refinement stop mid-run with "directed AMR fine-to-coarse boundary depth exceeds source patch dimension" (a deliberate check with a terse message; 1 and 2 ranks run). RUN 0 and RUN 1 use blocks of 8 or 16 cells | C14, at `f7851bca` | No order |
| 16^3 MHD derefinement is refused on 2 and 4 ranks by the MP02 memory limit (the tests run on 24^3 leaves) (refusal) | #279 review | No order (B9 is merged) |
| `diffuseRkl2` refuses negative energy on entry, so round-off from advection or streaming would stop a run | #278 review, #285 | D3 |
| A NaN magnetic field and a negative time step are accepted by the cosmic-ray diffusion (older than #278) | #278 review | D3 |
| Shadow replay of mixed ISM ghosts keeps the step-start pressure | #188 | A7 |
| Composition transport still gets one child ID for a mixed ISM ghost | #188 | A7 (placed here by the register) |
| Hot long-step cells still run out of chemistry substeps | #211 | A7 |
| No real metal-ion rate table was tested. Data | #211 | A7 |
| AGN refinement balance buffers: cost grows with patch count, not profiled | #185 | A7 |
| The CLASS P(k) 1% comparison is `NOT_RUN`; unequal masses are tested only with synthetic tables. Data | #172, #221, #248 | A17 (rest; order file not written) |
| Zoom with `transfer_ratio` or `linear_response` has no registered end-to-end or multi-rank test; its neutrino force has global-mesh resolution | #248 | A17 (rest; order file not written) |
| The refined-grid MHD test with `linear_response` runs on one rank, two root patches, one level | #248 | A17 (rest; order file not written) |
| `stale_within_cadence` rejects a run with moving matter, also with neutrinos and no gas. Choice (the A23 question) | #221, #248 | A23 |
| The `d_ncdm[i]` column check catches a wrong order but cannot prove a right one; nearly equal masses or a super-horizon-only table could be refused | #248 | A17 (rest; order file not written) |
| Neutrino phase sampling of the initial conditions (`EXP-N02`). Choice | #172, #221, #232 | A22 |
| Particle and delta-f neutrinos are refused with zoom, isolated boundaries, hierarchical steps, MHD, GPU or generated initial conditions (refusal) | #232 | A21 |
| No neutrino particle run with AMR gas or a rejected step with gas; admission of every new buffer not shown | #232 | A21 |
| No comparison of particle, delta-f and linear response; free streaming not checked through a run | #232 | A21 |
| Real neutrino initial conditions and reference comparisons not run. Data; CUDA not run | #232 | A21 |
| The delta-f event list grows with the number of steps | #232 review | A21 |
| No real MHD coefficient table. Data | #222, #279 | No order (B9 is merged) |
| Face fluxes differ by round-off after restart on 2 and 4 ranks (cause unknown); rank comparison of fluxes uses sums only | #222, #279 | No order (B9 is merged) |
| The equilibrium closure is a single-threaded root solve per cell and is slow (measured, not sped up) | #222, #279 | No order (B9 is merged) |
| Mixed refine and coarsen of magnetic fields is untested | #191 | B11 |
| Gravity and cooling work terms of the MHD energy budget; expansion work is not exported | #189, #192 | B11 |
| Coarse-fine EMF authority | #189 | B11 |
| Acceptance test 1 fails: 4.39% of faces fall back from HLLD to HLLE on `cube_mhd_ref_v01`, limit 0.1% | #212 | B12 |
| `entropy_v1` loses shock heat at small time steps; not for science runs. A shock check was tried and stopped by the owner | #212 | B12 (placed here by the register) |
| Cold flow is wrong on coarse cubic grids, and cold smooth compression is heated falsely | #212 | B12 (placed here by the register) |
| The tracer resume was not done through a checkpoint file | #212 | B12 (placed here by the register) |
| A 24^3 composition and non-ideal setup is refused for memory with `entropy_v1` on (refusal) | #212 | B12 (placed here by the register) |
| Streams at bulk speed 30 are refused; `cube_mhd_ref_v01` finishes only with star formation and feedback off | #212 | B12 (placed here by the register) |
| The dual-energy contract header still says "no code yet"; a damaged ledger value would terminate the run (read from code) | #212 review | Lead |
| With less than about 512 KiB of spare pool per rank, a 4-rank snapshot write can still be refused, mostly on the small `snapshot.mhd_field_sampler` reservation (clean refusal on all ranks) | #247 | A14 |
| `source_runtime`, `hydro_amr_runtime` and `time_coordinator` can build the multiphase table without admission when no shared table is passed | #247 | A14 |
| No registered test runs mechanical feedback on several ranks, including retry and restart | #229 | A23 |
| With one mesh cell per particle spacing and split radius 1.25, a long wave grows 1.6% too fast | #239 review | Lead |
| `mhd_level_stepper_mpi_4_rank` runs close to its 300 s limit and timed out in the full run at `6483bb7f`; not traced to a merge | full run | Lead |
| The `neutrinos.method` row of the MHD restriction table in `docs/configuration.md` is stale, and the line saying Part 2 refuses metal diffusion needs a check | #248, #242 review | Lead |
| The multiphase table uses the primordial rates the thermochemistry module still gates as unqualified; TNG parameters are not offered | #237 | Lead |
| `MHD-N06` manufactured solution needs a forcing interface | #192 | B7 |
| The MHD communication budget counts a fixed label list; governor label-pool overflow is untested | #213 | B7 |
| Recombination light and the representation term are not independently checked; a mismatch under the round-off floor is not detected | #181 | C13 (placed here by the register) |
| The spectral source tables are not shown in a run from a `.param.txt` alone (the test injects the cell, star and black hole) | #245, #253 | C13 |
| Table sources: AMR regrid, retry, stellar resume and 4 ranks untested | #253 | C13 |
| The spectral table loaders take no memory reservation | #253 | C13 |
| The count of stars below the metallicity floor is not written to output; waits for A6 | #253 | C12 |
| One AGN spectral shape for every mass and accretion rate, unobscured; redistribution terms of both source datasets unresolved | #253 | Lead |
| `sed_table` with stellar and AGN sources in one run stays refused (refusal) | #218, #253 | C13 |
| Joint solve: no case with an empty rank; expansion with Compton cooling not shown | #218 review, #245 | C13 (placed here by the register) |
| No registered test of the coarse-fine first-order transport path | #255 | C13 |
| The dense-front deck compares neither a resumed run with a direct one nor results across rank counts | #255 | C13 |
| No front from accretion-fed light | #255 | C13 |
| A grey run without ionization on very opaque cells stops at `rt_c_fraction` 0.1 and 0.01, in the local solve; not investigated | #245 review | C13 (placed here by the register) |
| No convergence study in `rt_c_fraction` or resolution | #245 | C13 (placed here by the register) |
| He III factor 2 not checked against Hummer 1994; He+ fit used outside its range | #218 | C13 (placed here by the register) |
| Science output of ionizing runs is not checked; the front, expansion and UV background checks do not run from a deck | #245 | C13 (placed here by the register) |
| MHD with ionizing radiation is refused (refusal) | #245 | C7 |
| No momentum gate on the photoionization path; long exponential-tail runs are refused | #182, #184 | C13 (placed here by the register) |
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
| For the runtime: decide negative cells collectively, restore the ledger with the energy, check proton-loss inputs before changing any cell, expect frequent RKL2 retries from zero initial energy | #244 review | D3 |
| Cosmic ray force: 7.1% error with reflecting walls at 32 cells; 24 B per cell outside admission | #228 review | D3 |
| No baryonic test deck shows an unresolved supernova receiving the final momentum and no heat from a `.param.txt` run | #229 | A11 |
| The new effective multiphase table has no real `.param.txt` run, and AMR, retry and output are not exercised with it | #237 | A11 |
| No `.param.txt` run refuses at a small limit for the readback buffer or the multiphase table; the table's collective refusal has no multi-rank test | #247 | A14 |
| New public fields of mechanical feedback have no documentation; one code comment states the wrong tested density range | #229 review | Lead |
| CMB primary data and atomic constants. Data | #172 | D6 |
| RMHD decks need 3D initial conditions with a seed; zoom RMHD initial conditions are missing | #180 | Lead |
| Zoom and isolated initial conditions; final cube decks need the SSP yield table. Data | #198, #204 | Lead |
| One `asan-debug` test runs past the 1800 s limit under ctest | #170 | Lead |
| The `[lightcone]` HEALPix text in `docs/configuration.md` (#236) and the `docs/output_schema.md` paragraphs for lightcone summary version 2 and HEALPix (#231, #236) are not added | #231, #236 | Lead |
| `lifecycle_mhd_effective_ism` (ideal MHD with the multiphase ISM from a parameter file) is not registered in `CMakeLists.txt`: merge `f5d65908` dropped it | #379 | No order (B13 is merged) |
| `lifecycle_amr_gas_species` (gas composition in readback and across ranks) and its break tests are not registered in `CMakeLists.txt`: merge `c6207c90` dropped them | #274 | No order |
| Non-ideal MHD and cosmic rays with the effective multiphase ISM are refused (refusal) | #379 | No order (B13 is merged) |
| With MHD and the multiphase closure, no test shows the solver and time step follow the per-cell regime gate; scale factors other than 1 are covered at unit level only; mixed-regime ghosts scale the closure by the effective fraction while hydro averages donor pressures | #379 | No order (B13 is merged) |
| The snapshot's `IsOnEffectiveEos` ignores the regime tag | #379 | No order (B13 is merged) |
| A dark-matter-only run with `stale_within_cadence` and `treepm_update_cadence_steps = 3` stops with "TreePM PM-field reuse rejected", also on one rank (refusal) | #380 review | No order |
| A hierarchical run that migrates does 11 long-range refreshes against 9 without migration, and no test covers it | #380 review | No order |
| A 2-rank resume before the first refinement stopped with "could not restore the pre-transaction homogeneous-DMO metadata representation" | #374 | B18 (PR #381, open) |
| `zoom_in` without root blocks differs between rank counts once AMR regrids | #378 | No order |
| The per-cell lists of the source stage commit and the thermodynamic refresh are not reserved (about 28 B per cell, read from code, not measured) | #378 review | A24 |
| With tree opening angle 0.7 a tight clump gives forces that differ between rank counts by about 5e-9 (reported by the author of #373, not reproduced by the review) | #373 | No order |
| Black hole mergers use the same staged table rebuild as seeding and do not reserve it | #373 | A24 |
| Tracer host cell rows got the snapshot fix but have no test | #373 review | No order |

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
