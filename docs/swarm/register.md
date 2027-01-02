# Requirement register

One row per requirement. Source state comes from the four audits of 23 December 2026, which read `6eee1a5`.
It was not re-derived from the code, except where noted. On 29 December 2026 the Reachable cell of `EXP-C01`, `C02-a`
and `RA03-a` was set to `no` (those functions are kernels that no run calls) and of `EXP-F02` to `partial`
(photoionization now runs without MHD). `BAR-H01` and `C02` were set to `partial`: the closing lane could not show that a
run reaches everything the v10 route asks of them, and unclear counts as not met. Rows touched by pull requests merged into
`swarm/integration` up to `5007361f` are updated from those pull requests and their reviews; see
[Merged pull requests](#merged-pull-requests).

| Column | Values |
| --- | --- |
| Source written | `yes`, `partial`, `no` |
| Reachable | From a `.param.txt` run: `yes`, `partial`, `no`, or `refused` (startup rejects it) |
| Tested | `partial`: the audit names tests or a partial verdict for it, or a merged pull request added a test for part of it. `no`: none, or the path cannot run. `not mapped`: no test has been tied to this row yet |
| Validated | Scientific validation. `no` everywhere: no gate is certified. Pull request reviews checked code changes; they are not scientific validation. Convergence studies are not run for now (owner, 29 December 2026: "dont need to perform the convergence tests worry more about code ok"); they stay listed as validation still to do |
| Perf. measured | `no` everywhere: no requirement has a performance measurement on record |

A row is source complete only when the five conditions in `plan.md` hold; `MHD-C20-01`, `C20-02`, `C20-04`, `BAR-C03`, `RBA-K03`, `RBA-K05`, `RBA-K08`, `RBA-K10` and `EXP-S03-a` do.
The `baseline.md` suite results cover the tests that exist; they do not show that a row is covered.

## Counts

Tallies of the rows below. Source written, by table:

| Table | Rows | yes | partial | no |
| --- | --- | --- | --- | --- |
| Baryonic families | 24 | 16 | 8 | 0 |
| MHD work items | 10 | 3 | 7 | 0 |
| MHD general, ideal and non-ideal gates | 27 | 0 | 27 | 0 |
| MHD performance gates | 12 | 0 | 12 | 0 |
| MHD workload gates | 10 | 0 | 4 | 6 |
| Radiation, black hole, AGN and RMHD capabilities | 39 | 4 | 27 | 8 |
| Expanded physics | 56 | 2 | 47 | 7 |
| **All** | 178 | 25 | 132 | 21 |

All 178 rows, by column:

| Column | yes | partial | no | refused | not mapped |
| --- | --- | --- | --- | --- | --- |
| Source written | 25 | 132 | 21 | - | - |
| Reachable | 79 | 47 | 35 | 17 | - |
| Tested | - | 93 | 40 | - | 45 |

`MHD-C20-01`, `C20-02`, `C20-04`, `BAR-C03`, `RBA-K03`, `RBA-K05`, `RBA-K08`, `RBA-K10` and `EXP-S03-a` are source complete. No row is validated or performance measured.

Conditions lacking, over the 178 requirements of the four campaigns, `P-04` (bound subhalos, added 31 December) and the shared-memory row `A24`. `P-01`, `P-02`, `P-03`, `P-05`, `P-15` and all `R` items are future research and have no rows:

| Source complete | Lacks 1 | Lacks 2 | Lacks 3 | Lacks 4 | Lacks 5 |
| --- | --- | --- | --- | --- | --- |
| 9 | 0 | 0 | 5 | 71 | 95 |

## Order delivery

Each merged order against its text in `plan.md`. **DELIVERED** means the work the plan asks for is merged; it does not
mean source complete. **PARTIAL** means part of it is missing or refused. Leftovers of both are in
[leftovers.md](leftovers.md).

| Order | Verdict | What is missing, or what shows delivery | Finished by |
| --- | --- | --- | --- |
| Phase 0 | DELIVERED | Baseline, register, guards and contracts (#170). CUDA recorded as not run (no GPU) | C9 (CUDA) |
| A1 | DELIVERED | Kicks checked by cell ID on 1, 2 and 4 ranks, restart, MHD on and off (#177) | A23 (leftovers) |
| A2 | PARTIAL | Retry with `stale_within_cadence` is refused; `MHD-F8` stays partial; rollback admission refusal untested | A23 |
| A3 | PARTIAL | `EXP-I04` is in the order's row and is not admitted (#210, #217) | A14 |
| A4 | PARTIAL | A fresh radiation state is still written before the commit vote (#214) | C13 |
| A5 | DELIVERED | Mixed ghosts average donor pressures, the owner's choice (#188) | A7 (leftovers) |
| A6 | PARTIAL | The evidence rule is in (#254, #272); its committed runs came with A25 (#293); shadow replay pressure open (A7) | A25, A7 |
| A8 | PARTIAL | CLASS gate not run; no registered end-to-end zoom test; refined MHD with response tested on one rank (#221, #248) | A17 |
| B1 | DELIVERED | Tiled execution within 512 B as counted; composition buffers counted by B2 (#178, #208) | B9 (leftovers) |
| B2 | DELIVERED | Donor cap before allocation and readback verification (#208, #213) | A14 (leftovers) |
| B4 | PARTIAL | Mixed refine and coarsen untested (#191); the false current at patch edges is fixed (#212) | B11 |
| B5 | PARTIAL | Gravity and cooling work terms open; `MHD-N06` moved to B7 (#189, #192) | B11, B7 |
| C1 | DELIVERED | Faults around every rename and sync on 1, 2 and 4 ranks (#171). No multi-node filesystem | A23 (leftovers) |
| C2 | DELIVERED | Budgets close as vectors; old checkpoints load (#174) | C8 (leftovers) |
| C3 | DELIVERED | Gross and net photons, energy ledger, collective rank failures (#175, #181) | C13 (leftovers) |
| C4 | DELIVERED | Every cell found and target width kept (#185) | C8 (leftovers) |
| C5 | PARTIAL | Photoionization is admitted without MHD (#218, #245, #255). Table sources only partly shown; refused with MHD | C13, C7 |
| C6 | PARTIAL | Gas drag, friction timestep limit and tidal context missing (#220) | C8 |
| D1 | PARTIAL | `EXP-A06-09` stays partial: MHD observables refused, polarized HI zero | D6, D7 |
| D2 | PARTIAL | `EXP-A06-07` reservations, neutrino phases, CMB data open (#172, #179) | A14, A22, D6 |
| D5 | PARTIAL | Hierarchical steps refused (#216). MHD and HEALPix added by D9 (#231, #236) | A12 (proposed) |
| B3 | PARTIAL | Derefinement, dust, molecule and electron counts, feedback coupling and a real table untested (#222) | B9 |
| D10 | DELIVERED | Force follows the pressure gradient at 45 degrees in both solvers (#228); CR03 contract text added with this update | D3 (leftovers) |
| A19 | PARTIAL | No registered test on several ranks; no real deck with an unresolved supernova (#229) | A23, A11 |
| D9 | PARTIAL | Hierarchical steps refused; MHD with AMR regrid not run (#231, #236) | D9, A12 (proposed) |
| A18 | DELIVERED | Initial electrons and CMB terms (#238), workflow test (#242); #251 checked that the element tables already include the CMB | Lead (leftovers) |
| A9 | PARTIAL | Refused combinations; AMR gas and admission not shown; no cross-method check (#232) | A21 |
| D3 | PARTIAL | The two-moment force fix, the proton loss fix, grey diffusion, the grey keys, unit conversion, the energy lane with its force and work in the MHD step, and its allocation fix are merged; cosmic rays are still refused (#234, #244, #278, #285, #295, #301, #307, #317) | D3 |
| A12 | PARTIAL | Design and clock contract (#319) and gas softening that follows the cell size (#325); mass-flux gravity work on gas, off by default, one rank only (#338); no finer time steps yet | A12 |
| A13 | PARTIAL | No real-deck run with the new table; AMR, retry and output not exercised (#237, #247) | A11 |
| A20 | DELIVERED | #243 added the missing AMR gas test with the gravity limit binding (#239) | Lead (leftovers) |
| A14 | PARTIAL | Four buffers, the readback buffer and the multiphase table admitted; the rest of its rows open (#241, #247) | A14 |
| A15 | PARTIAL | Five defects fixed; retry, rank and stale-particle items open (#243, #249) | A23 |
| A16 | PARTIAL | Decks, shielding, energy ledger and H2 done (#242, #251); MHD with legacy cooling refused; shock heat in fast bulk flows and ledger photoionization counts moved | A23, A7 |
| A17 | PARTIAL | Zoom with neutrinos admitted; CLASS gate and end-to-end zoom test open (#248) | A17 (rest) |
| B10 | PARTIAL | Merged with the mode off and not for science runs; acceptance test 1 fails; `MHD-F1` to `F3` open (#212) | B12, B11 |
| C11 | PARTIAL | The dense-gas front abort is fixed; coarse-fine, comparison and accretion-front tests missing (#255) | C13 |
| C12 | PARTIAL | Tables used in runs; no run from a deck alone, lifecycle and memory admission partly missing, output count waits for A6 (#253) | C13, C12 |
| A24 | PARTIAL | Initial-condition, startup, per-step timestep, restart, snapshot readback and isolated gravity and extra tree node memory admitted (#267, #286, #292, #304, #313); the state kept during startup is reserved after the read; one 256 MiB safety reserve per rank is admitted and checked against peak memory (#334); some runs that passed before are now refused (the owner's choice) | A24 |
| B9 | PARTIAL | Derefinement, dust, ladder and feedback cases under MHD (#279); face-flux round-off after restart open; no real coefficient table | No order for the rest |
| A25 | DELIVERED | Sample fix, C+ electrons kept, adaptive lifecycle, resume, switching and cost tests (#293); refusal tests, derefinement and the four modes (#378) | A25 |
| P-04 | PARTIAL | Halo and subhalo catalogue (#323); gas member IDs depend on the rank count (A29) | A29, P-04 |
| B12 | PARTIAL | Fewer HLLE fallbacks on the reference deck (#329); double-star states are settled by B16 | B12 |
| B15 | PARTIAL | 16^3 ideal MHD admitted on 4 ranks (#331); with `entropy_v1` it is still refused | B15 |
| B16 | PARTIAL | HLLE fallback when an Alfven speed leaves the HLLD fan (#341); one bad update left in the author's sweep | B16 |
| A33 | PARTIAL | Fixed-size root grid blocks (#342, #346); jumps on patch faces are flagged (#355) and the run decks no longer cycle refinement (#360); some layouts are refused | A33 |
| A31 | PARTIAL | No second seeding of a halo (#340); seeding is faster and its memory reserved (#352, #353); 256^3 does not fit on this machine | A31 |
| A32 | PARTIAL | Slow chemistry steps about 3 times faster (#337), not gone | A32 |
| A34 | PARTIAL | Ownership no longer depends on timing (#349) | A34 |
| A35 | PARTIAL | Cause found, no code change (#354); the owner accepted it as solver accuracy | none |
| C14 | PARTIAL | Jet tracer (#350, #356, #358); tracer conservation is not asserted | C14 |
| A29 | PARTIAL | Gas cell IDs match across ranks and are now compared (#365); a three-level derefinement is not shown | A29 |
| B14 | PARTIAL | Opt-in `entropy_shock_v1` (#367); sensitive to round-off in fast cold flow | B14 |
| C15 | PARTIAL | The AGN closure stops are fixed, with owner-approved round-off room (#364, #368, #369) | C15 |
| B13 | PARTIAL | Ideal MHD runs the effective multiphase ISM (#379); non-ideal MHD and cosmic rays with it are still refused; no test shows the solver and time step follow the per-cell regime gate; its lifecycle test `lifecycle_mhd_effective_ism` is not registered (dropped in merge `f5d65908`), so no registered test runs it from a parameter file | No order for the rest |
| B17 | DELIVERED | Multi-rank resume after a migration matches the uninterrupted run (#374); hierarchical runs and older checkpoints keep the old path | B17 |
| B19 | DELIVERED | Dark-matter-only runs on several ranks survive a migration (#380) | B19 |

| Total | Count |
| --- | --- |
| Merged orders | 57 |
| Delivered | 15 |
| Partial | 42 |
| Requirements source complete (of 178) | 9 |

## Source-complete conditions

The five conditions of `plan.md`, one column each, for every requirement row a merged pull request worked on. `met`
means there is evidence. Anything else is **not met**, and the cell says why. "not shown" means no merged pull request
or review shows it. "part" means the test or the review covers only part of the requirement; each review accepted its
pull request, not the whole requirement. Registered tests of merged pull requests up to #284
passed in the full run at `4af7ced5` (690 of 691), except `integration_mhd_composition_tiled_multi_patch`, which
timed out at its 120 s limit (the owner raised it to 600 s, #291). "pending" counts as not met, and so does a row marked "part". **Condition 3 (owner, 31 December 2026, replacing the 29
December rule):** it covers a requirement's own memory. The shared particle, gas and initial-condition memory is its
own row, `A24`, and must close before the final freeze. Own memory means every array that can exceed 1% of peak
memory; the rest falls under one safety reserve, admitted at startup and checked against measured peak memory, which
is tracked on `A24`. **Ready for owner (same decision):** a row whose only remaining work is scientific validation or
convergence is marked "ready for owner" and is not counted as complete. No row qualifies yet.
**Restart (owner, 29 December 2026):** restart conditions are checked through a resume option
of the `chui` command. It exists since #264, but restart through it has not been shown for any row except where a cell
says so, and the memory of a resume is not fully shown to be admitted. All 706 registered tests passed in the full run at
`b205bb7f`, which covers everything up to #296. The owner's project instructions name the
`mpi-hdf5-fftw-checked` preset for full runs once #306 merged. The last full run, at `91bd6d2e`, passed 727 of 731 and
covers everything up to #323; its four failures were the composition derefine restart and hydro cases, a test fault
fixed by #322. A later full run at `9cdd7dd6`
passed 732 of 732 and covers everything up to #332, so no test was pending a full run then. A full run at `7d801d2a` passed 771 of 771 and covers everything up to #368 except #366, which was still open. A later full run at `a4bc89f1` passed 781 of 781 and covers everything up to #372 and #375. Tests added or changed by #373, #374 and #376 to #380 are **pending** a later full run, except the `BAR-C03`, `RBA-K03` and `RBA-K05` tests, run at `5007361f` (see below). **Lacks** counts the conditions not met. Requirements no
merged pull request worked on are in the next table.

| ID | 1 Reachable | 2 Lifecycle | 3 Memory first | 4 Test passes | 5 Review | Registered test | ACCEPT on | Source complete | Lacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A24` | met | part: the state kept during a resume startup is reserved after the read | part: initial-condition, startup, timestep, restart, readback, isolated gravity and tree node memory admitted, and the 256 MiB safety reserve (#334); not every array above 1% of peak is reserved | part | part | `integration_ic_memory_admission_mpi_np4`, `integration_startup_memory_admission` | #267, #286, #292, #304, #313, #334, #357, #359 | no | 4 |
| `P-04` | met: `analysis.enable_halo_workflow` from a parameter file (#323) | part: gas member IDs depend on the rank count (order A29); a run resumed into another directory starts without links | part: members are reserved at an estimated 1024 bytes each, not measured against peak memory | met | part: accepted as partial (#323) | the `lifecycle_halo_catalogue` tests | #323, #333 | no | 3 |
| `BAR-H02` | met | reflux neighbour test stops at the patch edge | whole row not shown | part | part | `unit_hydro_dual_energy`, `unit_amr_reflux_thermodynamics` | #188, #215 | no | 4 |
| `BAR-I01` | met | no registered test of mixed-ghost composition (checked by probe, #251) | whole row not shown | part | part | `unit_ism_regime_gate`, `unit_effective_multiphase_ism` | #188, #237, #247, #251 | no | 4 |
| `BAR-C03` | met | met: refinement, derefinement, recursive stepping, 1, 2 and 4 ranks, a rejected step, restart, readback and `chui run --resume` in all four adaptive modes (#293, #378); zoom and cosmological cases are the small test box under those mode names | met: its own per-cell buffers are reserved and each refusal is tested (#378); fixed-size objects rest on the safety reserve | met | met: #378 | `unit_chemistry_adaptive`, `unit_chemistry_evidence`, the `lifecycle_amr_gas_adaptive` tests, `integration_chemistry_adaptive_resume_mpi_np4` | #254, #272, #293, #378 | yes | 0 |
| `BAR-C01` | met | hot long-step cells run out of substeps | composition admitted; whole row not shown | part | part | `unit_thermochemistry_backends`, `unit_gas_composition_cache` | #204, #210, #211, #217, #238, #242, #245, #251 | no | 4 |
| `BAR-M01` | partial | no registered test of the checkpoint-time refusal | EXP-I04 rows are open | part | part | `unit_gas_composition_cache`, `unit_memory_governor_best_effort`, `integration_mhd_output_set_mpi_np4` | #210, #217, #241 | no | 5 |
| `BAR-D01` | met | whole row not shown | not shown | part | part | `integration_amr_metal_diffusion_row_order_mpi_np2`, `unit_composition_transport` | #186, #203 | no | 4 |
| `BAR-S01` | met | whole row not shown | not shown | part | part | `integration_global_step_gas_retry_sources_mpi_np1` | #187 | no | 4 |
| `BAR-A01` | partial | whole row not shown | not shown | part | part | `integration_amr_regrid_kick_gas_mpi_np4`, `unit_amr_production_regrid` | #177, #205, #219 | no | 5 |
| `BAR-A02` | met | AMR hydro only; whole row not shown | not shown | part | part | `integration_comoving_amr_reflux_conserve_mpi_np4`, `integration_amr_subcycling_periodic_mpi_np4` | #193, #197, #201 | no | 4 |
| `BAR-A04` | met | whole row not shown | not shown | part | part | `integration_amr_predictive_empty_rank_mpi_np4` | #201 | no | 4 |
| `BAR-G01` | met | particle copies stale inside a step | not shown | part | part | `integration_gas_particle_mirror_mpi_np4`, `unit_pm_solver`, `integration_dmo_first_step_gravity_limit_mpi_np4`, `validation_dmo_plane_wave_linear_growth` | #195, #202, #223, #239, #243 | no | 4 |
| `BAR-T01` | partial | stale_within_cadence retry refused | rollback refusal untested | part | part | `integration_global_step_gas_retry_hydro_mpi_np4` | #187, #202 | no | 5 |
| `MHD-C20-01` | met | met: refined set resumed through the marker (#322, #327 review), resume through `chui` (#308), retry, rank without gas, other rank count refused | met: its own memory, commit metadata, marker read and restart writer (#260, #286) | met | met: whole-row review with #327 | `integration_mhd_output_set_mpi_np4`, `integration_mhd_composition_chemistry_derefine_restart_mpi_np4` | #171, #260, #286, #304, #308, #322, #327 | yes | 0 |
| `MHD-C20-02` | met | met: resume through `chui --resume` on 1, 2 and 4 ranks (#308, single level), resume of a refined hierarchy (#305, #322), retry and output readback | met: its own memory, donor buffers and the regrid controller record (#297) | met | met: whole-row review of 31 December (with #322); the review of #339 found the wrapper re-test after 21A met by the chemistry MPI cases | `integration_mhd_composition_donor_stream_mpi_np4`, `integration_mhd_composition_command_resume_mpi_np4`, `integration_mhd_composition_chemistry_derefine_restart_mpi_np4` | #208, #297, #305, #308, #322 | yes | 0 |
| `MHD-C20-03` | partial | whole row not shown (retry limits) | not shown | part | part | `integration_amr_regrid_kick_mhd_mpi_np4` | #177, #187 | no | 5 |
| `MHD-C20-04` | met | met: refined readback on 1, 2 and 4 ranks, both verification policies, retry and resume on a refined grid (#327) | met: its own memory, set metadata, validator IDs and streaming buffer (#263, #282) | met | met: whole-row review of #327 | `integration_mhd_snapshot_readback_mpi_np4`, `integration_mhd_output_set_mpi_np4` | #208, #247, #263, #281, #282, #283, #327 | yes | 0 |
| `MHD-21A` | partial | part: retry and restart over tiled composition not shown; open-boundary admission now tested (#279) | met: its own buffers | part | met | `integration_mhd_composition_tiled_memory_nonideal` | #178, #208, #279 | no | 3 |
| `MHD-F1` | partial | mixed refine/coarsen untested | not shown | part | part | `unit_mhd_composite_prolongation` | #191, #200, #212 | no | 5 |
| `MHD-F2` | met | coarse-fine EMF authority open | not shown | part | part | `unit_mhd_tiled_edge_consistency` | #189 | no | 4 |
| `MHD-F3` | met | gravity and cooling work terms open | not shown | part | part | `unit_mhd_boundary_energy_budget`, `unit_mhd_expanding_energy_budget` | #189, #192 | no | 4 |
| `MHD-F8` | partial | stale_within_cadence refused | rollback refusal untested | part | part | `integration_global_step_gas_retry_mhd_mpi_np4`, `integration_mhd_composition_chemistry_hybrid_mpi_np4` | #187, #222 | no | 5 |
| `MHD-MP02` | met | part: open, wall and two-leaf 16^3 non-ideal cases now tested (#279); the whole-row lifecycle is not judged | met: its own buffers | part | part | `integration_mhd_composition_tiled_memory_ideal` | #178, #208, #279, #331 | no | 3 |
| `MHD-MP03` | met | label overflow and long regrid run untested | counted labels only | part | part | `integration_global_step_gas_retry_mhd_mpi_np4` | #213 | no | 4 |
| `MHD-MP05` | met | not measured beyond the tiled cases | met: its own buffers | part | part | `integration_mhd_composition_tiled_memory_ideal` | #178 | no | 3 |
| `RBA-K02` | met | fresh radiation state moved before the vote | part: the AGN batch is reserved (#366); other users of the transaction batch are not checked | part | part | `unit_source_transaction` | #175, #181, #214, #366 | no | 4 |
| `RBA-K04` | met | no checkpoint round trip of a populated vector-disk block | not shown | part | part | `integration_bh_engine_interval` | #174 | no | 4 |
| `RBA-K05` | met | met: seeding from a parameter file with AMR, a rejected step, restart, `chui run --resume`, snapshot readback and 1, 2 and 4 ranks (#373) | met: the halo finder and the staged tables and scheduler copy of seeding are reserved, with collective refusal (#373) | met | met: #373 | `integration_lifecycle_bh_seeding_mpi_np4`, `integration_bh_seeding_command_resume_mpi_np4`, `integration_bh_seed_occupancy` | #220, #303, #373 | yes | 0 |
| `RBA-K03` | met | met: torque and suppressed supply from a parameter file with AMR, a rejected step, restart, `chui run --resume`, snapshot readback and 1, 2 and 4 ranks (#377); the torque resolution study of specification section 9 is validation and stays with the owner | met: the supply arrays grow with black holes and ranks, not cells, and rest on the safety reserve (review of #377) | met | met: #377 | `unit_bh_agn_numerics`, `integration_lifecycle_bh_torque_mpi_np4`, `integration_lifecycle_bh_suppressed_mpi_np4`, `integration_bh_torque_command_resume_mpi_np4`, `integration_bh_suppressed_command_resume_mpi_np4` | #377 | yes | 0 |
| `RBA-K06` | met | gas drag and friction timestep limit missing | not shown | part | part | `integration_rt_distributed_halo_mpi_np4` | #220 | no | 4 |
| `RBA-K07` | met | tidal context not evaluated | not shown | part | part | `integration_rt_distributed_halo_mpi_np4` | #174, #220 | no | 4 |
| `RBA-K08` | met | met: the four channels from a parameter file with AMR, a retried step, restart, `chui run --resume`, snapshot readback, overlapping supports and 1, 2 and 4 ranks (#366; the snapshot does not carry the module restart sidecars) | met: recipient entries and rows, which grow with the gas, are reserved (#366); the other black hole arrays rest on the safety reserve, none shown above 1% of peak and none measured at size | met | met: third review of #366 | `unit_rt_bh_agn_pass02`, `integration_bh_support_exchange_memory_mpi_np4`, `integration_bh_engine_interval`, `integration_lifecycle_agn_mpi_np4`, `integration_agn_channels_command_resume_mpi_np4`, `integration_agn_overlap_command_resume_mpi_np4` | #214, #271, #284, #289, #303, #366 | yes | 0 |
| `RBA-K10` | met | met: refined support with split gas and resume through `chui` on 1, 2 and 4 ranks (#310), per-source history written each accepted step, none on a rejected one (#330; tracer distribution left out by the owner, 31 December) | met: its own memory, the refinement queue and forced rows (#299, #302, #309) | met | met | `unit_rt_bh_agn_pass03`, `integration_bh_engine_interval`, `integration_rt_distributed_halo_mpi_np4`, `integration_agn_split_support_mpi_np4`, `integration_agn_split_command_resume_mpi_np4` | #185, #294, #299, #302, #303, #309, #310, #330 | yes | 0 |
| `RBA-K11` | met | grey row-order path untested | not shown | part | part | `unit_rt_photochemistry_runtime`, `unit_rmhd_integration` | #194, #199 | no | 4 |
| `RBA-K12` | partial | no RMHD deck runs | not shown | part | part | `unit_rt_bh_agn_pass02` | #182 | no | 5 |
| `RBA-K13` | partial | MHD refused (C7); no run with an empty rank | stage lanes admitted | part | part | `unit_rt_photochemistry_runtime`, `integration_rt_ionization_workflow_mpi_np4`, `integration_rt_ionization_front_mpi_np4`, `unit_radiation_core`, `integration_rt_dense_front_n1000_mpi_np4` | #175, #184, #218, #245, #255 | no | 5 |
| `RBA-K14` | partial | AMR regrid, retry, stellar resume and 4 ranks untested; both source types in one run refused (C13) | table loaders not admitted | part | part | `unit_rt_source_tables`, `integration_rt_source_tables_run_mpi_np2` | #245, #253 | no | 5 |
| `RBA-K18` | met | whole row not shown | not shown | part | part | `integration_rt_distributed_halo_mpi_np4` | #185, #194 | no | 4 |
| `RBA-K20` | partial | whole row not shown | EXP-I04 open | part | part | `unit_memory_governor_best_effort` | #210 | no | 5 |
| `RBA-K22` | met | no populated black hole restart round trip in #174 | not shown | part | part | `integration_bh_engine_interval` | #174 | no | 4 |
| `RBA-K23` | partial | thick state missing | not shown | part | part | `integration_bh_engine_interval` | #174 | no | 5 |
| `RBA-K24` | partial | no parameter-file run of the jet | not shown | part | part | `integration_bh_engine_interval` | #174 | no | 5 |
| `RBA-K25` | partial | recoil off | not shown | part | part | `integration_bh_engine_interval` | #174 | no | 5 |
| `EXP-S01` | met | consumer proof for cosmic rays missing | not shown | part | part | `unit_thermochemistry_backends` | #172, #179 | no | 4 |
| `EXP-S02` | partial | CMB data and constants missing | not shown | part | part | `unit_spectral_data` | #172, #179 | no | 5 |
| `EXP-S03-a` | met: `chui run` on a parameter file (#347) | met: AMR, 1, 2 and 4 ranks, `chui run --resume` bit-identical, FITS readback; rejected step checked for SZ and dispersion, forest and HI retry judged not needed by the reviewer (observables never change matter state, shared publication path); lightcone shells are `EXP-S03-b` (#347) | met: geometry, candidate list, segment lists, samples and the 21 cm table in the memory plans (#347) | met | met: whole-row review of #347 | `unit_lightcone_geometry`, `integration_distributed_rays_mpi_np4`, `integration_lifecycle_observables`, `integration_observables_command_resume_mpi_np4` | #173, #183, #190, #273, #276, #347 | yes | 0 |
| `EXP-S03-b` | hierarchical steps refused | MHD with AMR regrid not run through the workflow | met: its own buffers | part | part | `integration_lightcone_mpi_np4` | #216, #231, #236 | no | 4 |
| `EXP-N01` | met | CLASS comparison not run | not shown | no test added by a merged PR | part | `unit_cosmological_background` (not changed by #172) | #172 | no | 4 |
| `EXP-N02` | partial | phase sampling open | not shown | part | part | `unit_spectral_data` | #172 | no | 5 |
| `EXP-N03` | met | no registered end-to-end or multi-rank zoom test; refined MHD on one rank; CLASS gate not run | not shown | part | part | `unit_neutrino_methods`, `integration_reference_workflow_distributed_treepm_mpi_two_rank`, `unit_neutrino_methods_mhd_amr` | #221, #248 | no | 4 |
| `EXP-N05-a` | partial | transfer_ratio spectra covered by a unit test only | not shown | part | part | `unit_neutrino_methods` | #221, #248 | no | 5 |
| `EXP-R01` | partial | MHD refused (C7); coarse-fine first-order path untested (C13) | stage lanes admitted | part | part | `unit_rt_photochemistry_runtime`, `unit_radiation_core`, `integration_rt_dense_front_n1000_mpi_np4` | #218, #245, #255 | no | 5 |
| `EXP-R02-a` | partial | real runs cover collisional ionization and a black hole source only in part (C13) | not shown | part | part | `unit_rt_photochemistry_runtime`, `integration_rt_ionization_workflow_mpi_np4`, `unit_radiation_core`, `integration_rt_dense_front_n1000_mpi_np4` | #175, #181, #184, #245, #255 | no | 5 |
| `EXP-I05` | partial | not every shipped deck runs | not shown | part | part | `integration_config_examples`, `python_monofonic_ics` | #180, #198, #204 | no | 5 |
| `MHD-21B` | met | part: derefinement, dust, ladder and feedback cases passed on 1, 2 and 4 ranks (#279), the derefinement restart and hydro cases pass again with #322 (run at `90c47a3c`); face fluxes differ by round-off after restart on 2 and 4 ranks; no real coefficient table | met: its own memory, the equilibrium closure solver and table (#279) | part | part | `integration_mhd_composition_chemistry_lifecycle_mpi_np4`, `unit_equilibrium_particle_closure` | #222, #279 | no | 3 |
| `BAR-F01` | not shown | no registered test on several ranks | per-source scratch not admitted | part | part | `unit_stellar_population_feedback` | #229 | no | 5 |
| `EXP-N04` | met | no run with AMR gas; no rejected step with gas | not shown for every new buffer | part | part | `integration_initial_condition_manifest_runtime`, `integration_neutrino_particles_runtime_mpi_np4` | #232 | no | 4 |
| `EXP-N05-b` | met | no run with AMR gas | not shown for every new buffer | part | part | `integration_neutrino_particles_runtime_mpi_np4`, `unit_neutrino_methods` | #232 | no | 4 |
| `EXP-CR01` | refused at startup | no run calls the loss function; no lifecycle | not shown | part | part | `unit_cosmic_ray_transport` | #244, #278 | no | 5 |
| `EXP-CR03` | refused at startup | no lifecycle | 24 B per cell outside admission | part | part | `unit_cosmic_ray_transport` | #228, #234 | no | 5 |
| `EXP-CR04-b` | refused at startup | no lifecycle | not shown | part | part | `unit_cosmic_ray_transport` | #228 | no | 5 |
| `EXP-I04` | no run refuses at a small limit for the AGN buffer | not shown | several buffers not admitted | part | part | `unit_composition_transport`, `unit_observables_kernels`, `integration_mhd_output_set_mpi_np4` | #241, #247 | no | 5 |

## Condition table: the other requirements

One row for each requirement that has no row in the table above, judged on 29 December 2026 from the code and the
registered tests at `3bbe39e8`. **Needs** is the first thing in the way:

- **code:** something the requirement asks for is not in the program (not wired into a run, refused, or a missing part).
- **proof:** the program has it; a test of the whole requirement, its lifecycle, its memory admission or its review is
  missing.
- **data:** it cannot be proven here without an outside table, reference solution or hardware.

**Lacks** counts the conditions that are not met, out of five. `part` counts as not met. `not shown` means no
registered test or review was found that shows it, not that it was tried and failed. No row has a review of the whole
requirement yet, so none lacks fewer than one. No row names its test, so a `part` in the test column cannot be
checked from this table. Restart is checked through the resume option of `chui` (#264; owner, 29 December 2026).

| ID | Needs | Lacks | 1 Reachable | 2 Lifecycle | 3 Memory first | 4 Test passes | 5 Review | What is missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BAR-H01` | code | 5 | part: a run is not shown to reach all the row asks | part: MUSCL-Hancock and CTU cases pass AMR, ranks, a rejected step, restart and readback (#275), and a three-level case passes on 1, 2 and 4 ranks (#288); HLLE fallback not exercised | part: AMR flux register lists and composition face records reserved (#269, #270); startup sort scratch, deferred and outbound flux register lists, magnetic face records and shared state are not | part | no | Signed x, y, z smooth convergence at a other than 1 (audit F1); oblique shock, AMR and positivity qualification; passive flux on the HLLE fallback (F3); startup sort scratch admission; four-mode lifecycle; a parameter-file run at `amr_max_level = 2` still differs between 1 and 2 ranks, and a one-digit change in velocity on one rank gives a change of the same size (#287, #288); CTU is a simplified two-solve transport, not shown to meet "unsplit CTU" |
| `BAR-C02` | data | 5 | part: a run is not shown to reach all the row asks | not shown | not shown | part | no | Ion rate table not in the repository and unverified; no metal photo-rates or low-temperature recombination; stiff convergence over the declared range; lifecycle |
| `BAR-C04` | code | 4 | met | not shown | not shown | part | no | Shadow replay of mixed ISM ghosts keeps the step-start pressure (A7); no change to committed state and bounded cost shown; rank layouts and stepping modes |
| `BAR-I02` | proof | 4 | met | not shown | not shown | part | no | Production, advection, transfer and dissipation budget; refine and derefine response; closure calibration |
| `BAR-S02` | data | 4 | met | not shown | not shown | part | no | Licensed, reproducible mass and metallicity yield tables, type Ia included; event chronology over restart; age zero at birth (audit F5) |
| `BAR-F02` | data | 4 | met | not shown | not shown | part | no | Chabrier-consistent multi-metallicity wind table; no budget counted twice and no invented event time |
| `BAR-A03` | proof | 4 | met | not shown | not shown | part | no | Every indicator family, the mandatory refusal and unit consistency shown; error at fixed resources |
| `BAR-T02` | code | 5 | part | not shown | not shown | part | no | Hierarchical steps for gas runs are not in the program (A12); accuracy against cost and stochastic-event separation |
| `BAR-M02` | code | 4 | met | not shown | not shown | none | no | No OpenMP in hydro or physics kernels; scalar, SIMD, OpenMP and MPI equivalence; work-aware balance; rank or node load, communication and scaling measurements |
| `BAR-V01` | code | 5 | part | not shown | not shown | part | no | Each of the four modes end to end on CPU with restart and MPI, with its own evidence (v10 section 6) |
| `BAR-V02` | proof | 4 | met | not shown | not shown | part | no | Adaptive against fixed reference comparisons; local estimators not presented as global error; negative results reportable |
| `MHD-G01` | proof | 4 | met | not shown | not shown | part | no | Same analytic order at least 1.8 with zero field, and legacy-off regressions |
| `MHD-G02` | proof | 4 | met | not shown | not shown | part | no | Open, reflective and nested AMR cases across ranks |
| `MHD-G03` | proof | 4 | met | not shown | not shown | part | no | 1,000 accepted dynamic AMR and MPI intervals |
| `MHD-G04` | proof | 4 | met | not shown | not shown | part | no | Total budgets with sources subtracted, to 1e-9 |
| `MHD-G05` | code | 4 | met | not shown | not shown | part | no | Floor energy and fallback fraction measured over the decks; B10 test 1 fails |
| `MHD-G06` | proof | 4 | met | not shown | not shown | part | no | Evolved run compared over 1, 2 and 4 ranks and restart |
| `MHD-G07` | proof | 4 | met | not shown | not shown | part | no | Ratio-2 cycles with real derefinement and failure before authority |
| `MHD-G08` | proof | 4 | met | not shown | not shown | part | no | Evolved round trip through snapshot and restart |
| `MHD-G09` | proof | 4 | met | not shown | not shown | part | no | Ceiling and zero arrays when off, over a whole run |
| `MHD-I01` | proof | 4 | met | not shown | not shown | part | no | 32, 64 and 128 cells per wavelength, axial and oblique, order at least 1.8 |
| `MHD-I02` | proof | 4 | met | not shown | not shown | none | no | Fast, slow and entropy eigenmode tests are not written |
| `MHD-I03` | data | 4 | met | not shown | not shown | part | no | Independent high-resolution Brio-Wu reference |
| `MHD-I04` | proof | 4 | met | not shown | not shown | none | no | Orszag-Tang energy, shape and spectra convergence |
| `MHD-I05` | proof | 4 | met | not shown | not shown | part | no | Translating loop, out-of-plane field and Galilean error |
| `MHD-I06` | proof | 4 | met | not shown | not shown | part | no | Rotor, blast and current sheet positivity and conservation |
| `MHD-I07` | data | 4 | met | not shown | not shown | none | no | Dynamo comparison across resolutions and codes |
| `MHD-I08` | proof | 4 | met | not shown | not shown | part | no | Shock and loop through real AMR and MPI boundaries |
| `MHD-I09` | proof | 4 | met | not shown | not shown | part | no | Comoving invariance to 1e-12 and both scaling laws in one test |
| `MHD-I10` | data | 4 | met | not shown | not shown | none | no | Independent reference for cosmological waves with gravity |
| `MHD-N01` | proof | 4 | met | not shown | not shown | part | no | Ohmic decay within 1% at 128 with its order |
| `MHD-N02` | proof | 4 | met | not shown | not shown | none | no | Ambipolar wave and C-shock tests are not written |
| `MHD-N03` | proof | 4 | met | not shown | not shown | part | no | Whistler phase at 128, convergence and sign reversal |
| `MHD-N04` | proof | 4 | met | not shown | not shown | part | no | Hall-only energy residual to 1e-9 |
| `MHD-N05` | data | 4 | met | not shown | not shown | none | no | Real coefficient tables; the table reader exists |
| `MHD-N06` | code | 4 | met | not shown | not shown | none | no | The manufactured solution needs a forcing interface (#192) |
| `MHD-N07` | proof | 4 | met | not shown | not shown | part | no | RKL2 against explicit at matched accuracy |
| `MHD-N08` | data | 4 | met | not shown | not shown | none | no | Independent comparator for magnetised collapse |
| `MHD-MP01` | proof | 4 | met | not shown | not shown | none | no | Owned face and edge bytes not measured against geometry |
| `MHD-MP04` | data | 4 | met | not shown | not shown | none | no | Needs a 48 GiB workstation; this machine has 16 GB |
| `MHD-MP06` | proof | 4 | met | not shown | not shown | part | no | Real coarsening and shared node stress |
| `MHD-MP07` | proof | 4 | met | not shown | not shown | none | no | No comparison with the pre-MHD baseline for memory and time |
| `MHD-MP08` | proof | 4 | met | not shown | not shown | part | no | Staging measured on a real run with metadata |
| `MHD-MP09` | proof | 4 | met | not shown | not shown | part | no | Full plateau probe at 16, 32 and 64 cubed |
| `MHD-MP10` | data | 4 | met | not shown | not shown | none | no | No GPU here |
| `MHD-MP11` | proof | 4 | met | not shown | not shown | none | no | No campaign enforces a finite hard limit |
| `MHD-MP12` | proof | 4 | met | not shown | not shown | part | no | Process and node high water and untracked bytes reported |
| `MHD-BP01` | data | 5 | no | not shown | not shown | part | no | Matched external reference run |
| `MHD-BP02` | code | 5 | no | not shown | not shown | none | no | The benchmark reports it as not evaluated |
| `MHD-BP03` | code | 5 | no | not shown | not shown | none | no | The benchmark reports it as not evaluated |
| `MHD-BP04` | code | 5 | no | not shown | not shown | part | no | The benchmark has no AMR reflux path |
| `MHD-BP05` | data | 5 | no | not shown | not shown | part | no | Matched external reference run |
| `MHD-BP06` | code | 5 | no | not shown | not shown | none | no | The benchmark reports it as not evaluated |
| `MHD-BP07` | code | 5 | no | not shown | not shown | none | no | The benchmark reports it as not evaluated; real tables also needed |
| `MHD-BP08` | code | 5 | no | not shown | not shown | none | no | The benchmark reports it as not evaluated |
| `MHD-BP09` | code | 5 | no | not shown | not shown | none | no | The benchmark reports it as not evaluated |
| `MHD-BP10` | code | 5 | no | not shown | not shown | none | no | The benchmark is a memory model only, with no process memory reading |
| `RBA-K01` | code | 5 | part | not shown | not shown | part | no | No admitted capability matrix over output, backend and cross products |
| `RBA-K09` | proof | 4 | met | not shown | not shown | part | no | Once-only radiant budget, frame and spectrum closure, memory |
| `RBA-K15` | code | 5 | part | not shown | not shown | part | no | Cosmological redshift and expansion energy ledger is not complete |
| `RBA-K16` | code | 5 | part | not shown | not shown | part | no | Reduced light speed runs on the isolated grey case only |
| `RBA-K17` | code | 5 | part | not shown | not shown | part | no | The coupling order is first order, not symmetric (C7) |
| `RBA-K19` | code | 5 | part | not shown | not shown | part | no | Radiation science output is refused in collective single-file mode; black hole catalogue |
| `RBA-K21` | code | 5 | refused | not shown | not shown | none | no | Resolved inward supply is refused |
| `RBA-K26` | code | 5 | no | not shown | not shown | none | no | Delayed binaries are not written |
| `RBA-K27` | code | 5 | no | not shown | not shown | none | no | Alternative seeds are not written; thresholds also needed |
| `RBA-K28` | code | 5 | refused | not shown | not shown | part | no | Magnetic jets are refused |
| `RBA-K29` | code | 5 | refused | not shown | not shown | part | no | Resolved nozzle is refused |
| `RBA-K30` | code | 5 | part | not shown | not shown | part | no | Refinement criteria and thresholds are missing |
| `RBA-K31` | code | 5 | no | not shown | not shown | part | no | Direct rays are a kernel, not wired into a run |
| `RBA-K32` | code | 5 | no | not shown | not shown | part | no | Variable Eddington tensor is a kernel, not wired into a run |
| `RBA-K33` | code | 5 | no | not shown | not shown | part | no | Monte Carlo is a kernel, with no driver or output |
| `RBA-K34` | code | 5 | refused | not shown | not shown | none | no | Hard AGN X-rays are refused; tables also needed |
| `RBA-K35` | code | 5 | refused | not shown | not shown | none | no | UV, IR and dust are refused; tables also needed |
| `RBA-K36` | code | 5 | no | not shown | not shown | none | no | No GPU radiation module, and no GPU here |
| `RBA-K37` | code | 5 | refused | not shown | not shown | none | no | Non-ideal RMHD is refused (C10) |
| `RBA-K38` | code | 5 | refused | not shown | not shown | none | no | Combined recursive stepping is refused (B8, C10) |
| `RBA-K39` | code | 5 | refused | not shown | not shown | none | no | Cosmological reduced light speed is refused (C10) |
| `EXP-F01` | proof | 4 | met | not shown | not shown | part | no | Halo and reflux admission, AMR, ranks and retry shown together |
| `EXP-F02` | code | 5 | part | not shown | not shown | part | no | Refused with MHD and with both source types in one run |
| `EXP-F03` | code | 5 | part | not shown | not shown | part | no | Combined RT and MHD stepping is missing (C7) |
| `EXP-F04` | code | 5 | part | not shown | not shown | part | no | Radiation science output is refused in collective single-file mode |
| `EXP-R02-b` | code | 5 | no | not shown | not shown | none | no | No FUV to hard X-ray providers; tables also needed |
| `EXP-R03` | code | 5 | no | not shown | not shown | part | no | VET, ordinates and FLD are kernels, not wired into a run |
| `EXP-R04` | code | 5 | no | not shown | not shown | part | no | Causal rays are a kernel, not wired into a run |
| `EXP-R05` | code | 5 | no | not shown | not shown | part | no | Monte Carlo is a kernel, not wired into a run |
| `EXP-CR02-a` | code | 5 | refused | not shown | not shown | part | no | Cosmic-ray runs are refused: no transport stage (D3); #278 added non-negative diffusion with retries, the grey keys and unit conversion, still refused; #285 made the diffusion retry rank-common and added cosmic-ray pressure to the fast speed, which the stepper does not fill yet; #295 carries cosmic-ray energy through the MHD step and #301 applies its pressure force and work, still with no deck able to switch it on |
| `EXP-CR02-b` | code | 5 | refused | not shown | not shown | part | no | Cosmic-ray runs are refused: no diffusion solver stage (D4) |
| `EXP-CR04-a` | code | 5 | no | not shown | not shown | part | no | Spectrum state is not in the run |
| `EXP-CR05-a` | code | 5 | refused | not shown | not shown | none | no | Cosmic-ray sources are not wired (D3); grey keys added (#278), still refused |
| `EXP-CR05-b` | code | 5 | refused | not shown | not shown | none | no | Secondaries and gamma rays not written; data sets also needed |
| `EXP-CR06` | code | 5 | no | not shown | not shown | part | no | Electron ageing is a kernel with no gas field |
| `EXP-CR07-a` | code | 5 | refused | not shown | not shown | none | no | No cosmic-ray state in AMR or restart (D3); restart number 29 reserved, state not written; an optional energy lane exists that the stepper refuses (#285); #295 moves the energy lane across ranks, levels and patch transfers, still not in restart or output |
| `EXP-CR07-b` | code | 5 | no | not shown | not shown | none | no | No spectral AMR and MPI lifecycle (D4) |
| `EXP-L01` | code | 5 | part | not shown | not shown | part | no | The 3-D flux statistic is not in the run |
| `EXP-L02` | code | 5 | no | not shown | not shown | part | no | Resonant Lyman-alpha is a kernel, not wired into a run |
| `EXP-L03` | code | 5 | no | not shown | not shown | part | no | Scattering rates are not coupled to the run |
| `EXP-C01` | code | 5 | no | not shown | not shown | part | no | Primary CMB is a kernel only: no run produces it |
| `EXP-C02-a` | code | 5 | no | not shown | not shown | part | no | Lens planes and Born are a kernel only: no run produces them |
| `EXP-C02-b` | code | 5 | no | not shown | not shown | part | no | Multi-plane ray shooting is a kernel only |
| `EXP-C03-a` | code | 5 | part | not shown | not shown | part | no | SZ maps are written; ISW is a kernel only |
| `EXP-C03-b` | code | 5 | refused | not shown | not shown | none | no | Relativistic tSZ is not written |
| `EXP-RA01` | code | 5 | part | not shown | not shown | part | no | Lyman-alpha colour coupling is not in the run |
| `EXP-RA02` | code | 5 | no | not shown | not shown | none | no | Cosmic-dawn coupling is not written |
| `EXP-RA03-a` | code | 5 | no | not shown | not shown | part | no | Free-free, synchrotron and Faraday are kernels only: no run produces them |
| `EXP-RA03-b` | code | 5 | no | not shown | not shown | part | no | Line providers are missing |
| `EXP-RA04` | code | 5 | no | not shown | not shown | part | no | Polarized integration is a matrix step, not a ray product |
| `EXP-RA05-a` | code | 5 | part | not shown | not shown | part | no | Dispersion maps are written; rotation measure is not |
| `EXP-RA05-b` | code | 5 | no | not shown | not shown | none | no | FRB and advanced radio products are not written |
| `EXP-O01` | code | 5 | part | not shown | not shown | part | no | No standalone sky input; world coordinates for sky and Stokes incomplete |
| `EXP-O02` | code | 5 | part | not shown | not shown | part | no | General polarized skies, calibration and measured beams are missing |
| `EXP-O03` | code | 5 | refused | not shown | not shown | none | no | Accelerated visibilities are refused |
| `EXP-O04` | code | 5 | no | not shown | not shown | none | no | UVH5 and Measurement Set writers are not written |
| `EXP-I01` | code | 5 | part | not shown | not shown | part | no | No single epoch and rollback authority across RT, AGN and MHD (C7) |
| `EXP-I02` | code | 5 | part | not shown | not shown | part | no | Guards still refuse required combinations |
| `EXP-I03` | code | 5 | part | not shown | not shown | part | no | No cosmic-ray or packet state to migrate and save |
| `EXP-I06` | proof | 4 | met | not shown | not shown | none | no | Ledgers and capability documents are not current |

### What v10 asks of the `BAR-` rows

The `BAR-` requirements are defined by the owner's v10 route (`chui_final_implementation_route_consolidation_v10`,
not committed here), checked on 29 December 2026. For every row, "lifecycle" includes: refine and derefine with
recursive subcycling where the row touches gas, MPI, collective reject and retry, restart, output, and a CPU-only run
in each mode that uses the row (v10 sections 6 and 9.1). Budgets close to stated, problem-specific tolerances. Memory
admission covers the whole node across ranks and the old and new state together (sections 5.2 and 9.1). Rows v10 marks
**research** must work, but need not beat the reference.

| ID | What v10 asks beyond that |
| --- | --- |
| `BAR-H01` | MUSCL-Hancock and CTU, PPM and linear, HLLC with HLLE fallback; multi-axis, positivity, convergence, passive fields, CPU performance; audit F1 and F3; oblique shocks, AMR and a check of each valid combination |
| `BAR-H02` | Dual energy, equation of state and comoving flux and step limit; a sweep over Mach number and regime; one pressure and energy authority; audit risk: high-Mach subtraction of kinetic from total energy |
| `BAR-C01` | Non-equilibrium light species, tabulated element cooling consistent with free electrons, cold gas heating and shielding; reference rates, equilibrium and transient histories; audit F2; audit risks: cooling row mapping to canonical cells, double cooling in finite ISM relaxation |
| `BAR-C02` | Equilibrium, analytic and detailed non-equilibrium references with selected metal ions and molecules; exact network inventory and accuracy; stiff trajectory convergence over the declared range |
| `BAR-C03` | Research. Conservative, hysteretic switching; never by temperature alone |
| `BAR-C04` | Research. Sampled references that do not change the run, at bounded cost |
| `BAR-I01` | Separate effective and resolved regimes; no double cooling or pressure support; audit F7; audit risks: effective EOS table limits and derivatives, double cooling in finite relaxation |
| `BAR-I02` | Research. Optional turbulent energy reservoir and mixing |
| `BAR-S01` | Eligibility across patches, levels and ranks; conservative stochastic births; independent of layout; durable birth time; audit risk: gradients at patch, coarse/fine, periodic and rank borders |
| `BAR-S02` | Returns and yields by mass, age and metallicity, event timeline, optional associations (research) |
| `BAR-F01` | Mechanical supernova deposit with mass, vector momentum, energy and metals; resolution and MPI tests; audit F4; separate thermal and stochastic options, never added together |
| `BAR-F02` | Winds and pre-supernova channels; refinement ahead of events (research) |
| `BAR-D01` | Element inventories, diffusion, live dust and molecules; partition across patches, levels and ranks |
| `BAR-A01` | A production run that really refines and derefines; audit F6; conservative prolong, restrict, reflux and migration |
| `BAR-A02` | General distributed recursive subcycling and a synchronized reference; audit F6; gravity synchronization |
| `BAR-A03` | Jeans, shock, cooling, chemistry, feedback and force resolution indicators; mandatory ones outrank optional; consistent units and dimensions |
| `BAR-A04` | Research. Same physics at a fixed budget |
| `BAR-G01` | Consistent force accuracy on every enabled level, with a correction where tests require it |
| `BAR-T01` | One time authority, Strang reference, full-interval stiff integration, event order; coupled convergence |
| `BAR-T02` | Recursive multirate particles, levels and sources; MPI synchronization |
| `BAR-M01` | One canonical state; node-wide reservations; actual capacities and resident memory |
| `BAR-M02` | CPU for all mandatory science; GPU optional |
| `BAR-V01` | Ledgers, complete mode tests, reproducible restart and provenance |
| `BAR-V02` | Research. Error and resource coordination with validated comparisons |

## Closed by PR #169 (`2d3f359`)

The audits read `6eee1a5`. PR #169 fixed two defects inside `BAR-B01` and `MHD-C20-03`: the crash after derefinement
and the missed gravity kick for cells created by refinement. It had single-process tests only and closed no row. PR #177
(A1) has since proved the fix on 1, 2 and 4 ranks and across restart, and PR #187 (A2) added gas-step rollback.

## Baryonic families (24)

From `bar_baryonic_audit_20261223.md` section 3. The plan places orders by finding (`BAR-B01` to `B08`); the family assignments are mine.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `BAR-H01` | Godunov hydrodynamics | A11 | yes | partial | not mapped | no | no |
| `BAR-H02` | Dual energy and EOS (`B03`) | A5, A11 | partial | yes | partial | no | no |
| `BAR-C01` | Hybrid chemistry (`B02`, `B04`, `B08`; rate data) | A3, A7, A11 | yes | yes | partial | no | no |
| `BAR-C02` | Fixed reference chemistry (rate data) | A3, A11 | yes | partial | not mapped | no | no |
| `BAR-C03` | Adaptive chemistry (`B06`) | A6 | yes | yes | partial | no | no |
| `BAR-C04` | Shadow chemistry and hydro | A6 | yes | yes | not mapped | no | no |
| `BAR-I01` | Effective and resolved ISM (`B03`) | A5 | partial | yes | partial | no | no |
| `BAR-I02` | Subgrid turbulence | A11 | yes | yes | not mapped | no | no |
| `BAR-S01` | Star formation (`B01`, `B02`) | A1, A2, A11 | yes | yes | partial | no | no |
| `BAR-S02` | Stellar populations (yield tables) | A7, A11 | partial | yes | not mapped | no | no |
| `BAR-F01` | Supernovae (`B01`, `B02`) | A2, A11 | yes | yes | partial | no | no |
| `BAR-F02` | Winds and pre-supernova (wind table) | A11 | partial | yes | not mapped | no | no |
| `BAR-D01` | Elements, dust and diffusion | A3, A7 | partial | yes | partial | no | no |
| `BAR-A01` | Automatic AMR (`B01`) | A1 | yes | partial | partial | no | no |
| `BAR-A02` | Recursive AMR | A2 | yes | yes | partial | no | no |
| `BAR-A03` | Physics-aware refinement indicators | A1, A11 | yes | yes | not mapped | no | no |
| `BAR-A04` | Predictive and cost-aware AMR (`B07`) | A7 | yes | yes | partial | no | no |
| `BAR-G01` | TreePM and KDK | A1, A2, A11 | yes | yes | partial | no | no |
| `BAR-T01` | Time authority (`B02`) | A2 | yes | partial | partial | no | no |
| `BAR-T02` | Multirate stepping, including hierarchical steps for gas runs (required, owner, 28 December 2026) | A1, A2, A12 | partial | partial | not mapped | no | no |
| `BAR-M01` | Memory governance (`B04`, `B05`) | A3 | partial | partial | partial | no | no |
| `BAR-M02` | CPU execution | A7 | yes | yes | not mapped | no | no |
| `BAR-V01` | Science and QA, four modes | A11 | partial | partial | not mapped | no | no |
| `BAR-V02` | Resource and error controller | A6, A11 | yes | yes | not mapped | no | no |

## MHD work items (10)

Residual defects and passes from `mhd_completion_audit_20261223.md`.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MHD-C20-01` | Restart set visible only after collective acceptance | C1 | yes | yes | partial | no | no |
| `MHD-C20-02` | Donor cap before donor allocation | B2 | yes | yes | partial | no | no |
| `MHD-C20-03` | Derefinement (PR #169) and gas-step rollback | A1, A2 | partial | partial | partial | no | no |
| `MHD-C20-04` | Verify magnetic output on readback | B2 | yes | yes | partial | no | no |
| `MHD-21A` | Tiled execution within 512 B per cell | B1 | partial | partial | partial | no | no |
| `MHD-21B` | Composition chemistry on the real pipeline | B3 | partial | partial | partial | no | no |
| `MHD-F1` | Anisotropic constrained transfer | B4 | partial | partial | partial | no | no |
| `MHD-F2` | Edge EMF and Riemann consistency | B5 | partial | yes | partial | no | no |
| `MHD-F3` | Non-ideal energy closure | B5 | partial | yes | partial | no | no |
| `MHD-F8` | Whole-step retry | A2 | partial | partial | partial | no | no |

**Order B5 (PRs #189 and #192).** `MHD-F2` and `MHD-F3` stay partial.

- `MHD-N06` was left out of B5 and moves to B7, by the owner's choice on 25 December 2026. The MHD stepper has no
  forcing interface, so B7 needs one, or another way to force a manufactured solution.
- Open under `MHD-F3`: the gravity and cooling work terms of the energy budget.

## MHD general, ideal and non-ideal gates (27)

All are `NOT_QUALIFIED` in the audit (section 7.1). `Tested` repeats its partial or incomplete verdict.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MHD-G01` | Zero-field invariant and hydro equivalence | B7 | partial | yes | partial | no | no |
| `MHD-G02` | Divergence with AMR and MPI | B7 | partial | yes | partial | no | no |
| `MHD-G03` | 1000 accepted AMR and MPI intervals | B7 | partial | yes | partial | no | no |
| `MHD-G04` | Periodic conservation | B7 | partial | yes | partial | no | no |
| `MHD-G05` | Floors and fallback rate | B7 | partial | yes | partial | no | no |
| `MHD-G06` | Rank and restart equivalence | B7 | partial | yes | partial | no | no |
| `MHD-G07` | Ratio-2 AMR cycles | B7 | partial | yes | partial | no | no |
| `MHD-G08` | Output and restart integrity | B7 | partial | yes | partial | no | no |
| `MHD-G09` | Bounded scratch and communication | B7 | partial | yes | partial | no | no |
| `MHD-I01` | Alfvén waves | B7 | partial | yes | partial | no | no |
| `MHD-I02` | Magnetosonic and entropy modes | B7 | partial | yes | no | no | no |
| `MHD-I03` | Brio–Wu | B7 | partial | yes | partial | no | no |
| `MHD-I04` | Orszag–Tang | B7 | partial | yes | no | no | no |
| `MHD-I05` | Field loop | B7 | partial | yes | partial | no | no |
| `MHD-I06` | Low-beta rotor, blast, current sheet | B7 | partial | yes | partial | no | no |
| `MHD-I07` | Turbulent dynamo | B7 | partial | yes | no | no | no |
| `MHD-I08` | Shock and loop through AMR and MPI boundaries | B7 | partial | yes | partial | no | no |
| `MHD-I09` | Comoving field invariance | B7 | partial | yes | partial | no | no |
| `MHD-I10` | Cosmological waves with gravity | B7 | partial | yes | no | no | no |
| `MHD-N01` | Ohmic decay | B7 | partial | yes | partial | no | no |
| `MHD-N02` | Ambipolar wave and C-shock | B7 | partial | yes | no | no | no |
| `MHD-N03` | Hall whistler | B7 | partial | yes | partial | no | no |
| `MHD-N04` | Hall-only energy | B7 | partial | yes | partial | no | no |
| `MHD-N05` | Variable coefficient tables | B7 | partial | yes | no | no | no |
| `MHD-N06` | Variable-coefficient manufactured solution | B7 | partial | yes | no | no | no |
| `MHD-N07` | RKL2 against explicit | B7 | partial | yes | partial | no | no |
| `MHD-N08` | Magnetised collapse | B7 | partial | yes | no | no | no |

## MHD performance gates (12)

Audit section 7.2: none is qualified. `MP10` applies only if the GPU tier is enabled.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MHD-MP01` | Face and edge capacity | B7 | partial | yes | no | no | no |
| `MHD-MP02` | 512 B per active cell | B1, B7 | partial | yes | partial | no | no |
| `MHD-MP03` | 64 MiB communication per rank | B7 | partial | yes | partial | no | no |
| `MHD-MP04` | Workstation memory ceiling | B7 | partial | yes | no | no | no |
| `MHD-MP05` | Growth over 100 intervals | B7 | partial | yes | partial | no | no |
| `MHD-MP06` | Old and new coexistence before mutation | B7 | partial | yes | partial | no | no |
| `MHD-MP07` | Zero cost when disabled | B7 | partial | yes | no | no | no |
| `MHD-MP08` | 8 MiB extra I/O staging | B7 | partial | yes | partial | no | no |
| `MHD-MP09` | Plateau under larger populations | B7 | partial | yes | partial | no | no |
| `MHD-MP10` | GPU memory and equivalence (conditional) | B7 | partial | yes | no | no | no |
| `MHD-MP11` | Finite hard limit in every campaign | B7 | partial | yes | no | no | no |
| `MHD-MP12` | High-water telemetry | B7 | partial | yes | partial | no | no |

## MHD workload gates (10)

Audit section 7.3: none qualifies. BP01, BP04 and BP05 are partial locally, BP10 is a model only, and the rest are not
evaluated.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MHD-BP01` | Alfvén 1D/3D order and time to accuracy | B7 | partial | no | partial | no | no |
| `MHD-BP02` | Brio–Wu and low-beta blast | B7 | no | no | no | no | no |
| `MHD-BP03` | Orszag–Tang and field loop dissipation | B7 | no | no | no | no | no |
| `MHD-BP04` | Tiled 128^3 with ratio-2 AMR halo and reflux | B7 | partial | no | partial | no | no |
| `MHD-BP05` | Ohmic explicit/RKL crossover | B7 | partial | no | partial | no | no |
| `MHD-BP06` | Stiff signed Hall whistler and refusal | B7 | no | no | no | no | no |
| `MHD-BP07` | Full ambipolar, Hall and Ohmic table cost and restart | B7 | no | no | no | no | no |
| `MHD-BP08` | Magnetized cloud collapse with AMR and sources | B7 | no | no | no | no | no |
| `MHD-BP09` | Magnetized cosmological 128^3 and zoom end to end | B7 | no | no | no | no | no |
| `MHD-BP10` | Allocation, regrid and migration memory stress | B7 | partial | no | no | no | no |

## Radiation, black hole, AGN and RMHD capabilities (39)

Audit section 3, in its order. `RBA-K` numbers are new; findings `RBA-F01` to `F10` are shown where they apply. Most order assignments are mine. Research-only items (GRRMHD, jet propagation, radial disk PDE, adaptive angular or frequency refinement) are outside the register.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `RBA-K01` | P0 typed config, legacy compatibility, units | Lead | partial | partial | not mapped | no | no |
| `RBA-K02` | P0 shared source transaction (`F05`, `F06`) | A4 | partial | yes | partial | no | no |
| `RBA-K03` | P0 Bondi, cold torque and suppressed supply | C6 | yes | yes | partial | no | no |
| `RBA-K04` | P0 instantaneous comparator and disk reservoir | C2 | partial | yes | partial | no | no |
| `RBA-K05` | P0 halo seeding | C6 | yes | yes | partial | no | no |
| `RBA-K06` | P0 orbit and unresolved friction | C6 | partial | yes | partial | no | no |
| `RBA-K07` | P0 bound-pair merger | C6 | partial | yes | partial | no | no |
| `RBA-K08` | P0 AGN thermal, kinetic, wind and jet | A4 | partial | yes | partial | no | no |
| `RBA-K09` | P0 AGN radiative channel | C3 | yes | yes | not mapped | no | no |
| `RBA-K10` | P0 AGN injection resolution (`F07`) | C4 | partial | yes | partial | no | no |
| `RBA-K11` | P0 M1 radiation | C7 | yes | yes | partial | no | no |
| `RBA-K12` | P0 grey RHD and ideal grey RMHD | C7 | partial | partial | partial | no | no |
| `RBA-K13` | P0 ionizing H and He (`F09`) | C5 | partial | partial | partial | no | no |
| `RBA-K14` | P0 stellar and AGN spectral coupling | C12 | partial | partial | partial | no | no |
| `RBA-K15` | P0 cosmological full light speed | C5 | partial | partial | not mapped | no | no |
| `RBA-K16` | P0 reduced light speed | C10 | partial | partial | not mapped | no | no |
| `RBA-K17` | P0 symmetric chronology | C7 | partial | partial | not mapped | no | no |
| `RBA-K18` | P0 AMR and migration | C7 | partial | yes | partial | no | no |
| `RBA-K19` | P0 restart and output (`F10`) | A10 | partial | partial | partial | no | no |
| `RBA-K20` | P0 OpenMP and memory governance | A3, C9 | partial | partial | partial | no | no |
| `RBA-K21` | P1 resolved inward supply | C8 | partial | refused | not mapped | no | no |
| `RBA-K22` | P1 vector disk and Kerr spin (`F01` to `F03`) | C2 | partial | yes | partial | no | no |
| `RBA-K23` | P1 thick, thin, slim disks (`F08`) | C2, C8 | partial | partial | partial | no | no |
| `RBA-K24` | P1 spin-powered jet (`F03`) | C2 | partial | partial | partial | no | no |
| `RBA-K25` | P1 merger remnant and recoil (`F04`) | C2, C8 | partial | partial | partial | no | no |
| `RBA-K26` | P1 delayed binaries | C8 | no | no | no | no | no |
| `RBA-K27` | P1 alternative physical seeds | C8 | no | no | no | no | no |
| `RBA-K28` | P1 CT magnetic jets | B6 | partial | refused | not mapped | no | no |
| `RBA-K29` | P1 resolved nozzle | C8 | partial | refused | not mapped | no | no |
| `RBA-K30` | P1 downstream AGN refinement | C4 | partial | partial | not mapped | no | no |
| `RBA-K31` | P1 adaptive direct rays | C9 | partial | no | not mapped | no | no |
| `RBA-K32` | P1 variable Eddington tensor | C9 | partial | no | not mapped | no | no |
| `RBA-K33` | P1 Monte Carlo reference | C9 | partial | no | not mapped | no | no |
| `RBA-K34` | P1 hard AGN X-rays | C9 | no | refused | no | no | no |
| `RBA-K35` | P1 UV, IR and dust | C9 | no | refused | no | no | no |
| `RBA-K36` | P1 GPU radiation and sources (blocked here: no GPU) | C9 | no | no | no | no | no |
| `RBA-K37` | Mandatory: non-ideal RMHD | C10 | no | refused | no | no | no |
| `RBA-K38` | Mandatory: combined recursive stepping | B8, C10 | no | refused | no | no | no |
| `RBA-K39` | Mandatory: cosmological reduced light speed | C10 | no | refused | no | no | no |

## Expanded physics (56)

Audit section 4. `A06-` findings are listed against their orders in `plan.md`.

| ID | Requirement | Order | Source written | Reachable | Tested | Validated | Perf. measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `EXP-F01` | P0 M1 interval, halos, reflux | C7 | partial | yes | partial | no | no |
| `EXP-F02` | P0 Photochemistry and source providers | C5 | partial | partial | not mapped | no | no |
| `EXP-F03` | P0 Remap, migration, CT, RT and MHD sync | C7 | partial | partial | partial | no | no |
| `EXP-F04` | P0 Radiation output and checkpoints | A10 | partial | partial | partial | no | no |
| `EXP-S01` | P0 One cosmological background | D2 | partial | yes | partial | no | no |
| `EXP-S02` | P0 Tables and data providers | D2 | partial | partial | partial | no | no |
| `EXP-S03-a` | P0 Distributed ray geometry | D1 | yes | yes | partial | no | no |
| `EXP-S03-b` | P1 Evolving lightcone | D5 | partial | partial | partial | no | no |
| `EXP-N01` | P0 Per-eigenstate neutrino background | D2 | yes | yes | partial | no | no |
| `EXP-N02` | P0 Species initial conditions | D2 | partial | partial | partial | no | no |
| `EXP-N03` | P0 Neutrino PM response | A8 | partial | yes | partial | no | no |
| `EXP-N04` | P1 Neutrino particles | A9 | partial | partial | partial | no | no |
| `EXP-N05-a` | P0 Species power spectra | A8 | partial | partial | partial | no | no |
| `EXP-N05-b` | P1 Particle diagnostics | A9 | partial | partial | partial | no | no |
| `EXP-R01` | P0 M1 with H and He coupling | C5 | partial | partial | partial | no | no |
| `EXP-R02-a` | P0 Ionizing photon accounting | C5 | partial | partial | partial | no | no |
| `EXP-R02-b` | P1 FUV to hard X-ray providers | C9 | no | no | no | no | no |
| `EXP-R03` | P1 VET, ordinates, FLD | C9 | partial | no | not mapped | no | no |
| `EXP-R04` | P1 Causal direct rays | C9 | partial | no | not mapped | no | no |
| `EXP-R05` | P1 Monte Carlo and scattering | C9 | partial | no | not mapped | no | no |
| `EXP-CR01` | P0 Grey cosmic-ray state | D3 | partial | refused | partial | no | no |
| `EXP-CR02-a` | P0 Field-aligned transport | D3 | partial | refused | no | no | no |
| `EXP-CR02-b` | P1 Anisotropic diffusion solver | D4 | partial | refused | no | no | no |
| `EXP-CR03` | P1 Two-moment runtime | D4 | partial | refused | partial | no | no |
| `EXP-CR04-a` | P0 Spectral momentum transport | D4 | partial | no | not mapped | no | no |
| `EXP-CR04-b` | P1 Spectral two-moment lifecycle | D4 | partial | no | partial | no | no |
| `EXP-CR05-a` | P0 SN, AGN and shock sources | D3 | partial | refused | no | no | no |
| `EXP-CR05-b` | P1 Secondaries and gamma rays | D4 | partial | refused | no | no | no |
| `EXP-CR06` | P1 Electron spectrum ageing | D4 | partial | no | not mapped | no | no |
| `EXP-CR07-a` | P0 CR state in AMR and restart | D3 | no | refused | no | no | no |
| `EXP-CR07-b` | P1 Spectral AMR and MPI lifecycle | D4 | no | no | no | no | no |
| `EXP-L01` | P0 Lyman-alpha sightlines | D6 | partial | partial | not mapped | no | no |
| `EXP-L02` | P1 Resonant Lyman-alpha | D6 | partial | no | not mapped | no | no |
| `EXP-L03` | P1 Scattering rates and coupling | D6 | partial | no | not mapped | no | no |
| `EXP-C01` | P0 Primary CMB | D6 | partial | no | not mapped | no | no |
| `EXP-C02-a` | P0 Lens planes and Born reference | D6 | partial | no | not mapped | no | no |
| `EXP-C02-b` | P1 Multi-plane ray shooting | D6 | partial | no | not mapped | no | no |
| `EXP-C03-a` | P0 SZ and ISW | D6 | partial | partial | not mapped | no | no |
| `EXP-C03-b` | P1 Relativistic tSZ | D6 | no | refused | no | no | no |
| `EXP-RA01` | P0 HI optical-depth cube | D7 | partial | partial | not mapped | no | no |
| `EXP-RA02` | P1 Cosmic-dawn spin coupling | D7 | no | no | no | no | no |
| `EXP-RA03-a` | P0 Free-free, synchrotron, Faraday | D7 | partial | no | not mapped | no | no |
| `EXP-RA03-b` | P1 Synchrotron and recombination lines | D7 | partial | no | not mapped | no | no |
| `EXP-RA04` | P1 Polarized ray integration | D7 | partial | no | not mapped | no | no |
| `EXP-RA05-a` | P0 DM and RM maps | D7 | partial | partial | not mapped | no | no |
| `EXP-RA05-b` | P1 FRB and advanced radio products | D7 | no | no | no | no | no |
| `EXP-O01` | P0 FITS and spectral export | D8 | partial | partial | not mapped | no | no |
| `EXP-O02` | P1 Polarized visibilities and beams | D8 | partial | partial | not mapped | no | no |
| `EXP-O03` | P1 Accelerated visibilities | D8 | partial | refused | no | no | no |
| `EXP-O04` | P1 UVH5 and Measurement Set | D8 | no | no | no | no | no |
| `EXP-I01` | P0 Cross-module epoch and rollback | C7 | partial | partial | partial | no | no |
| `EXP-I02` | P0 Config, providers and guards | Lead | partial | partial | not mapped | no | no |
| `EXP-I03` | P0 Migration and persistence of new state | A10 | partial | partial | partial | no | no |
| `EXP-I04` | P0 Memory admission of full live set | A3 | partial | partial | partial | no | no |
| `EXP-I05` | P0 Example decks and integrated tests | Lead | partial | partial | partial | no | no |
| `EXP-I06` | P0 Build registration and capability docs | Lead | partial | yes | not mapped | no | no |

## Merged pull requests

Every pull request merged into `swarm/integration` up to `5007361f`. #196, #206, #224, #225, #235, #240, #246, #250, #252, #256, #257, #258, #262, #265, #266, #277, #290, #296, #298, #314, #315, #316, #339, #345, #351, #362 and #370 are this register's own updates. "Accepted" is the verdict of a separate review thread on
the merged change. For #170 to #205, open items and limits are in `docs/repair_open_issues.md` under the 2026-12-25 headings.
For the later pull requests, most are recorded only in their descriptions and in this table.
A row not listed here was not changed. The rows that are source complete are `MHD-C20-01`, `C20-02`, `C20-04`, `BAR-C03`, `RBA-K03`, `RBA-K05`, `RBA-K08`, `RBA-K10` and `EXP-S03-a`.

| PR | Order | Review | Rows | What the evidence shows |
| --- | --- | --- | --- | --- |
| #170 | Phase 0 | accepted | none | Register, baseline, contracts and two startup refusals |
| #171 | C1 | accepted | `MHD-C20-01` | Commit order fixed; faults injected on 1, 2 and 4 ranks. No multi-node filesystem |
| #172, #179 | D2 | accepted | `EXP-S01`, `S02`, `N01`, `N02` | Declared CMB temperature and table cosmology checks. All four stay as partial or yes as before |
| #173, #183, #190 | D1 | accepted | `EXP-S03-a` | Distributed rays through AMR leaves, any patch row order. Not validated, not measured |
| #174 | C2 | accepted | `RBA-K04`, `K07`, `K22` to `K25` | Disk, spin and merger ledgers close in tests. No `.param.txt` run with black holes on several ranks |
| #175, #181 | C3 | accepted | `RBA-K02`, `K13`, `EXP-R02-a` | Photon, species and energy ledgers (`F05`, ledger part of `F09`, `EXP-A06-01`, `A06-05`). Photoionization is still refused at startup |
| #176 | none | accepted on 28 December, after merge; its setup-guard fix is #233 | none | `python-debug` builds and passes at `fd82c21` |
| #177 | A1 | accepted | `BAR-A01`, `MHD-C20-03` | Every cell gets its kick on 1, 2 and 4 ranks, with restart, MHD on and off |
| #178 | B1 | accepted | `MHD-21A`, `MP02`, `MP05` | Tiled kernels meet 512 B as the code counts it. Composition buffers are not counted |
| #180 | none | accepted | `EXP-I05` | Some refused example decks now start. The BH/AGN cluster run holds no black hole |
| #182 | none | accepted | `RBA-K12` | The grey RHD reference deck completes |
| #185 | C4 | accepted | `RBA-K10` | AGN refinement finds every cell and keeps the target width (`F07`). `K30` unchanged |
| #186 | none | accepted | `BAR-D01` | Ghost exchange, metal diffusion and velocity gradient no longer assume x-fastest rows |
| #187 | A2 | accepted | `BAR-S01`, `T01` (`B02`); `MHD-F8`, `C20-03` | Rung-zero gas steps retry on 1, 2 and 4 ranks |
| #188 | A5 | accepted | `BAR-H02`, `I01` | Mixed ISM ghosts average donor pressures (`B03`, owner's choice) |
| #184 | none | accepted | `EXP-R02-a`, `RBA-K13` | Faint light is no longer refused: a per-cell species remainder is kept, restarted and migrated |
| #194, #199 | none | accepted | `RBA-K11`, `K18` | Coupled radiation places gas rows by cell centre; an RMHD test fixture it broke is corrected |
| #189, #192 | B5 | accepted | `MHD-F2`, `F3` | Heating diagnostic corrected; energy budget tests. Both rows stay partial |
| #193 | none | accepted | `BAR-A02` | AMR reflux divides by the scale factor; tested on 1, 2 and 4 ranks |
| #197, #201 | none | accepted | `BAR-A02`, `A04` | Subcycling and predictive refinement work with an empty rank and in periodic boxes with mixed levels |
| #198 | none | accepted | `EXP-I05` | monofonIC initial conditions for seven decks; not all of them run |
| #200 | none | accepted | `MHD-F1` | Magnetized refinement check and patch migration place cells by position |
| #191 | B4 | accepted | `MHD-F1` | Anisotropic interior prolongation weighted by squared widths. F1 stays partial |
| #195 | none | accepted | `BAR-G01` | Gas parent particles match their cells across ranks at step end |
| #202 | A2 follow-up | accepted | `MHD-F8`, `BAR-T01` | A retried step rebuilds the long-range mesh |
| #203 | none | accepted | `BAR-D01` | Open boundaries take inflow composition from the edge cell |
| #204 | none | accepted | `BAR-C01`, `EXP-I05` | H2 dissociation stays finite in hot gas; settings let more cosmological decks run |
| #205 | none | accepted | `BAR-A01` | Regrid no longer gives new gas cells the IDs of other particles |
| #207 | none | accepted | none | Ledger note on possible speed-ups; no code |
| #209 | none | accepted | none | Proposes order A12 (hierarchical time steps for gas runs). Not started |
| #210 | A3 | accepted | `BAR-M01`, `C01` (`B04`, `B05`); `RBA-K20` | Gas composition is admitted before allocation and refused on all ranks; node memory band is atomic. `EXP-I04` unchanged |
| #208 | B2 | accepted | `MHD-C20-02`, `C20-04` | Donor cap checked before allocation; magnetic output verified on readback; composition buffers under their own limit (owner's choice). Open then: the non-MHD AMR donor list and checkpoint manifest metadata (both reserved since) |
| #213 | B2 follow-up | accepted | `MHD-MP03` | Only MHD and composition traffic counts against the MHD communication budget. A new MHD communication label must be added to the list |
| #214 | A4 | accepted | `RBA-K02`, `K08` (`F06`, `EXP-A06-06`) | Source transactions publish as a group with no allocation after the vote. `K02` stays partial |
| #216 | D5 | accepted | `EXP-S03-b` | Evolving lightcone maps of y, optical depth, kSZ and dispersion measure. MHD and hierarchical steps are refused; no HEALPix. Full suite not run by the author |
| #221 | A8 | accepted | `EXP-N03`, `N05-a` (`EXP-A06-03`) | Unequal neutrino masses, species spectra, restart epoch check. Open: the CLASS 1% comparison was not run; zoom runs with neutrinos are refused; neutrino phase sampling |
| #220 | C6 | accepted | `RBA-K05` to `K07` | Seeding, friction and mergers on several ranks. Open: gas drag, friction timestep limit, recoil; the merger tidal context has no formula in the specification. `K03` has no torque rank test |
| #219 | none | accepted | `BAR-A01` | Composition check at regrid uses compensated sums, so large uniform regrids are no longer refused. Tolerance unchanged |
| #217 | A3 follow-up | accepted | `BAR-M01`, `C01` (`B04`) | The restart composition image is admitted before allocation |
| #215 | none | accepted | `BAR-H02` | Neighbour threshold for dual energy, default 0.003 (owner's choice), removes spurious heating. Results change |
| #211 | none | accepted | `BAR-C01` | Tighter ionized-hydrogen tolerance (owner's choice) ends the large divergence with stellar evolution. Some hot long-step cells still run out of substeps |
| #223 | none | accepted | `BAR-G01` | A rank without mesh planes no longer aborts a TreePM solve |
| #218 | C5 stage 1 | accepted | `RBA-K13`, `EXP-R01` | H and He chemistry, gas energy and photons are solved together. Production runs are unchanged and still refused; not tested on several ranks |
| #222 | B3 | accepted | `MHD-21B` | Table, adaptive and equilibrium chemistry with MHD on several ranks. Open: derefinement, dust and molecule counts, real table |
| #226, #227, #230 | none | accepted | none | Documents: audit fix orders, the plan to 3 January, the A16 deck choice |
| #228 | D10 | accepted | `EXP-CR03`, `CR04-b` | Cosmic ray gas force at oblique fields. Still refused at startup |
| #229 | A19 | accepted | `BAR-F01` | Unresolved supernovae use the final momentum and radiate the leftover energy |
| #231 | D9 | accepted | `EXP-S03-b` | Lightcone with MHD, set-aside shells recovered, map checksums. No HEALPix |
| #232 | A9 | accepted as partial | `EXP-N04`, `N05-b` | Particle and delta-f neutrinos from a parameter file, with refused combinations. First review rejected a weight error, fixed |
| #233 | none | accepted | none | Cloud setup installs `pybind11[global]` when only `pybind11` is present |
| #236 | D9 | accepted | `EXP-S03-b` | Full-sky HEALPix maps and a stronger magnetic leak test. Hierarchical steps still refused |
| #238 | A18 | accepted as partial | `BAR-C01` | Residual electrons at the cosmological start and CMB terms in C II and O I cooling. First review rejected a change to non-cosmological results, fixed |
| #234 | D3 | accepted as partial | `EXP-CR03` | False sideways cosmic ray force fixed; D3 order and D11 to D13 named |
| #237 | A13 | accepted | `BAR-I01` | Star-forming gas pressure follows Springel & Hernquist (2003). Results of nine decks change |
| #239 | A20 | accepted | `BAR-G01` | First step obeys the gravity limit; plane-wave growth test |
| #241 | A14 | accepted | `BAR-M01`, `EXP-I04` | Four buffers reserved before allocation. Text fixes were asked for after acceptance of the code |
| #242 | A16 | accepted as partial | `BAR-C01` | Fourteen gas decks move off `legacy_cooling`; generated gas now has density equal to mass over volume. Results change |
| #243 | A15 | accepted as partial | `BAR-G01` | Black hole budget, flux-register area, directory sync, particle ID limits and a retry test with refined gas. First review rejected a fixed 64 MiB check, fixed |
| #244 | D3 | accepted as partial | `EXP-CR01` | Hadronic cosmic ray losses use the nucleon density. Cosmic rays are still refused |
| #245 | C5 stage 2 | accepted as partial | `RBA-K13`, `K14`, `EXP-R01`, `R02-a` | Ionizing H and He radiation admitted in production without MHD. Two rejected reviews first. A bright source into dense gas still aborts |
| #247 | A14 | accepted as partial | `BAR-I01`, `MHD-C20-04`, `EXP-I04` | Snapshot memory race fixed; multiphase table admitted |
| #248 | A17 | accepted as partial | `EXP-N03`, `N05-a` | Zoom with neutrino response admitted, neutrino term on the global mesh only (owner's choice) |
| #249 | A15 follow-up | accepted | none | Fixes the dependency guard that #243 broke |
| #251 | A16 | accepted as partial | `BAR-C01`, `I01` | Moved cosmological decks shield dense gas; the energy ledger follows the accepted state; H2 without helium fixed |
| #253 | C12 | accepted as partial | `RBA-K14` | BPASS stellar and FG20 quasar tables; AGN group fractions are now shares of the whole spectrum. Results with `sed_table` AGN sources change |
| #255 | C11 | accepted as partial | `RBA-K13`, `EXP-R01`, `R02-a` | A light front into dense gas no longer aborts: two round-off causes fixed |
| #259 | none | accepted | none | Memory allocation audit; read from source, nothing run |
| #261 | Lifecycle test | accepted on the second pass | none | Shared lifecycle harness for `.param.txt` decks |
| #254 | A6 | accepted as partial | `BAR-C03`, `C04` | Evidence cells chosen once per step with its own budget. Merged after #272; it restored the A6 tests that merge had dropped |
| #272 | A6 follow-up | accepted as partial | `BAR-C03` | The bias is held when the chosen cells exceed the stage cap, on any rank count |
| #264 | Closing lane | accepted as partial | none | `chui --resume` |
| #268 | Closing lane | accepted on re-review | `BAR-H01` | Startup builds no fixed-grid faces or row maps |
| #269 | Closing lane | accepted as partial | `BAR-H01` | AMR flux register entry lists reserved |
| #270 | Closing lane | accepted as partial | `BAR-H01` | Composition face records reserved on the AMR path |
| #271 | Closing lane | accepted on the second review | `RBA-K08` | Black hole support exchange buffers reserved |
| #273 | Closing lane | accepted as partial | `EXP-S03-a` | Owned-ray candidate list reserved; sightline maps through the lifecycle |
| #260 | Closing lane | accepted as partial | `MHD-C20-01` | Restart-set marker reserved before it is read |
| #263 | Closing lane | accepted as partial | `MHD-C20-04` | Set validation buffers reserved; a rejected set loses its marker |
| #267 | A24 | accepted as partial | none | Initial-condition and startup memory admitted |
| #274 | Lifecycle test | accepted | none | Gas composition compared in readback and across ranks; the registration of `lifecycle_amr_gas_species` was later dropped in merge `c6207c90`, so it no longer runs |
| #275 | Closing lane | accepted as partial | `BAR-H01` | Deep AMR ghost sources fetched across ranks; scheme lifecycle cases |
| #276 | Closing lane | accepted as partial | `EXP-S03-a` | Sightline maps compared after retry and across ranks |
| #278 | D3 | accepted as partial | `EXP-CR01`, `CR02-a`, `CR05-a` | Non-negative grey diffusion, grey keys, unit conversion; still refused |
| #279 | B9 | accepted as partial | `MHD-21B`, `MHD-MP02` | Composition cases under MHD; closure memory reserved |
| #280 | Closing lane | accepted as partial | `BAR-H01` | Thin finer source with deep ghosts |
| #281 | Closing lane | accepted as partial | `MHD-C20-04` | A rejected one-rank snapshot no longer blocks the retry |
| #282 | Closing lane | accepted as partial | `MHD-C20-04` | Validator streaming buffer reserved |
| #283 | Closing lane | accepted as partial | `MHD-C20-04` | Readback checked on a two-level MHD hierarchy |
| #284 | Closing lane | accepted as partial | `RBA-K08` | AGN injection owner lists reserved |
| #285 | D3 | accepted as partial | `EXP-CR02-a`, `CR07-a` | Rank-common diffusion retry; cosmic-ray pressure in the fast speed; still refused |
| #286 | A24 | accepted as partial | `MHD-C20-01` | Per-step timestep, resume and restart-writer memory reserved |
| #287 | Closing lane | accepted as partial | `BAR-H01` | Ideal-gas face states use gamma as Gamma1 |
| #288 | Closing lane | accepted as partial | `BAR-H01` | Three-level AMR lifecycle case |
| #289 | Closing lane | accepted as partial | `RBA-K08` | Black hole engine lists and friction samples reserved |
| #291 | none | accepted | none | Two-leaf tiled MHD test limit raised from 120 to 600 s, chosen by the owner |
| #293 | A25 | accepted as partial | `BAR-C03` | Adaptive chemistry lifecycle, resume, switching and cost tests; C+ electrons kept |
| #292 | A24 | accepted as partial | none | The restart read reserves enough before it allocates |
| #294 | Closing lane | accepted as partial | `RBA-K10` | AGN ledger and resolution flag written to output |
| #295 | D3 | accepted as partial | `EXP-CR02-a`, `CR07-a` | Cosmic-ray energy carried through the MHD step |
| #297 | Closing lane | accepted as partial | `MHD-C20-02` | Regrid controller record bounded by construction |
| #299 | Closing lane | accepted as partial | `RBA-K10` | Refinement queue reserved before it is built or decoded |
| #300 | none | accepted | none | Wall-boundary tiled MHD test limit raised to 600 s, chosen by the owner |
| #301 | D3 | accepted as partial | `EXP-CR02-a` | Cosmic-ray force and work on the gas in the MHD step |
| #302 | Closing lane | accepted as partial | `RBA-K10` | Forced refinement row list reserved at its full size |
| #303 | Closing lane | accepted as partial | `RBA-K08`, `RBA-K10` | A resume no longer skips black hole feedback |
| #304 | A24 | accepted as partial | none | Snapshot readback and isolated gravity work area reserved |
| #305 | Closing lane | accepted as partial | `MHD-C20-02` | Resume from disk for magnetized composition (test only) |
| #306 | none | accepted as partial | none | Optimized test preset; a race in the lightcone MPI test fixed |
| #307 | D3 | accepted as partial | `EXP-CR02-a` | Cosmic-ray gas work refluxed with the force |
| #308 | Closing lane | accepted as partial | `MHD-C20-02` | Resume magnetized composition through `chui` (test only) |
| #309 | Closing lane | accepted as partial | `RBA-K10` | Predictive forced rows stay within their admitted size |
| #310 | Closing lane | accepted as partial | `RBA-K10` | Split-gas and resume tests for a refined AGN support |
| #311 | Closing lane | accepted as partial | none | New AMR cells get the same IDs on any rank count |
| #312 | none | accepted as partial | none | The checked test preset runs tests in parallel |
| #313 | A24 | accepted as partial | none | Gravity tree nodes beyond the model reserved before allocation |
| #317 | D3 | accepted as partial | `EXP-CR02-a` | Cosmic-ray boundary work no longer allocates per patch |
| #318 | none | accepted | none | Owner decision of 31 December in the plan; new orders |
| #319 | A12 | accepted as partial | none | Finer gas time-step design and clock contract (design only) |
| #320 | A28 | accepted | none | RUN 2 blockers filled in (documents) |
| #321 | A26, A27 | accepted | none | RUN 0 and RUN 1 blockers filled in (documents) |
| #322 | Closing lane | accepted | `MHD-C20-01`, `C20-02` | Resume-from-disk test picks the right checkpoint (test only) |
| #323 | P-04 | accepted as partial | `P-04` | Bound subhalos and halo catalogue |
| #324 | none | accepted | none | Orders for the RUN 0 and RUN 1 blockers |
| #325 | A12 | accepted as partial | none | Gas softening that follows the cell size (off by default) |
| #326 | none | accepted | none | Owner approvals and RUN 1 choices recorded |
| #327 | Closing lane | accepted | `MHD-C20-01`, `C20-04` | Magnetic readback on a refined grid and both policies (test only) |
| #328 | A26, A27 | accepted | none | RUN 0 and RUN 1 trial decks and second trial |
| #329 | B12 | accepted as partial | none | HLLD kept when the middle total pressure is not positive (the owner's reading of specification 6.2) |
| #332 | none | accepted | none | A31 to A33 approvals; jet tracer order prepared |
| #330 | Closing lane | accepted | `RBA-K10` | Per-source AGN history |
| #331 | B15 | accepted as partial | `MHD-MP02` | 2-cell tiles admit 16^3 ideal MHD on 4 ranks |
| #333 | P-04 | accepted as partial | `P-04` | The halo catalogue no longer stops a run that has formed a star |
| #334 | A24 | accepted as partial | none | One shared memory safety reserve |
| #335 | A26 | accepted | none | RUN 0 deck: jump refinement off |
| #336 | none | accepted | none | Black hole seeding and halo linking decisions; order B16 |
| #337 | A32 | accepted as partial | none | Slow chemistry steps about 3 times faster; results no longer bit-identical (owner approved) |
| #341 | B16 | accepted as partial | none | HLLD wave-speed check |
| #338 | A12 | accepted as partial | none | Gravity work on gas from the mass flux (off by default) |
| #340 | A31 | accepted as partial | none | A halo is no longer seeded twice after its black hole leaves |
| #342 | A33 | accepted as partial | none | Fixed-size root grid blocks |
| #343 | none | accepted | none | Owner answers of 31 December and 1 January |
| #344 | A27 | accepted | none | RUN 1 deck: jump refinement off |
| #346 | A33 | accepted as partial | none | Joint error control keeps its ranking with root blocks |
| #347 | Closing lane | accepted | `EXP-S03-a` | Ray geometry for sightlines |
| #348 | A12 | accepted as partial | none | Tighter gas gravity work test |
| #349 | A34 | accepted as partial | none | Wall-clock time no longer decides particle ownership |
| #350 | C14 | accepted as partial | none | Tracer of material injected by black hole jets |
| #352 | A31 | accepted as partial | none | Black hole seeding 2 to 7 times faster, same results |
| #353 | A31 | accepted | none | Seeding search tree memory reserved |
| #354 | A35 | accepted as partial | none | Rank energy difference traced to amplified round-off (owner accepted) |
| #355 | A33 | accepted as partial | none | Jumps on patch faces are flagged |
| #356 | C14 | accepted | none | Jet tracer mixing checked on a refined run (test only) |
| #357 | A24 | accepted as partial | none | Star history record and AMR composition buffer reserved |
| #358 | C14 | accepted | none | Jet tracer checked across several rank faces (test only) |
| #359 | A24 | accepted as partial | none | Tests for both reservations |
| #360 | A33 | accepted as partial | none | RUN 0 and RUN 1 decks coarsen at 0.125 of the split mass |
| #361 | none | accepted | none | Owner decisions of 1 January |
| #363 | none | accepted | none | Review notes added to B14 and A29 |
| #364 | C15 | accepted as partial | none | AGN energy closure no longer refuses good injections |
| #365 | A29 | accepted as partial | none | Gas cell IDs compared across rank counts (test only) |
| #366 | Closing lane | accepted | `RBA-K08` | AGN recipients reserved; the four channels tested end to end |
| #367 | B14 | accepted as partial | none | Opt-in shock sensor for MHD dual energy |
| #368 | C15 | accepted | none | Round-off room for the kick energy check (owner approved) |
| #369 | C15 | accepted | none | Round-off room for momentum jets (owner approved) |
| #371 | A26 | accepted as partial | none | Cube decks use a gravity mesh of 128 |
| #372 | A26 | accepted as partial | none | Gravity is evaluated before the step is chosen when a rebalance dropped the forces |
| #373 | Closing lane | accepted | `RBA-K05` | Halo seeding end to end, staging memory reserved, snapshot host cell fixed |
| #374 | B17 | accepted as partial | none | Exact resume after a migration on several ranks |
| #375 | none | no separate review | none | 300 s limit for the two long MHD shock heat tests (owner approved) |
| #376 | none | accepted as partial | none | AMR sweep no longer keeps per-face descriptors |
| #377 | Closing lane | accepted | `RBA-K03` | Torque and suppressed supply end to end; star formation ledgers at full precision |
| #378 | Closing lane | accepted | `BAR-C03` | Adaptive chemistry refusals, derefinement and four modes |
| #379 | B13 | accepted as partial | none | Ideal MHD with the effective multiphase ISM; the later merge `f5d65908` dropped the registration of its lifecycle test |
| #380 | B19 | accepted as partial | none | Dark-matter-only runs survive a migration |
| #212 | B10 | accepted as partial | `MHD-F1` | `mhd.dual_energy = entropy_v1`, off by default, not for science runs; false current at patch edges fixed |

### Full suite evidence

`mpi-hdf5-fftw-debug` on `swarm/integration`; logs are in the project's `reviews/` folder.

| Commit | Adds | Result |
| --- | --- | --- |
| `fd82c21` | #170 | 478 passed, 1 skipped, 2 failed (TreePM on 2 and 4 ranks) |
| `136407e` | #172, #171 | 480 passed, 1 skipped, 0 failed |
| `a772b11` | #175, #176, #179 | 480 passed, 1 skipped, 0 failed |
| `8d8fb5f` | #180, #174, #181 | 480 passed, 1 skipped, 0 failed |
| `6cf6ba6` | #177, #182, #173, #178, #185, #183, #186 | 500 passed, 0 skipped, 0 failed |
| `7eaae06` | #187, #188, #190, #184, #194, #189, #192, #193, #197, #201, #199, #200, #191, #195, #198, #202, #203, #204 | 533 passed, 0 failed, in two runs: 527 without the 6 slowest (reported by the owner, no log) and the 6 slowest (logged, with 3 other tests) |
| `75e5eb7c` | #205, #207, #209, #210, #208 (and #196, #206) | 536 passed, 0 failed |
| `067e20ec` | #213, #214 | 536 passed, 0 failed |
| `a8240915` (local trial merge, not on the branch) | #219, #217, #216, #215, #211 on `067e20ec`; without #220 and #221 | 539 passed, 0 failed |
| `6f2d9b07` | #216, #221, #220, #219, #217, #215, #211 | 539 passed, 0 failed |
| `bdcae9ee` | #218, #222, #223, #228, #229, #231, #233 | 555 passed, 0 failed |
| `2b612203` | #232, #235, #238, #236 | 557 passed, 0 failed |
| `6483bb7f` | #234, #237, #239, #241, #243, #244 | 565 passed, 2 failed: the dependency guard (from #243, fixed by #249) and `mhd_level_stepper_mpi_4_rank` (timeout, not traced to a merge) |
| `8564f3e7` | #242, #245, #247, #248, #249 | 575 passed, 0 failed |
| `53143fb8` | #251, #253, #255, #212 | 594 passed, 0 failed |
| `08cd9139` | #261, #264, #268 to #271 | 628 passed within limits on at least one attempt; `mhd_level_stepper_dual_nonideal_mpi_2_rank` timed out twice on a slow machine (same time on `53143fb8`) |
| `4af7ced5` | #254, #260, #261, #263, #264, #267 to #276, #278 to #284 | 690 passed, 1 failed: `integration_mhd_composition_tiled_multi_patch` times out at 120 s (183 s without the limit, 192 s at B9's own merge `2b1b5cb1`); the limit is unchanged |
| `b205bb7f` | #285 to #289, #291 to #296 | 706 passed, 0 failed |
| `728cdf41` | #297, #299 to #306 | `mpi-hdf5-fftw-checked` preset (`-O2`, not the debug build, so no condition is marked from it): 705 passed, 4 failed, the `mhd_composition_chemistry_derefine_restart` and `_hydro` cases on 2 and 4 ranks (test change in #305) |

The latest full `mpi-hdf5-fftw-checked` run, at `a4bc89f1`, passed 781 of 781 and covers everything up to #372 and #375; no full run covers #373, #374 or #376 to #380 yet. Branch runs, not counted here: #239 561 of
561 at `c18e71b3`; #237 556 of 557 at `7f285f20`, the failure being the magnetic output memory race, which passed alone.
