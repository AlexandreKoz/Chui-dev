# CHUÍ — RT/BH/AGN/RMHD coding-completion audit

**Date:** 23 December 2026  
**Audit authority:** `Chui-dev-main(18)(2).zip`, ZIP commit comment `6eee1a5e2cf23524b7f10ea3ecb31d163b9ee952`, SHA-256 `a3f0ae8f3f0440a8fed750eb40242d192e9f227f66d640eb1ad00c4987680782`. The ZIP comment identifies the supplied archive, not independently authenticated live Git.  
**Mode:** repository AGENTS.md audit mode, static source and contract inspection. Verification **NOT_RUN**; science **NOT_QUALIFIED**.

## 1. Executive verdict

Retain the existing module. Neither foundational P0 nor competitive P1 is coding-complete. This is not a from-scratch physics module: the runtime already has neighborhood BH accretion, disk mass reservoir, serial BH lifecycle, mechanical AGN channels, multigroup M1/PD-ARS, radiation transport/AMR/MPI machinery, an admitted *ideal grey* RMHD reference mode, and actual (unqualified) Kerr/slim/BZ/NR paths. The outstanding difficulty is closing scientific and distributed invariants, wiring disabled physics into the real runtime, and implementing the remaining advanced backends, not adding more standalone helper functions.

The 23 December source contains the previous Pass 03 campaign and later shared MHD/infrastructure work. The five frozen original RT/BH/AGN design specifications are byte-identical to the corresponding handoff originals. The standalone MHD specification, memory companion and compatibility amendment also compared identical. The earlier archive 20 was not compared byte-for-byte; the earlier independent audit is historical reference, and findings below are re-anchored to the actual supplied revision. The master charter v1.1 and memory-governance project specifications were consulted for scope and resource constraints; the RT/BH/AGN companions and RMHD addendum govern detailed requirements.

### Important differences from December 3

- **F02 narrow correction is present:** `src/physics/black_hole/bh_spin.cpp:303–325` now debits the disk by the actual projected spin change, rather than the unprojected increment. This repairs the original torque-reaction defect. A post-accretion zero-norm guard at 304–305 and primary-equation/domain review remain. F01's wider disk/horizon accounting is not fixed.
- Shared sidecar registry gained private replacement-table preparation and structural-admission APIs; `src/core/simulation_state_metadata.cpp:383–488`. These are useful infrastructure, not group publication. Simultaneously prepared insertions still share the original size guard and AGN uses separate prepares. Existing RT/BH/AGN callers do not use the new admitted-structure overload in the inspected paths.
- Combined migration verification source is stronger: `tests/integration/test_magnetized_migration_streaming_mpi.cpp:477–491` serializes radiation E and all three flux lanes alongside magnetized/particle sidecar records; registered for 1/2/4 ranks (`CMakeLists.txt:1286–1302`). Combined v28 sharded HDF5 round-trip fixture exists (`test_mhd_output_set_mpi.cpp:475–498,963`). This is meaningful **test-source** progress; not end-to-end RMHD/BH/AGN restart qualification.
- Collective single-file radiation science output now explicitly fails rather than entering a mismatched HDF5 metadata sequence. A config/runtime-selection mismatch remains (F10).

## 2. Reinspection of the eight Pass 03 F-series issues

Severity refers to consequences inferred from source, not observed failures.

| ID | Current source disposition | Evidence and closure work |
|---|---|---|
| F01 (critical) | OPEN | `bh_spin.cpp:291–295` credits ISCO angular momentum; `bh_engine.cpp:718–733,753–769` separately drains disk J by mass fraction. Couple disk M,J and BH M,J on the same substeps, debit actual inner J, isolate wind/radiative/orbital losses and reject unavailable J. |
| F02 (high) | NARROW SOURCE REPAIR PRESENT; residual guard | `bh_spin.cpp:303–325` restores spin magnitude and applies the opposite actual change to disk. Test source `test_rt_bh_agn_pass03.cpp:156–169`. Guard jjn=0 after accretion before forming unit vector and check published torque law/validity; wider F01 persists. |
| F03 (high) | OPEN | `bh_spin.cpp:329–357` emits vector saturation/BZ losses; `bh_engine.cpp:731–738,775–783` consumes energy, stores only saturation norm; `bh_engine_state.hpp:59–107` has no pending J/escape vector. Version state and event-oriented angular momentum budget; mechanically deposit or explicitly account escape, never assume jet axis equals J transport. |
| F04 (critical) | OPEN | `bh_engine.cpp:1023–1069`: COM velocity uses pre-GW mass, then remnant mass is reduced without outgoing momentum/J ledger. Invalid remnant fit currently falls through to ordinary merged record. Mutation precedes prepare/migration/remap/retirement at 1060–1106. Require fit validity, frame-consistent GW momentum/energy/J and atomic retirement. |
| F05 (critical) | OPEN | `radiation_runtime.cpp:535–565` throws before rank agreement; 1169,1187 and 157–177 allocate around global ledger. `rt_bh_agn_bridge.cpp:123–152,164–168` shrink/copy outside guards. Extend collective preflight and post-communication decode/admission; no rank-local throw between collective stages. |
| F06 (high/critical) | OPEN, shared infrastructure improved | `bh_engine.cpp:963–996` touched-row insert after unanimous withdrawal vote before BH publication; `rt_bh_agn_bridge.cpp:390–392,652–674` after RT commit. `simulation_state_metadata.cpp:430–488` prepares one insert, checks original live size at publication; `agn_injection.cpp:814–856` prepares two separately. `source_transaction.cpp:171–185,338–352` independent donor validation optional; actual withdrawal, seed, AGN plans set source increment from negative gas delta (`bh_engine.cpp:346–351`, `bh_seed_provider.cpp:117`, `agn_injection.cpp:447–454`). Admit all capacities, stage actual donor image/version/cursors and group block replacements before the vote. |
| F07 (high) | OPEN | `agn_refinement_queue.cpp:67–101` spacing max(required, coarse/2), budget may enlarge spacing/truncate; mixed-width leaves can be missed. `hydro_amr_runtime.cpp:5393–5409` emits XYZ only; required width lost. Direct intersect owned leaf AABBs against region, attach target level/width, deterministic deferral and downstream refinement. |
| F08 (high) | OPEN | `bh_engine.cpp:636–711` scalar fixed t_visc and reference horizon cap computed first, spin evolution overwrites result, slim chosen globally. `bh_spin.cpp:175–198,277–289` clamps fit domain and always evaluates slim for selected mode. Implement state-dependent thick/thin/slim transition and alpha-disk characteristic radius/timescale with fit domain, aligned/counteraligned policy and evolving cap. |

Example F01: in a closed illustrative disk/spin exchange, losing 0.1 of disk J while giving BH 0.03 creates unexplained 0.07 loss. In a correct ledger, internal exchanges cancel **as vectors**, including the actual wind share, not just scalar norms. F02 correction alone cannot solve F01. For F04 a boosted system with radiated rest-frame energy has lab-frame carried momentum even when recoil is zero; COM velocity may be defensible but the escaping momentum is not optional accounting. No primary-paper coefficient certification was performed.

### Additional findings on this revision

**F09 (high, blocked path): joint recombination cannot pass the current photon ledger in general.** `radiation_matter_coupling.cpp:339–367` computes gross photoionizations and recombination separately and returns the final absorber populations. Runtime `radiation_runtime.cpp:821–835` accumulates gross stage events in gas scratch, but 1102–1134 reconstructs events from **net** species mass changes, then 1197–1198,1234–1239 compares net events to absorbed photons. For hydrogen, net ionizations = gross photoionizations − recombinations; at ionization equilibrium a cell can absorb photons continuously while net ionization is approximately zero. The gate will reject a legitimate equilibrium whenever recombination is nonzero beyond tolerance. Keep ionizing production admission closed. Carry separately time-weighted gross species ionizations and recombinations; close photons against gross absorptions, species against net reactions and chemical/thermal/escaping-or-reemitted energy against the same events. Include H/He/electron/charge, temperature at the nonlinear stage rather than only opening temperature (790–805), collisional chemistry and background overlap. Audit molecular/other species pathways and nonnegative absorber limits. The dormant joint solver is not an integrated thermochemical authority. Add equilibrium, dark recombination, simultaneous absorption/emission, stiffness, restart and full-c/RSLA tests.

**F10 (high, admitted-mode I/O gap): ordinary MPI snapshot layout selects an unsupported Radiation codec.** `src/core/config.cpp:2033,6051` defaults output.snapshot_layout to auto; `src/workflows/output_restart_runtime.cpp:215–233,430,603` selects collective single-file with MPI+Parallel HDF5 for auto/single; `src/io/snapshot_hdf5.cpp:1295–1303` correctly refuses initialized radiation on that file because the codec is rank-local. An RT run with standard auto layout can therefore reach snapshot time and fail even though the physics config was admitted. Current workaround is explicit sharded output, not deleting the guard. Complete rank-agreed global radiation patch/offset and E,F hyperslab layout including empty ranks and digest/schema checks, or explicitly gate incompatible settings before evolution until the codec exists. Add real MPI combined single-file fixture and restart/science-output corruption checks. Existing sharded test at `test_mhd_output_set_mpi.cpp:963` cannot cover this case.

## 3. Full capability register: code still required

Statuses distinguish source-integrated reference, partial/incorrect code, refused integration, missing implementation and remaining verification. Source presence is not numerical or empirical qualification.

| Priority | Capability | Current coding state | Required closure |
|---|---|---|---|
| P0 | Typed config, legacy compatibility, units/frame | Reference path exists; partial overall | Preserve normalized legacy/deactivated behavior, add explicit admitted capability matrix including I/O/backend/cross-product and validation tests. |
| P0 | Shared source transaction, cursor, donor authority | Partial, F05/F06 | Guard/pre-admit all exchange and local stages, independent donor postimages, atomic group publication, replay/rollback/retry; verify scheduler and gravity invalidation. |
| P0 | Hot Bondi, cold torque, angular-suppressed supply | Reference integrated | Confirm actual ownership/phase quadrature and coefficient domains, conservative capture M,P,E,J, deterministic contention and sparse spatial traversal. |
| P0 | Instantaneous comparator + scalar disk reservoir | Integrated reference, partially complete | Eddington-limited mass evolution, explicit retained/captured energy and wind ledgers, floor/saturation checks; protect from P1 changes. |
| P0 | Halo seeding | Serial only | Bounded distributed authoritative FoF/candidate provider, globally unique per-halo seed and birth ID, occupancy evolution, gas donor/mass/composition/P transaction and scheduler. |
| P0 | BH orbit and unresolved friction | Serial correction | TreePM orbit retained; distributed DM/star density/dispersion, deterministic global support and physical reaction momentum/work, timestep constraints. |
| P0 | Bound-pair merger | Rank-local; partial transaction | Distributed cross-rank discovery/arbitration, disjoint pairs, energy/orbit/J ledger, owner transfer, retirement and scheduler remap atomicity. |
| P0 | AGN thermal, reservoir, kinetic, wind, bipolar jet | Integrated reference, incomplete common transactions | Shared true donor budgets, overlap resolution, moving-source recoil, actual deposited specific energy and deferred/replayed releases. |
| P0 | AGN radiative channel | Integrated quote/receipt path | Preserve exactly-once pending radiant budget, momentum/energy/frame and spectrum closure, consistent source timing and hard resource admission. |
| P0 | AGN AMR injection resolution | Partial F07 | Direct region/leaf intersection + requested target width/level, owner/epoch and queue persistence; max-level/memory refusal or hold and recompute before commit. |
| P0 | M1 radiation, HLL/GLF, PD-ARS | Integrated reference | Retain realizability, 3 work states, bounded retry, proper boundary weights and AMR reflux; complete accuracy/conditioning verification sources and coupled stage authority. |
| P0 | Grey RHD, ideal grey RMHD | Admitted reference only | Global thermal/kinetic/RT exchange ledger and CT untouched; complete coupled energy/timestep/AMR and production integration fixtures. |
| P0 | Ionizing multigroup H/He RT | FAIL_CLOSED F09 | Authoritative joint species, photons, thermal and energy exchange; recombination/escape/emission, collisional chemistry, background partition; no duplicate cooling. |
| P0 | Stellar and AGN spectral source coupling | Stellar provider/SED exists but ionizing gate blocks | Versioned stellar and AGN group/Spectral tables, ages/metallicity and source timing, mixed spectral consistency (number moments or qualified approximation), no artificial data. |
| P0 | Cosmological full-c RT | Partial; grey opt-in admitted | Complete redshift and Hubble/expansion/boundary energy and momentum ledger; `radiation_runtime.cpp:940–968,1199–1233` currently applies frequency remap but gates global balance only for isolated grey. |
| P0 | RSLA | Isolated grey reference; cosmological refused | Distinguish modified invariants from full-c physics; implement cosmological variant only with separately derived and qualified equations. Never lower c_hat due to hardware pressure. |
| P0 | Shared chronology | Named end-of-interval Lie, not symmetric | Integrate legitimate RT half/MHD(full)/RT half or equivalent derived composition with proper stage times. SourceRuntime discrete epoch at `source_runtime.cpp:2692–2749`; do not rerun births, mergers or AGN emissions twice. |
| P0 | AMR and migration | RT topology/halo/reflux/first-order remap integrated; stronger shared migration fixture | Conservative realizability-safe prolongation/restriction/reflux including multigroup/CT, geometry identity, joint distributed regrid and rollback. Separate recursive combined temporal AMR as conditional capability. |
| P0 | Restart and output | v27 RT/v28 RMHD present, sharded fixture; F10 | Finish all canonical lane, ledger, event/queue schema migration and restart tests; full BH science catalogue and collective RT scientific output. |
| P0 | CPU/OpenMP and MemoryGovernor | Reference CPU/MPI present, partial resources | Patch/tile OpenMP with thread-local scratch and deterministic reductions; no full-rank payload replication, admission for all irregular staging and sidecar payloads; workload estimates and telemetry. |
| P1 | Resolved inward control-surface supply | Helper, explicitly refused | Actual owned face/geometry flux, moving proper control surface and recrossing; feed accepted withdrawal into engine. `bh_supply.cpp:209+`, config 354–355. |
| P1 | Vector disk/Kerr spin | Runtime opt-in, conservation defective | F01/F02/F03; J capture/debit/credit/losses, dimensioned substeps and cap validity; persistent source epoch/orientation. |
| P1 | Thick/thin/slim and optional super-Eddington | Thin/slim partial, thick refused | F08; published state thresholds and efficiencies, H/R and alpha disk; no arbitrary clamp/invented fit. |
| P1 | BZ spin-powered jet | Energy runtime opt-in, missing J | F03: physical spin depletion, J and magnetic/jet budget; hold/restart exact transfer. |
| P1 | NR remnant + recoil | Remnant M/spin opt-in defective, recoil absent/refused | F04; calibrated remnant and recoil fit domain, outgoing energy/P/J and orbital kick. |
| P1 | Delayed binary evolution | Not integrated | Persistent pair state, hardening and eccentricity/separation, GW evolution, deterministic birth/merge/retire and restart. |
| P1 | Alternative physical seeds | Absent | Stellar-remnant, direct-/cluster-collapse providers with actual chemistry/stellar/RT evidence and calibrated thresholds, not invented defaults. |
| P1 | CT magnetic jets | Helper, refused | On synchronized CT owner faces, edge potential/EMF curl, actual cross-term magnetic energy, AMR reflux-curl, budgeted thermodynamic/kinetic update and coupled rollback. `agn_magnetic.cpp` + config 587–590. |
| P1 | Resolved nozzle | Refused / incomplete | Actual embedded control surface geometry, face fluxes mass/P/enthalpy/KE/Poynting, pressure/geometry adequacy and unique budget use. |
| P1 | Downstream AGN refinement | Incomplete | Conservative tracer/age, pressure/cooling-length/shock, shear/current criteria, priority/hysteresis/residence, memory caps, no indiscriminate refinement. |
| P1 | Adaptive direct rays | Helper only | Connect causal packet and angular kernels to production source partition, AMR traversal, bounded migration, direct/diffuse receipts and restart. |
| P1 | Variable Eddington tensor | Helper only | Actual angular solve cadence/state, closure transport and realizability, boundary/AMR/MPI handling. |
| P1 | Monte Carlo RT reference/postprocessing | Helper only | Usable independent offline/reference driver, provenance and output, comparison with transport; not just an isolated kernel. |
| P1 | Hard AGN X-ray spectra | Refused | Authoritative Compton/secondary-electron ionization/heating and group opacities; versioned hard SED, photon/energy accounting. |
| P1 | Broad UV/IR+dust | Refused | Dust extinction/absorption/scattering, thermal IR reemission and dust temperature/energy/material authority, no double-counting with expanded physics. |
| P1 | GPU RT/source execution | Not implemented as real module runtime | Device-resident moment transport and local solves, bounded CPU exceptional-cell fallback with same equations, device/pinned budgets and halo path; reference parity. |
| Conditional | Nonideal RMHD, recursive cross-module subcycling, cosmological reduced-c | Explicitly refused | Complete individual contracts and qualification or retain fail-closed. They are not prerequisites to ideal level-synchronous reference release merely because standalone MHD supports them. |
| Research only | GRRMHD, relativistic jet propagation, radial disk PDE, adaptive angular/frequency refinement | Outside baseline | Separate later campaign; do not allow research extensions to delay competitive P0/P1 closure. |

## 4. Practical dependency-ordered coding programme

These are suggested internal milestones, not estimates of calendar time or promises that one agent turn is sufficient. Pass numbers refer to this RT/BH/AGN track, not MHD or expanded-physics pass IDs.

| Milestone | Work package | Exit evidence to author in source |
|---|---|---|
| 04A | Freeze/restrict known-broken opt-ins; close F01–F04/F08 | Coupled M,J, E/p mass-defect ledger, outgoing GW/BZ/cap vectors; zero-spin, retrograde, high-spin, wind and boosted merger fixtures; schema migration. |
| 04B | Shared transaction + MPI closure (F05/F06) | Rank-local fault and zero-work paths at every stage, governed route and ledger buffers, independent donor versions and staged reports, allocation-free group publication, exact replay/refusal. |
| 04C | Geometry-correct injection AMR (F07), output admission F10 immediate gate | Mixed-width leaf and periodic intersection, target level, bounded refusal/hold, regrid and restart queue tests. |
| 05A | Complete P0 chemistry/RT/RMHD (F09), cosmological full-c and scheduler | Joint gross/net reaction accounting, transported stellar/AGN spectra, stage temperature/charge, expansion ledger, symmetric integration when supported, zero-rad and MHD-off limits, no duplicate discrete event. |
| 05B | P0 distributed BH lifecycle | Bounded halo provider, owned cross-rank DF, pair arbitration, population IDs and atomic scheduler remap; 1/2/4 rank and migration/restart cases. |
| 06A | Remaining advanced BH/AGN | Resolved supply, valid thick/thin/slim, BZ/remnant/recoil/binary/physical seeds, true CT magnetic feedback, nozzle and downstream AMR. |
| 06B | Remaining advanced RT | Direct/diffuse rays, VET, MC reference driver, hard radiation and dust/IR; actual source-to-solver-and-IO path rather than helper-only work; separate missing external data/provenance blockers. |
| 07 | HPC and output cross-cutting completion | OpenMP patch/tiled paths, RT GPU, bounded source routing, workload weights, complete BH catalogue, collective RT HDF5 output, actual v28/BH event round-trip and fault sources. |
| 08 | Independent final source closure and build/test handoff | Every P0/P1 requirement traceable from typed config to live state/update, transaction, AMR/MPI, persistence, diagnostics and registered validation. Then user-authorized build/test/evaluation separately. |

Do not branch on the same common transaction, scheduler, schema, chemistry or CT owner independently without governance. If user later runs an agent swarm, serialize ownership of these interfaces, parallelize independent numerical kernels/fixtures against frozen interfaces, then integrate with adversarial reviewer. No branch, changes, or external Git action was performed here.

### Priority rationale

Do not spend the next pass adding VET/GPU while admitted source transactions can hang or lose J. Repair unsafe admitted paths first. The minimum viable P0 reference requires distributed lifecycle, an ionizing thermochemistry path, correct full-c cosmological ledger and robust source/AMR/runtime ownership; ideal grey RMHD alone does not satisfy this. P1 then needs real advanced models/backends and remains part of the agreed competitive baseline, not optional future research.

### Resource rules and units

Use existing MemoryGovernor and measured capacity, before all allocation: canonical, phase, scratch, communication, diagnostics, host/device/node/rank. The M1 canonical payload FP64 is 32 bytes per stored cell per group (E + 3 flux lanes); with 3 same-size working states the nominal 128 bytes/cell/group is **only this moment subtotal**, not total CHUÍ RAM. E.g. 3 groups x 256^3 allocated cells x 128 bytes = 6 GiB before gas, MHD, ghosts, sidecars, geometry or staging. Avoid unbounded all-rank allgathers, full-state copies and global source replica. Existing BH proximity filter inverts query loops but scans all cells in several rounds (`bh_engine.cpp:95–155,229–270`); use bounded patch/spatial index traversal, not a new dense array or per-BH global scan. Current source routing scans rank boxes and allocates byte vectors; refine to governed sparse routing. Keep deterministic mode and no FMA/reassociation changes that weaken its contract. Resource shortage must defer scientifically optional work or refuse; never silently disable chemistry, reduce groups/c, or replace the selected method.

Always label dimensional variables/code conversions: physical/proper dx = a dx_comoving; rho_phys = rho_comov/a^3; peculiar velocities physical; proper cosmological dt = da/(aH(a)); energy total vs specific vs energy density; J = M L^2/T; mass and momentum in code units; opacities cm^2/g and number densities cm^-3 where required; physical c vs reduced c_hat and the repository flux representation; normalized MHD B vs Gaussian B with exactly one conversion. BH Eddington mass-rate ratio differs from luminosity ratio. Preserve actual scientific naming conventions.

## 5. Verification coding, not execution

Already-present/registered sources include:
- `test_rt_bh_agn_config`, `test_source_transaction`, `test_bh_agn_numerics`, `test_radiation_core`, `test_rt_photochemistry_runtime`, `test_rt_bh_agn_pass02`, `test_rt_bh_agn_pass03`, `test_rmhd_integration` (CMakeLists 1824–1836).
- `test_radiation_regrid_remap`, `integration_bh_engine_interval`, 2/4-rank RT distributed halo/reflux test (CMakeLists 1180–1191).
- Combined sharded output/v28 round-trip and magnetized streaming migration including radiation moment fixtures described in §1. These reduce backlog; their existence is not evidence they pass.

Still author/extend: full system disk+BH+wind/jet E,P,J and cap ledger, boosted and invalid NR/recoil, fault injected at *every* collective preparation/publication boundary, group sidecar first insert on empty rank, stale donor independent images, zero-work/restart duplicate events, region intersection across mixed AMR widths and target level, photon gross-vs-net equilibrium and recombination emission, spectral overlap, cosmic expansion tests, radiation magnetosonic waves and radiative shocks, complete regrid and end-to-end RMHD/AGN/BH distributed continuation. v28 corrupt/mixed schemas, actual all moment lanes and BH pending/event/queue data across checkpoint/resume; shared output all ranks including zero-width members; distributed seeding/DF/merger topology equivalence; CPU/OpenMP/GPU and governed capacity/fault tests. Author benchmarks with actual peak measurements to be collected only when authorized. Primary literature and datasets need independent provenance validation; do not fabricate thick-disk efficiencies, opacity tables, recoil parameters, or seed thresholds.

Compile/syntax, ctest, simulations and performance measurement intentionally NOT_RUN on this source-only audit. Later authorized qualification must use frozen tolerances and datasets, compare with independently matched references, and distinguish numerical verification from empirical calibration. Neither standalone fixture count nor earlier project-wide build success proves these module paths pass now.

## 6. Historical issue reconciliation

The Dec 3 handoff's 36-ID ledger is retained; below is not an independently re-executed 36-case audit. R means previously narrow source repair retained in the historical assessment (no contradictory evidence in this targeted update), P means incomplete, B blocked, N disconnected. Marked updates in §1/2 supersede older locations/status; the original archive is not available for a full diff. Do not turn these counts into a percent complete.

| ID | Coding disposition | Remaining work / evidence |
|---|---|---|
| A01 | R (historical) | Model-aware normalization; verify new keys and legacy hashes. |
| A02 | R (current) | Explicit grey-only constant opacity at config 92–111; ionizing remains separate. |
| A03 | P | Serial retirement present; F04 and distributed lifecycle. |
| A04 | R (historical) | Seed birth epoch/undeclared identifier fix retained as historical narrow repair. |
| A05 | P | Channel update staged, independent donor/whole transaction and F06. |
| A06 | R (historical) | Recoil algebra correction; not NR recoil model qualification. |
| A07 | R (current narrow) | RT+receipt single authorization bridge 643–654; F05/F06 outside it. |
| A08 | P | Isolated modified RSLA invariant, cosmological RSLA refused. |
| A09 | P | Actual donor authority optional (F06). |
| A10 | R (historical) | Thermodynamic refresh before RT; later chronology separate. |
| A11 | R (historical) | Explicit jet model selection; BZ J missing. |
| A12 | P | Low-storage moments but irregular staging/governance. |
| A13 | P | Distributed topology/remap; mixed regrid correctness/fixtures. |
| A14 | P | F07 width and downstream refinement. |
| A15 | P | F08 regimes, actual diagnostics and science catalogue. |
| A16 | P | v28/queue persistence, Lie chronology; sharded fixture now present. |
| N01 | P | Resource accounting, touched reports and all staging. |
| N02 | R (historical) | Spectral SED consumption; mixed photon representation separate. |
| N03 | B | Ionizing stellar RT blocked (F09). |
| N04 | N | Advanced RT helpers without production drivers. |
| N05 | P | Grey RMHD only; magnetic jets refused; F10 I/O. |
| D01 | R (historical) | Exact recipient-count narrow reservation. |
| D02 | P | F05 collectives. |
| D03 | P | Distributed support vs lifecycle and equivalence. |
| D04 | P | Staged RT receipts but shared group publication F06. |
| D05 | R (narrow prior) | Isolated boundary weights/global gate; expansion remains. |
| D06 | R (historical) | Geometry identity narrow mechanism. |
| E01 | R (current narrow) | Isolated grey global signed ledger at runtime 1163–1233. |
| E02 | P | F05. |
| E03 | P | F04/F06. |
| E04 | R (historical) | Grey direct incremental thermal solve. |
| E05 | R (historical) | Corrected RMHD fixture; not a full production solution. |
| E06 | P | F07. |
| E07 | R (current narrow) | Persistent queue block and rollback mechanism; actual coverage separate. |
| E08 | P | Ungoverned route, sidecar and report capacities. |
| E09 | P | Actual donor authority conditional, F06. |

RMHD R01–R10 disposition: R01 grey equations documented/corrected, primary recheck outstanding; R02 local increments present; R03 grey only and blocked ionizing; R04 first-order Lie; R05 shared migration stronger but remap/refinement and combined temporal path incomplete; R06 distributed RT present with F05, BH lifecycle refused; R07 magnetic injection refused; R08 v28/sharded fixture improvement, collective radiation output and BH exact persistence incomplete; R09 partial combined resource admission; R10 existing unit/MPI fixture sources strengthened, integrated wave/shock/chemistry/fault/restart coverage incomplete and unexecuted here.

## 7. Audit limitations

Targeted static source inspection, not line-by-line proof of the entire module or independent reproduction of every previous repaired item. No source edits, build, tests, benchmarks, live Git access or external coefficient verification were performed. No percent coding-complete or measured speed/memory claim is justified. Source line numbers refer to the supplied snapshot. F09/F10 are independently observed static source inconsistencies, not observed run failures. F02 original narrow defect is addressed but does not establish complete torque physics or coupled numerical correctness. The suggested work-package ordering and severity classifications are engineering judgments, not user-mandated pass boundaries.
