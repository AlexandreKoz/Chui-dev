# CHUÍ swarm plan

> CHUI's purpose is physical fidelity, not a list of features. Priorities, in order: correct physics and conservation,
> reproducibility, honest reporting of limits, then performance. An honest 'partial' is better than a superficial
> 'complete'. Label every approximation with where it is valid. If a shortcut would change the physics, stop and ask.

Dec 23, 2026 · @Alexandre de Sena Kozlowski

The swarm finishes all four existing CHUÍ campaigns at source level, then hands one frozen commit to integrated validation. It starts from `main` at `2d3f359`. The audits of 23 December 2026 read the commit before it, `6eee1a5`.

## Owner decision of 31 December 2026

This section comes first. Where any other part of this plan differs, it wins.

**Goal:** CHUI runs a full-physics cosmological cube that forms galaxies, with the code complete to the owner's
specification. The CHUÍ Master Project Charter v1.1 (18 December 2026) is the top-level reference; detailed
specifications decide inside their area. The charter is not in the repository.

### Scope

The four original campaigns stay mandatory, live dust (`BAR-D01`) included. **P-04** is added: bound subhalos, meaning unbinding, nested systems, a
catalogue and links between snapshots. `P-01`, `P-02`, `P-03`, `P-05`, `P-14` (GPU gravity), `P-15` and all `R` items are
future research: no new work on them. Monte Carlo radiation stays in `C9`.

### Target runs

Each is a `cosmo_cube` of small size on 1, 2 and 4 ranks, with AMR, restart and output.

| Run | Physics | Order |
| --- | --- | --- |
| RUN 0 | Dark matter, gas, non-legacy cooling, star formation, feedback, enrichment, halo and subhalo catalogue | A26 (`orders/a26.md`) |
| RUN 1 | RUN 0 plus ideal MHD, black holes and AGN | A27 (`orders/a27.md`) |
| RUN 2 | RUN 1 plus ionizing radiation, cosmic rays, non-ideal MHD and massive neutrinos | A28 (`orders/a28.md`) |

RUN 0 and RUN 1 count as working only if the physics happens and its numbers are reported (`orders/a26.md`,
`orders/a27.md`). The box starts at about 10 Mpc/h with 64^3. No physical threshold is lowered to force a result.

**P-04 method (owner, 31 December):** SUBFIND (Springel et al. 2001), with gas, stars and black holes as in Dolag et
al. 2009 and gas thermal energy in the binding check, written from the papers and not by copying code. The minimum
particle number per subhalo and the counting of AMR gas cells are shown to the owner before merging (`orders/p04.md`).

RUN 0 and RUN 1 use the effective multiphase ISM. B13 comes before the real RUN 1, and RUN 1 is still tried now to list
its other blockers.

On 31 December, RUN 0 and RUN 1 are tried and every refusal and crash is reported in order, and RUN 2 is worked through
on paper.

### Priority

1. What stops RUN 0. P-04 runs beside it.
2. What stops RUN 1.
3. `B11`, which starts now, ahead of `A12` (owner, 1 January). `B8` stays after `A12`.
4. `D3` and `C7`.
5. `C10`.

GPU work in `C9` goes last, because there is no GPU to test it on. `B12` is brought forward. `B13` is the new order for MHD with the effective multiphase ISM. **The owner sees the A12
design before any solver code is written.** Zoom, galaxy and cluster modes follow the cube.

### Closing rules

1. Condition 3 covers a requirement's own memory. Shared memory (A24) is its own row and must close before the final
   freeze. This replaces rule 10 of 29 December.
2. Reserve every array that can exceed 1% of peak memory. Cover the rest with one safety reserve, admitted at startup
   and checked against measured peak memory.
3. Each requirement's checklist is frozen from its specification. A later finding blocks closure only for wrong
   results, lost data, a crash, or an unmet item already on the list. Anything else gets a new order.
4. One owner per requirement, at most three requirements open at once. `MHD-C20-02` is reviewed as a whole on
   31 December: it is closed, or what fails is listed exactly.
5. The owner does scientific validation and convergence. The swarm delivers code, decks, harness and correctness tests:
   conservation, restart, rank independence and analytic checks. A validation-only row is marked **ready for owner**,
   not complete. Speed and scaling gates are ready for owner; memory limits stay the swarm's job.
6. A refusal is never bypassed just to make a run start, and no tolerance or test is loosened.
7. The daily report says how far each RUN gets, then the requirements source complete.

### A12 (owner, 31 December)

The design is `a12_design.md`, with the shared rules in `clock_contract.md`, both written by the A12 design order.

1. Adjacent levels' steps differ by at most 4 times (2 to 4), and a broken limit retries the whole coarse step.
   Substeps are recomputed after events. If more than 5% of coarse steps are retried, the owner is shown. This replaces
   the wake-up rule in `orders/a12.md`.
2. MHD stays at exactly 2. The MHD specification is not amended.
3. The new gravity work term goes in a separate pull request before the rest of A12, for hydro only. The old method
   stays behind a switch until the owner has seen before and after: energy drift, cold-gas temperature and RUN 0. MHD
   changes with B8.
4. Limits use a fixed margin, not 1.01 times: energy drift at most the fine run's plus 0.01, momentum drift at most the
   fine run's plus 0.001, on the scales in the design. Both must shrink when steps are halved. Young stars are as the
   design defines them. For black holes the accretion limit bounds the step; the 1 Myr cap applies only while AGN
   energy is waiting to be released.

### RUN 0 and RUN 1 orders and choices (owner, 31 December)

- The new orders are approved. `B15` starts now and `B14` after `B12`. `A29` and `A30` waited for A12 until 1 January
  (below). Overlapping changes are serialized.
- RUN 0 and RUN 1 may go ahead before the finer gas time steps of A12 are built, and `B11` starts now (owner,
  1 January). So `A29` and `A30` no longer wait for A12, and the time steps are judged on real numbers from RUN 0.
  `B8` stays after A12.
- The RUN 0 and RUN 1 decks set `amr_derefine_hysteresis = 0.125`, so a cell coarsens only when every child is under 1/8
  of the split mass (owner, 1 January; PR 360).
- The gas energy difference between rank counts in dense cooling gas is accepted as solver accuracy, with no code or
  tolerance change (owner, 1 January; `orders/a35.md`).
- `C15` fixes the stop of the AGN energy closure check on round-off (owner, 1 January; `orders/c15.md`). It was approved
  with the tolerance unchanged. Later the same day the owner chose to let the check also allow the round-off of the large
  terms that cancel, for black hole kicks: physics is unchanged, but the 1e-10 test is looser for very small releases.
- `B13` also uses the multiphase effective pressure in MHD's cold-flow energy backup, as the gas-only solver does
  (owner, 1 January).
- In `B11`, a merge of cells that would give negative heat is skipped on all ranks, counted in the log, and the run
  carries on with the fine cells (owner, 1 January).
- `A33` (fixed-size root grid blocks) starts first among the RUN 0 orders; `A29` and the A12 gravity work wait for
  it. `A31` and `A32` start when their files are free. A tracer order for black hole jets (`C14`) was prepared, and
  the owner started it later the same day ("happy i am go"), accepting the six choices in `orders/c14.md`.
- RUN 0 and RUN 1 refine by cell mass only, with refinement at density and pressure jumps switched off (owner,
  31 December). The limits the owner was told: shocks, and RUN 1's jets, are refined only where enough mass collects,
  and late collapse has not been tested. Both decks now have the jump rule off. Refinement stays non-local until
  `A33`.
- `A33` uses root blocks of 16 cells a side with MHD and 8 otherwise (owner, 31 December).
- `A32` may reuse the solver's derivatives (`orders/a32.md`). The differences measured afterwards in PR 337 are larger
  than the card said, and whether they are acceptable is an open question for the owner.
- `B16` builds a wave-speed check instead of the double-star thermal check (owner, 31 December; `orders/b16.md`).
- `C14` counts gas pushed by a momentum jet as jet material (owner, 31 December; `orders/c14.md`). Tracer volume and
  radius count gas with at least 1% jet material, and the history splits the shared tracer by nearest black hole (owner,
  1 January).
- The mass-flux gravity work of PR 338 stays switched off for RUN 0, which uses the old method (owner, 1 January). In
  the test box the energy error is about 10 times larger than it could be.
- `B14` keeps designing the `entropy_v1` rule rather than accept a worse cold flow result: the test limit stays at 10%
  (owner, 1 January).
- The best shock detector of `B14` is added as a new dual energy mode, opt-in and off by default, with a threshold of a
  1.5 times density jump (owner, 1 January). `entropy_v1` is unchanged (`orders/b14.md`).
- Synchronized AMR counts as AMR for RUN 1, provided its acceptance gates pass. `B8` no longer blocks RUN 1;
  subcycling stays mandatory in the long term.
- `mhd.dual_energy=entropy_v1` is conditionally approved for engineering and qualification runs. Scientific use in
  RUN 1 needs B14 and its validation (`orders/a27.md`). B14 may design a new `entropy_v1` rule so that shocks keep
  their heat, and shows it to the owner before any solver code merges (`orders/b14.md`).
- RUN 1 seeds black holes by the reference prescription in `orders/a27.md`: FoF halos of 5 × 10¹⁰ h⁻¹ solar masses and
  a seed of 8 × 10⁵ h⁻¹ solar masses.
- The FoF groups for seeding link dark matter only, with b = 0.2 of the mean dark matter interparticle separation.
  Gas, stars and black holes join the group of their nearest dark matter particle. The mass threshold applies to the
  total mass assigned to the group, not to its dark matter alone.
- Persistent dark matter core-particle tracking against duplicate seeding is approved: 32 particles and a 50% retention
  threshold, both provisional and configurable reference values, preferring the most bound particles where binding
  information is reliable. It complements the exactly-once seeding transaction and does not replace it (`orders/a31.md`).
- Future extensions: HBT-HERONS-style historical subhalo tracking and physically motivated black hole seeding. The
  interfaces are designed so that both can be added without replacing the baseline FoF infrastructure.

### Closing work (owner, 31 December)

Work on `MHD-C20-02`, `MHD-C20-01` and `MHD-C20-04`, then `RBA-K10`. `BAR-H01` is paused, except its rank-difference bug
if it affects RUN 0.

### Points settled by the owner on 31 December

| Point | Answer |
| --- | --- |
| The charter puts tracers, zoom and attached dust next | The decision is followed. Live dust (`BAR-D01`) stays mandatory |
| `P-06` and `P-14` | Monte Carlo stays in `C9`. GPU gravity is future work, and GPU work in `C9` goes last |
| ISM model of the runs | RUN 0 and RUN 1 use the effective multiphase ISM |
| `B11` | The order was `A12`, `B11`, `B8`. On 1 January the owner started `B11` now, ahead of `A12` |
| Arrays under 1% of peak memory | The safety reserve meets the charter if it is admitted at startup and checked against measured peak memory |
| Performance gates | Speed and scaling gates are ready for owner. Memory limits stay the swarm's job |

## How progress is measured (owner, 29 December 2026)

These rules come next. Where an older part of this plan differs, they win, and the decision of 31 December wins over
them.

1. **Progress is counted in requirements source complete, not in merged orders.** Delivery verdicts stay in the
   register as a record.
2. **A permanent closing lane** adds no features. It takes one small group of requirements at a time and works until all
   five conditions hold, fixing any bug it finds. Since 31 December each requirement has one owner and at most three are
   open at once. The order of work is under "Closing work" above.
3. **First batch,** target 3 January: `MHD-C20-01`, `MHD-C20-02`, `MHD-C20-04`, `EXP-S03-a`, `RBA-K08`, `RBA-K10`,
   `BAR-H01`. A requirement that A12, B8 or C7 will rewrite is swapped out, with the reason. `BAR-C02` was swapped out
   by the owner on 29 December: it waits for verified rates, metal photo-rates and low-temperature data.
4. **Two shared jobs come first,** because they help many rows: a memory audit that lists every allocation that grows
   with problem size and whether it is admitted first; and a reusable lifecycle test on a real deck (AMR regrid, 1, 2
   and 4 ranks, forced retry, restart, output readback).
5. **Each requirement gets the exact lifecycle its specification asks for**, written down. "Not applicable" needs a
   quoted reason from the specification and the reviewer's agreement. It is never used to skip something hard.
6. **The reviewer judges the whole requirement,** not only the pull request, against its frozen checklist (31 December).
7. **Every order names the requirements it will close.** An order that closes none says what it unblocks.
8. **The register is to carry a condition row for every requirement,** each marked needs code, needs proof or needs
   data. Until that table is filled, the daily report says how many are unassessed.
9. **A daily report** gives how far each RUN gets, then the requirements source complete (31 December), then one
   condition away and two away. No tolerance or condition is loosened.
10. **Condition 3 covers a requirement's own memory** (31 December, replacing the rule of 29 December). Shared memory
    (particle, gas and initial-condition arrays, order `orders/a24.md`) is its own row and must close before the final
    freeze.
11. **Restart is checked through `chui`.** The closing lane adds a small resume option to the `chui` command, with its
    test, and every restart condition is checked through it (owner, 29 December 2026).
12. **Convergence studies are not run for now.** The owner wrote on 29 December 2026: "dont need to perform the
    convergence tests worry more about code ok". They are validation (the `Validated` column, `no` everywhere) and stay
    listed as still to do. No source-complete condition changes. A requirement that is itself a convergence result, such
    as an MHD gate, stays open until it is run. Since 31 December a validation-only row is marked ready for owner.

## Goal and scope

- **In scope:** the original baryonic specification; ideal and nonideal MHD; BH, AGN, radiation transport and RMHD; all 56 expanded-physics rows, both P0 and P1. Nonideal RMHD, combined recursive stepping and cosmological reduced light speed are mandatory too.
- **Also in scope:** every shared infrastructure and integration defect that blocks them.
- **Also in scope:** `P-04`, bound subhalos (31 December).
- **Out of scope:** new speculative features and rewrites of working solvers; `P-01`, `P-02`, `P-03`, `P-05`, `P-14`,
  `P-15` and all `R` items.
- **Checkpoints are not releases.** Passing one never removes or postpones a requirement.

A requirement is source complete when all five of these hold:

1. A real run can reach it from a `.param.txt` file.
2. It works through the lifecycle its specification requires: AMR, MPI, retry, restart and output.
3. Its own memory is admitted before allocation, as closing rules 1 and 2 of 31 December define it.
4. A registered test covers it and passes.
5. An independent reviewer has accepted it.

A startup refusal is a temporary safety guard. It does not close a mandatory requirement.

**Use campaign prefixes on every ID.** The audits reuse labels: `F01` means supernovae, M1 transport and black hole spin in three different documents. This plan uses `BAR-`, `MHD-`, `RBA-` (radiation, BH, AGN, RMHD) and `EXP-` (expanded physics).

## The crew

Three workers write code in phase 1. The fourth joins in phase 2 if the workstation has room for its builds.

| Role | Job | Writes code? |
| --- | --- | --- |
| Owner (you) | Decides physics, scope and merges to `main` | No |
| Lead | Issues work orders, merges, runs full tests, keeps the register | Only lead-owned files |
| Lane A | Core runtime, baryonic physics and neutrinos | Yes |
| Lane B | MHD | Yes |
| Lane C | Radiation, BH, AGN and RMHD | Yes |
| Lane D | Cosmic rays, lightcone, observables and instruments | Yes, from phase 2 |
| Reviewer | Tries to disprove each finished order, in a fresh session | No |

Each lane works on one order at a time. A worker never reviews its own work. When Lane B finishes MHD, it takes over orders from Lanes C or D.

## Who owns which files

Every file has one writer. The main collision risk is `src/workflows/`: at 47,659 lines it is the largest module, and every campaign has to connect through it.

| Owner | Files |
| --- | --- |
| Lead | `config*.cpp`, `runtime_capabilities.cpp`, `CMakeLists.txt` (any order may add its own test registrations), `CURRENT_STATUS.md`, `docs/repair_*`, schema version numbers |
| Lane A | `src/core`, `src/gravity`, `src/hydro`, `src/amr`, `src/parallel`, `src/neutrinos`, `src/io`, `src/workflows`, and the rest of `src/physics` |
| Lane B | `src/mhd`, `workflows/internal/mhd_*`, `composition_donor_stream.*`, `composition_transport.*` |
| Lane C | `src/radiation`, `physics/black_hole`, `physics/agn`, `rt_bh_agn_bridge.*`; for order C1 only, `restart_set*` and `transactional_file.*` |
| Lane D | `src/cosmic_rays`, `src/lightcone`, `src/observables`, `src/spectral`, `src/instruments` |

Matching headers and tests follow the same owner.

**When a lane needs someone else’s file,** it sends the lead a hook request with the function signature, the call site and a test. The owner adds the hook as a small separate patch. Hook requests go ahead of the owner’s next order, so Lane A does not hold up the others.

## Phases

*Diagram: Four lanes work in parallel and meet at a checkpoint after every phase (Swarm phases by lane; dashed lines are checkpoints)*

A: Core and baryonic · B: MHD · C: RT, BH, RMHD · D: Expanded physics\
Phase 0, lead alone: baseline, safety guards, contracts, register\
Phase 1: foundations · Finish regrid fix · Gas step retry · Pass 21A: tiled · execution and memory · Restart-set safety · BH conservation · Joins in phase 2\
Phase 2: shared contracts · Memory admission · Source transactions · Donor memory caps · Pass 21B: chemistry · Photon ledger · AGN refinement · Distributed rays · Physical data tables\
Phase 3: close the main solvers · Baryonic gaps · Neutrino response · Pass 23: AMR transfer, · EMF and energy · Ionizing chemistry · Distributed BHs · Grey cosmic rays · coupled to MHD\
Phase 4: couple the physics · Neutrino particles · Shared restart, output · Field sampling · Jets, recursive AMR · Symmetric RMHD · Bounded RT exchange · Spectral cosmic rays · Evolving lightcone\
Phase 5: advanced models and products · Baryonic test decks · in all four modes · MHD test decks · Performance harness · Advanced BH and AGN · Advanced RT, RMHD · Observables · Virtual observatory\
Phase 6: freeze, audit all four registers, then integrated validation

At each checkpoint, the lead runs the full test matrix on the merged code. A lane does not have to wait there: it can start its next order as soon as the orders it depends on are merged.

**Two chains set the pace.** A1 → A2 → A4 unlocks ionizing chemistry, distributed black holes and cosmic rays. B1 → B3 unlocks cosmic rays coupled to MHD. Lanes A and B should never sit idle in phases 1 and 2.

Phase 0 is five jobs for the lead alone:

1. Build every preset at `2d3f359` and save the results as the baseline.
2. Merge the four audits into one register with prefixed IDs: 24 baryonic families, all MHD gates, every RT/BH/AGN capability and 56 expanded rows.
3. Make two bad combinations stop at startup: MHD with legacy cooling, and multi-rank radiation with single-file snapshots.
4. Freeze the shared contracts: cell identity after regridding, step acceptance, source transactions, memory leases, and restart schemas.
5. Add `CLAUDE.md`, the worker and reviewer definitions, and the first work orders.

## First launch: five work orders

Since 28 December 2026 the owner allows several orders at once, as long as they share no files. A test registration
line in `CMakeLists.txt` does not count as sharing a file. Each order except A1 begins with a test that fails on the
current code.

### A1: Finish the regrid fix (`BAR-B01`, `MHD-C20-03`)

- **State:** PR #169 fixed the derefinement crash and the missed gravity kick after refinement.
- **Remaining:** prove it on 1, 2 and 4 ranks, with an empty rank, a restart, MHD on and off, and a regrid that keeps the same cell count.
- **Files:** `time_coordinator.cpp`, `gravity_runtime.cpp`, `hydro_amr_runtime.cpp`, `time_integration.cpp`.
- **Done when:** every surviving or new cell gets the right kick in each case. If the new tests already pass, the tests are the whole delivery.
- **Watch for:** never remove the range check.

### A2: Retry a rejected step with gas (`BAR-B02`, `MHD-F8`)

- **Problem:** rollback covers gas-free hierarchical runs only. MHD requires retries but cannot use them.
- **Files:** the A1 files plus `source_runtime.cpp` and `gravity_force_endpoint.*`.
- **Fail-first test:** reject a gas step after hydro, after sources and after a star forms.
- **Done when:** the retry matches a clean run at the reduced step, no event is applied twice, and rollback memory is admitted first.
- **Needs:** A1.

### B1: MHD Pass 21A, tiled execution (`MHD-21A`)

- **Problem:** composition with MHD exceeds the 512 B per active cell limit. The repo records 3,069,824 B requested against 2,097,152 B allowed on a 16³ patch.
- **Files:** `mhd_level_stepper.*`, `mhd_memory.*`, `mhd_state.*` and the MHD internals.
- **Fail-first test:** `integration_mhd_composition_production_path`, which currently skips with code 77.
- **Done when:** that test runs under the real limit, results match the whole-patch reference, and 100 further steps grow memory by at most 2%.
- **Never:** raise the limit, drop rollback or turn off physics.

### C1: Restart-set safety (`MHD-C20-01`)

- **Problem:** the completion marker is written before the final check on all ranks, so a reader can accept a set that is then withdrawn.
- **Files:** `restart_set_commit.*`, `restart_set.*`, `transactional_file.*`.
- **Fail-first test:** fail the acceptance check on one rank and look for a visible marker.
- **Done when:** faults injected before and after each rename never expose a bad set or damage an earlier good one.

### C2: Black hole conservation (`RBA-F01` to `RBA-F04`, `RBA-F08`)

- **Problem:** disk and hole angular momentum are updated separately. Losses from the spin cap and jet are not carried forward, and mergers do not book the momentum carried by gravitational waves.
- **Files:** `bh_spin.*`, `bh_engine.*`, `bh_disk.*`, `bh_merger.*`, `bh_engine_state.*`.
- **Fail-first test:** a closed disk and hole system, then a moving binary merger, each with a full mass, energy, momentum and angular momentum budget.
- **Done when:** both budgets close as vectors, invalid fits are refused before anything changes, and old checkpoints still load.
- **Needs:** the fit-range and loss decisions listed at the end.

## The full queue

These orders follow the first five and place all 56 expanded-physics rows. The phase 0 register maps the other three campaigns row by row. The lead splits any order too large for one reviewable patch.

| Order | Work | Closes | Needs |
| --- | --- | --- | --- |
| A3 | Admit composition, restart and node memory before allocation | `BAR-B04`, `BAR-B05`, `EXP-I04` | A2 |
| A4 | One shared source transaction with group publication | `RBA-F06`, `EXP-A06-06` | A2 |
| B2 | Cap donor memory; verify magnetic output on readback | `MHD-C20-02`, `MHD-C20-04` | B1 |
| B3 | Pass 21B: table, stored, adaptive and equilibrium chemistry on several ranks | `MHD-21B` | B1, B2, A3 |
| C3 | Separate gross and net photon events; make rank failures collective | `RBA-F05`, `RBA-F09` ledger, `EXP-A06-01`, `EXP-A06-05` | None |
| C4 | AGN refinement that finds every cell and keeps the target width | `RBA-F07` | A1 |
| D1 | Distributed rays through AMR leaves | `EXP-S03-a`, `EXP-A06-09` | None |
| D2 | Cosmological background, species ICs and data providers | `EXP-S01`, `S02`, `N01`, `N02`, `A06-07` | None |
| A5 | Consistent ghosts between effective and resolved ISM | `BAR-B03` | A1 |
| A6 | Adaptive chemistry evidence rule | `BAR-B06` | A2 |
| A7 | Bounded global work, stiff ionization cost and dust conditions | `BAR-B07`, `BAR-B08`, `BAR-D01` | A3 |
| A8 | Neutrino PM response and species power spectra | `EXP-N03`, `N05-a`, `A06-03` | A2, D2 |
| B4 | Pass 23A: anisotropic AMR field transfer | `MHD-F1` | B1 |
| B5 | Pass 23B: edge EMF consistency and energy closure | `MHD-F2`, `MHD-F3` | B1 |
| C5 | Joint H/He chemistry, spectral sources and full-c cosmological radiation | `EXP-F02`, `R01`, `R02-a`, `A06-02`; `RBA-F09` | A4, C3 |
| C6 | Seeding, friction and mergers across ranks | RBA P0 black hole lifecycle | A4, C2 |
| D3 | Grey cosmic rays coupled to MHD | `EXP-CR01`, `CR02-a`, `CR05-a`, `CR07-a` | A4, B3, D10 |
| A9 | Neutrino particles and their diagnostics | `EXP-N04`, `N05-b` | A8 |
| A10 | Shared restart schemas and collective radiation output | `EXP-F04`, `I03`; `RBA-F10` | C1, C5, D3 |
| B6 | Magnetic field sampling; magnetic jets | RBA P1 magnetic feedback | B4, C2 |
| C7 | Symmetric RMHD order, bounded halos and refluxing | `EXP-F01`, `F03`, `I01`, `A06-04`, `A06-08` | B3, C5 |
| D4 | Spectral and two-moment cosmic rays | `EXP-CR02-b`, `CR03`, `CR04-a`, `CR04-b`, `CR05-b`, `CR06`, `CR07-b` | D3 |
| D5 | Evolving lightcone | `EXP-S03-b` | D1 |
| A11 | Baryonic test decks in cube, zoom, galaxy and cluster modes | `BAR-V01`, `BAR-V02` | A3 to A7 |
| B7 | MHD gate decks and performance harness | MHD G, I, N, BP and MP gates, with `MHD-N06` moved from B5 by the owner's choice (needs a forcing interface, or another way to force a manufactured solution) | B3 to B5, B11 |
| C8 | Resolved supply, disk states, recoil, delayed binaries, seeds, nozzle | RBA P1 BH and AGN | B6, C6 |
| C9 | Rays, VET, Monte Carlo, hard X-ray, dust and IR, OpenMP and GPU | `EXP-R02-b`, `R03`, `R04`, `R05`; RBA P1 radiation | C7, D1 |
| D6 | Lyman-alpha, CMB, lensing and SZ | `EXP-L01` to `L03`, `C01` to `C03-b` | C5, D5 |
| D7 | HI, radio continuum, polarization and dispersion | `EXP-RA01` to `RA05-b` | B6, D4, D5 |
| D8 | Virtual observatory and its file formats | `EXP-O01` to `O04` | D7 |
| B8 | Recursive magnetic AMR subcycling, including across ranks | MHD recursive AMR tier | A2, B4, B5, B11, A12 (`orders/b8.md`) |
| C10 | Nonideal RMHD, combined recursive stepping and cosmological reduced light speed | RBA conditional tier, now mandatory | B3, B8, C7 |
| A12 | **Required, not started:** hierarchical time steps for gas runs (`orders/a12.md`) | extends `BAR-T02`; mandatory (owner, 28 December 2026) | A2, A3, A4, owner's go-ahead; proposed after B10 and A13 |
| Lead | Configuration, example decks, CMake and capability table | `EXP-I02`, `I05`, `I06` | Every order |

## Scope to 3 January 2027

The priority order of 31 December replaces the order of work in this section. B12 no longer waits for 3 January.

3 January is the first milestone. The owner suggested on 28 December that everything could be finished by "the 27th",
read as 27 January 2027: the target for the code of 39 orders: the 32 that were undelivered on 28 December; A21, A22, B11 (split from B10) and D11 to D13, added that day; and A23, added on 29 December. C11 and C12, added later on 29 December, have no date and are not counted in these 39, and neither are C13 and B12. Check that date
again after 3 January against how long the 10 committed orders really took.

The owner approved the groups of orders below on 28 December 2026. The goal for that date is code and its tests, not
comparison runs or other work on the owner's side. The planner reads that other work as scientific validation,
performance measurements, large-memory and GPU runs, and real data tables; the owner may correct this. Meeting the
date never makes partial work complete.

| Group | Orders |
| --- | --- |
| Committed | B3, A9, A19, D10, A13, A18, A20, A16, C5 stage 2, B10 with the MHD solver work |
| If on track | A15, A14 (part), A6, A7, B9, D9 (part), D3, A17 |
| After 3 January | A10, A11, A12, A21, A22, A23, B6, B7, B8, B11, C7, C8, C9, C10, D4, D6, D7, D8, D11, D12, D13 (not yet approved); C13 and B12 (approved on 29 December) |

A12, B8 and C10 remain mandatory.

The days are estimates. An order starts only when what it needs is merged, and never beside an order that shares a
file. The owner merges every morning and evening, 1 January included. The A6 evidence limit is decided: per interval
(`orders/a6.md`). A6 starts after C5 stage 2 is merged. A16's deck list is decided (`orders/a16.md`). B10 and A13 have no order files yet, so check their
files against the other running orders before starting them, B10 against A18 in particular.

| Day | Start or finish | Full run covering the batch |
| --- | --- | --- |
| 28 December | Finish the B3 review and the A9 pull request. A19 runs. D10 and D9 start | #218, #223, #222 |
| 29 December | A13, A18, A20 and B10 start | A9, A19, D10 |
| 30 December | C5 stage 2 after A18. A14 after A18. A16 after A13. A15 after A20 | A13, A18, A20 |
| 31 December | C5 stage 2 and B10 continue. D3 after D10 and C5 stage 2 | D9, A14, A16 |
| 1 January | A6, A17. B9 after B10 | C5 stage 2, B10 |
| 2 January | A7. Last pull requests open by midday | The remaining batch |
| 3 January | Final full run, register update, list of what stays partial. No new features | Final head |

Make the full test suite faster after 3 January.

## Decisions of 29 December 2026

1. **#212 (B10)** merges as partial, with the dual-energy mode off by default, after its related tests are rerun on the
   current `swarm/integration`. It is not for science runs yet. The 0.1% fallback limit stays; acceptance test 1 stays
   failed.
2. **B10's shock check** was to come next. It was built and measured, failed one cold-flow test, and the owner stopped
   it the same day. It is not merged.
3. **C11** is issued before C7. **C11, C12 and A6** are issued and start now.
4. **A6** may share `docs/configuration.md`, `src/core/config.cpp` and `config.hpp` with open work. The branch that
   merges later takes in the earlier one. This exception covers those files only.
5. **A7** and **B9** are approved, not issued. **D3 goes before A7**, so A7 follows A6 and D3. **B9** starts after
   #212 merges. A7 has no equilibrium starting state for cold gas and leaves out grain collisions; B9's real
   coefficient table waits for data.
6. The full run on the current `swarm/integration`, including C5 stage 2, finishes before the next batch of merges. It
   is split over four machines.
7. Until 3 January, partial orders are finished before new ones are opened.
8. A16's two leftovers go to existing orders: shock heat lost by the dual-energy switch without MHD to A23, and the
   thermochemistry ledger's transported photoionization counts to A7.
9. **C13** takes what C12 and C11 leave open, after 3 January. A6's leftover, the shadow replay of mixed ISM ghosts,
   goes into A7.
10. **B12**, after 3 January, takes B10's failed acceptance test 1. The 0.1% limit stays.
11. #212 is merged as in item 1. **B9** is issued.

## Follow-up orders

Added on 28 December 2026 for leftovers that no order above covers. An order is issued only when its order file or
the decisions above say so. The owner approved A21 and A22 on 28 December, and A23 on
29 December, for after 3 January. The owner approved C11 and C12 on 29 December, with no date. The item list for each is in [leftovers.md](leftovers.md). `A13` is
reserved for the star-forming gas pressure fix.

Until B11 merges, runs that combine `entropy_v1`, non-ideal MHD and AMR are labelled unqualified (owner, 28 December).

| Order | Work | Lane | Needs |
| --- | --- | --- | --- |
| A14 | Memory admission follow-up: `EXP-I04`, donor lists, manifest metadata, row maps and reservations | A | A3 |
| A15 | Retry, restart, rank and ID gaps left by A1, A2, A4 and the step-end fixes | A | A2, A4 |
| A16 | Cooling, dual-energy and mixed ISM ghost leftovers | A | A5 |
| A17 | Neutrino response follow-up: `EXP-N03`, `N05-a` | A | A8 |
| B9 | Pass 21B remainder: derefinement with composition, dust, molecules and electron counts under MHD, feedback coupling, a real coefficient table | B | B3, B10 stages 1 to 3 |
| B10 | The MHD reference deck stop and dual energy (stages 1 to 3). Merges as partial: `MHD-F1` to `F3` stay open | B | B4, B5; the owner's decision on draft #212 |
| B11 | Pass 23 remainder, moved from B10 stage 4: `MHD-F1` to `F3` (`orders/b11.md`). Not on the same files as B9 at once | B | B10 stages 1 to 3; started by the owner on 1 January, ahead of A12 |
| B12 | B10 acceptance test 1: the HLLD to HLLE fallback rate on the reference deck (`orders/b12.md`) | B | B10; brought forward on 31 December; after the D3 change to `mhd_step_operator.cpp` merges |
| A26 | RUN 0 (`orders/a26.md`) | A | What the trial run lists |
| A27 | RUN 1 (`orders/a27.md`) | A | A26; what the trial run lists |
| A28 | RUN 2 (`orders/a28.md`) | A | A27; what the paper study lists |
| B13 | MHD with the effective multiphase ISM (`orders/b13.md`) | B | B10, A13 |
| A29 | RUN 0: refined gas cell IDs depend on the rank count (`orders/a29.md`); approved | A | A33 (merged, PR 342, partial) |
| A30 | RUN 1: a retried step stops on a stale memory baseline (`orders/a30.md`); approved | A | None |
| B14 | RUN 1: MHD in cold supersonic gas (`orders/b14.md`); approved | B | B12, B16 |
| B15 | RUN 1: MHD memory per cell on 4 ranks (`orders/b15.md`); issued | B | None |
| B16 | HLLD wave-speed check with HLLE fallback, MHD specification 6.2 (`orders/b16.md`); approved | B | B12 |
| A31 | RUN 1: black hole seeding occupancy and halo definition (`orders/a31.md`); approved | A | Its files free |
| A32 | RUN 0: chemistry cost once the UV background comes on (`orders/a32.md`); approved | A | Its files free |
| A33 | RUN 0: fixed-size root grid blocks, so refinement is local (`orders/a33.md`); approved, first among RUN 0 orders | A | None; A29 and the A12 gravity work wait for it |
| C14 | Tracer of material injected by black hole jets (`orders/c14.md`); approved and issued | C | PR 330 |
| P-04 | Bound subhalos, catalogue and merger links (`orders/p04.md`, added by its own branch `swarm/p04`); runs beside RUN 0 | A | None; issued 31 December |
| P-04b | History-based bound tracing, HBT+ (`orders/p04b.md`); later than P-04 | A | P-04 |
| A23 | Retry, restart and rank follow-up: what A15 leaves open (`orders/a23.md`) | A | A15; after 3 January |
| A21 | Neutrino particle follow-up: what A9 leaves open under `EXP-N04`, `N05-b` (`orders/a21.md`) | A | A9; A12 for hierarchical steps; after 3 January |
| A22 | Neutrino phase sampling: `EXP-N02` (`orders/a22.md`) | A | A9; after 3 January |
| C11 | Bright source into dense gas: the abort in the first-order transport step (`orders/c11.md`) | C | C5; issued 29 December, before C7 |
| C12 | Stellar and black hole spectral tables, `RBA-K14` (`orders/c12.md`) | C | C5; issued 29 December |
| C13 | What C12 and C11 leave open: stellar and AGN tables in one run, a run from `.param.txt` alone, lifecycle, memory admission and C11's test gaps (`orders/c13.md`) | C | C11, C12; after 3 January |
| D9 | Lightcone follow-up: MHD, hierarchical steps, HEALPix (`EXP-S03-b`) | D | D5; A12 for hierarchical steps |
| D11 | Cosmic rays from AGN jets (the jet part of `EXP-CR05-a`); not issued | D | D3 |
| D12 | Shock finder and shock injection (the shock part of `EXP-CR05-a`); not issued | D | D3 |
| D13 | Electron part of `EXP-CR01`; not issued | D | D3 |
| A24 | Admit the shared particle, gas and initial-condition memory (`orders/a24.md`); merged partial on 30 December (#267); the rest is in `leftovers.md` | A | A6 |
| A25 | Finish the adaptive chemistry evidence, `BAR-C03` (`orders/a25.md`); merged partial on 30 December (#293) | A | A6, A24 |

Added on 28 December 2026 for the physics audit findings. The owner approved each plan and its choices in `orders/`
that day. A19 and D10 are issued; the others are not yet. A16 also takes finding 3. D10 comes first, because D3 must not enable cosmic rays before it.

| Order | Work | Lane | Needs |
| --- | --- | --- | --- |
| D10 | Finding 7: cosmic ray force with the field at an angle to the grid | D | A9 |
| A18 | Findings 2 and 6: initial electrons, CMB terms in fine-structure cooling | A | B3 |
| A19 | Findings 4 and 5: supernova momentum and leftover heat | A | None |
| A20 | First-step gravity limit and growth test | A | A9 |

## Merge, test and machine rules

### Life of a work order

1. Each lane keeps one worktree and starts every order on a new branch from the tip of `swarm/integration`. Claude Code’s automatic worktrees start from the default branch, so the launch script creates these itself.
2. The worker shows the test failing, fixes the code and runs the focused tests.
3. The reviewer reruns that test on the old and new code, then attacks the change with other ranks, restart and bad input.
4. Each order runs its own new and related tests on its branch. Every finished order must be covered by a full
   `mpi-hdf5-fftw-debug` run. One run on a trial merge of several finished orders may cover them all (owner,
   28 December 2026). Report any regression. The owner merges.
5. At a checkpoint, the lead runs every CPU preset plus sanitizers. You decide when `swarm/integration` goes into `main`.

### A worker stops and reports when

- It needs a file it does not own.
- The specification leaves a physics choice open.
- The only way forward is to loosen a tolerance, test or memory limit.
- The reviewer has rejected the same order twice.
- The order turns into a rewrite of something that works.

### Machines

- The swarm runs in cloud threads or on the i7-14700F with 48 GB. Cloud threads have about 4 CPUs, 16 GB and no GPU, so heavy memory and GPU work waits for the workstation.
- On each machine, allow one full test suite or MPI run at a time, behind a shared lock such as `flock`.
- Allow two builds at once at first. Raise that only after measuring memory and time.
- Rerun any timeout alone before calling it a failure. The repo already records one caused by load.
- Give every worktree its own build directory.

### Reporting

For every requirement, the register records five things separately: source written, reachable in a run, tested, scientifically validated and performance measured. Missing data or hardware is marked blocked, never passed.

## What the swarm needs from you

Scope and legacy cooling are decided. Order C2 also needs the black hole answer below.

| Decision | Needed before | Answer or suggestion |
| --- | --- | --- |
| MHD with legacy cooling: support or refuse? | Phase 0 | Decided: refuse at startup. Move `cube_mhd_ref_v01` to a newer cooling model, because it now selects a combination that silently skips cooling |
| Black hole spin and merger fits: what happens outside their range, and where do lost momentum and angular momentum go? | C2 | Refuse the fit; record every loss as an explicit outgoing vector |
| Adaptive chemistry: evidence limit per stage or per interval? | A6 | Decided: per interval, with the rules in `orders/a6.md` |
| Ghost cells between effective and resolved ISM: which closure? | A5 | Lane A derives options and you choose |
| Recombination: case A or B, and where does the emitted energy go? | C5 | Follow the RT specification; otherwise you choose |
| Tracer mass when its host cell splits or merges | A11 | You choose; no workflow uses it today |
| Nonideal RMHD, combined recursive stepping and cosmological reduced light speed: mandatory? | C10 | Decided: all three are mandatory. Orders B8 and C10 cover them |

### Data and hardware to line up early

- [ ] Matched AREPO run and initial conditions
- [ ] Independent MHD comparison runs (REF asks for at least four)
- [ ] Full yield and wind tables that match CHUÍ’s stellar mass function
- [ ] Verified ion rates and photo-rates
- [ ] Hard X-ray, dust, cosmic-ray secondary and primary CMB tables
- [ ] Fit coefficients for merger recoil and thick disks, with their papers
- [ ] A CUDA GPU for the radiation GPU order

Missing data blocks only the order that uses it. Workers never invent a table or coefficient.

## Sources

This plan combines the integrated decision brief and four source audits dated 23 December 2026 with the repository at `6eee1a5`. The code behind A1, A2, C1, most of C2 and both startup guards was read directly. The B1 figures come from the repository’s own ledger. `RBA-F08` and most of the later queue rest on the audits. Nothing was built or run for this plan.

Claude Code behaviour: [subagents and worktrees](https://code.claude.com/docs/en/sub-agents).
