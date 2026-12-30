# Memory allocation audit (29 December 2026)

Audit of `swarm/integration` at `3bbe39e8`. It covers job 3a of the owner's steering of 29 December: every allocation
that grows with problem size, and whether it is admitted first. It changes no code. It closes no requirement. It
unblocks condition 3 (memory admitted before allocation) for the closing lane and the condition table.

**Nothing was built or run.** Every status below comes from reading the source.

The full list is [`memory_allocation_sites_20261229.csv`](memory_allocation_sites_20261229.csv), one line per growth
site: file, line, function, source text, what it scales with, admitted, reserve call, note, register rows.

**For condition 3, `yes` is needed but is not enough**, because byte counts were not checked. Read `partial`, `no`, `unverified` and `caller dependent` as not met.

"Admitted" means a `core::MemoryGovernor` reservation (or an arena or lease backed by one) is taken before the
allocation. These do not count: `setBaselineOwnedBytes` (accounting after the fact), the module registry's
reserve-then-release preflight, and a size cap that the governor never sees.

| Value | Meaning |
|---|---|
| yes | Traced by reading to the reserve call in `reserve_call`. The byte count was **not** checked against real use |
| reservation call | The line is itself a governor reservation, not an allocation |
| partial | Only some paths, or some of the bytes, are covered |
| no | No reservation found on the path |
| unverified | A reservation may cover it (often a caller or a phase estimate), but the site was not traced to it |
| caller dependent | A helper whose status depends on the caller. Not confirmed |
| outside runtime | No caller found by name, or the feature is refused at startup |
| not problem-sized | Config, names, text, tables or fixed counts |

Every `yes` assumes a governor is configured; most of these paths skip the reservation when the pointer is null.

## Biggest gaps

1. **Canonical state is not admitted.** Particle, cell, patch and sidecar arrays are built before the baseline is
   recorded (`src/workflows/reference_workflow.cpp` near lines 555 and 564).
2. **Initial-condition ingestion has no governor at all** (`src/io/ic_*.cpp`, per particle and gas cell).
3. ~~New particles from star formation, black-hole seeding and tracers grow state with no reservation.~~
   **Corrected (A24):** star and black-hole growth is reserved by `preparePopulationGrowth`
   (`star_formation.cpp:1104`, `bh_seed_provider.cpp:221`, `black_hole_agn.cpp:358`, `source_runtime.cpp:4511`).
   The CSV rows marked `no` for those sites are wrong. Only tracer injection (`tracer_support.cpp:41`) is
   unreserved, and it has no runtime caller.
4. **The restart writer** reserves nothing, although the comment in `include/cosmosim/io/restart_checkpoint.hpp` says it
   does.
5. **AGN and black-hole epoch buffers** have no reservation in the physics files or the support exchange.
6. **The uniform-grid hydro path** (geometry, row maps, faces, ghost snapshot and refresh) is mostly unadmitted. The
   AMR sweep is mostly admitted.

## First batch

Line numbers are the start of the allocating block.

| Row | Admitted | Not admitted or not shown |
|---|---|---|
| `MHD-C20-01` | Commit metadata gather, `restart_set_commit.cpp:258` (the local offer at `:251` comes first and is unverified). Restart verify and readback, `restart_checkpoint.cpp:4829`, `:5375`, `:5459` | Writer `restart_checkpoint.cpp:4237`: scheduler copies `:4296`, gas ids `:422`, gas identity `:1415`, flux registers `:1584`, temporal history `:1806`, radiation `:2070`. Cache and geometry checks `:292`, `:495` |
| `MHD-C20-02` | MHD donor lists, `composition_donor_stream.cpp:316`, `:335`, `:383`, `:606`. Non-MHD, `hydro_amr_runtime.cpp:4883` | The register's "generic controller callbacks" leftover was **not located or checked**. Face records, `composition_transport.cpp:156`, `:183`, are reserved only on the MHD path (`mhd_runtime_bridge.cpp:2278`) |
| `MHD-C20-04` | Reservations for snapshot write and readback, `snapshot_hdf5.cpp:1113`, `:1365`, `:1384`, `:2104`, `:2653`; `output_restart_runtime.cpp:699`; `snapshot_identity.cpp:27`. Not every buffer beside them was traced; see the CSV | Set marker, `snapshot_set.cpp:1210` (grows with ranks). Validator ID vector, `snapshot_validator.cpp:421` (global particle count, capped by its own budget, not the governor) |
| `EXP-S03-a` | 21 cm table `observable_pipeline.cpp:129`, provider `:608`, epoch and plan `:655` | Per-ray candidate list, `ray_geometry.cpp:292` (small, but not admitted). Other ray geometry sites are unverified |
| `RBA-K08` | Source deposit list, `rt_bh_agn_bridge.cpp:1085` | `agn_injection.cpp:190` to `:253`, `:444`, `:468`, `:689` to `:719`, `:831` to `:846`; `bh_engine.cpp:367`, `:589` to `:734`, `:1077` to `:1260`; `bh_engine_state.cpp:71` to `:84`; `source_transaction.cpp:221` to `:297`; support exchange `rt_bh_agn_bridge.cpp:116` to `:182` |
| `RBA-K10` | Patch gather and selection, `hydro_amr_runtime.cpp:5143` | Request queue, `agn_injection.cpp:509`, `:828`, `agn_refinement_queue.cpp:21`, `:56`. It is decoded before the reservation |
| `BAR-C02` | A staged-row reservation exists, `source_runtime.cpp:3270` | The containers in `baryonic_source_stage.cpp` are unverified, and no reservation was found for the replay at `source_runtime.cpp:1893`. Composition face records, shared with `BAR-H01` |
| `BAR-H01` | AMR sweep in `amr_hydro_orchestrator.cpp` (`:2565`, `:2623` to `:3151`, `:3843`, regrid `:1238`, `:4450`, `:4667`), active batch `hydro_amr_runtime.cpp:2835`, composition deltas `:1493` | Flux register entry vectors, `amr_hydro_orchestrator.cpp:3535`. Uniform path: `hydro_amr_runtime.cpp:6150` to `:6187`, `:1322`, `:625`, `:3019`, `:3152` to `:3310`; `cartesian_gas_cell_layout.cpp:290` |

## Other allocations

| Area | Admitted | Not admitted, partial or unconfirmed |
|---|---|---|
| Gravity | TreePM phase estimate and scratch (`gravity_runtime.cpp:1778`, `:1798`), leaf scratch (`tree_pm_coupling.cpp:3701`) | Zoom ID loads (`gravity_runtime.cpp:382`, `:419`), restart force cache (`:1440`). Most solver and cache sites are unverified against the phase estimate |
| Parallel and migration | Migration, decomposition, proofs, AMR exchange, composition exchange, bounded all-to-all | Particle ghost refresh (`particle_ghost_runtime.cpp:283` into `distributed_memory_hydro.cpp`) |
| Core | Sidecar blocks (`simulation_state.cpp:354`), timestep retry and hierarchy | Canonical state, active views and CFL metadata (unconfirmed). Corrected (A24): hierarchical scheduler start-up is reserved (`reference_workflow.cpp:735-750`), though its estimate appears to omit gas cells |
| MHD | Stepper and topology (`mhd_level_stepper.cpp:3410`, `mhd_level_topology.cpp:436`, `mhd_memory.cpp:212`). Most patch and workspace buffers are unverified against these | Refinement masks built before their reservation (`mhd_runtime_bridge.cpp:2877`, reserve at `:2936`) |
| Sources and stars | Parts of source staging, supernova feedback, stellar evolution. Corrected (A24): star and black-hole growth | Stellar population planning (`source_runtime.cpp:4088`, `:4589`) |
| Radiation | Runtime and transport state | Source planning vectors |
| Analysis | Power spectrum, diagnostics, neutrino linear response | Neutrino particle positions and masses (`analysis_runtime.cpp:148`, only the grid is reserved) |
| I/O | Snapshot and restart readback | Restart writer, IC ingestion, snapshot read as input (`snapshot_hdf5.cpp:2946`), `snapshot_set.cpp:794` |
| Library only | | Resonant Lyman alpha, CMB secondaries, angular and causal radiation solvers, cosmic rays |

Many vectors sized by the MPI rank count are also unadmitted. They are small.

## Site counts

These count growth statements, not bytes. One `yes` can be a tiny push and one `no` the whole particle set.

| Directory | Sites | Yes | Reservation call | Partial | No | Unverified | Caller dependent | Outside runtime | Not problem-sized |
|---|---|---|---|---|---|---|---|---|---|
| `amr` | 260 | 64 | 12 | 40 | 0 | 97 | 14 | 30 | 3 |
| `analysis` | 83 | 18 | 3 | 42 | 0 | 20 | 0 | 0 | 0 |
| `core` | 735 | 1 | 1 | 90 | 135 | 1 | 262 | 0 | 245 |
| `cosmic_rays` | 62 | 0 | 0 | 0 | 0 | 0 | 0 | 47 | 15 |
| `gravity` | 315 | 1 | 3 | 0 | 0 | 297 | 0 | 0 | 14 |
| `hydro` | 119 | 17 | 0 | 48 | 6 | 47 | 1 | 0 | 0 |
| `include` | 183 | 2 | 3 | 0 | 25 | 20 | 24 | 2 | 107 |
| `instruments` | 13 | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| `io` | 606 | 22 | 8 | 0 | 205 | 105 | 80 | 0 | 186 |
| `lightcone` | 14 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 5 |
| `mhd` | 205 | 5 | 10 | 0 | 0 | 151 | 0 | 0 | 39 |
| `neutrinos` | 103 | 30 | 1 | 18 | 0 | 54 | 0 | 0 | 0 |
| `observables` | 190 | 46 | 7 | 0 | 0 | 63 | 0 | 30 | 44 |
| `parallel` | 399 | 51 | 15 | 0 | 0 | 33 | 300 | 0 | 0 |
| `physics` | 422 | 17 | 9 | 35 | 205 | 65 | 0 | 4 | 87 |
| `radiation` | 193 | 30 | 5 | 3 | 31 | 68 | 0 | 35 | 21 |
| `spectral` | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 48 |
| `workflows` | 1199 | 212 | 105 | 219 | 85 | 375 | 77 | 0 | 126 |
| **Total** | 5149 | 516 | 182 | 495 | 693 | 1417 | 758 | 148 | 940 |

## Findings for the register

These are read from source and need the registers thread's judgement.

1. `RBA-K08` shows memory as met. The AGN and black-hole buffers above are unadmitted.
2. `MHD-C20-01` says no admission is recorded for the commit protocol. Commit metadata is now reserved. The writer is
   not.
3. `EXP-S03-a` says the collision table is not reserved. It is (`observable_pipeline.cpp:129`).
4. The #208 row says the non-MHD AMR donor list is uncapped. It is now capped (`hydro_amr_runtime.cpp:4883`).
5. #208 also says checkpoint manifest metadata is not reserved. It is now. For `MHD-C20-04`, the snapshot set marker
   and validator are not.
6. Unadmitted canonical state and IC ingestion could fail condition 3 for every row. Whether they count against each
   row is a judgement this audit does not make.

## How this was searched

1. A script scanned every function in `src/` and `include/` (boundaries from `tools/ctx/ctx.py`) for growth calls:
   `resize`, `reserve`, `assign`, `insert`, `push_back`, `emplace`, sized containers, containers built from another
   container or a call, `make_unique<T[]>`, `make_unique_for_overwrite`, `new[]`, `malloc`, `fftw_alloc` and similar.
2. Each major module was reviewed by function. `no`, `partial` and `caller dependent` were assigned by rules on file
   and function name taken from that review. **They are per function or group, not proven line by line.**
3. `yes` was then restricted to sites traced by reading from an explicit list of reserve call and covered lines.
   Every other former `yes` became `unverified`. A second review of this PR prompted that and the added search
   patterns.

## What the search can miss

- Copies that allocate without a matching pattern: `auto copy = vector;`, pass or return by value, struct copies.
- Growth through `operator[]` on maps, `operator+=`, string streams, `std::function`, and member helpers with other
  names.
- Allocations inside HDF5, FFTW, MPI and the standard library, and allocator overhead.
- A reservation that exists but is too small. No byte estimate was checked against real use.
- "Outside runtime" rests on a name search, which misses function pointers, virtual dispatch and macros.
