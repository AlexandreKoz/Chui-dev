# Memory allocation audit (29 December 2026)

Audit of `swarm/integration` at `3bbe39e8`. It covers job 3a of the owner's steering of 29 December: every allocation
that grows with problem size, and whether it is admitted first. It changes no code. It closes no requirement. It
unblocks condition 3 (memory admitted before allocation) for the closing lane and the condition table.

**Nothing was built or run.** Every status below comes from reading the source.

The full list is [`memory_allocation_sites_20261229.csv`](memory_allocation_sites_20261229.csv), one line per growth
site: file, line, function, source text, what it scales with, admitted, register rows.

"Admitted" means a `core::MemoryGovernor` reservation (or an arena, lease or stage transaction backed by one) is taken
before the allocation. These do not count: `setBaselineOwnedBytes` (accounting after the fact), the module registry's
reserve-then-release preflight, and a size cap that the governor never sees.

| Value | Meaning |
|---|---|
| yes | A reservation covers it, often one taken by a caller or a phase estimate |
| partial | Only some paths, or some of the bytes, are covered |
| no | No reservation found on the path |
| caller dependent | A helper whose status depends on the caller. **Not confirmed** |
| outside runtime | No caller found by name, or the feature is refused at startup |
| not problem-sized | Config, names, text, tables or fixed counts |

## Biggest gaps

1. **Canonical state is not admitted.** Particle, cell, patch and sidecar arrays are built before the baseline is
   recorded (`src/workflows/reference_workflow.cpp` near lines 555 and 564).
2. **Initial-condition ingestion has no governor at all** (`src/io/ic_*.cpp`, per particle and gas cell).
3. **New particles from star formation, black-hole seeding and tracers** grow state with no reservation
   (for example `src/physics/star_formation.cpp:1119`).
4. **The restart writer** reserves nothing, although the comment in `include/cosmosim/io/restart_checkpoint.hpp` says it
   does.
5. **AGN and black-hole epoch buffers** have no reservation in the physics files or the support exchange.
6. **The uniform-grid hydro path** (geometry, row maps, faces, ghost snapshot and refresh) is mostly unadmitted. The
   AMR sweep is mostly admitted.

## First batch

Line numbers are the start of the allocating block.

| Row | Admitted | Not admitted or not shown |
|---|---|---|
| `MHD-C20-01` | Commit metadata, `restart_set_commit.cpp:258`. Restart verify and readback, `restart_checkpoint.cpp:4829`, `:5375`, `:5459` | Writer `restart_checkpoint.cpp:4237`: scheduler copies `:4296`, gas ids `:422`, gas identity `:1415`, flux registers `:1584`, temporal history `:1806`, radiation `:2070`. Cache and geometry checks `:292`, `:495` |
| `MHD-C20-02` | MHD donor lists, `composition_donor_stream.cpp:316`, `:335`, `:383`, `:606`. Non-MHD, `hydro_amr_runtime.cpp:4883` | The register's "generic controller callbacks" leftover was **not located or checked**. Face records, `composition_transport.cpp:156`, `:183`, are reserved only on the MHD path (`mhd_runtime_bridge.cpp:2278`) |
| `MHD-C20-04` | Snapshot write and readback, `snapshot_hdf5.cpp:1113`, `:1365`, `:1384`, `:2104`, `:2653`; `output_restart_runtime.cpp:699`; `snapshot_identity.cpp:27` | Set marker, `snapshot_set.cpp:1210` (grows with ranks). Validator ID vector, `snapshot_validator.cpp:421` (global particle count, capped by its own budget, not the governor) |
| `EXP-S03-a` | 21 cm table `observable_pipeline.cpp:129`, provider `:608`, epoch and plan `:655` | Small: per-ray candidate list, `ray_geometry.cpp:292` |
| `RBA-K08` | Source deposit list, `rt_bh_agn_bridge.cpp:1085` | `agn_injection.cpp:190` to `:253`, `:444`, `:468`, `:689` to `:719`, `:831` to `:846`; `bh_engine.cpp:367`, `:589` to `:734`, `:1077` to `:1260`; `bh_engine_state.cpp:71` to `:84`; `source_transaction.cpp:221` to `:297`; support exchange `rt_bh_agn_bridge.cpp:116` to `:182` |
| `RBA-K10` | Patch gather and selection, `hydro_amr_runtime.cpp:5143` | Request queue, `agn_injection.cpp:509`, `:828`, `agn_refinement_queue.cpp:21`, `:56`. It is decoded before the reservation |
| `BAR-C02` | Staged source rows, `source_runtime.cpp:3268` to `:3279` | Composition face records, shared with `BAR-H01` |
| `BAR-H01` | AMR sweep in `amr_hydro_orchestrator.cpp` (`:2565`, `:2623` to `:3151`, `:3843`, regrid `:1238`, `:4450`, `:4667`), active batch `hydro_amr_runtime.cpp:2835`, composition deltas `:1493` | Flux register entry vectors, `amr_hydro_orchestrator.cpp:3535`. Uniform path: `hydro_amr_runtime.cpp:6150` to `:6180`, `:1322`, `:625`, `:3019`, `:3152` to `:3310`; `cartesian_gas_cell_layout.cpp:290` |

## Other allocations

| Area | Admitted | Not admitted, partial or unconfirmed |
|---|---|---|
| Gravity | TreePM phase estimate and scratch (`gravity_runtime.cpp:1778`, `:1798`), leaf scratch (`tree_pm_coupling.cpp:3701`) | Zoom ID load (`gravity_runtime.cpp:382`), restart force cache (`:1440`) |
| Parallel and migration | Migration, decomposition, proofs, AMR exchange, composition exchange, bounded all-to-all | Particle ghost refresh (`particle_ghost_runtime.cpp:283` into `distributed_memory_hydro.cpp`) |
| Core | Sidecar blocks (`simulation_state.cpp:354`), timestep retry and hierarchy | Canonical state, scheduler arrays at first build (`time_integration.cpp:1680`), active views and CFL metadata (unconfirmed) |
| MHD | Stepper and topology (`mhd_level_stepper.cpp:3410`, `mhd_level_topology.cpp:436`, `mhd_memory.cpp:212`) | Refinement masks built before their reservation (`mhd_runtime_bridge.cpp:2877`, reserve at `:2936`) |
| Sources and stars | Source staging, supernova feedback, stellar evolution | Star formation growth, stellar population planning (`source_runtime.cpp:4088`, `:4589`) |
| Radiation | Runtime and transport state | Source planning vectors |
| Analysis | Power spectrum, diagnostics, neutrino linear response | Neutrino particle positions and masses (`analysis_runtime.cpp:148`, only the grid is reserved) |
| I/O | Snapshot and restart readback | Restart writer, IC ingestion, snapshot read as input (`snapshot_hdf5.cpp:2946`), `snapshot_set.cpp:794` |
| Library only | | Resonant Lyman alpha, CMB secondaries, angular and causal radiation solvers, cosmic rays |

Many vectors sized by the MPI rank count are also unadmitted. They are small.

## Site counts

These count growth statements, not bytes. One `yes` can be a tiny push and one `no` the whole particle set.

| Directory | Sites | Yes | Partial | No | Caller dependent | Outside runtime | Not problem-sized |
|---|---|---|---|---|---|---|---|
| `amr` | 254 | 147 | 62 | 0 | 12 | 30 | 3 |
| `analysis` | 82 | 41 | 41 | 0 | 0 | 0 | 0 |
| `core` | 726 | 3 | 90 | 135 | 258 | 0 | 240 |
| `cosmic_rays` | 59 | 0 | 0 | 0 | 0 | 44 | 15 |
| `gravity` | 312 | 298 | 0 | 0 | 0 | 0 | 14 |
| `hydro` | 117 | 62 | 48 | 6 | 1 | 0 | 0 |
| `include` | 178 | 20 | 0 | 25 | 1 | 2 | 130 |
| `instruments` | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| `io` | 596 | 134 | 0 | 198 | 80 | 0 | 184 |
| `lightcone` | 14 | 9 | 0 | 0 | 0 | 0 | 5 |
| `mhd` | 201 | 164 | 0 | 0 | 0 | 0 | 37 |
| `neutrinos` | 101 | 85 | 16 | 0 | 0 | 0 | 0 |
| `observables` | 186 | 113 | 0 | 0 | 0 | 30 | 43 |
| `parallel` | 386 | 96 | 0 | 0 | 290 | 0 | 0 |
| `physics` | 408 | 89 | 34 | 195 | 0 | 4 | 86 |
| `radiation` | 174 | 103 | 0 | 16 | 0 | 34 | 21 |
| `spectral` | 43 | 0 | 0 | 0 | 0 | 0 | 43 |
| `workflows` | 1173 | 664 | 234 | 75 | 75 | 0 | 125 |
| **Total** | 5022 | 2040 | 525 | 650 | 717 | 144 | 946 |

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
   `resize`, `reserve`, `assign`, `insert`, `push_back`, `emplace`, sized containers, `make_unique<T[]>`, `new[]`,
   `malloc`, `fftw_alloc` and similar.
2. Each major module was reviewed by function, with callers checked where the status turned on them.
3. The CSV statuses were then assigned by rules on file and function name, taken from that review. **They are per
   function or group, not proven line by line.** Check a line against the source before acting on it. Some `reserve`
   hits are governor reservations rather than allocations.

## What the search can miss

- Copies that allocate without a matching call: `auto copy = vector;`, pass or return by value, constructors from
  another container, struct copies.
- Growth through `operator[]` on maps, `operator+=`, string streams, `std::function`, and member helpers with other
  names.
- Allocations inside HDF5, FFTW, MPI and the standard library, and allocator overhead.
- A reservation that exists but is too small. No byte estimate was checked against real use.
- "Admitted by the caller" was spot-checked only, and there may be a second, unreserved caller.
- "Outside runtime" rests on a name search, which misses function pointers, virtual dispatch and macros.
