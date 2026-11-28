# CHUÍ MHD — Independent after-action audit, pass 05

**Date:** 2026-11-27. **Input:** `Chui-dev-main(14).zip`; predecessor `Chui-dev-main(13)(1).zip`. **Disposition:** SOURCE_ONLY / NOT_CERTIFIED. No repository mutation, configure, compile, tests, benchmark or simulation. Comparison of non-directory archive members by relative path, CRC and size: 5 additions, 46 modifications, 0 deletions. The new ledger reports HEAD `2795d11f12040b824fcdecd3fda749a70c9eeb0c`; this is a report, not independently verified Git metadata.

## Scope and basis

Read the repository copies of CHUI-MHD-REF-v1, CHUI-MHD-PERF-v1, development compatibility amendment, pass04 corrective prompt, audit dated 2026-11-27, and implementation pass04 status ledger. Compared archive changes, independently traced selected new numerical, runtime, memory, IO and transaction paths. REF checkpoint v25/G08 wording is superseded by the amendment's v26; do not reassign schema numbers. This is targeted source review, not formal proof of every kernel, nor a whole-code audit.

## Executive decision

Real progress: global epoch, run-wide magnetic checkpoint selection, R-UCT consistency correction, aspect-ratio-aware prolongation, composite seed, pre-step magnetic initialization, boundary telemetry, three-axis geometry validation, indexed output sampling, CTest labels and neutrino journal. The campaign is NOT complete. Dynamic AMR/migration and composition advection remain unimplemented (refused). The production memory planner omitted the new R-UCT lanes, and the round scheduler does not bound actual retained communication capacity. Fix these before moving into validation. No evidence justifies removing present safety guards prematurely. Preserve static synchronized CPU MHD as the initial reference tier; distributed recursive MHD, GPU, chemistry-derived coefficients and new multiphysics couplings retain their explicitly deferred/guarded status.

## Independent dispositions of the 20 previous findings

| ID | Source disposition | Evidence / remaining work |
|---|---|---|
| M03-01 | Implemented, unvalidated | `src/workflows/internal/mhd_runtime_bridge.cpp:490–535,849–861`: global canonical digest, generation and collective agreement; rank-local fingerprint only for invalidation. Stale-epoch in-process test, not production MPI. |
| M03-02 | Fail-closed, NOT implemented | `src/workflows/runtime_capabilities.cpp:454–469`: Part-2 composition refused. No accepted mass-flux transport owner integration. |
| M03-03 | Implemented, unvalidated | `src/io/restart_checkpoint.cpp:2889–2906,4180–4192`; output runtime :794; codec empty_rank marker. Actual distributed empty-rank restart still required. |
| M03-04 | Partial | bridge :214–310,538–690; topology :354–465. Some reserves precede large allocations, not all. Coefficient provider :143 still before admission. See M05-03/04. |
| M03-05 | Partial | destination-partition rounds exist; retained per-peer capacities and irreducible destinations violate intended bounded staging. M05-02. |
| M03-06 | Partial | full outer rollback, bridge staging and level images coexist; no lifetime reconciliation/measurement. M05-01 aggravates. |
| M03-07 | Fail-closed | capability :441–449; bridge bindFaces :705–714 refuses topology mismatch. Dynamic refine/coarsen and magnetic migration not implemented. |
| M03-08 | Implemented, unvalidated numerical candidate | R-UCT correction in step operator :825–967 and induction :461–470; new test covers axes and schemes. Needs multidimensional stability, fallback/energy convergence verification and formal decision documenting deviation from frozen UCT. |
| M03-09 | Partial | aspect-ratio coefficient corrected, anisotropic transfer test added. No demonstrated Toth–Roe equivalence, random cycles or production transfer. |
| M03-10 | Partial | compositeEdgePotential :130–189 wired :637–648. Imported face flux and magnetized shock preset absent; two-level stochastic test missing; cost M05-05. |
| M03-11 | Implemented, unvalidated | RuntimeResourceKey magnetic RW hydro, read-only output/analysis; `initializeMagneticState` before retry capture; `ensureMagneticState` :745–781 disallows candidate seeding. Rung-zero only by admission. |
| M03-12 | Partial | boundary integrals enabled on nonperiodic domain; accepted mass and energy/Poynting counters; divergence-output false refused. No full budget integration, topology-resolved optional output or v7 readback gate. |
| M03-13 | Partial | bridge :695–742 validates widths/origins xyz and provider digest; indexed sampler. Sampler allocation still ungoverned. |
| M03-14 | Partial | more accepted/attempted/rejected and exchange counters. No phase-class HWM, per-peer waits, RSS/PSS, accounting delta. |
| M03-15 | Labels corrected, suite incomplete | CMake :1275,2436. Eight dedicated MHD executables and restart suite labels. Real MPI and missing science gates absent. |
| M04-01 | Journal implemented, combined path fail-closed | neutrino :269–327,412–431; gravity :642–709; testLinearResponseTransactionRollback. MHD+linear response still refused. M05-06. |
| M04-02 | Fail-closed | composition and observables refused; dependency M03-02 remains. |
| M04-03 | Fail-closed | observables/instruments forbidden with MHD, publication lifecycle and budget not fixed. |
| M04-04 | Deferred | CR/RT/AGN magnetic/RM couplings remain unavailable; appropriate guard, not a completed capability. |
| M04-05 | Partial verification source | expansion with relativistic background test added; I10 gravity/wave production test missing. |

## New source findings

### M05-01 — P0: production scratch undercount after R-UCT

`src/mhd/mhd_induction.cpp:186–202,237–245` now allocates and counts **four** arrays per normal direction: two signal speeds and two induction corrections. `src/mhd/mhd_memory.cpp:89–90` correctly updates the standalone patch estimator. But `src/mhd/mhd_level_stepper.cpp:2003,2052–2057` still reserves six total signal lanes (two per direction), not twelve. `ensureAllocated:1300–1305` allocates all four lanes in each slot and `ownedCapacityBytes:1977–1983` includes them. `MhdMemoryAdmission::commit` :193–205 compares actual capacity to admitted bytes *after allocation* and rejects excess. Therefore the production estimate is structurally understated, with potential immediate refusal even for otherwise admissible runs and a temporary hard-budget violation.

For a cubic 32^3 patch each extended signal array has 33*34*34=38,148 doubles. Omitted six arrays = 1,831,104 bytes = 1.746 MiB per slot before alignment, 55.88 B per cell; eight slots omit ~13.97 MiB. These are formula values, not measurements. Do not just increase the 512 B/cell cap. Unify the allocation descriptor for both estimators and stage layout; evaluate corrected MP02; reuse/compact scratch if necessary, keeping R-UCT scientific contract. Add positive governed level-stepper admission/advance tests (existing hierarchy memory test :463–488 only tests refusal) and compare exact capacity for 32^3, rectangular, PPM/PLM, ideal and nonideal, multiple slots; strict preallocation rejection with unchanged state and governor accounting.

### M05-02 — P0 resource contract: per-round logical size is not retained communication high-water

`mhd_level_stepper.cpp:360–420` partitions destinations using globally reduced logical demand; `:2124–2133` reduces the reservation to largest logical round. `:479–509,521–546` clears vectors but does not release per-peer capacity. A round dominated by peer A followed by one dominated by peer B can leave both allocations resident; send doubles, send bytes, receive doubles, fresh receive byte payload and underlying transport staging can overlap. `ownedCapacityBytes:1955–1983` does not count these vectors (separate reservation exists but has wrong bound). Vector growth and header/reduction buffers also require accounting. Actual peak can exceed MP03 even when each round fits. Destination indivisibility also refuses a large patch instead of splitting items into edge/plane ranges (`:2150–2160`). The new 4 KiB bitwise test :640–660 is useful but does not exercise governed capacity high-water or peer alternation. Use admitted fixed pools/credits or precomputed per-peer retained capacities with explicit simultaneous lifetimes; include underlying MPI scratch and reductions, split individual destinations when necessary. Real multi-peer, multi-round fragmented and zero-work-rank tests, with fault injection and peak counters. Do not rely on clear()/shrink_to_fit as a proof of boundedness.

### M05-03 — P0 collective preparation safety

`planExchangeRounds:360–420` allocates list metadata, two global-destination arrays, and per-round boundaries before/between collectives (`allreduceSumDoubles:399`) without rank agreement on allocation success at each seam. `admitMemory:2141–2147` calls it directly. The bridge catches failures only around the whole call (`mhd_runtime_bridge.cpp:862–879`); a rank throwing during preparation may reach the outer failure reduction while others are inside a demand reduction. This is a source-derived possible deadlock, not a reproduced hang. Pre-admit planning metadata and wrap each fallible preparation stage in collective error agreement before entering its associated collective. Test injected rank-local planning failure before first and later reductions. Apply the same rule to communication exchange backend preparation.

### M05-04 — P1 incomplete pre-admission and reservation lifetime

The new directory reservation is meaningful but `mhd_runtime_bridge.cpp:214–260` creates local descriptor/byte vectors before admission; :508–509 releases the directory lease while retained remote directory metadata and function-scope gathered/local buffers still live. `mhd_level_topology.cpp:354–426` counts topology metadata already built and estimates future items before reservation, not all initial topology allocations. `mhd_runtime_bridge.cpp:143` constructs table provider without preadmission. Ensure every persistent owner and temporary lifetime is explicitly charged and replacement coexistence handled; checked multiplication, measure actual capacities, release after destruction. The post-hoc topology bound also needs a measured sizing/streaming strategy rather than unconditional huge overreservation. Test each seam at tight budget and allocation failure. Include metadata-scale snapshot index and table HDF5 reads.

### M05-05 — P1 composite seeding may be prohibitively expensive

`mhd_initial_conditions.cpp:130–189` recursively sums finest-lattice unit edges, a valuable way to enforce additive coarse/fine integrals. Work is O(2^depth) per coarse edge even away from interfaces. At depth 20 that is 1,048,576 evaluations per coarse edge. Stochastic potential :238–279 uses a dense Fourier-mode loop at every quadrature sample and constructs/copies mode vectors without seed-specific governor admission. Work scales with mode count times unit-edge evaluations. This is a deterministic cost risk, not a timed result. For Fourier modes use analytic line integrals with stable sinc limits, bounded immutable mode storage, canonical interface sums restricted to needed edges, or another verified additive construction. For other potentials bound work and preflight costs; preserve divergence and periodic mean flux. Add composite seed tests on 2+ levels, seeded reproducibility, measured-cost forecast and guard. Check intended spectral semantics (vector potential vs magnetic field spectrum) against REF and record provenance; do not silently change it.

### M05-06 — P1 neutrino transaction journal scope

Journal is a useful improvement, but `neutrino_linear_response.cpp:240–265` pre-reserves journal buffers only for linear response. `beginTransaction:269–287` unconditionally assigns current ratio and multiplier into journal vectors, including transfer-ratio mode, where those destination vectors have not been pre-reserved. `gravity_runtime.cpp:642–660` sets open before the potentially throwing neutrino begin. `restore:624–656` materializes full temporary history arrays, so peak history/sidecar/journal must be considered. Tighten begin/restore transactional preparation and admission, ensure failed begin leaves both owners closed, avoid unexpected allocation on rollback. Add transfer-ratio and first-use restart injected-failure tests; keep MHD+linear_response refusal until combined verification succeeds. This does not invalidate the existing journal algorithm by itself.

## Verification and scope

General G01–G09 all lack executed evidence. Dedicated missing tests remain I02/I06/I07/I08/I10, N02/N06/N08; R-UCT tests add useful 1D checks but oblique check tests divergence, not convergence/stability; G06 real MPI remains absent. MP01/02/03 have source but defects above; MP04/05/07/08/09/11/12 lack full qualification evidence. MP10 optional GPU deferred. BP01–10 harness is not comparative performance evidence. Preserve spec tolerances; G03 1000-step CT with MPI+dynamic AMR, G04 1e-9 closed periodic conservation, G06 1/2/4-rank diagnostics 1e-8 relative, MP02 512 B/active-cell phase+scratch, MP03 64 MiB/rank default/128 MiB approved high-memory. Do not claim a gate passed from source.

## Next pass priority

1. Close M05-01/02/03 first. These concern the currently admitted CPU reference path, not optional physics. Add source tests exercising successful governor admission and true bounded communication plus collective preparation failure.
2. Complete accepted-stage conservative composition transport and dynamic magnetic AMR/regrid/migration with atomic gas/face/ownership transactions; keep refusals until closure. These are reference requirements, not feature creep. Finish M03-04/06/09/10/12/13/14; resolve M05-04/05/06.
3. Write remaining MPI, regrid, numerical and performance test source; maintain requirement ledger with precise remaining gaps. Preserve v25/v26/v27 distinctions and MHD-off behavior. Keep advanced CR, RT, GPU and linear-response combination gated as appropriate.
4. Only after source completion, user authorizes configure/build/test/benchmark campaign. Do not remove guards merely to reach compilation. Agent recommended build now; audit disagrees with that recommendation under current source-first strategy.
