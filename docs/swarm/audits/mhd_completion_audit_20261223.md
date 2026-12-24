# CHUÍ / CosmoSim — MHD completion audit and final engineering register
**23 December 2026 | Post-Pass 20A/20B/20C and host-link corrections | Independent static audit**

## 1. Verdict and scope

The reference classical ideal and non-ideal MHD code is substantially implemented. The latest distributed, composition and I/O patches are real production-path changes, not merely designs. There is no basis to repeat Passes 13–20 wholesale. **CHUI-MHD-REF-v1 (ideal/nonideal) and PERF-v1 remain NOT_QUALIFIED.** The next critical implementation is Pass 21A, the deterministic tiled execution and whole-live-set admission architecture. Pass 21B closes the thermochemical production lifecycle after 21A. Mathematical closure, remaining shared-runtime correctness, and measured scientific/performance qualification follow. Narrow P0 defects can be repaired independently of the tile kernels.

### Provenance

- Current attachment: `Chui-dev-main(18)(1).zip`, 1,448 regular file entries, SHA-256 `a3f0ae8f3f0440a8fed750eb40242d192e9f227f66d640eb1ad00c4987680782`, ZIP comment `6eee1a5e2cf23524b7f10ea3ecb31d163b9ee952`.
- Previous independently audited attachment: `Chui-dev-main(17)(1).zip`, 1,420 files, SHA-256 `f2d853fe347bfa36c2c5eb9e5ff11effdc2ee5be32e816b30237345ddf347726`, ZIP comment `5e31baadbf77ede1a9c210854d79a7f0175ba721`. Both pass archive CRC checks. Actual uncompressed byte comparison: **64 modified, 28 added, zero deleted, 1,356 unchanged**. Not a Git ancestry proof.
- Normative: `docs/architecture/chui_mhd_architecture_specification_v01.md` (REF), `chui_mhd_memory_performance_specification_v01.md` (PERF), `chui_mhd_dev_branch_compatibility_amendment_v01.md` (R1–R7). All three unchanged byte-for-byte. Project memory architecture/governance document §§6–9 also requires pre-allocation scheduling, phase reuse, bounded messages, explicit old/new coexistence. AGENTS.md and developer workflow contract govern this audit.
- Evidence: exact source, test registration, unchanged specification and previous `chui_mhd_independent_audit_20261222_pass20.md` plus Pass 20A/B/C prompts and ledgers, repair ledgers, ADR-MHD-TRANSACTION-001, ADR-MHD-STREAM-001, ADR-RESTART-SET-001, ADR-SIDECAR-HOST-001 and ADR-UNITS-001. The archive includes ledger entries dated December 24; these are reproduced as **dates stamped in the source**, not an assertion that a future execution has been witnessed.
- No repository changes, compilation, CTest, benchmark execution or external reference run performed during this independent audit. PASS below always means **reported** if referring to a run. Static source evidence is cited by relative file path and line/function. Historical gate coverage inherited from the previous audit is retained where the files and specs are unchanged; this is not a new mathematical proof or exhaustive reinspection of all unchanged source. No percentage of readiness.

## 2. What Passes 20A, 20B and 20C genuinely achieved

| Prior finding | Current assessment | Source and limits |
|---|---|---|
| R20-01 first forecast with global mu | Corrected on implemented route | `prepareCompositionMode` at bridge :430–434, `HydroAmrRuntime::initializeMagneticState` / `prepareGasComposition` at hydro runtime :4240–4269; restore/init before bind, max-rank composition mode. Fresh and restarted production runtime forecast fixture reported, ungoverned. Full TimeCoordinator governed table run still blocked. |
| R20-02 local preparation, terminal fault and leases | Substantially corrected | Bridge candidate mode lease and vote, attempt stage lease before flux, actual retained checks, sparse capacity stays charged, typed terminal errors propagate (`core/terminal_fault.hpp`, `distributed_memory_mpi.cpp:234–241`); remaining initial/restored composition and row-map admission, donor cap ordering (C20-02 below), legacy MPI sites, typed budget error. |
| R20-03 gas/composition/face publication and cache | Substantially corrected | `mhd_runtime_bridge.cpp:1575–1690`: prepare gas, boundary and normative divergence before stepper acceptance; noexcept publish, commit composition, recalculate mu/T. Cache owner and rederive at layout events. Local attempt retry not whole-step rollback (F8). |
| R20-04 bounded composition donor completion | Source route implemented; production run still open | `composition_donor_stream.cpp` windowed requests/responses/corrections; `hydro_amr_runtime.cpp:5021–5058` calls it with governor, live bytes, epoch and SSPRK2 stage. Helper 2/4-rank exact oracle reported, production wrapper not exercised under table+composition. |
| R20-05 scratch cap + deterministic tile | Unchanged, critical blocker | `mhd_level_stepper.cpp:2818–2924` still constructs max-shaped whole-patch reusable slot plan, patch-resident rollback, EMFs, records and stage lanes. No genuine intra-patch tile scheduling. |
| R20-06 migration/geometry/startup | Substantially corrected in production magnetic path | `migration_stream_exchange.cpp`, `migration_wire.cpp`, `startup_partition_proof.cpp`, `amr_geometry_assurance.cpp`: direct ranges/private candidate, exact stable-ID/word proof, elected-owner corner routing, shared cap. Test reported patch >64 MiB streamed; finite-mu derived cache fix. Generic controller allocation remains partial, source metadata scaling and batched particle cost need qualification, physical coarsening and G07 remain. |
| R20-07 collective output and restart | Substantially corrected; narrower P0 edge remains | `restart_set_commit.cpp`, `restart_set.cpp`, `snapshot_verification.cpp:38–40`: staged/verified members and set marker; runtime chooses v7, wide-row byte cap, sharded and collective face on/off/SHA; memory pool shrink/refusal. Tests hand-built state, not an evolved MHD state. C20-01/03/04 below. |

The new ledger also records post-20B host-link repairs: production migration previously refused hosted BH/tracer links; now remap ownership, and the follow-up `amr_sidecar_host_remap.cpp` with `collective_regrid_transaction.cpp:330–336` plans private regrid link updates. `tests/integration/test_amr_regrid_sidecar_hosts.cpp` explicitly checks the *refine* path; its header states workflow continuation after derefinement is still broken. Do not re-open the original host-link defects wholesale, but verify both paths in production.

### Reported execution, kept separate from current independent evidence

| Patch | Reported runs | Scope boundary |
|---|---|---|
| 20A | MPI/HDF5/FFTW debug, 50 PASS + 1 MP02 skip for baseline/final focused 51; 6 newly named tests PASS; CPU 9 PASS + 1 HDF5 skip | No full suite of 469 tests on this tree; no governed table lifecycle |
| 20B | MPI/HDF5/FFTW debug 91 PASS + 1 MP02 skip of 92 selected; CPU 36 PASS + 3 skips of 39; migration/geometry 1/2/4, donor 2/4 | No full suite; no multi-node shared pressure; CPU no-HDF5 production-path zero-second success not evidence |
| 20C | MPI/HDF5/FFTW debug 101 selected, zero failures, 2 skips (MP02 and Python); final 33/33 related tests; MPI+serial-HDF5 writer 3/3; CPU selected 28, zero failures, 4 skips | Hand-built magnetic state, no advancement; limited final rerun; no other final presets |
| Later host updates | Repair ledger reports all-field hosted migration tests and regrid host correction, reports failure on production derefine | Not a full final suite; test header deliberately excludes continuation after merge |

Earlier December 22 broad build/test stabilization is valuable regression evidence but precedes 92 changed/added files. It cannot be called a current full-matrix pass. No identified new registered test failure in the three focused pass reports except documented skips/dependency setup, but the separate derefinement reproduction is open. Do not add all totals together: suites overlap.

## 3. Current P0 residuals (small corrective packages, not repeat campaigns)

### C20-01 — Restart set authority must not become externally visible before collective acceptance

**Confirmed source ordering gap; failure at durability boundary is a source-level risk, not a reproduced failure here.** In `src/workflows/internal/restart_set_commit.cpp:148–170,259–279`, members are renamed, root writes the completion marker, then the next phase verifies set membership on all ranks. A marker is already readable before the subsequent collective acceptance can fail (the fixture injects restart_set_acceptance failures). On ordinary failure, each rank independently discards its member; the root's removal of the marker is not ordered before other ranks remove their members. Thus the comment's guarantee that no reader sees a marker naming deleted members is not globally established. A concurrent reader could accept a set subsequently withdrawn.

A further concrete exception boundary: `src/io/transactional_file.cpp:225–232` renames then syncs the parent directory; default durable publication is true (`include/cosmosim/io/restart_set.hpp:81,100`). A sync failure after successful rename can leave the final file/marker visible while `published` / `marker_written` flags remain false (set only after the helper returns). Presence is not assurance of success. Earlier sets must be preserved; do not blindly delete a marker or path from another generation.

**Exit:** agree visibility, identity, digest and all fallible member validation before the final authority edge; explicit ownership receipts across rename/durability failure; make recovery and post-commit failure semantics explicit, never delete a truly accepted set. Fault injection before/after rename/directory sync, marker before/after visibility, rank-local rejection, prior accepted bytes, incomplete set discovery and clean retry at 1/2/4 ranks. A portable process-crash/shared-FS guarantee must state actual OS/storage assumptions. Use the existing marker/transactional helper contract, not a second restart schema.

### C20-02 — Donor communication cap must be enforced before the donor population allocation

**Confirmed ordering, not a measured cap violation.** `src/workflows/internal/composition_donor_stream.cpp:270–305` creates `requiredRemoteDonorIds()`, groups, and `beginRemoteDonorFractions` before the cap window agreement. `src/physics/composition_transport.cpp:211–219,234–243` grows a vector of IDs (before deduplication), then allocates the complete donor fraction table. The stage phase lease exists in `mhd_composition_attempt.cpp:119–129`; the new cap calculation subsequently includes table/index bytes. But the cap is checked after those arrays can exist; the index lease declaration after PeerGroups also releases before group storage at scope exit. Analogous corrections index prep :486–526 and unleased empty-peer offsets merit inspection. Do not misrepresent this as an absence of host-governor protection: it is a residual **aggregate communication-cap** pre-admission and capacity-lifetime issue, although the stage lease also requires a proven true high-water including transient IDs. `settleStage` checks retained capacity after distributed completion, not the maximum during preparation.

**Exit:** calculate conservative upper bound or bounded exact count from borrowed records before constructing population metadata; collective cap/phase admission before allocation; track actual capacities including temporary deduplication and simultaneous A/B donor/correction storage, zero-work peers, reused arrays and lease destruction order. If only a protocol unit fits, window/stream the population or reject before mutation. Tests: cap below required IDs/table, asymmetric rank rejection at preparation, no uncharged peak, low cap and increasing populations, bitwise cap-independent order. Re-test real HydroAmrRuntime wrapper after 21A. Generic controller non-production callbacks still have postallocation bound (20B §1); close if supported API or constrain explicitly to bounded callback, not a blanket production rewrite.

### C20-03 — Production AMR derefinement and gas global rollback are separate shared-runtime blockers

**Reported reproduction + source guard, not independently run.** New `docs/repair_open_issues.md:1–8` says a gas-only production run fails after derefinement with `gas KDK fresh-force cell index is outside the active slot map`; source `src/workflows/gravity_runtime.cpp:3216–3223` checks precisely that index. Do not remove guard: fix the authoritative scheduler row/ID and gravity force-slot rebuild/epoch at accepted layout change, preserving KDK chronology. Run actual refine → derefine → advance with MHD off and on, stale-map negatives, MPI migration of host family, checkpoint/restart and no stale kick to replacement cell. The ledger additionally leaves tracer host-mass semantics open (model owner decision), and an unused direct gas-migration API refuses removal of a hosted cell. Do not conflate these with the fixed host-remap path.

**F8 unchanged:** `time_coordinator.cpp:1272–1283,1556–1580` has rollback only where a valid force endpoint exists; gas/global nonhierarchical layout fails closed on rejection. Local SSPRK2 retry (20A) is not the global transaction. To claim whole-step retry for MHD, implement and memory-admit exact gravity/source/scheduler/integrator/sidecar rollback or reviewed equivalent; inject rejection after gas/gravity/source changes and prove same-runtime clean retry. If owner chooses a fail-closed rather than retryable supported tier, record explicit requirement change; do not label F8 fixed. Legacy MPI methods still throw untyped errors; audit all MHD-reachable calls, prohibit another collective after terminal communicator failure. No claim of process-loss recovery.

### C20-04 — Runtime I/O verification and metadata governance

`snapshot_verification.cpp:38–40` correctly selects v7. 20C §7 and the function confirm that runtime readback does **not** compare live derived MagneticField and optional /MHD/FaceFlux against output values; the test does so. Add bounded verification of shapes, ID/order, units and per-owned fields/hashes; preserve v7 face-off semantics and provider SHA independent of face output. Check both structural and full policies. Checkpoint set offers and manifest are unleased O(ranks) gather/strings at `restart_set_commit.cpp:238–256` (explicit limitation in 20C §4); reserve/count metadata and opaque library overhead as applicable, include actual I/O high-water and node reserve. Verify all member digests collectively on resume, reject wrong set/hash/schema. Automatic newest accepted checkpoint discovery is a workflow convenience unless made required; acceptance of explicit set is mandatory already. RT collective radiation export is a separate integration requirement, not a reason to redesign the core MHD writer.

## 4. Largest remaining implementation: Pass 21A, deterministic tile and workspace architecture

### Evidence of blocker

- 20A §6: governed 16³ table+composition needs **3,069,824 B** against **2,097,152 B**, approximately **749.47 B/active real cell**, 46.4% above cap. Ideal+composition admitted for one 48³ patch but refused on 16³, 32³, 40³ and two 48³ leaves. Older Pass 20 calculation for 32³ nonideal+lane is approximately 631 B/cell; do not regard this as new measured capacity. 20B fixture deliberately selects 64×32×32 with earlier 529 B/cell and seeds before composition. Larger fixtures are not a solution to MP02.
- CMakeLists.txt:1558–1563 still defines SKIP_RETURN_CODE 77 for integration_mhd_composition_production_path; test :315–326 still returns 77 on real admission refusal. Current implementation does not satisfy mandatory production table route by running with no governor.
- Whole-patch slot and resident plan remains at stepper :2818–2924. It accounts full-patch rollback, stage faces, increments, EMFs, gas/energy records, halo imports, optional RKL2 and per-stage mass integrals, particle closure lanes, maxima of reused workspaces. A tile reduces slot-local padded primitives/reconstruction/etc, not automatically the level-resident term. Retained capacity and denominator matter, including underfilled final batches.

### Mandatory work and objective exit

1. Produce explicit per-phase live-set graph (canonical exclusions, rollback, stage, composition deltas, nonideal, RKL2, per-thread arena, scratch maps, I/O and MPI classes) and byte reconciliation. Tile selection for every valid rectangle must preserve patch geometry and original global stage order. Shrink by deterministic tile sizes if full patch cannot fit; release/reuse conflicting phase scratch. Reduce resident lanes through actual lifetime aliasing or a mathematically equivalent reversible algorithm, not reclassification. No duplicate state authority or artificially larger active-cell denominator.
2. Keep one global stage barrier before shared face/edge authority and CT; tile overlap is read-only stencil context; exclusive face/edge update ownership, deterministic FP accumulation across tile and worker order; do not turn SSPRK2 into tile-by-tile substeps or recompute using already-updated neighbors. Keep Hall/RKL2 and boundary/reflux integrals consistent. Govern all arenas, no synthetic scratch on empty ranks.
3. Real governed 32³ PPM with ideal and all nonideal operators + table/stored composition: ≤512 B/active real cell counted at simultaneous phase+scratch peak (16 MiB per 32³). Include 16³/64³, anisotropic patches, mixed shapes, multi-tile/patch, final partial groups, 1/2/4 rank and workers, small headroom, intentional refusal. Do not simply up cap, disable operators, drop rollback, simplify reconstruction or bypass governor. Preserve bitwise equivalence where reference deterministic contract applies and existing numeric tolerances otherwise; independently compare original whole-patch feasible run.
4. Exhibit actual capacity, attempted and accepted high-water, per-stage/per-worker numbers; 100 accepted fixed-topology iterations after warmup with ≤2% growth. Compare no fabricated time savings. Preserve old nonmagnetic regressions and native FP contraction policy.

## 5. Pass 21B — Finish thermochemistry (M07-09/M07-10), and connect the entire real pipeline

The stored composition particle census and SSPRK2 transport now exist, as do local stage D/H/I/H/D coefficient hooks, first-mode agreement, donated fractions and atomic publication. Do not rebuild these from scratch. Current guard `mhd_runtime_bridge.cpp:459–489` refuses multi-rank table+composition; `composition_particle_closure.cpp:65–69` explicitly refuses equilibrium_primordial because element lanes alone do not store ionization state. `thermochemistry.cpp:462–475` already has T(u) equilibrium root iteration; reuse the chemistry owner with correct radiation rates, physical units, stage thermal energy and failure semantics. No default or stale mu for active stored species, no fabricated live carrier conductivity.

- Demonstrate fixed hybrid/detailed and supported adaptive/tagged sparse chemistry, light species, heavy elements, C+/CO, ladder, dust and electron particle counts. Analytic reference model constant and equilibrium implicit closure each need independent oracle. Verify mass-weighted P/M_c with ghost/restricted/prolonged donors, M^n+D_A stage-B donors, final M^n+D_A/2+D_B, floors/element budgets, no duplicate composition transport.
- Integrate actual production `TimeCoordinator → HydroAmrRuntime → bridge → level stepper → donor stream → publication`. First forecast fresh/restart should choose the proper table temperature axis and predicted stiffness. Require real 1/2/4 rank runs with zero-work rank, changing chemical composition, variable sign Hall and no extrapolation, refinement and coarsening/migration, source updates, feedback coupling where supported, full checkpoint continuation and v7 snapshots face on/off.
- Remove MPI refusal only once path implemented and discriminating tests pass; make MP02-related skip an explicit required positive gate when relevant dependencies available, without weakening physical tolerances. Real-table provenance/hash, synthetic analytic independently checked table, invalid table/hash restart refusal.
- Cover inherited direct admission edges from C20-02/03/04. Report blocked whole-step rollback or supported model honestly; no "qualification by bypass."

## 6. Pass 23 — Mathematical consistency (F1/F2/F3 and numerical residuals)

These were explicit open obligations in Pass 11 §C.2–4 and have not been modified by 20A/B/C. The next package should be narrowly numerical, after tile API and acceptance boundaries are stable (independent derivations can start earlier).

| Item | Required closure |
|---|---|
| F1 constrained transfer | Derive metric-aware anisotropic ratio-2 transfer: boundary flux restriction, exact daughter divergence, discrete curl compatibility and independent rank/constraint analysis of interior face unknowns; demonstrate on noncubic cells, nonuniform AMR/MPI and mixed refine/coarsen transactions. A divergence-only minimum-norm solution does not by itself prove compatible curl. G07 boundary flux and thermal positivity/energy checks before publishing. |
| F2 R-UCT | Prove/test 1D reduction to Riemann induction flux, all axes and edge orientations, multidimensional upwind signal/fallback coordination, HLLD/HLLE energy consistency, D*C=0 and same authority across tiles and patch/MPI interfaces. Verify with independent manufactured data not implementation self-comparison. |
| F3 nonideal energy | Discrete magnetic-energy change, Poynting/boundary work, thermal energy, kinetic/expansion/gravity/cooling/source work, floor corrections, numerical dissipation and physical Ohmic/ambipolar Joule heating. Hall physical heat exactly zero; track any numerical transport separately; energy closed periodic ≤1e-9. Include stage, RKL2, Hall subcycle and D/H/I/H/D integral consistency. |
| N06/I01/N03 | Full variable-coefficient expanding manufactured solution ≥1.8 order; full 32/64/128 axial and oblique Alfvén convergence; Hall phase ≤2% at 128 and group convergence/polarity. Corrected old helicity/shock/periodic fixtures are not the complete campaigns. |
| F8/C20-03 | Shared-runtime scheduler/force ownership, global failure safety as above, accepted-state chronology. Keep independent numerical math distinct from runtime errors. |

## 7. Full specification coverage register

| REF section | Current status and pending contract |
|---|---|
| 1–3 mission/reference | Frozen v1: second-order unsplit FV, SSPRK2, MC/PPM, HLLD→HLLE, UCT-HLL, f64 integrated face truth, ratio-2 CT, D/H/I/H/D. No normative change. |
| 4 equations and units | Operators present; F3, I09/I10/N06 actual convergence, paired length-unit coverage. |
| 5 state topology | Face authority and derived B implemented; exact migration and direct streaming improved; long-run all boundaries and regrid verification. |
| 6 spatial solver/energy | Source implemented; tile, F2 and smooth/floor budgets. |
| 7 CT/AMR/MPI | Synchronized dynamic regrid/migration and halo exist; production derefine, F1, G06/G07/G03, complete exact authority and memory tests. |
| 8 nonideal | Constant/table provider, explicit/RKL2 and Hall subcycles; 21A/B, F3, N-campaign. |
| 9 source coupling | Stored-species source path, transaction and caches improved; equilibrium/real MPI/table/AMR and whole-step ownership pending; coupled optional physics profiles separate. |
| 10 initial/boundary | Seed/import paths and periodic/open/conducting walls exist; production rank/boundary/IC tests complete later. |
| 11 API/runtime | Production bridge in canonical stage chain; tile and closure changes maintain owner, parser schemas, derived cache; no second scheduler. |
| 12 config | Existing profiles and explicit refusals; positive production admission after 21A/B. |
| 13 output | v7 and v26 production writers and set marker, I/O cap reported; C20-01/04, evolved restart, integrity and actual process memory evidence. |
| 14 resources | PERF matrix below; largest open architecture 21A. |
| 15 determinism/observability | Better votes, typed terminal paths, phase/cap telemetry; F8, full error/budget/normalizer reporting, source/work rank accounting. |
| 16 validation | 27 gates, none newly certified; see matrix. |
| 17 research promotion | Separate, controlled by versioned promotion and Pareto evidence, not a requirement for initial reference release. |
| 18 sequence | M0–M1 substantial; M2–M4 partial; M5 campaign missing complete evidence; M6 optional/extension. |
| 19 compatibility | Preserve legacy profiles, source, normalized config/hash/schema; full final build matrix. |
| 20 release | REF-I, REF-NI and PERFORMANCE_QUALIFIED not established. |

Compatibility amendment R1/R6 replaces historical v25 magnetic/v24 nonmagnetic references with v26 MHD/v25 non-MHD, science v7/v6; separate existing combined RMHD schema v28 (and RT schema v27 where applicable) must retain own contracts. R2/R3 preserve existing nonmagnetic recursive stepping and energy behavior, synchronized MHD by default; R4 existing scheduler/source ownership, R5 genuine constant/table physics vs conditional live chemistry, R7 historical evidence not qualification.

### 7.1 All general, ideal and nonideal gates — remaining evidence

Source fixtures exist for many items. All gate judgments below are **NOT_QUALIFIED**; not claims that every test is absent or failing.

| Gate | Required benchmark and current gap |
|---|---|
| G01 | Zero B invariant and hydro equivalence, same analytic order ≥1.8, legacy off regressions after tile/shared repairs. Partial. |
| G02 | D*C=0 all periodic/open/reflective/nested AMR/MPI ≤1e-12; include tile and anisotropic metrics. Partial. |
| G03 | 1,000 accepted dynamic AMR/MPI intervals normalized div ≤1e-11 with B_ref/A_ref/eps; telemetry stores B_ref but hydro counters lack export. Partial. |
| G04 | Periodic mass/energy/momentum ≤1e-9 no source/floor; total budgets and source subtraction. Partial. |
| G05 | Floors ≤1e-8 initial absolute E, smooth fallback ≤0.001, no unexplained nonfinites. Partial. |
| G06 | 1/2/4 rank integral ≤1e-8, same-topology restart key fields ≤1e-10; full evolved migration/restart, not static transfer alone. Partial. |
| G07 | Ratio-2 cycles exterior flux to roundoff, E ≤1e-9, positivity, failure before authority and actual derefinement. Partial. |
| G08 | v26/v25/v7 and completed marker; invalid table SHA/missing fields refused; strong new focused C20 evidence, evolving roundtrip and residuals pending. |
| G09 | Bounded scratch/comm, hard ceiling, off no arrays. MP02 actual blocked. |
| I01 | Axial/oblique 32/64/128 cells/wavelength, phase/amplitude L1 order ≥1.8; current focused axial 64/128 and smaller oblique workload not full gate. |
| I02 | Fast/slow magnetosonic and entropy eigenmodes second-order, speed/polarization. Incomplete. |
| I03 | Brio–Wu ordered waves/refinement to independently sourced high-res reference. Partial. |
| I04 | Orszag–Tang energy, morphology, magnetic spectra convergence. Incomplete. |
| I05 | Stationary/translating field loop deformation, spurious out-of-plane field, Galilean error. Partial. |
| I06 | Low-beta rotor/blast/current sheet positivity, fallback, conservation, no hidden diffusion. Partial. |
| I07 | Turbulent dynamo growth/saturation and spectra across resolution/codes. Full campaign missing. |
| I08 | Shock/loop through actual AMR/MPI boundaries, time-integrated EMF completion and regrid. Partial. |
| I09 | Homogeneous B_comov invariant 1e-12, B_phys∝a^-2, comoving magnetic E∝a^-1. Substantial source; final evidence needed. |
| I10 | Cosmological waves/gravity second-order, no double source, independent comparison. Incomplete. |
| N01 | Ohmic decay ≤1% at 128, spatial order ≥1.8. Partial. |
| N02 | Ambipolar wave/C-shock diffusion, heating, profiles and nonnegative thermal heat. Incomplete. |
| N03 | Hall whistler phase ≤2% at 128, group/phase convergence and sign reversal. Corrected helicity oracle RP, full campaign pending. |
| N04 | Hall-only periodic physical Joule heat zero, total E residual ≤1e-9. Partial. |
| N05 | Strong table variability/charged grains, no extrapolation, signed eta_H, interpolation convergence and hash restart. Actual coupled production blocked. |
| N06 | Variable-coefficient expanding D/H/I, manufactured order ≥1.8 and EMF/work consistency. Incomplete. |
| N07 | RKL2 vs explicit matched accuracy, no overshoot/floors beyond G05. Partial. |
| N08 | Collapse, magnetic braking/M-to-flux, thermodynamics/angular momentum resolution and independent comparator. Full campaign missing. |

At least four representative independent cross-code scientific comparisons required by REF §16.4 (Alfvén wave, Orszag–Tang, AMR loop, Ohmic/Hall case); relevant Athena++/AthenaK, IDEFIX and AREPO data/controls with provenance. External datasets must be provided/generated legitimately; no invented results. Cross-code requirement cannot be marked passed based on synthetic tests.

### 7.2 PERF coverage and memory acceptance

PERF §§1–5: fixed envelopes, accounting and ownership exist; measured reconciliation missing. §§6–7 deterministic tiling/per-worker bounds open. §§8–9 bounded MPI, migration and regrid greatly improved but C20 residuals and scaling/coexistence remain. §10 stiffness control present, cost/accuracy qualification open. §11 optional accelerator. §12 output improvements, final stage metadata and runtime readback. §13 partial telemetry. §§14–15 mandatory workload/evidence, §16–20 promotion and release follow measured results.

| MP | Contract and pending evidence |
|---|---|
| MP01 | f64 face/edge owned capacity within 1% of exact aligned geometry, itemize other bytes (not RSS). Measure. |
| MP02 | ≤512 B/active real cell, 32³ PPM, actual combined phase+scratch; critical open 21A. |
| MP03 | ≤64 MiB/rank combined send/receive/reduce, 128 approved; streaming tests substantial, donor pre-admission and real pipeline/pressure/scaling pending. |
| MP04 | 48 GiB workstation, ≤42 GiB whole-host actual, reserve 6 GiB, nominal 36 GiB. Rank RSS/PSS plus opaque overhead, not lease total alone. No measured complete fit. |
| MP05 | warm-up + 100 accepted fixed-topology intervals ≤2% capacity growth except documented state change. Full path missing. |
| MP06 | Exact old+new+scratch+wire before mutation; migration/regrid evidence much improved; real coarsen/chemistry and shared node stress pending. |
| MP07 | Disabled no face/edge/coefficient arrays, ≤1% peak memory and ≤3% median time vs pinned pre-MHD legacy baseline. Not measured. |
| MP08 | ≤8 MiB extra MHD I/O staging or smaller with reserve, no full duplicate; focused shrink test reported, final real pipeline/metadata/RSS. |
| MP09 | 16³/32³/64³ exact face slope and comm plateau under bigger populations. Partial migration evidence, full probe pending. |
| MP10 | Conditional GPU <=6 GiB target + pinned host, CPU/GPU equivalence. Not required for CPU tier; if enabled, separate gate. |
| MP11 | Positive finite hard limit for every performance-qualified run, no unlimited bypass. Enforce in campaigns. |
| MP12 | Rank max and class capacities, committed/reserved high-water, observed process/node, untracked delta, no silent drops. Partial. |

All 12 unqualified; 11 mandatory CPU gates, MP10 conditional. Numerical correctness and performance qualification remain distinct.

### 7.3 BP01–BP10 — no placeholder workload qualifies

`bench/mhd/bench_mhd_reference_suite.cpp:164–234` remains unchanged; BP01/04/05 local partial, BP10 model-only, BP02/03/06/07/08/09 explicitly not_evaluated.

| BP | Complete workload |
|---|---|
| BP01 | Alfvén 1D/3D 32/64/128, order/time-to-accuracy |
| BP02 | Brio–Wu and low-beta blast 32³–128³, fallback/energy/stage time |
| BP03 | Orszag–Tang and stationary/translating field loop, dissipation/time-to-accuracy |
| BP04 | 32³ patches tiled to 128³, actual production ratio-2 AMR crossing halo/reflux, not plain fixed-patch batch |
| BP05 | Ohmic constant and varying eta, explicit/RKL crossover |
| BP06 | signed Hall whistler escalating stiffness and explicit refusal |
| BP07 | full D/H/I/H/D table, stage counts/resource costs and evolved restart |
| BP08 | magnetized cloud collapse with AMR/source interactions |
| BP09 | magnetized cosmological 128³ and zoom-in toy end-to-end gravity/hydro/MHD |
| BP10 | 16³/32³/64³ allocation/regrid/migration growth, MPI cap and host memory stress |

Complete independent references, decks, exact commands, hashes, metrics and raw artifacts. Same PDE, initial data, boundaries, coefficients, error and matched resolution/fixed accuracy; no debug timing as production. For empirical convergence ≥3 resolutions; ≥7 independent medium/kernel samples after warmup; long runs ≥3 where feasible; >10% claims ≥5 paired and documented 95% CI. PERF §14.3 targets 2x Athena-family ideal time-to-accuracy on two of BP01–03, 2.5x IDEFIX on two of BP05–07, four-thread speedup ≥2.5x on eight independent 32³ patches, 65% weak scaling at eight homogeneous ranks where available. Unavailable references/hardware = not_evaluated; failing performance does not justify physical changes. GPU if pursued separate 1.5x target or measured limitation.

## 8. Final work packages and recommended dependency graph

| Package | Priority | Required output / exit |
|---|---|---|
| 21A | Highest critical-path engineering work | True tile+residency architecture; admitted 32³ PPM ideal/nonideal composition; deterministic stage/rollback; MP02 objective proof, not just whole-patch fixture rescue. |
| 22A (new narrow corrective) | P0 | C20-01 restart authority/durability; C20-02 donor/metadata pre-admission plus generic-controller bound; C20-04 actual magnetic verification; retain focused 20B/20C regressions. Can proceed independently of tile kernels, integrate before 21B. |
| 22B (new shared-runtime corrective) | P0 | C20-03 actual refine/derefine and active-force map, host and scheduler identity; F8 rollback and terminal MPI/error classification. Can start independently but coordinate interfaces with 21A, not mix arbitrary gravity rewrites. |
| 21B | P1; depends on 21A, donor and lifecycle fixes | Stage-local table+stored/adaptive/equilibrium and real governed MPI positivity, forecast, source/AMR/restart path; remove justified refusal only after positive evidence. |
| 23A | P1 | F1 anisotropic transfer and G07; independent derivation can precede final tile integration. |
| 23B | P1 | F2 edge/Riemann/CT and F3 energy closure, N06/I01/N03 numerical evidence (use coordinated shared interfaces). |
| 25A | P1 | All G/I/N science decks, independent oracles, actual production lifecycle fault and convergence matrix; broaden I02/I04/I07/N02/N08. |
| 25B | P1 | Complete BP/MP and telemetry, host/rank pressure, load balance and measured cost factors, comparator inputs/normalizations and hardware reports. May develop harnesses concurrently, time on final frozen code. |
| 26 | Final | Independent release audit against unchanged REF/PERF/amendment; full CPU/MPI/HDF5 variants, native FP policy, sanitizer, legacy regression (plus available Python/CUDA linked builds), exact results, artifact hashes, explicit unsupported tier. No qualification while mandatory gate unpassed. |

For a single Claude conversation, use one work package at a time. Recommendation: 21A first because it unlocks 21B; the narrow 22 work can be separated from numerical tile development. 21B only on merged corrected source, Pass 23 numerical after stable APIs; 25 science and perf after stable algorithms; 26 acceptance. Numbering 22A/B and 23A/B/25A/B is a proposed task split, not a statement that new passes already exist. With a future swarm, 22A and 22B can run in separately reviewed branches in parallel with 21A if the owner coordinates cross-file changes; merge/verify before lifecycle integration. No actual agents invoked or code edits made for this audit.

### Unit/frame reminder (mandatory in every implementation/test prompt)

The existing ADR-UNITS-001 is unchanged. Configured comoving h-free Mpc or kpc must convert **once** through UnitSystem; named code-length vs physical quantities are not interchangeable. Isolated a=1. rho_phys=rho_c/a^3; p_phys=p_c/a^3; B_phys=B_c/a^2; B_eff=B_c/sqrt(a) in the comoving MHD energy convention. Peculiar velocities physical, face flux integrated with comoving geometry. Physical diffusivities converted to dimensionally correct code units, then eta_comov=eta_phys/a^2. Tables in documented physical cgs rho/T/B and signed eta_H, no extrapolation. mu_amu multiplies atomic mass unit m_u; if formula uses proton mass convert mu_mp=mu_amu*m_u/m_p; do not substitute a constant or unit-mismatched value. Preserve a!=1 paired length-unit regression and add full coupled/refined cases.

### Definition of done

1. **Implemented:** all reference mandatory operations in real supported production dispatch under frozen bounds; no body stub, silent fallback to different physics, cap or guard bypass.
2. **Runtime accepted:** deterministic stage/face truth, full rank agreement/failure atomicity, no stale identity, governed full evolving lifecycle, v26/v7 exact and legacy compatibility, raw evidence or explicit blocked unsupported tier.
3. **Scientifically certified:** every applicable REF gate and independent comparison passed with retained source/config/data hashes and exact methodology.
4. **Performance qualified:** every applicable PERF memory gate and workload assessed on named actual hardware; record performance target failures/not_evaluated honestly. Not equivalent to scientific certification.
5. **Release:** final independent audit on the exact delivered source, test reports all current, no old failures treated as current, no skips called passes; no new design claims without evidence. Owner must supply legitimate comparator data/compute or keep certification blocked.

Out of scope for finishing synchronized classical CPU reference: full distributed recursive MHD subcycling is required only for its separately promised certification tier; CUDA device/GPU acceleration conditional, alternate DG/vector-potential/IMEX solver research separate; advanced live ionization/carrier conductivity beyond the specified reference table conditional on model/data; coupled RT/RMHD, new AGN magnetic jets and expanded physics have their own project specifications. Preserve interfaces and audit combined profiles, do not hold the core synchronized classical reference hostage to all future research.

**Bottom line:** the most consequential implementation blocker is MP02 / Pass 21A, followed by the actual 21B production thermochemistry lifecycle. Residual P0 issues deserve narrow corrective work, not repeated broad transport and I/O rewrites. Mathematical completion and the full science/performance campaign are substantial and cannot be skipped simply because focused tests are green.
