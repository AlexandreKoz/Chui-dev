# CHUÍ / CosmoSim — Integrated Completion Assessment and Swarm Decision Brief

**Date:** 23 December 2026  
**Prepared for:** Alexandre Kozlowski, project owner, and Claude Code as prospective lead implementation planner  
**Status:** Independent synthesis of four supplied source-audit reports; proposed execution order, not a new specification or implementation mandate.

## 1. Executive decision

Do not launch four unconstrained module-completion agents. Establish a single integrated closure programme with a small, controlled swarm. Finish the common correctness contracts first or in narrowly isolated parallel branches, then let specialists close their respective vertical production/reference paths.

The existing numerical engine and substantial earlier repairs must be retained. The original baryonic implementation is the most mature; classical MHD is substantially implemented but has one major architectural resource blocker and numerical obligations; RT/BH/AGN/RMHD has real reference paths alongside dangerous incomplete paths; expanded physics remains a substantial implementation programme, not just a stabilization pass.

The goal is to complete **all owner-approved mandatory source scope**, including P0 and P1 where specified, while separately recording validation, physical data and performance qualification. A staged release is not permission to delete or downgrade requirements.

### Evidence basis and limits

The four attached audit reports:
- Original baryonic v10/v02 — sections 1–6, B01–B08 and 24-row register.
- MHD completion — sections 1–8, C20-01–04, 21A/B, F1–F3/F8, REF/PERF gates.
- RT/BH/AGN/RMHD — sections 1–7, F01–F10 and capability register.
- Expanded physics Pass 06 — sections 1–8, A06-01–09 and 56-row register.

All four reports cite the same source archive SHA-256, `a3f0ae8f3f0440a8fed750eb40242d192e9f227f66d640eb1ad00c4987680782`; three name ZIP revision `6eee1a5e2cf23524b7f10ea3ecb31d163b9ee952`. Differences in attachment names do not imply four independent source baselines or four independent defects. The reported 1,448 regular files and 1,606 archive entries are different counting categories. Before implementation Claude must confirm the actual live checkout and reconcile any later changes. No raw repository ZIP or live source was independently inspected in this synthesis; no build, test, simulation, benchmark or agent run was performed. Reported historic test passes and ledger reproductions must not be presented as freshly verified facts.

The project charter v1.1 and project memory-governance specification reinforce reference/production versus research separation, exact resource scheduling and independent acceptance. Frozen subsystem specifications and valid compatibility amendments govern; the ordering proposed below is editorial. Use the original audits for precise file/line evidence and unabridged requirement coverage.

## 2. Campaign assessment

| Track | Source maturity | Main pending implementation | Exit distinction |
|---|---|---|---|
| Original nonmagnetic baryonic v10/v02 | All 24 original requirement families have substantial identifiable implementations; not all closed | B01/B02 topology and global rejection, B03 mixed-ISM ghost closure, B04/B05 prospective and node-green admission, B06 adaptive evidence semantics, bounded work where needed | Independent G2 nonmagnetic acceptance and four operating modes; do not make this wait for all expanded physics |
| Classical MHD | Ideal/nonideal solvers, CT/AMR, distributed migration, SSPRK2 composition and output infrastructure present | 21A deterministic tiled live-set design; 21B real governed composition lifecycle; F1 anisotropic transfer/curl, F2 edge/Riemann consistency, F3 energy closure; narrow P0 repairs | REF-I, REF-NI, and PERF qualification separately; not every optional coupled/recursive/GPU tier is a baseline prerequisite |
| BH/AGN/RT/RMHD | Existing supply/disk/SF-related source coupling, mechanical feedback, M1/PD-ARS, restricted grey ideal RMHD, v27/v28 persistence | BH M/P/E/J conservation, shared source transaction, distributed seeding/DF/merger, AGN geometry, joint H/He/thermal/spectral coupling, full-c cosmology, symmetric and conservative combined lifecycle, real advanced backends | P0 and P1 remain in scope; existing restricted grey reference is not full completion |
| Expanded physics | 56 rows: 1 principal source present, 40 partial, 10 fail-closed, 5 not started; 32 P0, 24 P1 | CR runtime absent despite kernels, conventional/δf particles refused, multi-mass response, physical RT providers, distributed leaf rays/lightcone, observation products and virtual observatory, reference transport drivers | Preserve whole 56-row register; do not count library helpers as complete runtime or inflate counts into a readiness percentage |

The difficult remaining effort is not measured by number of source lines, audit IDs, or test count. A single shared transaction or CR runtime vertical slice may exceed many isolated fixture corrections in effort. The goal should be source closure with genuine runtime admission, not merely making the tests green.

## 3. Canonical shared-blocker register

Create one master register that retains all original audit IDs as aliases. IDs below are proposed planning IDs, not replacement specification IDs. Multiple audit aliases do not constitute independent work items; conversely, distinct invariants should not be merged just because their fixes touch the same files.

| Master ID | Audit aliases / connections | Closure and ownership |
|---|---|---|
| C01 Accepted topology and scheduler identity | Baryonic B01; MHD C20-03 (first part) | Single shared owner. Rebuild or remap active-set/force-slot generations using stable IDs after accepted refine/derefine, including same-size identity change, hosts and empty ranks. Preserve KDK kicks. Do not mask out-of-range guards. |
| C02 Gas-bearing whole-step rejection | Baryonic B02; MHD F8/C20-03 (rollback part) | Same scheduler/transaction owner. Bounded exact rollback or equivalent reviewed legal synchronization design covering all mutable authorities, force endpoint, source events, controllers, outputs and retry epochs. Local SSPRK2 rollback is not a substitute. |
| C03 Prospective memory and lifetime contract | Baryonic B04/B05; MHD R20-02/C20-02; Expanded A06-04/07; RT F05/F06 | One resource owner. Admit composition initialization/restoration, old/new coexistence, atomic optional node-green reservation, donor and peer count-before-allocation, leases surviving storage, sidecar/report staging, rank/node/opaque overhead. MHD tiling is a separate algorithmic package, but shares the accounting API. |
| C04 Source/candidate transaction and MPI phases | RT F05/F06; Expanded A06-05/06 and I01/I03 | One shared source transaction owner alongside C02. Use independent donor preimages and versions, collective preflight, group sidecar publication and no-throw authority edge. Seal RT candidates with geometry/state epochs, not merely row count. Distinguish terminal communicator faults from recoverable numerical rejections. |
| C05 Thermochemical ownership | Baryonic B03/B06 and historical F-02; MHD 21B; RT F09; Expanded A06-01/02 | One composition/reaction-owner contract. Distinguish mixed-ISM donor EOS, adaptive evidence sampling, MHD stage mu/T closure and RT gross/net reaction accounting as subpackages; do not solve them with conflicting proxies, duplicated chemistry or invented rates. |
| C06 Distributed RT topology and combined chronology | RT P0 AMR/chronology, 05A; Expanded A06-04/08, F01/F03/F04; MHD coupling boundary | One radiation/CT integration owner: governed peer windows, conservative epoch-stamped topology, symmetric stage ordering, discrete events exactly once, combined regrid/migration/retry and conditional recursive tier. |
| C07 Persistent authority and science I/O | MHD C20-01/04; RT F10 and F06; Expanded F04/I03; baryonic accepted outputs | One schema/I/O owner: marker visibility after collective verification, rename/durability recovery receipts, prior accepted generations safe; bounded runtime magnetic verification according to policy; supported layout selected before evolution; v25/v26/v27/v28 and v6/v7 compatibility; complete radiation collective codec when mandatory. |
| C08 Neutrino PM identity | Expanded A06-03/N03 | Gravity owner; reuse persisted field-build scale factor, prove accepted history relationship and reject stale-but-valid sidecar. Do not introduce duplicate scheduler/epoch if existing authority suffices. Coordinate with C01/C02. |
| C09 Shared geometry and providers | Expanded A06-09/S03 and L/C/RA/O; RT direct/diffuse ray paths | Define common immutable accepted-leaf geometry, distributed ordering, periodic/observer/time metadata and CT sampling. Reference ray transport and observable postprocessing can share primitives but have distinct causal/time/energy contracts. |

Immediate known-risk fences: preserve the photoionizing guard until C05/C06 verified; explicitly fence defective opt-in BH models when their invariants cannot hold; prevent RT auto-layout selecting a refused collective codec (document sharded as a temporary supported alternative, not final implementation); reject legacy cooling+MHD combination precisely until supported, rather than silently dropping cooling. Do not use refusals as final closure of mandatory supported features.

## 4. Recommended pre-swarm decisions

Claude should inspect the authoritative HEAD first, not simply trust this document as a code audit.

1. Pin the commit, tree status, compiler presets, normative specs and data identities. Mark old reports superseded only after evidence. Preserve all prior changes, especially the host-link, migration, composition, and I/O work in MHD passes 20A/B/C.
2. Build a requirement-to-work-package matrix covering ALL 24 baryonic families, MHD REF/PERF/gates, RT/BH/AGN P0/P1 plus historical aliases, and all 56 expanded rows. Include code paths and required fixtures, scope/tier, evidence strength, open dependency, owner and acceptance condition. Distinguish implemented, runtime-reachable, verified, scientifically qualified, data-blocked and outside approved scope.
3. Detect overlapping files/interfaces and declare single-writer ownership. Claude should propose the actual task dependency DAG and file ownership based on current source, including conflict checks for generated files/CMake, config registration, schema versions and shared tests. The plan may differ from this brief if supported by concrete evidence.
4. Freeze common invariants and interface contracts at a lightweight design review: stable ID/layout generations, scheduler accepted-step protocol, source/donor/event ownership, CT face authority, chemistry and provider authority, canonical vs derived state, canonical checkpoint schema evolution, collective failure and resource lifetimes. Define a small discriminating regression for each shared blocker before broad modifications.
5. Collect owner decisions rather than invent scientific contracts: mixed composite-ISM pressure/EOS reconstruction; adaptive chemistry interval vs stage evidence budget; opt-in BH fit validity, angular-momentum/energy loss conventions; RT case-A/B and spectral photon representation; exact required vs conditional combined/GPU/recursive tiers; lawful dataset coverage. Preserve existing numerical choices whenever specifications resolve them.
6. Identify data and external comparison dependencies now. User-local staged and hash-pinned data remain governed by the existing staging policy. Missing data is not a reason to invent providers or use an approximation labelled as scientific reference.

No need to delay all swarm work until every shared defect is fixed. The readiness gate is that task boundaries and invariants are understood, with integration owners assigned and changes fenced. Claude may recommend beginning C01/C02 and 21A first in one controlled session if the contracts are not yet stable.

## 5. Suggested execution graph

Ordering is dependency-oriented, not an elapsed-time or number-of-agent-turn estimate. Each wave may contain multiple reviewed merge batches.

| Wave | Work packages | Dependency/exit |
|---|---|---|
| W0 — reconciliation / safety | Pin actual HEAD; small reproducers for C01, C02, C04, RT F09, BH F01/F04, layout F10; known-risk fences; freeze common contracts | A single master register and code-backed DAG; no new broad research |
| W1 — foundations, in bounded parallel branches | C01 then C02 shared scheduler; C03 & C07 targeted admission/durability repairs; MHD 21A tiling; BH F01–F04/F08 independent equation/ledger design; RT gross/net reaction derivation, and independent math/oracle development | Merge topology/rollback and resource/transaction contracts before affected module runtime publication. BH/RT derivations and fixture authorship can progress without mutating shared interfaces. C08 may proceed under gravity ownership if conflict-free |
| W2 — complete mature paths | Baryonic B03/B04/B05/B06 and measured B07/B08 follow-up; MHD 21B governed MPI table/stored/adaptive/equilibrium composition where required, F1/F2/F3; RT/BH F05–F07, C04, collective-output gate; actual thermal/reaction owner | Nonmagnetic and synchronized classical MHD reference closures can be assessed separately; no unsupported cross-product removed by policy alone |
| W3 — full coupled foundational physics | RT F09 + photon, species, thermal and cosmological full-c ledgers; exact discrete event and source budget chronology; distributed BH seeding/DF/merger; C06 combined RT/CT lifecycle, migration/restart, collective science output; grey CR-MHD vertical slice | Stable CT, composition, scheduler, transaction and resource contracts; actual 1/2/4-rank, regrid, retry and restart source paths |
| W4 — expanded and competitive physical backends | Spectral/two-moment CR lifecycle; conventional and δf neutrino particles, multi-mass PM response; advanced BH/AGN and magnetic jet/nozzle, direct/diffuse RT, VET, FLD/ordinates/MC, hard spectra and UV/IR dust per frozen specs; physical providers | Individual dependencies subject to the master DAG; build real source-to-runtime-to-output/reference paths; conditional accelerators and tiers explicitly recorded |
| W5 — scientific observables | C09 distributed leaf rays/lightcone can begin earlier in isolated ownership; finish Ly-alpha, CMB/lensing/SZ/ISW, HI, radio and Stokes/DM/RM; virtual observatory direct RIME, selected acceleration, UVH5/MS and external interoperability | Provider/geometry/epoch provenance, memory and rank determinism; accurate field/CT/CR dependencies rather than synthetic values |
| W6 — acceptance | Source-closure audit, focused and full builds/tests on final merged HEAD, datasets and scientific verification, independent comparators, performance measurement and release | Explicit tier reports; failed/not-run qualification never called passed, mandatory rows remain visible |

Waves are not rigid barriers for independent leaf work. In particular the ray geometry/reference drivers, independent numerical derivations and verification suite authoring can overlap earlier waves once their interfaces are frozen. Grey CR cannot be declared integrated from a single energy-exchange kernel; require canonical lazy state, CT sampling, scheduler, all-lane lifecycle, memory and production bridge. Advanced BH/RT capabilities must not be postponed indefinitely simply because the foundational tier is ready.

### MHD critical-path details

The 21A audit reports a table+composition 16³ case using 3,069,824 B against 2,097,152 B (about 749.47 B/active real cell, 46.4% above limit). This is a reported historical case, not a measured current peak. The required MP02 limit remains 512 B/active real cell (32³ = 16 MiB counted phase+scratch). It is not resolved by larger patches, relaxed caps, dropping physics or removing the governor.

A credible tile implementation must analyze both per-tile scratch and level-resident state. Keep original global SSPRK2 barriers, deterministic exclusive face/edge ownership, CT, Hall/RKL2 integral semantics, real tail/anisotropic/zero-work behavior and full-phase lifetimes. Prove actual high-water, same-reference equivalence and 100-iteration capacity stability. Do not allow another independent worker to rewrite MHD stage/workspace interfaces concurrently. Source/regrid/coupling work depends on stable interfaces; independent proofs and I/O can progress earlier.

### RT/BH/AGN closed-system invariants

Fix angular momentum as a vector across disk, BH, wind, BZ/cap and GW/remnant bookkeeping; fit refusal must precede mutation. Validate actual donor preimages, not a receipt tautologically copied from gas deltas. For radiation compare absorbed photons to gross photo-events, species change to signed reaction stoichiometry (including recombinations), and energy to heating/chemical/reemitted or escaping radiation. At equilibrium net species change can vanish despite nonzero photon absorption. No tolerance relaxation. Avoid duplicate UVB/chemistry/source terms. Conservative coupling must use one thermal authority and correct accepted stage times; do not replay stellar births, mergers or AGN emissions when composing symmetric splitting.

## 6. Swarm organization and execution policy

Suggested starting configuration: **three implementation workers active at most, one lead/integrator, one independent read-only reviewer when reviewing**. Adjust to available model concurrency and hardware; these are roles, not a requirement to keep five model calls active continuously. Scientific review can be separate from integration review when a difficult mathematical change warrants it. Do not begin by assigning entire modules to three or four agents indefinitely.

At W1 a sensible initial split:
- Worker A: shared topology/scheduler and rollback (C01/C02; only touching owned contracts).
- Worker B: MHD 21A independently, using the agreed scheduler/memory interfaces and explicit integration dependency.
- Worker C: narrow memory/admission/restart transaction patches, or BH mathematical corrections in an isolated branch once the overlap matrix is known.
- Read-only specialist reviews as needed, possibly overlapping independent derivations/fixture design.

The orchestrator assigns each work package with one commit base, exact permitted paths and shared-interface versions, predecessor IDs, scientific contract, expected failure-before/passing-after tests, maximum scope/cost, integration owner and stop conditions. One isolated worktree per writing worker. No independent changes to shared scheduler/state/config/memory/CT/chemistry/MPI/schema or CMake contracts by different writers; report proposed interface changes to lead. Lead owns integration order and manifest; no auto-push, force-push, broad merge or scope change without owner policy. A worker must not approve its own change. Review failures return the same work package with concrete evidence; no endless retry loops.

On the workstation (i7-14700F, 48 GB RAM), let source-level work run concurrently but queue memory-heavy builds, MPI tests and large simulations. One major build/test workload at a time initially, enforce node headroom and telemetry, and only increase concurrency after measurements. Do not guess worker counts from model context or force all workers to run full suites concurrently. Use focused tests per patch then integration/final matrix under owner-authorized policy. Avoid treating timeout under overload as a scientific failure. The 48 GiB MHD contract's 42 GiB host ceiling and 6 GiB reserve remain as specified; hardware actual usable memory must be verified.

Expanded allocations illustrate why cross-module memory must be designed, not assumed: FP64 RT moment state = 32G B/cell; canonical + three working moment states = 128G B/cell (if resident according to the modeled profile). At 256³, G=3, that is 6 GiB before all other arrays. The expanded audit's 10.62 GiB example includes different gas/staging terms and is not a complete peak. Spectral CR (2 species × 16 bins × 8 lanes × 8 B) is 2,048 B/cell, or 32 GiB at 256³; a full one-species preimage (16 GiB) plus stated 2.25 GiB workspace yields 50.25 GiB before other physics if simultaneously resident. These are conditional capacity models, not measured requirements or unavoidable peaks. Establish phase/tile/group lifetime proofs and honest refusal. Do not silently change precision, groups, reduced c, resolution or physics to meet budgets.

## 7. Acceptance and non-negotiable constraints

- Preserve AGENTS.md, naming conventions, ADR-UNITS-001, subsystem specifications, deterministic FP/FMA contract, source/energy/mass/charge/momentum/angular-momentum budgets and fixed reference thresholds. Never weaken tests just to turn red into green. An independently justified contract change needs owner approval.
- Always label B bytes, MiB and GiB binary units, physical/comoving/code frames and SI/CGS conversions, proper cosmological dt, scale factor, wavenumber, temperature, photon energy and spectral axes. Convert configured h-free lengths through UnitSystem exactly once. Isolated a=1, rho_phys=rho_c/a³, B_phys=B_c/a², MHD normalized field/energy convention and integrated CT flux, signed physical-to-comoving diffusivity and mu_amu vs mu_mp distinguished. Physical c versus ĉ, CR p/(mc), BH dimensional J and Eddington mass-rate vs luminosity ratio must be explicit. Use the full subsystem unit contracts in every implementation prompt.
- Require negative cases: stale same-size layout, zero-work or empty rank, one-rank admission/refusal, allocation before/after MPI, regrid refine/derefine, rejected attempt after partial source mutation, clean reduced-step reference, rank/worker permutation, restart and corrupt/mismatched checkpoint, disabled-feature equivalence.
- For every requirement report five separate statuses: source implementation; supported runtime dispatch/lifecycle; numerical verification; scientific/physical qualification; performance qualification. Missing data or hardware is BLOCKED/NOT_EVALUATED, not pass. Source-only audits and historical passes are not fresh execution.
- Match independent comparisons by physics, ICs, units, boundaries, cosmology, resolution and error; preserve raw inputs, commands, build/commit hashes, datasets, logs, hardware and evidence. Respect owner-local data and provenance; do not republish unlicensed tables. No broad rewrite of already-working core without failing-before reproducer.
- Preserve research scope separately: SHAI-HULUD/DUNE, speculative adaptive representations/CR bins/radiation groups, native GR/GRRMHD and unrelated experimental research must not block frozen mandatory production closure. Conversely, agreed P1 reference backends and observational capabilities cannot be relabeled research to make charts look complete.

## 8. Request to Claude (decision phase, before swarm launch)

Read this synthesis alongside the **four complete audits**, authoritative checkout, current repair ledgers, frozen specs, project charter and memory architecture. Act as the prospective lead scientific-software integrator.

Return a **code-backed implementation plan**, not an implementation yet:
1. Confirm HEAD and source/audit consistency; identify any already-resolved or newly discovered blocker with evidence.
2. Provide a deduplicated requirement-to-task register (preserve original IDs, class and scope), dependency DAG, critical path and exclusive ownership/conflict map. Distinguish owner decisions, source defects, implementation work, test-authoring, executed evidence and data/benchmark blockers.
3. Judge the proposed wave sequence. Give a concrete recommendation for what must be done before activating a swarm, and what can run immediately in safe isolated branches. Decide whether C01/C02 need an initial serial pass and whether 21A can proceed in parallel.
4. Propose an initial small set of bounded worker tasks with acceptance criteria, exact paths/interfaces and stop rules. Estimate complexity in relative terms only unless actual evidence supports time/usage estimates.
5. Propose integration, reviewer, checkpoint, cost/concurrency and test execution policy that respects the repository's governance and hardware.
6. Enumerate any required owner scientific decisions, external data, comparator or runtime access. Do not silently decide unresolved physics or narrow scope.
7. Recommend the next action and await owner approval before writing code, launching autonomous workers, modifying shared state or running costly qualification jobs.

This brief intentionally leaves sequencing and tool choice open to Claude once it has read the live source. Its role is to prevent an uncoordinated swarm from duplicating shared infrastructure, bypassing restrictions, or claiming completion on incomplete science.
