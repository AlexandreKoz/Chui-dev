# Closing lane, batch 1: lifecycle and gaps

Read at `swarm/integration` `3bbe39e8`. Gap entries come from the register, the memory audit (code reading, nothing
run) and this lane's reading. The reviewer checks them and must agree to every "not applicable".

## Common to all eight

- **Restart is not reachable from `chui`.** `src/core/harness_main.cpp` has no resume option. Only
  `ReferenceWorkflowOptions::restart_state_override` resumes, and only tests set it. The owner decided on 29 December that
  condition 2 needs it; draft PR 264 adds `--resume`.
- The baryonic v10 specification is not in the repository. The owner supplied it on 29 December; `BAR-H01` and
  `BAR-C02` quote it.

## Order, nearest done first

`MHD-C20-01`, `MHD-C20-04`, `EXP-S03-a`, `MHD-C20-02`, `RBA-K10`, `BAR-H01`, `RBA-K08`.

## MHD-C20-01: restart set visible only after collective acceptance

Specification: MHD audit C20-01, "agree visibility, identity, digest and all fallible member validation before the
final authority edge ... Fault injection before/after rename/directory sync, marker before/after visibility,
rank-local rejection, prior accepted bytes, incomplete set discovery and clean retry at 1/2/4 ranks." MHD
specification 13.2: checkpoints "only at globally agreed MHD-safe synchronization boundaries"; "unsupported
rank-count changes fail before loading into authoritative state."

| Stage | Required |
| --- | --- |
| Reach | `output.write_restarts` from a `.param.txt` MHD run |
| AMR | A set written from a refined hierarchy is accepted and resumes |
| MPI | 1, 2, 4 ranks; a rank without gas; other rank count refused |
| Retry | A failed publication retries cleanly; a set written after a rejected step equals the clean one |
| Restart | Resume equals the direct run |
| Output | The marker is the output: never visible for a rejected set |
| Memory | Commit metadata (admitted, `restart.set_manifest_metadata`); marker read on resume (`restart.set_marker_read`, not yet wired) |

Lacks: marker read admission (`verifyRestartSetMember` can now reserve it; the resume call in
`restart_checkpoint.cpp` must pass the governor after A6 merges), refined-hierarchy set and resume, the common restart
item. The restart writer's own scratch (`restart_checkpoint.cpp`, memory audit) is the checkpoint requirement's, not
this commit protocol's; the reviewer may disagree.

## MHD-C20-04: verify magnetic output on readback

Specification: audit C20-04, "Add bounded verification of shapes, ID/order, units and per-owned fields/hashes;
preserve v7 face-off semantics and provider SHA independent of face output. Check both structural and full
policies." MHD specification 13.3: "collective agreement before publishing successful MPI HDF5."

| Stage | Required |
| --- | --- |
| Reach | MHD run with snapshots, face flux on and off, both verification policies |
| AMR | Readback passes on a refined hierarchy and rejects a changed coarse or fine value |
| MPI | 1, 2, 4 ranks, single file and sharded, a rank without gas |
| Retry | Snapshot after a rejected step verifies |
| Restart | Snapshot after resume verifies |
| Output | This requirement is the output check |
| Memory | Readback buffers (admitted); snapshot set marker work (`snapshot_set.cpp`, not admitted) |

Lacks: refined-grid readback test, sharded structural policy on a refined grid, set marker admission.

## MHD-C20-02: donor cap before donor allocation

Specification: audit C20-02, "collective cap/phase admission before allocation; track actual capacities including
temporary deduplication and simultaneous A/B donor/correction storage, zero-work peers ... Tests: cap below required
IDs/table, asymmetric rank rejection at preparation, no uncharged peak, low cap and increasing populations, bitwise
cap-independent order. ... Generic controller non-production callbacks still have postallocation bound ... close if
supported API or constrain explicitly to bounded callback."

| Stage | Required |
| --- | --- |
| Reach | MHD with composition, several ranks, `.param.txt` memory limit |
| AMR | Donor exchange across refinement levels under the cap |
| MPI | 1, 2, 4 ranks; one rank refuses, all refuse, nothing changed |
| Retry | Refusal before mutation; rejected step repeats the exchange without leaking a lease |
| Restart | Resumed run admits the same and gives the same result |
| Output | Not applicable proposed: the exchange is a transient inside a stage and writes no product |
| Memory | The requirement itself |

Lacks: the generic controller callbacks (bound them or constrain the API). Touches `composition_donor_stream.cpp`,
possibly near B9.

## EXP-S03-a: distributed ray geometry

Specification: bulk implementation S03, "snapshot ray traversal, segment ordering, periodic/open boundaries, proper
path length, ... deterministic tie handling, covering parents excluded ... bounded ray migration ... Reuse real AMR
geometry ... Observables and instruments never mutate canonical matter state. Add analytic geometry/coverage, frame,
interpolation, MPI and restart test sources." Shells, temporal interpolation and resumable products are `EXP-S03-b`.

| Stage | Required |
| --- | --- |
| Reach | Observable sightlines from a `.param.txt` run |
| AMR | Rays through leaves, including output from an AMR run |
| MPI | 1, 2, 4 ranks with identical products |
| Retry | Not applicable proposed: "never mutate canonical matter state"; still check products follow the accepted step |
| Restart | Products after resume equal the direct run |
| Output | Observable files read back |
| Memory | Collision table, epoch, geometry admitted; per-ray candidate list (`ray_geometry.cpp`) not |

Lacks: restart test, AMR output test, candidate list admission.

## RBA-K10: AGN injection resolution (F07)

Specification: AGN specification 7, "Refine before deposition only at legal topology boundary; hold budget pending if
required. Recompute recipient plan after regrid. ... A memory denial of mandatory refinement fails closed or defers";
RBA audit 04C, "Mixed-width leaf and periodic intersection, target level, bounded refusal/hold, regrid and restart
queue tests."

| Stage | Required |
| --- | --- |
| Reach | AGN run with refinement from a `.param.txt` file |
| AMR | The requirement itself, including derefinement conserving budgets |
| MPI | Supports split across 1, 2, 4 ranks |
| Retry | A rejected step leaves queue and pending budget unchanged |
| Restart | A held or queued request survives resume |
| Output | Applied ledger and "resolution inadequate" flag appear in output (specification 8) |
| Memory | Patch gather and selection admitted; request queue and decode not |

Lacks: restart and split-gas tests of a refined support, queue and decode admission, output check.

## RBA-K08: AGN thermal, kinetic, wind and jet

Specification: AGN specification 3, "owner queries intersecting patch owners ... all participants check current
donor/cell feasibility and reserve memory, then commit ... A rejected plan leaves source and targets unchanged ...
recover last fully committed checkpoint"; section 2, "Pending energy remains restart truth"; section 9, "MPI: uneven
ranks, overlapping supports, simultaneous donors, rejection/rollback, migration and checkpoint".

| Stage | Required |
| --- | --- |
| Reach | Each of the four channels from a `.param.txt` file |
| AMR | Deposit on leaves only, conservation across levels |
| MPI | Overlapping supports, 1, 2, 4 ranks |
| Retry | Rejected plan and rejected step leave no trace; no double release |
| Restart | Reservoir and event identity exact |
| Output | Ledger of section 8 |
| Memory | Injection, engine and support exchange are not admitted (memory audit) |

Lacks: the most. Admission of all of the above and a whole-row lifecycle test. The jet has no parameter-file run.

## BAR-H01: Godunov hydrodynamics

Specification: v10 final route consolidation (supplied by the owner, not in the repository). Section 2: "Corrected
MUSCL–Hancock fast path; multidimensional unsplit CTU; PPM and linear reconstruction; HLLC with HLLE safety
fallback", evidence "Multi-axis, positivity, convergence, conserved passive fields, CPU performance". Section 4.1:
"Tests must compare valid combinations" with "correct predictor signs and temporal centering; exact declared comoving
scale-factor factors; ... transverse terms; fallback flux for every advected scalar, chemistry and dust species;
positivity; contact/high-Mach and shock treatment; correct Riemann-to-reflux flux registries across AMR levels." and
"CTU/PPM batch/ghost storage stays scratch-scoped." Section 7: F1 "signed manufactured advection in x/y/z; at a ≠ 1;
measured smooth convergence"; F3 "Every wave branch transports all enabled fields consistently with mass flux".

| Stage | Required |
| --- | --- |
| Reach | Every valid pair of integrator (`muscl_hancock`, `ctu`), reconstruction (linear, PPM) and solver (HLLC, with the HLLE fallback) from a `.param.txt` file |
| Numerics | Short correctness tests of repaired code (F1 predictor sign and scale factor, F3 fallback fluxes) |
| AMR | Refluxed, conservative across levels, passive fields included |
| MPI | 1, 2, 4 ranks |
| Retry | A rejected step restores the previous state exactly, flux registers included |
| Restart | Resume equals the direct run |
| Output | Snapshot readback of gas and passive fields |
| Modes | Section 6 and 9: each of the four modes runs CPU only, with restart and MPI |
| Memory | Section 5.1: "Reserve actual concurrent batches; no whole-mesh scratch mirror" |

**Convergence evidence: not done.** The owner, 29 December: "dont need to perform the convergence tests worry more
about code ok". So none of these is run or claimed as passed, and the register's validation column stays "no": smooth
convergence in x, y and z, at a ≠ 1; the integrator, reconstruction and solver convergence comparisons; multi-axis
and oblique shock convergence; CPU performance. The only registered smooth test is a 1D sine wave at a = 1 asking
for order 0.15, which shows none of them.

**The fixed Cartesian (uniform) path needs no work.** The memory audit lists its allocations as unadmitted, but no
`.param.txt` run reaches it: `materializeRootHydroPatchIfMissing` (initial_condition_runtime.cpp) gives every gas
state with a Cartesian layout a root patch, and the path's own layout check is the same function, so it only accepts
states that already have patches. A serial gas run without AMR keys took the production AMR path
(`hydro.amr.geometry_retained` in its profile). The reviewer checks this.

Lacks (code): no lifecycle test; on the AMR path, the flux register entry vectors (`amr_hydro_orchestrator.cpp`, memory
audit) and the composition face records are not admitted, and many sweep sites are marked unverified; a short test of the F1 predictor sign and scale factor was not found; the shared
particle and gas memory (A24) comes first for condition 3. The reviewer decides whether the "simplified" CTU in
`docs/configuration.md` meets section 2's "multidimensional unsplit CTU".

