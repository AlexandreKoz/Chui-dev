# CHUÍ — Independent Extended Physics Audit 03

**Date:** 29 November 2026  
**Campaign:** CHUI-EXT-PHYS-REF-v1  
**Archive:** `Chui-dev-main(9)(1).zip`  
**Revision (ZIP comment):** `64ba6353142fd1997b5348580dc29381128d002d`  
**Previous revision:** `3ee95cfddbbf2b956922c718fc6ab358197d1bf8` (Audit 02)  
**Verdict:** SOURCE CLOSURE REJECTED; NOT_RUN; NOT_QUALIFIED.

## 1. Scope and delta

Inputs: master architecture v0.1, complete bulk implementation charter, Audits 01/02 and both ZIP archives, inspected directly. Bytewise file comparison: 29 modified, two new, zero deleted. New files are `docs/architecture/chui_mhd_implementation_pass06_status.md` and `tests/integration/test_mhd_production_lifecycle.cpp`. The new work is MHD Pass 06. All files in the dedicated radiation, neutrino, cosmic-ray, lightcone, spectral, observable and instrument source directories and headers are byte-identical to Audit 02. The extended physics implementation ledger is also identical. No live branch/ancestry check, compilation, execution, benchmarks or edits to the repo. This report reuses the Audit 02 full matrix for unchanged paths and updates affected contracts; it is not an exhaustive separate MHD-spec audit or a mathematical verification of every kernel.

## 2. Verified source progress

- `runtime_capabilities.cpp:441–465`: removes magnetic dynamic regrid, multi-rank rebalance and Part-2 thermochemistry refusals. Synchronized magnetic hierarchy remains the supported reference tier, not recursive subcycling. This is a genuine expansion of admitted combinations, not qualification.
- `hydro_amr_runtime.cpp:1136–1194`, `mhd_level_stepper.cpp:1945–2000,2027–2031`, `composition_transport.cpp:210–275,299–309,412–421`: per-stage face mass integrals, stage-A intermediate composition, stage-B donor fractions and half reversal of stage-A delta. The SSPRK2 weighting is recognizable: C1=C0+D0, Cnew=C1-0.5D0+D1/2. D1/2 is already the half-weighted second flux. No further factor of 1/2 should be applied. Distributed donor exchange computes fractions from current composition, not end-of-step hydro mass. Preserve this architecture; qualification of conservation, AMR and MPI remains open.
- `hydro_amr_runtime.cpp:5689`, `mhd_runtime_bridge.cpp:1606–1904`: magnetized refine/derefine path, CT prolongation/restriction, gas thermal correction for change in magnetic energy, rebind following topology change. Local source test includes circular Alfvén initial field, divergence, mass/energy and refine/derefine round trip, but cannot reach the asserted results with its current fixture (A03-01).
- `simulation_state_species.cpp:2292–2397`, `migration_wire.cpp:784–809,858–898`: migration wire v6 includes magnetic patch identity and three face lanes, coefficient-provider identity, finite payload checks, atomic local candidate installation. Actual distributed TimeCoordinator rebalance not tested even in source per Pass 06 ledger; the local test does not prove distributed epoch/ownership closure.
- `mhd_runtime_bridge.cpp:685–754`, `snapshot_hdf5.cpp:1377–1385`, `mhd_restart_state.cpp`: certified face-flux import and optional /MHD/FaceFlux output. New group-level round-trip source, not full science snapshot round-trip. This improves F04 without adding radiation export or a joint checkpoint schema.
- Pass 06 ledger estimates 504.3 B/cell single-patch Ohmic/PPM scratch, with RKL2 EMF borrowing. This is a formula, not measured peak RAM; oversized patch splitting, per-peer wait/HWM telemetry and OpenMP audit remain open.

## 3. All historical findings — current status

| ID | Status | Current evidence |
|---|---|---|
| A01-01 | OPEN critical | config.cpp still uses flat matter+Lambda inverse (asinh/sinh, lines 62–67); full cosmological time authority missing. |
| A01-02 | OPEN critical | Observable buffers/config unchanged; maximum HI cube 8 TiB before copies. |
| A01-03 | OPEN critical | interferometry.cpp:295 still uses stokes_per_channel.front(), destroys spectral information. |
| A01-04 | OPEN critical | gas_science_view.cpp unchanged; missing species consumed as zero and incomplete charge authority. |
| A01-05 | OPEN | line_transfer.cpp unchanged; individual-ray mean vs ensemble mean. |
| A01-06 | OPEN | channel-centre sampling remains, not channel-integrated transfer. |
| A01-07 | PARTIAL REPAIR (inherited) | journal exists from Audit 02, no new neutrino changes. |
| A01-08 | OPEN | focused isolated PM copies periodic spectral hook. |
| A01-09 | OPEN | force split/IC normalization and phase assumptions unchanged. |
| A01-10 | OPEN | RT topology/pre-allocation unchanged. |
| A01-11 | OPEN | SED config present; rt_bh_agn_bridge.cpp still does not consume stellar_sed_table_path. |
| A01-12 | OPEN | spectral two-moment CR not implemented; enabled modes refused. |
| A01-13 | OPEN | CMB covariance/polarization and kSZ completeness unchanged. |
| A01-14 | OPEN | radio product metadata unchanged. |
| A02-01 | OPEN | gravity_runtime.cpp:2404–2409 still discards restoreFrom result. |
| A02-02 | OPEN | neutrino restore semantics/initial arrays still insufficient. |
| A02-03 | OPEN conditional | first-use restore vs rollback lifecycle remains unmodified. |
| A02-04 | OPEN | neutrino reservation and history workspace unchanged. |
| A02-05 | OPEN | analysis_runtime and publication path unchanged. |
| A02-06 | PARTIAL REPAIR | MHD+Part-2, magnetic regrid and migration admitted; RT/MHD, CR/MHD, observables, linear-response and recursive MHD still refused. |
| A02-07 | OPEN | extended ledger is byte-identical. Some MHD comments now stale. |

No previous finding can be fully closed. The two partial findings are A01-07 (inherited) and A02-06 (new progress). Four critical defects remain open. See appended historical report for the original evidence and repair instructions; line numbers refer to their respective audited revisions.

## 4. New or expanded findings

### A03-01 — High — new regrid regression fixture cannot reach its assertions (F03/I06)
`tests/integration/test_mhd_production_lifecycle.cpp:192,210–213`: bridge is constructed with null governor and options leave `regrid_memory_governor` null (`amr_hydro_orchestrator.hpp:130`). The production refine called by `mhd_runtime_bridge.cpp:1766` calls `admitProductionAmrRegrid` at `amr_hydro_orchestrator.cpp:4301`; `:1146–1149` unconditionally throws on null governor. This is a deterministic source contradiction if the test reaches refine. Do not weaken production admission. Use a real governor, initialize its process baseline from actual state before seed/regrid, attach it to bridge and options, and assert its ownership invariants throughout refine and derefine. Add negative insufficient-budget fixture. This test is CMake-registered at 1281–1286; it has not been executed.

### A03-02 — High — magnetic regrid persistent capacity not handed to the governor (F03/I04)
`mhd_runtime_bridge.cpp:1752–1768,1871–1881` reserves and commits a replacement magnetic layout, invokes the gas regrid commit, then moves the candidate into authoritative `state.magnetic_faces`. The reservation is local to the loop and releases at the end of the operation. The gas AMR owner reconciles the baseline in `amr_hydro_orchestrator.cpp:1177–1207`, before the magnetic move. `memory_accounting.cpp:529` includes magnetic faces in the state baseline. Unlike fresh-seed code (`mhd_runtime_bridge.cpp:842–848`), the new regrid does not reconcile the magnetic old/new capacities. After growth, the baseline may be understated; a second refine in the same plan may hit the stale-baseline guard `amr_hydro_orchestrator.cpp:1154–1156` (depending on unrelated baseline headroom). This is a missing ownership handoff; exact runtime manifestation untested. Keep candidate lease through the single commit, calculate actual retired/new capacities, reconcile baseline with reservation without double count, and handle refusal atomically. Test two refinements in one plan, refine/derefine, rollback and low headroom, assert reported vs actual state capacities.

### A03-03 — High — retained stage-A composition delta lease does not survive its allocation (F03/I04)
`hydro_amr_runtime.cpp:1142–1158,1169,1190–1194` allocates stage A under a loop-local reservation, moves accumulator into outer `stage_a`, then destroys the reservation at loop exit. `composition_transport.cpp:416` explicitly retains the delta buffer by swap. The stage-B reservation covers two buffers once acquired, but the retained allocation is ungoverned during the transition, and scope exit order releases the stage-B lease before the accumulator is destroyed. Pending reservations count toward admission, but are not a lifetime substitute; `memory_governor.cpp:281,346–359` releases them at destructor. For 256^3 cells, every retained FP64 lane costs 128 MiB. Hold one reservation for the complete two-stage scope, or separately own stage-A and stage-B leases; include record/donor/correction storage and actual capacities. Verify allocation order, rejection between stages, multi-rank collective refusal and memory high water.

### A03-04 — High — composition-dependent temperature for nonideal MHD not closed (F02/F03/RA)
Pass 06 itself records composition-dependent mu as OPEN. `mhd_runtime_bridge.cpp:1201` uses a scalar internal-energy-to-temperature conversion; `mhd_transport.cpp:792,824` coefficient properties rely on a prescribed mean molecular weight. With Part-2 thermochemistry newly admitted, composition and ionization can change mu, and thus coefficient table sampling. The ledger confirms the remaining discrepancy; this is not a claim every coefficient backend depends on T. Route authoritative cell-local thermochemical temperature/mu into temperature-dependent coefficient providers, including frame and unit conversion, or refuse that particular unsupported combination. Test neutral vs ionized gas at fixed density/internal energy; constant coefficients must remain unchanged.

### A03-05 — High — new dynamic AMR and MPI migration lack full lifecycle closure (F03/I03)
Pass 06 admits magnetic rebalance and dynamic regrid, while actual real-MPI TimeCoordinator regrid/rebalance, full v7 snapshot reader and workflow-level MHD+Part-2 tests remain explicitly OPEN. `mhd_runtime_bridge.cpp:1660–1904` commits per operation; `hydro_amr_runtime.cpp:5687–5703` agrees collectively only after local application. Verify rollback restores the entire multi-operation topology and faces, composition, cache generations, governor baseline and migration state if a later operation or other rank rejects. No observed failure claimed. `simulation_state_species.cpp:2351–2369` checks ID/dimensions and finite lanes; prove full physical geometry, level, generation, contract, face continuity and provider identity before distributed publication, including empty ranks and malformed payloads. `tests/integration/test_mhd_production_lifecycle.cpp:259–310` exercises local pack/commit, not wire+MPI+coordinator. Author 2/4-rank tests with a real governor, nonuniform fields, mixed-level boundaries, rank with zero work, forced rejection after one operation, restart and repeat. Preserve current local tests. Do not claim recursive subcycling is implemented merely because it is excluded by the narrower MHD reference-tier amendment; the full extended charter F03 still requests it.

### A03-06 — Medium — documentation and refusal explanations contradict new composition authority (I02/I06)
`hydro_amr_runtime.cpp:1118–1130` still says Part-2 thermochemistry is refused and stage-0 donors used; `runtime_capabilities.cpp:466–473` still claims no MHD composition transport in its observables refusal. The refusal itself remains justified by unaccepted product publication and incomplete physics providers; update its reason rather than removing it. Pass 01 extended ledger remains stale. Reconcile cross-campaign ledger, status, exact guards and test evidence, with all unexecuted paths NOT_RUN.

## 5. Full specification coverage (56 rows)

Carry forward unchanged Audit 02 source classifications, update impacted rows. F03 alone moves from FAIL_CLOSED to PARTIAL because several magnetic components are now admitted; complete joint radiation/magnetic/recursive contract still unavailable. This is a conservative row count, not percent engineering effort.

| Tier | Principal source present | Partial | Fail-closed | Not started | Total |
|---|---:|---:|---:|---:|---:|
| P0 | 1 | 26 | 5 | 0 | 32 |
| P1 | 0 | 13 | 6 | 5 | 24 |
| Total | 1 | 39 | 11 | 5 | 56 |
| Qualified | 0 | 0 | 0 | 0 | 0 |

| ID | Tier | Original Pass 01 ledger | Audit 03 | Remaining contract |
|---|---|---|---|---|
| F01 | P0 | PARTIAL | PARTIAL | RT MPI/halo/reflux, quadratic topology and pre-admission unresolved; MHD exchange work is not RT exchange. A01-10. |
| F02 | P0 | PARTIAL | PARTIAL | SSP sources exist; Part-2 MHD thermochemistry now admitted, but RT photoionization, photon/energy budgets and source-specific SED not closed. A01-11, A03-04. |
| F03 | P0 | FAIL_CLOSED | PARTIAL | Magnetic dynamic regrid and migration admitted; stage-consistent composition implemented. A03-01/02/03/05; dynamic radiation regrid, recursive magnetic stepping and joint RT/MHD still refused. |
| F04 | P0 | NOT_STARTED | PARTIAL | Optional /MHD/FaceFlux v7 output and certified IC importer; full snapshot round-trip missing, radiation science export and combined restart schema absent. |
| S01 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | FD background factory exists; code-time endpoint still uses flat matter+Lambda inverse. A01-01. |
| S02 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Table and provider infrastructure exists; recalled physical rates unverified; unavailable chemistry fields silently treated as zero in consumer (A01-04). |
| S03-a | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Leaf rays exist; rank-local geometry only, ungoverned index/products, line integration and publication gaps. |
| S03-b | P1 | PARTIAL | PARTIAL | Shell planning and temporal weights only; no distributed streaming lightcone driver, rank exchange/resumable products. |
| N01 | P0 | IMPLEMENTED_UNVALIDATED | SOURCE_PRESENT | Per-mass FD background present; integrated endpoint defect is S01; CLASS/CAMB comparison and weak-field validity qualification pending. |
| N02 | P0 | PARTIAL | PARTIAL | Table adapter but no canonical neutrino species IC/mass/phase authority; A01-09. |
| N03 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | PM ratio/history hook present; transaction improved; A01-07/08/09, A02-01..04 remain; degenerate-mass linear response only. |
| N04 | P1 | FAIL_CLOSED | FAIL_CLOSED | Particle/delta-f kernels not integrated; species, signed PM estimator, migration/restart and force split missing. |
| N05-a | P0 | PARTIAL | PARTIAL | Species/cross P(k) kernels not runtime diagnostics. |
| N05-b | P1 | PARTIAL | PARTIAL | Noise estimators present; halo profiles and runtime absent. |
| R01 | P0 | EXISTING_UNQUALIFIED | PARTIAL | Existing M1/PD-ARS path restricted, not complete photoionization, MPI/reflux, recursive AMR. |
| R02-a | P0 | EXISTING_UNQUALIFIED | PARTIAL | Ionizing3 exists; group/source spectra and photon-number/chemistry consistency incomplete. |
| R02-b | P1 | NOT_STARTED | NOT_STARTED | No complete real FUV/LW/optical/IR/X-ray cross-section provider set. |
| R03 | P1 | PARTIAL | PARTIAL | Reference FLD/angular tensor kernels; no admitted nonlocal VET backend. |
| R04 | P1 | PARTIAL | PARTIAL | Causal ray kernels, no coupled direct/diffuse stage and persistence. |
| R05 | P1 | PARTIAL | PARTIAL | Packet reference not integrated; implicit/AP scope remains unimplemented/refused. |
| CR01 | P0 | FAIL_CLOSED | FAIL_CLOSED | Grey fluid kernels, no CR state/stage or conservative CR-MHD coupling. |
| CR02-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Anisotropic diffusion/streaming kernels; no actual CT-linked runtime. |
| CR02-b | P1 | FAIL_CLOSED | FAIL_CLOSED | RKL2 reference only; no integrated implicit diffusion. |
| CR03 | P1 | FAIL_CLOSED | FAIL_CLOSED | Grey two-moment kernel only; no coupled spatial transport stage. |
| CR04-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Fixed number/energy group kernels; no runtime or realizability closure. |
| CR04-b | P1 | PARTIAL | PARTIAL | Piecewise power-law kernel; per-group number and energy flux moments absent; A01-12. |
| CR05-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Injection/loss helpers; no real feedback budget debit or complete losses. |
| CR05-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Secondary/gamma/ionization provider data absent. |
| CR06 | P1 | PARTIAL | PARTIAL | Electron spectral helpers; no time-dependent production CR or tracer history pipeline. |
| CR07-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Storage helper/lease only; no CR AMR/MPI/transport ownership. |
| CR07-b | P1 | NOT_STARTED | NOT_STARTED | Regrid, migration, restart, RNG, spectral flux registers absent. |
| L01 | P0 | PARTIAL | PARTIAL | Snapshot absorption exists; common mean/channel quadrature/chemistry defects A01-04/05/06, no distributed forest/lightcone. |
| L02 | P1 | PARTIAL | PARTIAL | Resonant MC kernel no CLI/runtime source/observer driver. |
| L03 | P1 | PARTIAL | PARTIAL | Estimators not coupled to spin/feedback with ledger and rollback. |
| C01 | P0 | PARTIAL | PARTIAL | Primary TT only; correlated TE/EE and covariance checks absent A01-13. |
| C02-a | P0 | PARTIAL | PARTIAL | Born/lensing kernel, no lens-plane builder. |
| C02-b | P1 | PARTIAL | PARTIAL | Multi-plane kernel, no lightcone integration/plane-convergence pipeline. |
| C03-a | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Snapshot optically thin SZ maps; ISW/RS history absent; electron authority and kSZ attenuation gaps. |
| C03-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Relativistic tSZ kernel not provided. |
| RA01 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | HI snapshot cube admitted, channel integration, chemistry, memory and metadata defects; no full spin-color coupling. |
| RA02 | P1 | NOT_STARTED | NOT_STARTED | Cosmic-dawn coupling, X-ray heating/transported Ly-alpha background absent. |
| RA03-a | P0 | PARTIAL | PARTIAL | Continuum/Faraday kernels; no authoritative B/ion provider or runtime. |
| RA03-b | P1 | PARTIAL | PARTIAL | Synchrotron spectral kernel; no time-dependent CR electrons in runtime. |
| RA04 | P1 | PARTIAL | PARTIAL | Full Stokes formal kernel; no runtime consumer; MHD observables explicitly refused. |
| RA05-a | P0 | PARTIAL | PARTIAL | DM map exists; RM/field access missing; electron accounting incorrect. |
| RA05-b | P1 | NOT_STARTED | NOT_STARTED | Stokes/spectral index/FRB product driver absent. |
| O01 | P0 | PARTIAL | PARTIAL | FITS and limited OSKAR; multichannel spectrum lost, WCS/provenance incomplete; no standalone full sky interop. |
| O02 | P1 | IMPLEMENTED_UNVALIDATED | PARTIAL | Direct RIME subset present; incomplete beams/gains, publication and memory metadata; A01-14. |
| O03 | P1 | FAIL_CLOSED | FAIL_CLOSED | Accelerated RIME refused; no complete dependency/backend. |
| O04 | P1 | NOT_STARTED | NOT_STARTED | UVH5/MS and reconstruction interoperability absent. |
| I01 | P0 | PARTIAL | PARTIAL | MHD composition/regrid stages expanded; CR/radiation coupling and accepted observable publication still missing. |
| I02 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Typed config exists but focused zoom compatibility, inert stellar SED, memory limits and runtime combinations not fully checked. |
| I03 | P0 | PARTIAL | PARTIAL | Neutrino sidecar defects remain; magnetic migration and regrid implemented, combined lifecycle tests missing; CR/RT lifecycle and provenance incomplete. |
| I04 | P0 | PARTIAL | PARTIAL | MHD scratch/regrid admission improves, but new magnetic retained baseline and composition lease gaps; RT, observables and neutrino allocations unchanged. |
| I05 | P0 | PARTIAL | PARTIAL | MHD + Part-2, dynamic regrid and rebalance admitted; no CR-MHD, RT photoionization, full Stokes, delta-f or distributed lightcone. |
| I06 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | New MHD lifecycle test registered but has a deterministic null-governor failure; extended ledger unchanged, no qualification. |

## 6. Qualification and next corrective campaign

All nine original extended test registrations and new MHD tests remain unexecuted. No new claims of parity or measured memory. Keep the original parity gates V00/VI, VN, VR, VCR, VL, VC, VRA and VO; see historical report for detail. The selected advanced methods and ten research exclusions remain unchanged. No source-only task permits weakening physical contracts or silently reducing resolution. The MHD reference exclusions are narrower than the full extended-physics charter and do not amend it automatically.

1. Fix A03-01..03 before relying on new MHD regrid and composition paths; complete coefficient authority and distributed lifecycle A03-04..05. Reconcile ledger and comments A03-06.
2. Repair all four critical admitted-path A01 defects, followed by all still-open A01/A02 issues. Preserve the existing neutrino journal. Recheck semantic restart and force/IC authority, governed memory, output lifecycle, spectrum and chemistry.
3. Close F01–F04 (MPI RT, radiation chemistry and spectral source budgets, radiation regrid, joint RMHD restart, source/AMR consistency). Keep unsupported configurations refused.
4. Implement actual neutrino particle/delta-f runtime and CR-MHD, including full per-bin number/energy/flux. At 256^3, two species × 16 bins × eight FP64 scalars = 32 GiB canonical, not 8 GiB. Retain grey and scalar spectral comparators.
5. Complete VET/causal/MC runtime, lightcones, Ly-alpha, CMB, radio/full Stokes, native/accelerated RIME and interoperable exports. Verify physical coefficients against primary sources separately.
6. Reconcile every requirement with actual runtime caller, state and memory owners, persistence, refusal, verification sources and unresolved blockers; independent audit before separately authorized execution/qualification or merge.

**Final decision:** meaningful prerequisite progress, but full extended physics source closure rejected. No live GitHub modifications, builds, tests or benchmarks. Severity and F03 classification are independent engineering judgments. Conditional risks are distinguished from concrete source contradictions. The report preserves the previous audit below for continuity, not as additional current findings.

---

# Appendix — Audit 02 historical report (including Audit 01)

# CHUÍ — Independent Extended Physics Audit 02

**Date:** 28 November 2026  
**Campaign:** CHUI-EXT-PHYS-REF-v1  
**Audited archive:** `Chui-dev-main(8)(4).zip`  
**Revision (ZIP comment):** `3ee95cfddbbf2b956922c718fc6ab358197d1bf8`  
**Comparison archive:** `Chui-dev-main(13).zip` (Audit 01 baseline)  
**Verdict:** SOURCE CLOSURE REJECTED; NOT_RUN; NOT_QUALIFIED.

## 1. Scope and methodology

Normative review basis: supplied `chui_extended_physics_master_architecture_v01.md` (all 17 sections), `chui_extended_physics_bulk_implementation_claude_v01.md` (P0/P1 requirements, test gates, research exclusions), `chui_extended_physics_independent_audit_pass01_v01.md`, the repository's own Pass 01 ledger and MHD Pass 04/05 status. Bytewise comparison of extracted files: 55 modified, 10 added, zero deleted. No assumption that a ZIP is a particular live GitHub branch; the revision is from its archive comment. No compilation, syntax-only compilation, configuration, test execution, simulation, benchmark or repository edits. No primary-source coefficient validation. This is a full requirement-coverage review of the extended-physics charter, with targeted source tracing of the changed code and prior findings, not exhaustive proof of all CHUÍ subsystems or the separate full MHD specification.

**Key finding:** this is largely the MHD corrective campaign, not Extended Physics corrective pass 02. The extended-physics ledger is byte-identical to the previous archive. The contents of `src/{cosmic_rays,radiation,observables,instruments,lightcone,spectral}` and corresponding public headers are unchanged. Neutrino history journal and restore logic changed, with gravity/time coordinator integration; MHD configuration, runtime, composition and output changed. Preserve these improvements; do not revert them or fork a competing runtime.

The original ledger's reported 56 rows are 2 existing unqualified, 10 implemented unvalidated, 26 partial, 12 fail-closed, 6 not started. No new requirement can be certified as qualified. The independent classifications below are deliberately more conservative than the old ledger: a kernel or subset does not satisfy the whole requirement. SOURCE_PRESENT means the principal source representation exists but is neither validated nor a source-closure certificate. PARTIAL includes restricted paths with known defects. FAIL_CLOSED is a known refusal; NOT_STARTED means the required target lacks an implementation, not that no preparatory work exists. Counts are requirement rows, not % effort.

## 2. Progress in the new archive

- `src/neutrinos/neutrino_linear_response.cpp:302–369`: journal begin/commit/rollback for response state; capacity prechecks; saves opening ratios and up to eight accepted history nodes. `:666–718`: two-pass deserialization without full temporary arrays. `src/workflows/gravity_runtime.cpp:642–740`: opens journal with gravity cycle and rolls it back; `time_coordinator.cpp:1231,1495,1508,2131,2269–2273` wires transactions. `tests/unit/test_neutrino_methods.cpp` contains transaction/restore test sources. All NOT_RUN.
- MHD Pass 05 ledger M05-01/02/03: slot scratch descriptor and borrowing, per-round bounded communication, agreed failure seams; relevant files `src/mhd/mhd_level_stepper.cpp`, `mhd_memory.cpp`, `mhd_transport.cpp`. These are useful RT/CR design references, not an implementation of those modules. M05-04 itself admits outstanding pre-admission/directory gaps. No measured peak memory.
- MHD composition: `MhdLevelStepper::faceMassIntegral`, `CompositionFluxAccumulator::recordResolvedTransfer`, `MhdRuntimeBridge::buildCompositionTransfers` and `HydroAmrRuntimeImpl` add SSPRK2 face-mass integral transport. `runtime_capabilities.cpp:455–479` still refuses Part-2 thermochemical sources and observables/instruments. Pass 05 ledger explicitly says the composition sidecar is only created with the refused Part-2 backend; the wired path is not reachable from an admitted configuration. This is a legitimate partial implementation, not end-to-end closure.
- MHD science-output improvements: `src/io/snapshot_hdf5.cpp:1120–1139` requires agreed diagnostics and uses a governed sampler; Pass 05 records typed face-flux request/readback. This improves F04 but does not add radiation science output. `src/io/restart_checkpoint.cpp:811–821` separates magnetic v26 and radiation v27 requirements. A combined schema is still needed before admitting RMHD.
- `src/workflows/runtime_capabilities.cpp:420–493` preserves regrid/subcycling, multi-rank rebalance, MHD + linear_response, MHD + observables refusals. `src/core/config_rt_bh_agn.cpp:241` refuses RT+MHD. Correct to keep the guards, not correct to count the requested combined methods as complete.

## 3. Audit 01 regression matrix

13 findings remain open without direct repair; one received substantial partial repair. Original exact evidence and test recommendations are reproduced in Appendix A, with line numbers from the earlier revision; changed-source locations are superseded by current anchors below.

| ID | Severity | Status on current archive | Evidence / next repair |
|---|---|---|---|
| A01-01 | Critical | OPEN | `config.cpp:43–82,6274,6319`: general background instantiated but flat matter+Lambda endpoint still selected. Numerical inverse of dt/da required. |
| A01-02 | Critical | OPEN | Unchanged observable pipeline/config: full HI cube permits 8 TiB; govern tile/ray/channel/FITS/visibility buffers. |
| A01-03 | Critical | OPEN | `interferometry.cpp:295`: `.front()` discards spectral channels; fail closed until correct spectral export. |
| A01-04 | Critical | OPEN | `gas_science_view.cpp:100–116`: only some provider statuses checked, charge lanes incomplete. Use chemistry authority. |
| A01-05 | High | OPEN | Unchanged common versus per-ray mean forest estimator. |
| A01-06 | High | OPEN | Unchanged spectral centre sampling; integrate emergent intensity/transmission per channel. |
| A01-07 | High | PARTIAL REPAIR | Journal and restore sizing now implemented; missing-sidecar handling and restore content still defective; see A02-01..04. |
| A01-08 | High | OPEN | Global neutrino hook still copied to isolated focused PM; guard not added. |
| A01-09 | High | OPEN | Same split-filtered PM multiplier, IC cold mass closure and binned RMS phase assumptions unresolved. |
| A01-10 | High | OPEN | RT allocations/topology unchanged; MHD fixes do not fix RT. |
| A01-11 | High | OPEN | Required stellar SED path remains inert in RT bridge; spectral photon budget inconsistent. |
| A01-12 | High | OPEN | CR spectral realizability and spectral two-moment absent; all enabled CR models refused. |
| A01-13 | Medium/high | OPEN | Primary TT only, covariance and full kSZ treatment incomplete. |
| A01-14 | Medium/high | OPEN | FITS and native visibility provenance, station beam/receiver/coordinate scope incomplete. |

## 4. New or expanded findings

### A02-01 — High — missing authoritative neutrino restart sidecar still accepted (N03/I03/I05)
`gravity_runtime.cpp:2404–2409` discards the boolean returned by `restoreFrom`; `neutrino_linear_response.cpp:720–724` returns false when absent. `beginSolve:480–485` reinitializes empty history from the transfer table. A history-bearing restart must not become a fresh initial-value problem. Distinguish fresh initialization, legitimate pre-first-refresh restart, and restart requiring authoritative history by accepted PM epoch/schema. Validate before force-cache reuse or mutation, fail closed if required payload is absent. Test missing required block, genuine initial checkpoint, cached force restart, continuation with identical physical history and different rank count. This is an inherited defect, not introduced by the new journal.

### A02-02 — High — restore validates shape but not physical values or complete initial rows (N03/I03)
`neutrino_linear_response.cpp:682–718` checks array maximum sizes, history counts and payload length, but does not require full initial vectors for nonempty history, finite positive/monotonic `a`, ordered finite `s`, positive amplitudes or finite ratios/multipliers. It also does not compare payload table/physics identity beyond method and k-binning (outer checkpoint config hash may constrain normal restarts; the codec alone does not establish it). A structurally valid payload with nonempty history and zero-length initial delta vector is accepted, then `computeLinearResponse:603` indexes that vector unchecked; `:606` divides by amplitude. This is a concrete input-validation gap. Validate semantics in first pass before committing bytes, verify fingerprint/table/cosmology provenance against restart authority. Test malformed counts, NaN, decreasing epochs, zero amplitudes, mismatched identity; assert unchanged live state on failure. Existing two-pass no-allocation pattern should be preserved.

### A02-03 — High — first-use restart and hierarchical rollback can conflict (N03/I01/I03)
Conditional lifecycle risk, not an observed run failure. `gravity_runtime.cpp:658,712` saves/restores the first-use flag; first-use history is loaded inside gravity execution at `:2406`. The hierarchical rollback path `time_coordinator.cpp:2253–2273` restores particle lanes rather than a complete sidecar snapshot and then calls `synchronizeModuleSidecarsAfterRollback`. The latter (`gravity_runtime.cpp:729–740`) serializes live state even when the opening flag was false and an existing restart sidecar is present. If first restore occurs inside an open cycle, rejection can roll the live object back to its pre-restore empty state and then replace the authoritative restart payload with that empty state. Verify reachability with force-cache reuse and multirate modes; no claim all configurations reach it. Move required restore into an accepted pre-transaction initialization stage, or journal sidecar existence and exact accepted contents with the flag. Do not overwrite a not-yet-imported authoritative block. Test fresh/restarted global and hierarchical cycle, force-cache reuse, injected rejection before/after first refresh, sidecar byte equality and subsequent accepted solution.

### A02-04 — High — neutrino reservation still not pre-allocation and incomplete peak authority (I04/N03)
`neutrino_linear_response.cpp:251–270` allocates bin grids, current vectors and six initial/journal rows before its own reservation. Linear response then admits history and journal at `:275–298`; the model does not explicitly include every grid/current/initial lane in its formula. `:515–541,599–608` allocates per-solve amplitude/observed and two history-length work vectors. `serialize:645–663` appends a separate payload and `storeTo` in header :117 upserts it; trace existing outer reservations rather than assume they cover payload capacity, replacement coexistence, and rollback re-publication. For 4096 bins and 1,048,576 history entries (admitted maxima in `config_extended_physics.cpp:433,451`), history alone is about 64.016 GiB per rank, excluding sidecars and work. Require checked arithmetic and capacity/owner reconciliation; all reserves precede corresponding allocations; separate live history, serialized buffer, retained sidecar, transaction copy and workspace. Pre-admit rollback re-publication or eliminate duplicate copies with an atomic ownership contract. Test exact/tight capacity and failure before mutation; no measurement claimed. Also document O(B H) history integration per refresh, O(B H^2) cumulative growth for H refreshes with full history, and a validated acceleration only after reference parity.

### A02-05 — High — observable publication is not transaction-safe, beyond MHD (I01/I03/I05/O01)
`analysis_runtime.cpp:176–182` calls `ObservablePipeline::execute` inside AnalysisHooks. `observable_pipeline.cpp:252,268–272,387–390,413` creates directories, writes FITS/visibility and summary products before global-step commit (`time_coordinator.cpp:1459–1508`). MHD capability guard explicitly acknowledges this (`runtime_capabilities.cpp:471–479`), but non-MHD retry-capable runs are not protected by that MHD-only guard. Risk: rejected or failed step can publish a product for an epoch that was never accepted; `.partial` rename is file integrity, not transaction acceptance. Exact reachability of a later numerical rejection requires a test. Move publication to accepted epoch; use staged manifest and atomic completion semantics, no partial family of products treated as complete; reject combinations until the lifecycle is implemented. Test rejection after analysis, output failure midway, restart/replay and cadence idempotence.

### A02-06 — High — composition/MHD/radiation authority still cannot be composed (F02/F03/F04/CR01/RA03/RA04/RA05)
`runtime_capabilities.cpp:455–493` admits transport source code but refuses the Part-2 source backend and observables; `config_rt_bh_agn.cpp:241` refuses RT+MHD; `config_extended_physics_sections.cpp:298–301` refuses enabled CR. The master explicitly requires one electron/neutral/CT magnetic field authority and real gas+CR/radiation exchange. These are correctly fail-closed but form a dependency blocker across multiple requirements. Implement thermochemical total-energy closure on canonical CT/gas state, conservative source ledger, combined retry/restart schema, accepted publication and real production tests. Do not solve it by replacing the Part-2 state with a second observational chemistry model or removing guards. MHD Pass 05 itself documents unreachable composition transport. Preserve MHD-only source progress.

### A02-07 — High — stale extended-physics ledger and unqualified cross-campaign evidence (I02/I06)
Pass 01 extended ledger is byte-identical; it does not record the changed transaction semantics, new combination refusals, or partial magnetic output progress. Do not infer that MHD tests certify extended physics. Reconcile requirement rows, capability table, restart/schema and memory docs; distinguish scope tiers from defect severity. Record each changed anchor and tests authored, no executed results. Keep both campaign ledgers with cross-references and exact revision provenance.

## 5. Full requirement coverage matrix (56 rows)

| Tier | Source present | Partial | Fail-closed | Not started | Total |
|---|---:|---:|---:|---:|---:|
| P0 | 1 | 25 | 6 | 0 | 32 |
| P1 | 0 | 13 | 6 | 5 | 24 |
| Total | 1 | 38 | 12 | 5 | 56 |

These conservative classifications are a review judgment, not a new repository ledger or certified progress metric. A partially implemented row may contain substantial code. F04 is upgraded from not started to partial because MHD output work advances one part of its combined contract. Most other changes do not close any complete extended requirement.

| ID | Tier | Old ledger | Current audit | Remaining contract / evidence |
|---|---|---|---|---|
| F01 | P0 | PARTIAL | PARTIAL | RT MPI/halo/reflux, quadratic topology and pre-admission unresolved; MHD exchange work is not RT exchange. A01-10. |
| F02 | P0 | PARTIAL | PARTIAL | SSP sources exist; chemistry/photoionization, spectral authority and source budgets not closed. A01-11; MHD Part-2 sources refused. |
| F03 | P0 | FAIL_CLOSED | FAIL_CLOSED | MHD face mass integration, static MPI communication improved; dynamic magnetic/radiation regrid, migration, recursive stepping, joint RT/MHD refused. |
| F04 | P0 | NOT_STARTED | PARTIAL | MHD v7 output improvements; radiation science export and combined restart schema absent; MHD v26 and RT v27 remain separate. |
| S01 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | FD background factory exists; code-time endpoint still uses flat matter+Lambda inverse. A01-01. |
| S02 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Table and provider infrastructure exists; recalled physical rates unverified; unavailable chemistry fields silently treated as zero in consumer (A01-04). |
| S03-a | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Leaf rays exist; rank-local geometry only, ungoverned index/products, line integration and publication gaps. |
| S03-b | P1 | PARTIAL | PARTIAL | Shell planning and temporal weights only; no distributed streaming lightcone driver, rank exchange/resumable products. |
| N01 | P0 | IMPLEMENTED_UNVALIDATED | SOURCE_PRESENT | Per-mass FD background present; integrated endpoint defect is S01; CLASS/CAMB comparison and weak-field validity qualification pending. |
| N02 | P0 | PARTIAL | PARTIAL | Table adapter but no canonical neutrino species IC/mass/phase authority; A01-09. |
| N03 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | PM ratio/history hook present; transaction improved; A01-07/08/09, A02-01..04 remain; degenerate-mass linear response only. |
| N04 | P1 | FAIL_CLOSED | FAIL_CLOSED | Particle/delta-f kernels not integrated; species, signed PM estimator, migration/restart and force split missing. |
| N05-a | P0 | PARTIAL | PARTIAL | Species/cross P(k) kernels not runtime diagnostics. |
| N05-b | P1 | PARTIAL | PARTIAL | Noise estimators present; halo profiles and runtime absent. |
| R01 | P0 | EXISTING_UNQUALIFIED | PARTIAL | Existing M1/PD-ARS path restricted, not complete photoionization, MPI/reflux, recursive AMR. |
| R02-a | P0 | EXISTING_UNQUALIFIED | PARTIAL | Ionizing3 exists; group/source spectra and photon-number/chemistry consistency incomplete. |
| R02-b | P1 | NOT_STARTED | NOT_STARTED | No complete real FUV/LW/optical/IR/X-ray cross-section provider set. |
| R03 | P1 | PARTIAL | PARTIAL | Reference FLD/angular tensor kernels; no admitted nonlocal VET backend. |
| R04 | P1 | PARTIAL | PARTIAL | Causal ray kernels, no coupled direct/diffuse stage and persistence. |
| R05 | P1 | PARTIAL | PARTIAL | Packet reference not integrated; implicit/AP scope remains unimplemented/refused. |
| CR01 | P0 | FAIL_CLOSED | FAIL_CLOSED | Grey fluid kernels, no CR state/stage or conservative CR-MHD coupling. |
| CR02-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Anisotropic diffusion/streaming kernels; no actual CT-linked runtime. |
| CR02-b | P1 | FAIL_CLOSED | FAIL_CLOSED | RKL2 reference only; no integrated implicit diffusion. |
| CR03 | P1 | FAIL_CLOSED | FAIL_CLOSED | Grey two-moment kernel only; no coupled spatial transport stage. |
| CR04-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Fixed number/energy group kernels; no runtime or realizability closure. |
| CR04-b | P1 | PARTIAL | PARTIAL | Piecewise power-law kernel; per-group number and energy flux moments absent; A01-12. |
| CR05-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Injection/loss helpers; no real feedback budget debit or complete losses. |
| CR05-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Secondary/gamma/ionization provider data absent. |
| CR06 | P1 | PARTIAL | PARTIAL | Electron spectral helpers; no time-dependent production CR or tracer history pipeline. |
| CR07-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Storage helper/lease only; no CR AMR/MPI/transport ownership. |
| CR07-b | P1 | NOT_STARTED | NOT_STARTED | Regrid, migration, restart, RNG, spectral flux registers absent. |
| L01 | P0 | PARTIAL | PARTIAL | Snapshot absorption exists; common mean/channel quadrature/chemistry defects A01-04/05/06, no distributed forest/lightcone. |
| L02 | P1 | PARTIAL | PARTIAL | Resonant MC kernel no CLI/runtime source/observer driver. |
| L03 | P1 | PARTIAL | PARTIAL | Estimators not coupled to spin/feedback with ledger and rollback. |
| C01 | P0 | PARTIAL | PARTIAL | Primary TT only; correlated TE/EE and covariance checks absent A01-13. |
| C02-a | P0 | PARTIAL | PARTIAL | Born/lensing kernel, no lens-plane builder. |
| C02-b | P1 | PARTIAL | PARTIAL | Multi-plane kernel, no lightcone integration/plane-convergence pipeline. |
| C03-a | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Snapshot optically thin SZ maps; ISW/RS history absent; electron authority and kSZ attenuation gaps. |
| C03-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Relativistic tSZ kernel not provided. |
| RA01 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | HI snapshot cube admitted, channel integration, chemistry, memory and metadata defects; no full spin-color coupling. |
| RA02 | P1 | NOT_STARTED | NOT_STARTED | Cosmic-dawn coupling, X-ray heating/transported Ly-alpha background absent. |
| RA03-a | P0 | PARTIAL | PARTIAL | Continuum/Faraday kernels; no authoritative B/ion provider or runtime. |
| RA03-b | P1 | PARTIAL | PARTIAL | Synchrotron spectral kernel; no time-dependent CR electrons in runtime. |
| RA04 | P1 | PARTIAL | PARTIAL | Full Stokes formal kernel; no runtime consumer; MHD observables explicitly refused. |
| RA05-a | P0 | PARTIAL | PARTIAL | DM map exists; RM/field access missing; electron accounting incorrect. |
| RA05-b | P1 | NOT_STARTED | NOT_STARTED | Stokes/spectral index/FRB product driver absent. |
| O01 | P0 | PARTIAL | PARTIAL | FITS and limited OSKAR; multichannel spectrum lost, WCS/provenance incomplete; no standalone full sky interop. |
| O02 | P1 | IMPLEMENTED_UNVALIDATED | PARTIAL | Direct RIME subset present; incomplete beams/gains, publication and memory metadata; A01-14. |
| O03 | P1 | FAIL_CLOSED | FAIL_CLOSED | Accelerated RIME refused; no complete dependency/backend. |
| O04 | P1 | NOT_STARTED | NOT_STARTED | UVH5/MS and reconstruction interoperability absent. |
| I01 | P0 | PARTIAL | PARTIAL | Existing analysis and gravity paths; CR/radiation coupling and accepted observable publication missing. |
| I02 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | Typed config exists but focused zoom compatibility, inert stellar SED, memory limits and runtime combinations not fully checked. |
| I03 | P0 | PARTIAL | PARTIAL | Neutrino sidecar/retry improved; A02-01/02/03, missing CR/RT lifecycle and product provenance. |
| I04 | P0 | PARTIAL | PARTIAL | MHD slot/communication improved; RT, observables and neutrino serialization/workspace remain unresolved. |
| I05 | P0 | PARTIAL | PARTIAL | Several restricted vertical paths; no CR-MHD, RT photoionization, full Stokes, delta-f or distributed lightcone. |
| I06 | P0 | IMPLEMENTED_UNVALIDATED | PARTIAL | CMake/tests/docs registered in source; extended ledger unchanged and no source closure; no builds or tests performed. |

## 6. Verification floor and scientific parity

Every gate remains NOT_RUN / NOT_QUALIFIED. Test-source presence is not proof of coverage. The 9 extended tests remain registered in source; the neutrino test was expanded and MHD added test/benchmark sources. Neither the new tests nor earlier ones have been executed by this audit.

| Gate | Assessment of source evidence and missing required coverage |
|---|---|
| V00 / VI | Typed config and disabled modes exist; missing sidecar, invalid provider, inert SED, focused zoom, accepted publication, memory and coupled rollback need test sources; no demonstrated disabled-path equivalence. |
| VN / N06 | Background and PM response kernel test sources; new journal tests; missing general inverse time, semantic restart rejection, workflow retry, weighted particle runtime, IC/force closure, species diagnostics and matched CLASS/SWIFT comparisons. |
| VR / R06 | Reference M1/FLD/ray/stellar kernels; missing coupled photon/chemistry conservation, VET/crossing beams, distributed RT and AMR/regrid integration. |
| VCR / CR08 | Local CR tests; no admitted CR stage, spectral two-moment, real source budget, CT coupling, MPI/AMR/restart tests. |
| VL / L04 | Line and scattering tests in source; common ensemble mean, integrated channels, source/observer driver, scattering/force budgets and MPI packet convergence absent. |
| VC / C04 | Snapshot SZ and TT/lensing kernel tests; no correlated CMB polarization, plane/lightcone driver, relativistic tSZ or temporal ISW/RS validation. |
| VRA / RA06 | HI/DM/Stokes reference tests; no complete MHD field/species authority, spectral CR synchrotron, full Stokes runtime, channel/WCS tests. |
| VO / O05 | Direct RIME reference tests; missing multichannel OSKAR preservation, advanced transforms, UVH5/MS, external reference and receiver completeness. |

Master §13 tolerances remain provisional, not measured: H(a) relative 1e-6 on a declared range; neutrino P(k) effect 1%; analytic front/CR profile 1%; deterministic optical depth/analytic CMB kernels 0.1% where well-conditioned. Comparisons with CLASS/CAMB, SWIFT, RAMSES-RT, VETTAM, Quokka, RAMSES-MCR, Nyx, COLT/RASCAS, Agora, POLARIS, 21cmFAST, OSKAR/pyuvsim and actual external formats are pending. No physical constants or rate tables independently verified here. All ten research exclusions remain outside P0/P1: adaptive neutrino phase space, spectral CR AMR, adaptive radiation groups, novel angular switching, innovative Ly-alpha MC/diffusion hybrid, observable-driven AMR, unified adaptive fidelity, native early-Universe GR/Boltzmann, global kinetic/PIC, full EM receiver hardware. No penalty for not implementing excluded research.

## 7. Corrective campaign order / acceptance gate

1. Baseline this exact revision on the designated extended-physics feature branch after verifying live branch ancestry. Preserve MHD Pass 04/05. Do not push to main, merge, or change campaign policy.
2. Fix admitted critical paths A01-01..04; tighten unsupported configurations immediately. Finish A01-05..11 and A02-01..05: general time authority, physical data authority, spectrum-preserving channel integrations/exports, proper restart/rollback and governed allocations, accepted output publication. Add regression sources with independent expectations.
3. Complete foundations F01..04: bounded RT MPI/AMR, scalable topology, source-specific SED and chemistry/photon/energy reconciliation; CT regrid/migration/time integration and combined state persistence; MHD+Part-2 source closure. Keep guards until all source ownership edges exist.
4. Complete actual neutrino particle/delta-f species, signed PM/gravity force policy and diagnostics; then grey and spectral two-moment CR stage including separate proton/electron number/energy/flux, realizability, losses/injection and AMR/MPI/restart. Full spectrum storage is not two-moment unless flux vectors exist; do not use the 8 GiB scalar-only 256^3 example as full two-moment cost (32 GiB for 2 species × 16 bins × 8 FP64 scalar lanes, before overhead).
5. Complete nonlocal VET, causal direct/diffuse handoff, packet runtime and shared lightcone; then Ly-alpha, CMB, radio, full Stokes, RIME and adapters. Use actual spectral and chemical authorities. Separate low-cost and rich methods. Respect P0/P1 and research exclusions; no model downgrade to fit hardware.
6. Reconcile all 56 rows, requirement-specific tests and nine gates; provide exact file/symbol, production call chain, refusal, state/memory ownership, regression source and remaining blocker. No claims of closure merely because code exists. Independent audit again before separately authorized compilation/qualification. No feature branch merge until owner's explicit approval.

**Acceptance decision:** no complete scientific-parity claim is supportable; source closure rejected. The next agent needs a bulk corrective implementation of the extended physics itself, rather than another MHD-only pass. Preserve the important MHD and neutrino journal improvements. The audit severity/ranking and conservative row statuses are independent engineering judgments. This is a targeted source audit plus comprehensive requirement coverage; uninspected numerical details and external scientific data remain risks, not certified defects. No live GitHub branch was inspected or modified in this turn.

## Appendix A — Audit 01 original findings (historical source anchors)

The following preserves the prior report's detailed evidence and repair instructions. Its older line numbers and assertions about absence of transaction support are superseded where Audit 02 explicitly records changes. This is not additional new findings.

### A01-01 | Critical | S01/N01/I05 — code-time cosmology authority
`src/core/config.cpp:43–82,6257–6306`: `resolveFlatLambdaCdmScaleFactorAfterTime` uses the closed-form matter+Lambda solution even for enabled radiation species, whereas a/ln(a) paths use `background.cosmicTimeIntervalSi`. The background has a separate photon, massless-neutrino and massive-neutrino evolution. This creates inconsistent endpoints for otherwise equivalent time decks. Fix by inverting the authoritative cosmic-time integral (bracketed monotone root, checked domain and precision), retaining the legacy analytic path only where mathematically applicable. Audit the runtime timeline too. Tests: equivalent a, ln(a), code-time configurations with relativistic species, high-redshift and disabled-background regressions.

### A01-02 | Critical | I04/L01/RA01/O02 — unbounded observable memory
`src/core/config_extended_physics_sections.cpp:344–368` admits 4096 sightlines per side and 65536 HI channels. `src/observables/observable_pipeline.cpp:121–149,293–307,358–377` materializes full FP64 cubes, copies them into FITS and builds per-pixel Stokes vectors. A single maximum-size HI cube is 8 TiB, before copies or sky. `src/instruments/interferometry.cpp:147–160` also allocates all baselines x channels per time step. `src/workflows/analysis_runtime.cpp:176–182` invokes pipeline without a dedicated reservation. Existing G-OBS-1 is understated. Fix checked arithmetic, preflight peak estimates, governor reservation BEFORE allocation, streamed/tiled FITS and sky/channel/baseline chunks, explicit output-size policy. Tests: refusal with tiny budget before allocation, arithmetic overflow, bounded streaming equality, disabled-module overhead.

### A01-03 | Critical | O01/O02 — OSKAR export destroys spectral information
`src/observables/observable_pipeline.cpp:380–383` passes only first channel frequency to exporter; `src/instruments/interferometry.cpp:288–297` exports `stokes_per_channel.front()` and spectral index zero. An arbitrary HI line cube cannot be reconstructed from one channel and a flat spectrum. Repair via explicitly frequency-resolved per-channel sky products or a verified supported spectral-cube adapter, plus observation configuration metadata; if not implementable, refuse multichannel OSKAR export rather than mislabel it. Test disjoint two-channel line sources and compare per-channel visibility/flux; keep broadband approximations explicit.

### A01-04 | Critical | S02/RA01/C03/RA05 — provider availability and electron authority
`src/observables/gas_science_view.cpp:81–117` checks HII status but consumes other `ProviderValue.value` fields unchecked. `include/cosmosim/spectral/provider_status.hpp` gives unavailable values a numeric zero. Negative or invalid He/H-/H2+ lane can be silently treated as zero. It also uses a private ion-mass convention differing from `src/physics/baryon_composition.cpp:38–51` and omits CII and metal-ion ladder contributions (`src/physics/chemical_network.cpp:420–425`, `src/physics/thermochemistry_operator.cpp:192–213`). The validator admits nonlegacy thermochemistry broadly. Reuse authoritative composition and charge-accounting APIs; enforce valid row-level species availability, finite inputs, exact layout, detailed-metal ownership/no double counting. If a provider cannot represent a configured network, refuse the product. Test malformed species lanes and detailed metal-rich neutral gas against thermochemistry electron density.

### A01-05 | High | L01 — forest statistics use inconsistent normalization
`src/observables/line_transfer.cpp:84–110` normalizes each skewer by its own mean; `observable_pipeline.cpp:219–229,400–408` averages these powers while separately calculating the ensemble mean. This is not the conventional common-mean flux contrast, and suppresses/modifies skewer-to-skewer amplitude statistics. Fully saturated first skewer produces empty power; initializing from a later skewer does not account correctly for skipped spectra. Support explicitly labelled per-skewer statistic if desired; make common ensemble mean the reference estimator, define handling of zero global mean and count valid samples. Test unequal skewer means, saturated skewers, permutation invariance and FFT normalization.

### A01-06 | High | RA01/L01 — spectral sampling is not conservative channel averaging
`src/observables/line_transfer.cpp:44–79,191–214` evaluates profiles at channel centers, with quadrature over spatial velocity gradients but not over channel widths. A narrow line between coarse channels may lose almost all integrated flux; for thick HI, average emergent intensity, not merely mean opacity. Add channel-integrated line kernels (analytic Gaussian where possible, controlled quadrature for Voigt and thick transfer). Test moving narrow line across channel boundaries and finite spectral window losses. Clarify periodic Voigt nearest-image approximation and its error/domain.

### A01-07 | High | N03/I02 — restart and rollback authority
`src/workflows/gravity_runtime.cpp:2368–2373` ignores false return from `restoreFrom` and marks restored; `src/neutrinos/neutrino_linear_response.cpp:328–351` initializes from current a if history empty. On restart with missing history it can reinitialize instead of rejecting (or fail table-domain checks). `gravity_runtime.cpp:667–704,2430–2436` does not transactionally restore the live neutrino source at rollback; `beginSolve` truncates by scale factor on next solve, not by accepted transaction identity. Verify current checkpoint reader enforces mandatory history; if absent, make restart admission require it, validate complete lengths/finite values/monotonic epochs and provenance before mutation; implement explicit begin/commit/rollback and cache invalidation. Tests: missing/corrupt sidecars, rejected step with changed retry time, restart equivalence including PM reuse. This is a source-supported risk, not an observed runtime failure.

### A01-08 | High | N03/I05 — zoom PM incompatibility
`src/core/config_extended_physics.cpp:474–476` requires periodic global Poisson but does not reject focused zoom correction. `src/gravity/tree_pm_coupling.cpp:2989–3040` copies global PM options including spectral hook into isolated focused correction, which conflicts with `src/gravity/pm_solver.cpp:1635–1639` requiring periodic host Poisson. Until a correct decomposition is implemented, reject this combination at admission. Later define global neutrino response versus cold-only focused residual without double count. Test focused zoom deck, global/focused source partition and unchanged cold baseline.

### A01-09 | High | N03/N02 — gravitational source completeness
`src/gravity/pm_solver.cpp:2636–2645` multiplies the entire split-filtered PM source by neutrino enhancement. A smooth neutrino contribution is then filtered by the cold TreePM split without a matching short-range neutrino correction. This can be a deliberate scale-limited approximation only with quantified error or a separate Poisson factor. `src/core/cosmology.cpp:320–329` subtracts present neutrino density from Omega_m for Omega_cb, but IC ingestion still checks header Omega0 against total Omega_m (`src/io/ic_stream_ingestion.cpp:900`). Require explicit cold particle mass closure, DMO baryon convention, total/cold header distinction, gauge compatibility and force split. The binned RMS history `neutrino_linear_response.cpp:373–404,420–470` assumes phase coherence and should be labelled an approximation, not exact nonlinear Vlasov response. Tests: single Fourier mode analytic forces and split-scale sweep; matched CLASS IC mass and phase histories. Unverified risk: cold mass normalization must be traced to IC generator and ingestion before claiming an actual mass mismatch.

### A01-10 | High | F01/I04 — RT reservation comes too late and undercounts
`src/radiation/radiation_runtime.cpp:139–152` constructs topology and level solver before reserving work; `520–524` accounts for work copies but excludes topology/ghost/level scratch. `src/workflows/internal/rt_bh_agn_bridge.cpp:350–379` allocates state and stellar deposits before interval work reservation. G-F01-3 is real and should be elevated. Trace existing canonical state reservation, govern all transient owners, replace O(P²) construction and global copies with bounded patch-batched execution; preserve all enabled physics. Test allocation rejection and peak owner reconciliation.

### A01-11 | High | F02/R02 — stellar SED input is inert
`src/core/config_rt_bh_agn.cpp:202–207` requires stellar SED path/SHA for sed_table, but `src/workflows/internal/rt_bh_agn_bridge.cpp:163–191` loads AGN SED or sets flat shape and separately loads SSP group luminosities; it never reads stellar SED path. `src/radiation/radiation_stellar_sources.cpp:286–297` deposits energy using group luminosity, only reports photon rate, and uses group mean energy set by another spectral shape. Remove/reject redundant inputs or integrate a consistent source-specific group spectral authority; reconcile photon number and energy with photoionization. Also note current metallicity interpolation admits positive Z only; zero-metallicity populations need explicit provider support or a documented refusal. Test invalid required SED SHA, different stellar/AGN SEDs, photon/energy budgets, Z=0 policy and nontrivial SSP age integral.

### A01-12 | High | CR04/CR07 — spectral two-moment is still absent and bin realizability is weak
`src/cosmic_rays/cosmic_ray_transport.cpp:431–560` is a grey face-flux relaxation method; `src/cosmic_rays/cosmic_ray_spectrum.cpp:148–160` holds number and optionally energy only. It does not provide coupled per-bin number/energy flux evolution. Already acknowledged in CR04-b. Additionally `reconstructPowerLaw:112–145` returns empty for N=0 even if E>0 and clamps slopes outside permitted energy/number range, then reconstructs from N without enforcing E. `advanceMomentumSpace:269–287` checks positivity only, not realizability. Need physically admissible moment constraints, conservative repair/refusal, and a complete literature-derived spectral two-moment solver with independent flux moments. Grey two-moment closure and wave/gas momentum exchange require separate mathematical audit (not certified here). Tests: N=0,E>0, bin-edge moments, steep spectra, stiff/free-streaming/diffusive limits, number/energy conservation, spectral flux transport.

### A01-13 | Medium/high | C01/C03 — CMB reference scope and input checks
`src/observables/cmb_secondaries.cpp:74–159` parses TT/EE/TE but generates TT only; no covariance check for nonnegative TT/EE and |TE|²<=TT*EE. `163–175` computes optically thin kSZ, no exp(-tau) weighting. Already declared partial for C01; label map as optically thin snapshot projection, not full CMB lightcone. Add correlated primary realizations with explicit lensed/unlensed provenance and visibility weighting for full lightcone. Test covariance, invalid spectra, foreground slab ordering, optically thin limit.

### A01-14 | Medium/high | O01/O02 — radio output metadata and instrumental limitations
`src/observables/observable_pipeline.cpp:256–267,293–307` writes code-length axes and VRAD without rest frequency, spectral reference frame or celestial WCS; FITS is a valid container but not a telescope-ready cube. `src/instruments/interferometry.cpp:132–210` uses common analytic beam, channel-constant Stokes and time/channel sub-sampling; no direction-dependent per-station beam from runtime or gain config. `213–230` native header lacks RA, longitude, complete beam parameters and Jones state. Explicitly classify direct solver as reference subset, document normalization convention XX+YY=2I, verify conversion to OSKAR/CASA/pyuvsim, include full observation provenance and reject unsupported config. Tests: FITS roundtrip/WCS, line frequency convention, nontrivial polarized Jones/known flux, reproducible observation manifest. Do not conflate this with fully implemented observatory.

