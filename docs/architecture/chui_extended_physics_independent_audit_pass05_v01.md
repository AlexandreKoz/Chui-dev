# CHUÍ — Independent Extended Physics Audit 05

1 December 2026 | CHUI-EXT-PHYS-REF-v1 | SOURCE ONLY | NOT_RUN / NOT_QUALIFIED

## 1. Scope and verdict

Audited ZIP: `Chui-dev-main(15).zip`, embedded revision `9bef0a6c6a86656e2d74d51f230fa55817fe7408`. Previous: `Chui-dev-main(13)(2).zip`, `f302cd77b8dcb50d6707dcc4148f49adb7c794a1`. Entry CRC comparison: 39 modified, 6 added, none removed (45 total). Claude reports remote `4f972ddcb425f1ed47de6519faa59937b478b81c`; remote equivalence was not established in this audit. Scope: master architecture, charter sections 4–15, previous audit 04, current source and ledger. Prior rows for unchanged modules carried forward; not a complete new line-by-line verification. No compilation, tests, simulation, benchmark or repo modifications. No external scientific-rate qualification. All line anchors are relative to this uploaded tree. Source closure rejected. Preserve implementation, repair issues below before extending production admission.

Meaningful progress: conservative CR number spatial update, donor momentum flux remap, preallocated scratch; unified time authority; neutrino v3 identity; staged observation generations and actual-layout quota; distributed RT ghost/reflux implementation; RT migration and remapping; HDF5 science group; photon absorption ledger/provider wiring. Photoionization is still explicitly refused by `src/core/config_rt_bh_agn.cpp:166–171`. Do not describe it as a usable photon-conserving solver. Combined RMHD, CR-MHD, canonical neutrino particles, distributed lightcones and most WP5 remain absent/incomplete. A refusal is not a completed capability.

## 2. New or expanded findings (10)

### A05-01 — Critical F02: chronology and stale row-indexed cache

`src/workflows/source_runtime.cpp:2264–2292,2659–2680,1234`; `src/workflows/internal/rt_bh_agn_bridge.cpp:444–451`; `include/cosmosim/radiation/radiation_matter_coupling.hpp:109–117`.

Both smooth chemistry halves run before the discrete source events, and the RT interval is executed inside those events. Thus the pre- and post-half of the current interval do not consume the rates produced by its RT solver. On the first interval the cache is empty; on subsequent intervals it may deliver the previous interval's rates. The cache is dense-row indexed, reset only after RT, and has no interval/accepted generation, stable cell identity, rollback, migration or restart contract. Regrid/migration can change row meaning. It is not sufficient to simply move the RT epoch before the halves; preserve source injection chronology, define a symmetric split or joint implicit stage, exactly-once debit and credit, stage/epoch/identity validation, rollback/restart, and ensure inactive or missing rates cannot silently become zero. Do not remove config refusal. Test two steps with different dt, regrid, retry, restart, changing source luminosity and UVB partition.

### A05-02 — Critical F02: frozen-density rate conversion cannot conserve photons

`src/radiation/radiation_runtime.cpp:449–477,729–747`; `src/physics/thermochemistry.cpp:688–693`; `tests/unit/test_radiation_core.cpp:233–237`.

The RT calculation uses unchanged species densities throughout its substeps and converts cumulative absorbed photon density B to Gamma=B/(n0 dt). The chemistry instead integrates Gamma*n(t) over evolving densities, as the existing backward-Euler event ledger shows. Equality holds only for constant n=n0. For a pure absorber with B=n0 and no recombination, constant Gamma=1/dt yields n_final=n0 exp(-1) and only 0.6321 n0 ionizations, even with exact continuous integration. For intense radiation the frozen opacity can absorb more photons than available absorbers; no species decrement during RT subcycles caps absorption. The authored regression merely verifies Gamma*n0*dt=B algebraically, not coupled conservation. Implement a coupled stiff conservative update or event-budgeted operator with species availability/recombination, photon/energy/momentum budget and chemistry reconciliation for every accepted cell/group/interval. Unused photons must remain in radiation or be explicitly accounted for. Include species depletion, recombination, multiple groups and high optical depth. Merely imposing rates in the correct order is insufficient.

### A05-03 — High F02: absorption ledger volume/frame and lifetime

`src/radiation/radiation_runtime.cpp:413–476,721–747`; `src/radiation/radiation_matter_coupling.cpp:139–164`; `src/physics/thermochemistry_operator.cpp:604`; bridge lines 448–451.

The field `absorbed_photons_cm3_volume` sums photon densities, without multiplying each by physical cell volume, while chemistry ledger multiplies its events by volume_cm3. It is not a total photon count; different AMR volumes break global comparisons. At intermediate a, radiation energy is divided by a^4 whereas gas density is frozen at frame_end; accumulation of proper density over expanding substeps needs a consistent material volume/comoving count contract. Cache/report allocations escape the interval lease: report.photo_rates is returned and m_photo_rates.assign grows persistent storage without a dedicated lifetime reservation. Cache is rebuilt even in grey RT. Require volume/scale-factor consistent number and energy exchange, named leases and allocation/validation before authoritative commit. Include c/c_hat convention, ionization potential vs thermal energy and radiation momentum work. No blanket claim of energy conservation; the photoionization guard must stay.

### A05-04 — High CR03/CR04: CR gas work is not a shared discrete exchange

`src/cosmic_rays/cosmic_ray_spectral_two_moment.cpp:190–202,446–499,505–534,628–682`; header lines 14–36.

The narrow number-conservation issue A04-01 is corrected: the new spatial divergence has no inherited sink. Donor flux transport also exists. But spatial gas impulse/heating uses face relaxation with K, frozen pressure, face velocity and weak-field cutoff, while the later momentum-space operator uses centered cell gradients/divergence and pressure recalculated after spatial transport, with only mag>0 cutoff. For a finite-flux non-equilibrium state these need not exchange equal and opposite energy (even the header acknowledges separate discretizations). In particular transient F-F_eq can give nonzero gas work without a matching centered-gradient CR work. No combined accepted-step residual gate is implemented. Use a single conservative discrete transfer authority and split radiative escaping energy separately; derive flux and pressure closure over p, strong/weak scattering and weak B; ensure combined retry is atomic. Test finite-flux transient, pressure gradient, compressive flow, streaming with weak B, closed energy/particle budgets and rejection. Keep CR runtime refused until corrected.

### A05-05 — Critical distributed RT: collective failure boundaries incomplete

`src/radiation/radiation_runtime.cpp:283–328,342–384,503–545,573–609,706–719`; `src/radiation/radiation_transport.cpp:214,383–460,495,537,781`.

The new allreduce agreement for boolean transport acceptance and global dt is valuable. However rank-local exception/admission paths precede collective calls. For example one rank may fail the workspace reservation at 321 while peers enter allgather in the topology constructor; local tiling/ghost exceptions precede halo request alltoall; final matter-batch prepare/validate/authorize is local before radiation mutation. A boolean collective after a function that itself enters collectives cannot catch an exception on a peer that never enters that collective. Risk: hang or partial publication, especially with asymmetric workstation/HPC headroom or malformed topology. Add phased collective prepare/admission decisions before each exchange, coordinated exception/error verdicts and final global commit decision; preserve opening state on all ranks. Test rank-specific low-memory, bad patch, invalid gas, invalid payload, zero-work rank and final-commit refusal; no deadlocks and no modified accepted state. Distinguish source-proven unsafe sequencing from unexecuted runtime manifestation.

### A05-06 — High F01/I04: distributed topology/communication bound is incomplete

`src/radiation/radiation_runtime.cpp:299–328`; `src/radiation/radiation_transport.cpp:112–126,185–311,519–548,735–795`.

constructionBytes() is computed from local moments, but actual bucket grid and incidences are built from local PLUS retained remote records. The additional distributed bound accounts for directory, halo and lists, not the expanded CSR explicitly. Local ghost requests do not bound incoming requests from all peers; send/receive buffers and reflux map/serialized contributions need independently counted sizes and actual capacities. Directory allgather globally replicates metadata (not the mesh); coarse bounding box may retain most remote patches. Add phased metadata reservation then checked expanded grid/CSR and peer request sizes, bounded buffers, reflux owner and multiplicity checks, reuse workspaces. No unconditional O(P) claim: remap and metadata scan may dominate. Test highly imbalanced layouts and scattered rank ownership. At 3 groups each canonical cell costs 96 bytes, 12 GiB at 512^3 before gas, topology or work; existing 25 radiation work lanes per group plus 5 gas copies still large. A full phase budget must remain explicit.

### A05-07 — High F03/F04/I03: zero-work radiation ranks conflated with disabled physics

`include/cosmosim/core/simulation_state.hpp:439–456`; `src/core/simulation_state_species.cpp:2460–2482`; `src/workflows/internal/rt_bh_agn_bridge.cpp:365–387`; `src/io/restart_checkpoint.cpp:4077`; `src/io/snapshot_hdf5.cpp:1392–1394`.

RadiationMomentSoa::empty means no local patches or moment lanes, even if group count/hash/edges identify initialized RT. Migration explicitly throws when radiative inbound arrives on an empty destination. Hence zero-work rank cannot receive its first radiative patch even with known spectral metadata. The same distinction affects restart schema selection and local snapshot emission; verify collective member consistency. Separate enabled/initialized metadata from has-local-cells, initialize all ranks at startup, carry spectral identity/epoch in wire/checkpoint, and permit valid zero-local storage. Test empty-rank receive, lose-all then receive, restart with changed rank count, and disabled RT equivalence. Until fixed, guard unsupported rebalance configurations.

### A05-08 — High F03/I03: migration and reflux physical validation incomplete

`src/core/simulation_state_species.cpp:2505–2537`; `src/workflows/internal/migration_wire.cpp:925–954`; `src/radiation/radiation_transport.cpp:398–460,780–795`.

Migration checks finite lanes and E>=0, but not the full M1 cone |F|<=c E (physical F stored, reduced G internal). Wire carries geometry_generation but inbound validation does not compare it, and no explicit radiation epoch is carried. Unchecked multiplication of dimensions/group count and allocations on decoded input need checked bounds and lease. Remote coarse-ghost handling rejects mixed local/remote child ownership; local branch requires all eight child samples in one finer record. Confirm whether actual patch alignment guarantees this and reject unsupported topology before any collective or generalize per-child record ownership. Reflux received key validation/multiplicity (exactly expected fine face area) needs explicit proof, not just map accumulation. Test malformed flux, mismatched epoch, invalid dimensions, mixed ownership and missing/duplicate reflux contributions. Not a claim that the ordinary 4^3 test tiling necessarily fails.

### A05-09 — High F03/I04: RT regrid ownership and rollback incomplete

`src/radiation/radiation_runtime.cpp:112–151,153–215,218–230`; `src/core/memory_accounting.cpp:308–324`; `src/workflows/hydro_amr_runtime.cpp:5715–5747`; `src/workflows/internal/collective_regrid_transaction.cpp:14–59,97–113`.

Conservative overlap-weighted remapping is a good reference implementation. But leaves, new patch descriptors, copied spectral metadata, and covered[ncells] are allocated outside the lane-only lease; baseline reconciliation subtracts/adds moment capacity only, although accountRadiationMoments also counts patch records. The new layout may grow or shrink record count. All old x new patch scanning is O(P_old P_new) even when unchanged. The shared regrid preimage is kept through acceptance (A04-08 narrow fix), but capture happens only on local operations while apply calls radiation remap even without local operations and accept writes controller sidecars on all ranks; preimage does not include those sidecars. Need full state/owner rollback at acceptance, avoid remap if no changes, reserve metadata and coverage scratch before allocation, reconcile actual capacity of all owners and use stable patch lineage/index for changed regions. Add full coordinator tests for RT+regrid+reject/restart; current helper test is not full workflow.

### A05-10 — Medium/high I03/I04: observable recovery and lease handoff still incomplete

`src/observables/observable_pipeline.cpp:267–335,397–435,833–841`.

Actual-layout disk check and immutable-generation manifest protocol are real progress (A04-05 narrow addressed). However provider reservation is released at 411 while station vector remains live, then a new epoch reservation is obtained later. Keep a continuous lease or transactional transfer; add actual-capacity reconciliation and failure test. Directory and manifest renames support process-level recovery, but file.flush is not fsync and old generations are removed immediately after manifest rename. If durable crash recovery is claimed, flush/fsync files and directory metadata (or explicitly limit guarantee to process failure), validate members and provenance before publishing, and isolate runs sharing an output directory. Quota applies to one staged epoch; clarify retained prior-generation and cumulative disk headroom. No unsupported claim of power-loss durability. A04-04/06 remain partial.

## 3. Historical audit findings (37)

Status is for narrow defects, not complete physics requirements. `SOURCE_ADDRESSED` means a credible source repair only, not scientific validation. All results NOT_RUN / NOT_QUALIFIED.

| ID | Independent state | Evidence / residual |
|---|---|---|
| A01-01 | SOURCE_ADDRESSED | time_integration.cpp:3460–3478 delegates inverse and interval to LambdaCdmBackground; legacy analytic fast path separately scoped. |
| A01-02 | PARTIAL | Streaming retained; revised geometry/provider/FFT plan; lease handoff A05-10. |
| A01-03 | SOURCE_ADDRESSED | interferometry.cpp:418–445 rejects multichannel legacy export; 448 onward produces per-channel sky models. Instrument equivalence remains separate O01/O02 work. |
| A01-04 | SOURCE_ADDRESSED | gas_science_view.cpp:96–113,128–184 checks unknown species and charges, handles metal ladder and C+ correction. Add actual composition fixtures; prefer shared authoritative API rather than copied charge logic. |
| A01-05 | SOURCE_ADDRESSED | line_transfer.cpp:161–211 uses ensemble mean, separate per-skewer statistic; pipeline does staged FITS read-back. Test ensemble heterogeneous mean and normalization. |
| A01-06 | SOURCE_ADDRESSED | line_transfer.cpp:85–147 integrates exp(-tau) over channel; HI equivalent. Fixed b_min quadrature still needs error/convergence studies, especially saturated profiles and large velocity spans. |
| A01-07 | SOURCE_ADDRESSED | gravity_runtime.cpp:729–759 plus reference_workflow.cpp:823 startup import before transaction; prior journal retained. |
| A01-08 | FAIL_CLOSED | config_extended_physics.cpp and tree_pm_coupling.cpp refuse focused zoom with hook. Required global neutrino field + cold-only isolated residual not implemented. |
| A01-09 | PARTIAL | pm_solver.cpp:2643–2652 adds unfiltered neutrino excess; initial_condition_runtime.cpp:292–347 checks cold mass closure. Need species IC and analytic mode/split sweep; finite PM resolution remains. |
| A01-10 | PARTIAL | 64-bit checked CSR; expanded remote topology, communication, regrid bounds still incomplete A05-06/09. |
| A01-11 | SOURCE_ADDRESSED | rt_bh_agn_bridge.cpp:168–181 consumes stellar SED, mixed stellar+AGN table configuration refused; photon number and chemical reconciliation still F02. |
| A01-12 | PARTIAL | Conservative N/E spatial transport and donor flux remap; coupled work A05-04 and runtime absent. |
| A01-13 | PARTIAL | cmb_secondaries.cpp:155–214 correlated T/E flat sky and :265–283 screening exist; no production call for primary T/Q/U, full lightcone/ISW/relativistic SZ absent. |
| A01-14 | PARTIAL | FITS and native visibility provenance expanded; celestial WCS, per-station direction-dependent models, physical export compatibility incomplete. |
| A02-01 | SOURCE_ADDRESSED | gravity_runtime.cpp:739–758 requires nonempty history for accepted PM restart; fresh start with history refused. |
| A02-02 | PARTIAL | v3 full expansion identity and future history rejection; exact accepted PM-history epoch relationship still needs contract. |
| A02-03 | SOURCE_ADDRESSED | Startup import moved outside transaction; inspect real restart+reject qualification separately. |
| A02-04 | PARTIAL | Exact serializedBytes reserve and table accounting improved; confirm actual old/new payload capacities and full lifetime in runtime. |
| A02-05 | PARTIAL | Generation/manifest publication improved; durable recovery and lease handoff A05-10. |
| A02-06 | PARTIAL | Distributed synchronized RT admitted; combined RMHD/CR/MHD observable restrictions remain. |
| A02-07 | SOURCE_ADDRESSED | Updated continuation ledger and Audit 04 preserved; reconcile overstated closures and stale row descriptions. |
| A03-01 | SOURCE_ADDRESSED | test_mhd_production_lifecycle.cpp real governor and low-headroom fixture. Test NOT_RUN. |
| A03-02 | SOURCE_ADDRESSED | mhd_runtime_bridge.cpp:1626–1644 magnetic old/new capacity handover; retain invariant checks. Wider rollback A04-08 separate. |
| A03-03 | SOURCE_ADDRESSED | hydro_amr_runtime.cpp:1215–1282 stage-A lease moved to outer lifetime; record capacity checks added. Need failure/peak tests. |
| A03-04 | FAIL_CLOSED | MhdRuntimeBridge::setCompositionTransport rejects composition + table coefficients; no composition-dependent coefficient implementation. |
| A03-05 | PARTIAL | Shared transaction and helper MPI tests; full coordinator and zero-work RT lifecycle A05-07/09 remain. |
| A03-06 | SOURCE_ADDRESSED | runtime capability wording and transport comments updated. |
| A04-01 | SOURCE_ADDRESSED | momentStep:206–219 has conservative divergence only; new coupled energy exchange A05-04. |
| A04-02 | SOURCE_ADDRESSED | cellMomentum:595–611 donor drift carries incoming number/energy flux. Full closure remains CR04. |
| A04-03 | SOURCE_ADDRESSED | CrSpectralWorkspace:354–380 and dry/commit loops remove previous nested grey allocations; actual peaks not qualified. |
| A04-04 | PARTIAL | Revised observable plan and geometry construction count; station lease gap A05-10. |
| A04-05 | SOURCE_ADDRESSED | observable_pipeline.cpp:415–421,833–841 actual station count and staged quota; cumulative storage separate. |
| A04-06 | PARTIAL | Generation/manifest protocol and orphan scan; durability and restart provenance scope A05-10. |
| A04-07 | PARTIAL | Checked uint64 CSR offsets; remote-expanded CSR and peer bounds A05-06. |
| A04-08 | SOURCE_ADDRESSED | collective_regrid_transaction.cpp:109–113 retains preimage through final acceptance. Broader zero-rank/controller state A05-09. |
| A04-09 | SOURCE_ADDRESSED | Shared cosmic time integration in time_integration.cpp:3460–3478. |
| A04-10 | PARTIAL | Identity v3 and reserve exact serialized bytes; current-a upper bound does not establish last accepted PM epoch equivalence. |

Independent counts: 20 SOURCE_ADDRESSED, 15 PARTIAL, 2 FAIL_CLOSED. Claude reports 23 addressed, 12 partial, 2 fail-closed. Newly identified A05 issues tracked separately, not added to historical denominator.

## 4. Full charter matrix (56 rows)

Reference: bulk charter §§4–15. Full row status is separate from narrow audit findings. Unchanged rows inherit Audit 04; current ledger descriptions corrected above.

| Row | Tier | Independent status | Evidence / blocker |
|---|---|---|---|
| F01 | P0 | PARTIAL | MPI halo/reflux implementation and synchronized dt; collective safety/expanded memory/ownership A05-05/06/08; recursive RT AMR not complete. |
| F02 | P0 | PARTIAL | Absorption ledger/rate provider wired but configuration still refuses photoionization; wrong chronology, frozen absorber math, volume and cache A05-01–03. Do not admit. |
| F03 | P0 | PARTIAL | Radiation remap and migration implemented; zero-work rank, physical wire checks, metadata leases, rollback A05-07–09; combined RMHD/recursive magnetic subcycling missing. |
| F04 | P0 | PARTIAL | Radiation science group exists; zero-work member and restart schema consistency A05-07, joint RMHD persistence absent. |
| S01 | P0 | PARTIAL | Unified runtime/config cosmic time fixed; complete shared background consumption by all physical modules and radiation observables not yet demonstrated. Full requirement partial. |
| S02 | P0 | PARTIAL | A01-04 consumer no longer substitutes zero (UNAVAILABLE), authoritative masses/charges. Open: primary-source verification of recalled rates. |
| S03-a | P0 | PARTIAL | Observable sightlines governed/streamed (A01-02). Open: distributed leaf-ray geometry and governed lightcone index. |
| S03-b | P1 | PARTIAL | Unchanged. Open: distributed streaming lightcone driver, rank exchange, resumable products. |
| N01 | P0 | SOURCE_PRESENT | Endpoint defect (S01) closed. Open: CLASS/CAMB comparison (qualification). |
| N02 | P0 | PARTIAL | A01-09 cold-mass closure check for external ICs. Open: canonical neutrino species IC/phase authority. |
| N03 | P0 | PARTIAL | v3 identity, future history rejected, exact serialization reserve. Accepted PM epoch, degenerate-mass assumption, IC and split-sweep remain. |
| N04 | P1 | FAIL_CLOSED | Unchanged: particle/delta-f runtime, signed PM estimator, migration/restart. |
| N05-a | P0 | PARTIAL | Unchanged: species/cross P(k) not a runtime diagnostic. |
| N05-b | P1 | PARTIAL | Unchanged. |
| R01 | P0 | PARTIAL | M1/IMEX distributed source path expanded; F02 remains refused, collective safety and AMR contracts A05-05–09. |
| R02-a | P0 | PARTIAL | Absorption photon-equivalent ledger not a conservative coupled update; per-group spectrum/number and source partition remain. |
| R02-b | P1 | NOT_STARTED | No FUV/LW/optical/IR/X-ray cross-section provider set (external data blocker). |
| R03 | P1 | PARTIAL | Unchanged. |
| R04 | P1 | PARTIAL | Unchanged. |
| R05 | P1 | PARTIAL | Unchanged. |
| CR01 | P0 | FAIL_CLOSED | Runtime CR-MHD stage absent (config refuses CR). Kernel progress A01-12. |
| CR02-a | P0 | FAIL_CLOSED | Unchanged (needs CR01 stage + CT field provider). |
| CR02-b | P1 | FAIL_CLOSED | Unchanged. |
| CR03 | P1 | FAIL_CLOSED | Separate spectral moment relaxation exists; shared discrete gas work A05-04 and CR-MHD runtime absent; admission refused. |
| CR04-a | P0 | PARTIAL | Realizability closure for number/energy bins (A01-12); runtime absent. |
| CR04-b | P1 | PARTIAL | Eight lanes, conservative spatial update, donor momentum flux, preallocated workspace; A05-04 and runtime/AMR/MPI remain. |
| CR05-a | P0 | FAIL_CLOSED | Unchanged: injection debit/losses not wired to feedback budget. |
| CR05-b | P1 | FAIL_CLOSED | Provider data absent (external blocker). |
| CR06 | P1 | PARTIAL | Unchanged. |
| CR07-a | P0 | FAIL_CLOSED | Unchanged. |
| CR07-b | P1 | NOT_STARTED | Unchanged. |
| L01 | P0 | PARTIAL | A01-02/04/05/06 closed in source. Open: distributed forest/lightcone. |
| L02 | P1 | PARTIAL | Unchanged. |
| L03 | P1 | PARTIAL | Unchanged. |
| C01 | P0 | PARTIAL | Correlated TT/TE/EE realization + PSD admission (A01-13). Open: CLASS/CAMB-driven full-sky/lightcone primary. |
| C02-a | P0 | PARTIAL | Unchanged: lens-plane builder. |
| C02-b | P1 | PARTIAL | Unchanged. |
| C03-a | P0 | PARTIAL | kSZ screening + electron authority (A01-04/13). Open: ISW/RS history. |
| C03-b | P1 | FAIL_CLOSED | Relativistic tSZ kernel not provided. |
| RA01 | P0 | PARTIAL | Channel integration, chemistry, memory, metadata (A01-02/04/06/14). Open: spin-colour coupling (Ly-a). |
| RA02 | P1 | NOT_STARTED | Unchanged. |
| RA03-a | P0 | PARTIAL | Electron authority closed; B provider absent (observables+MHD refused with updated reason). |
| RA03-b | P1 | PARTIAL | Unchanged. |
| RA04 | P1 | PARTIAL | Unchanged. |
| RA05-a | P0 | PARTIAL | DM electron accounting closed (A01-04). Open: RM field provider. |
| RA05-b | P1 | NOT_STARTED | Unchanged. |
| O01 | P0 | PARTIAL | Streamed products, generation manifest and actual-layout disk quota; WCS and full interop, recovery contract A05-10 remain. |
| O02 | P1 | PARTIAL | Streamed batches, Jones provenance (A01-02/14). Open: per-station beams/gains from config. |
| O03 | P1 | FAIL_CLOSED | Accelerated backend absent. |
| O04 | P1 | NOT_STARTED | UVH5/MS adapters absent (external library blocker: HDF5 UVH5 schema / casacore). |
| I01 | P0 | PARTIAL | Coupling chronology, accepted stage, exactly-once exchange and collective failure contracts A05-01–05, CR stage absent. |
| I02 | P0 | PARTIAL | Focused zoom refusal, max_product_mib, sed_table mixed refusal, inert stellar SED consumed. |
| I03 | P0 | PARTIAL | RT wire v7 and v3 neutrino history, radiation export; zero-work, migration, sidecar rollback/epoch A05-07–09. |
| I04 | P0 | PARTIAL | Improved observable/CR/RT work bounds; A05-03/06/09/10 outstanding; measured peaks NOT_RUN. |
| I05 | P0 | PARTIAL | Distributed RT enabled but photoionization, RMHD, CR-MHD, delta-f and full Stokes paths remain missing/refused. |
| I06 | P0 | PARTIAL | New regression sources registered; source-level ledger has stale claims and no full coupled photon conservation or full coordinator RT migration coverage; NOT_RUN. |

Counts: {('P0', 'PARTIAL'): 27, ('P1', 'PARTIAL'): 13, ('P0', 'SOURCE_PRESENT'): 1, ('P1', 'FAIL_CLOSED'): 6, ('P1', 'NOT_STARTED'): 5, ('P0', 'FAIL_CLOSED'): 4}; 0 qualified. Verification IDs N06/R06/CR08/L04/C04/RA06/O05 remain separate from the 56 implementation rows: authored partial regression sources, no execution; comprehensive charter suites not complete. Research exclusions unchanged.

## 5. Next agent sequence

1. F02/A05-01–03: derive coupled conservative source operator and discrete time ordering, with authoritative budgets, identity, leases and accepted transaction. Do not use scheduling alone as the repair. Keep refusal until real contract complete.
2. F01/F03/F04/A05-05–09: collective failure agreement, remote topology/communication accounting, zero-work rank identity, migration/reflux validation and complete regrid transaction including retained metadata and sidecars. Author end-to-end 2/4-rank and restart/failure sources. Preserve RT science export, inspect all snapshot modes and restart rank/schema handling.
3. A05-04: close exact shared CR/gas discrete energy and momentum contract before CR01 runtime; complete CR07 lifecycle, then spectral runtime and verified loss providers. A05-10 and outstanding earlier partial defects remain in scope.
4. N04/N02/N05: canonical neutrino particles and delta-f, IC/diagnostics, signed estimator and proper force ownership; no signed masses through positive-mass tree. Complete WP5: distributed lightcones, VET, causal rays, resonant Ly-alpha, CMB, magnetic radio, full Stokes and accelerated RIME/UVH5/MS. Retain reference comparators and explicit external-data blockers.
5. WP6: independently reconcile all IDs and 56 rows; author tests, benchmark sources and actual config/runtime paths. No compile, tests, simulations, benchmark, CI, or qualification in this campaign. No silent fidelity reduction, no weakening capability guards just to count closure. Continue existing branch/ledger, no speculative X methods.

## 6. Limitations and decisions

Targeted static source audit of changed paths, full requirement tracking using earlier source audit for unchanged modules. Severity and classification are engineering judgments; MPI deadlock/rollback manifestation, performance and scientific accuracy require later qualification. No live remote branch verification, literature coefficient audit, compilation, or execution. The 10 new findings overlap some earlier IDs and must not be counted as independent engineering tasks of equal effort. The original narrow cosmic time repair is accepted, but full S01 is partial because the full charter covers all consumers; this is stricter than the agent ledger, not a regression in code. The original master architecture and implementation charter remain authoritative; prior audit 04 retains historical source evidence.
