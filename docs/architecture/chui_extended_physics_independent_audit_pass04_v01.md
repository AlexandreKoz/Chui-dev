# CHUÍ — Independent Extended Physics Audit 04

30 November 2026 | CHUI-EXT-PHYS-REF-v1 | SOURCE ONLY

## 1. Scope and revision

Archive `Chui-dev-main(13)(2).zip`, ZIP comment revision `f302cd77b8dcb50d6707dcc4148f49adb7c794a1`. Previous archive `Chui-dev-main(9)(1).zip`, revision `64ba6353142fd1997b5348580dc29381128d002d`. ZIP entry CRC/size comparison: 60 modified, 4 added, 0 removed. The total matches Claude's 64-file report. The reported branch head `5acb96891f910405bb917cecf77663f427d8ca3b` is not the archive revision; remote Git equivalence not verified. All paths/line numbers refer to the uploaded new archive. Source-only, no CMake, compiler, simulation, test, benchmark or remote modification. Literature constants are not independently qualified. Previous audit history is preserved in `docs/architecture/chui_extended_physics_independent_audit_pass03_v01.md`; requirement authority is the master and bulk charter in that directory. This is targeted independent review and inherited requirement tracking, not exhaustive verification of every unchanged kernel.

## 2. Verdict

Real corrective progress: magnetic retained-capacity handover and composition leases; config cosmological inverse; streamed observables, per-channel OSKAR, common-mean forest power and channel quadrature; startup neutrino restore and PM split; bucketed radiation topology; spectral CR state; CMB covariance kernels. Claude correctly reports incomplete WP3–WP5. Do not merge or qualify. Do not remove existing fail-closed guards before their complete contracts are met.

Historical classification below is stricter than Claude's 20 addressed / 5 partial / 2 refused. Independent: 13 source-addressed for the original narrow defect, 12 partial, 2 fail-closed. All NOT_RUN / NOT_QUALIFIED. A source-addressed defect is NOT a full scientific requirement or certification.

## 3. Historical defect matrix (27 IDs)

| ID | Independent state | Evidence and residual action |
|---|---|---|
| A01-01 | PARTIAL | config.cpp:60–64 and cosmology.cpp:409–455 fix restricted analytic inversion; time_integration.cpp:3469–3514 still uses fixed midpoint quadrature. A04-09. |
| A01-02 | PARTIAL | Full resident cube removed; geometry, FFT, capacity and instrument output planning incomplete. A04-04/05. |
| A01-03 | SOURCE_ADDRESSED | interferometry.cpp:418–445 rejects multichannel legacy export; 448 onward produces per-channel sky models. Instrument equivalence remains separate O01/O02 work. |
| A01-04 | SOURCE_ADDRESSED | gas_science_view.cpp:96–113,128–184 checks unknown species and charges, handles metal ladder and C+ correction. Add actual composition fixtures; prefer shared authoritative API rather than copied charge logic. |
| A01-05 | SOURCE_ADDRESSED | line_transfer.cpp:161–211 uses ensemble mean, separate per-skewer statistic; pipeline does staged FITS read-back. Test ensemble heterogeneous mean and normalization. |
| A01-06 | SOURCE_ADDRESSED | line_transfer.cpp:85–147 integrates exp(-tau) over channel; HI equivalent. Fixed b_min quadrature still needs error/convergence studies, especially saturated profiles and large velocity spans. |
| A01-07 | SOURCE_ADDRESSED | gravity_runtime.cpp:729–759 plus reference_workflow.cpp:823 startup import before transaction; prior journal retained. |
| A01-08 | FAIL_CLOSED | config_extended_physics.cpp and tree_pm_coupling.cpp refuse focused zoom with hook. Required global neutrino field + cold-only isolated residual not implemented. |
| A01-09 | PARTIAL | pm_solver.cpp:2643–2652 adds unfiltered neutrino excess; initial_condition_runtime.cpp:292–347 checks cold mass closure. Need species IC and analytic mode/split sweep; finite PM resolution remains. |
| A01-10 | PARTIAL | radiation_runtime.cpp:140–165 pre-admission and radiation_transport.cpp:99–169 bucket construction. Missing construction peak reconciliation/CSR count safeguards. A04-07. |
| A01-11 | SOURCE_ADDRESSED | rt_bh_agn_bridge.cpp:168–181 consumes stellar SED, mixed stellar+AGN table configuration refused; photon number and chemical reconciliation still F02. |
| A01-12 | PARTIAL | New spectral 8-lane state exists; inherits energy exchange in number update, incorrect momentum flux remap, scratch bound incomplete. A04-01–03. Runtime absent. |
| A01-13 | PARTIAL | cmb_secondaries.cpp:155–214 correlated T/E flat sky and :265–283 screening exist; no production call for primary T/Q/U, full lightcone/ISW/relativistic SZ absent. |
| A01-14 | PARTIAL | FITS and native visibility provenance expanded; celestial WCS, per-station direction-dependent models, physical export compatibility incomplete. |
| A02-01 | SOURCE_ADDRESSED | gravity_runtime.cpp:739–758 requires nonempty history for accepted PM restart; fresh start with history refused. |
| A02-02 | PARTIAL | neutrino_linear_response.cpp:724–829 validates finite ordered epochs and shapes; provenance/epoch consistency not exhaustive. A04-10. |
| A02-03 | SOURCE_ADDRESSED | Startup import moved outside transaction; inspect real restart+reject qualification separately. |
| A02-04 | PARTIAL | neutrino_linear_response.cpp:270–347 reserves history/work lanes; serialize:702–721 grows vector incrementally, and provider ownership plus actual capacities need accounting. A04-10. |
| A02-05 | PARTIAL | analysis_runtime.cpp:176–199,413–425 stages and delays publication; manifest protocol and restart recovery incomplete. A04-06. |
| A02-06 | PARTIAL | MHD thermochemistry admitted in previous campaign; radiation+MHD, CR+MHD, magnetic observables and neutrino response combination still refused. |
| A02-07 | SOURCE_ADDRESSED | Pass 01 supersession, updated repair/status docs, new ledger. Must incorporate independent revised status. |
| A03-01 | SOURCE_ADDRESSED | test_mhd_production_lifecycle.cpp real governor and low-headroom fixture. Test NOT_RUN. |
| A03-02 | SOURCE_ADDRESSED | mhd_runtime_bridge.cpp:1626–1644 magnetic old/new capacity handover; retain invariant checks. Wider rollback A04-08 separate. |
| A03-03 | SOURCE_ADDRESSED | hydro_amr_runtime.cpp:1215–1282 stage-A lease moved to outer lifetime; record capacity checks added. Need failure/peak tests. |
| A03-04 | FAIL_CLOSED | MhdRuntimeBridge::setCompositionTransport rejects composition + table coefficients; no composition-dependent coefficient implementation. |
| A03-05 | PARTIAL | hydro_amr_runtime.cpp:82–135,5778–5836 preimage and collective result; migration validation added. Preimage released before final tiling and sidecar proof; 2/4 rank coordinator tests absent. A04-08. |
| A03-06 | SOURCE_ADDRESSED | runtime capability wording and transport comments updated. |

## 4. New or expanded independent findings

### A04-01 — Critical numerical defect: number equation inherits energy exchange

`src/cosmic_rays/cosmic_ray_spectral_two_moment.cpp:259–264,282–288,298–301`; `src/cosmic_rays/cosmic_ray_transport.cpp:499–519,527–558`.

The new spectral solver calls the grey energy solver for both N and E, sets gamma=1 for N, and passes nullptr as gas accumulator. That does NOT disable the internal energy-transfer term: for kappa>0 the grey kernel computes face_impulse = h*(F_avg-F_eq)/(3*kappa), energy_moved = (u+v_st)*face_impulse, and subtracts transfer from work.e in all calls. The nullptr only prevents returning exchange, not subtracting it. For the number call this is a spurious number source/sink, even with no physical particle production or loss. On periodic/reflecting boundaries, divergence sums telescope but transfer does not in general. A spatially variable flow or streaming with nonzero gradients is sufficient to expose this. With number interpreted as a density the pressure-work expression is also dimensionally inappropriate. The new test uses a simple stationary medium and cannot establish general number conservation.

Repair: derive published number and energy moment equations separately, including appropriate scattering/streaming closure, species pressure, gas momentum/energy exchanges and momentum-space terms. A conservative spatial number flux must have no gas work sink. Do not merely suppress ledger output. Tests: moving compressive/expanding periodic medium, streaming and nonzero diffusion, gas-present and gas-null paths, global number and energy conservation, zero-work and reflecting boundaries, stiff diffusion and free-streaming limits. P0 correctness gate before CR runtime admission; preserve CR04-b as partial.

### A04-02 — High: momentum remap does not transfer incoming flux

`src/cosmic_rays/cosmic_ray_spectral_two_moment.cpp:326–393`.

The code computes conservative N/E momentum-edge fluxes, then multiplies each bin's preexisting F_N and F_E by new/old moment ratios. It never transports the corresponding flux moments across bin interfaces. If an initially empty destination bin receives particles with nonzero directed flux from an adjacent bin, it is initialized with zero flux (old_n=0 -> sn=0), independent of donor flux. With different bin drift velocities the remap is not conservative for the transported angular moments; local rescaling is an explicit closure approximation, not the claimed conservative flux remap. Also the face bound is checked only at the next spatial step, and `realizable()` :143–160 merely checks finite flux components.

Repair: derive momentum-space flux-moment evolution from the chosen kinetic closure, remap donor fluxes with correct source/edge terms and frame, enforce joint realizability before commit. Do not assume the physical energy flux itself is invariant under momentum losses. Regression: empty receiver, nonzero donor flux, different adjacent drift, cooling and compression, both signs, boundary loss and rollback. P0 numerical gate.

### A04-03 — High: spectral CR scratch estimate misses nested live buffers

`cosmic_ray_spectral_two_moment.cpp:89–94,241–304`; `cosmic_ray_transport.cpp:450–458,528`.

`scratchBytesFor()` advertises 16 double lanes/cell. In dry-run energy update, trial N/F_N and trial E/F_E coexist (8 lanes); wrapper scratch (4); inner `work` state (4); inner `exchange` (4, even if gas=null); transfer and impulse (4); e_new (1). At least 25 double lanes/cell can coexist, before coefficient arrays, capacities and metadata. This is a source-derived lower bound, not measured RSS. At 256^3, 16 lanes = 2 GiB, 25 = 3.125 GiB, difference >=1.125 GiB for one species/bin workspace; canonical arrays separate. The function assumes caller admission and has no production owner yet. Phase-two recomputation also allocates and can fail after earlier bins are committed; deterministic arithmetic is not an allocation guarantee. Gas accumulator can be resized before dry-run rejection.

Repair: authoritative scratch descriptor covering nested kernels, reusable preallocated buffers or a real journal, reserve before allocation, validate gas vector lengths, keep all externally visible state and ledgers unchanged on refusal/exception. Test exact cap, insufficient cap, injected allocation failure at later bin, rollback and memory lifetime. P0 before CR runtime wiring.

### A04-04 — High: streamed observable memory plan is incomplete

`src/observables/observable_pipeline.cpp:97–164,254–279,406–435`; `src/lightcone/ray_geometry.cpp:23–82,85–100`; `src/observables/line_transfer.cpp:150–159,188–211`.

Full cubes removed, but plan omits LeafGeometry leaf descriptors, CSR offsets/entries and construction counts; geometry lives through all phases. Segment lists grow by push_back without exact capacity accounting. Forest second pass includes persistent accumulators, PDF counts, FFT complex lane, flux readback, result copies and summary strings; the 3 doubles/pixel budget is not a demonstrated simultaneous peak. Station layout and collision table loading are outside epoch admission. Fixed plan can reserve almost all headroom before unaccounted allocations. `forest_pdf_bins` has only lower bound in config. Row batches themselves are a genuine improvement.

Repair: plan geometry before construction, checked entry counts and exact capacities; budget providers, FFT, per-channel temporaries, writer buffers, persistent estimator and all phase overlaps. Prefer one governed arena per batch and explicit minimal-batch refusal. Add geometry-heavy, large PDF, multi-output, high-station-count and tight-budget test sources.

### A04-05 — High: disk limit is not enforced for actual instrument products

`src/core/config_extended_physics_sections.cpp:362–388`; `src/observables/observable_pipeline.cpp:254–258, instrument phase`; `src/instruments/interferometry.cpp:310–386,448 onward`.

The config adds only one baseline's visibility data, comments that runtime checks the true volume. No runtime use of max_product_mib exists. Runtime memory batching is not a disk-volume check. Native file record includes 65 bytes per baseline-channel plus 32 bytes per baseline per channel batch and headers; OSKAR text products are not counted at all. Example: 512 stations, 2048 channels and 100 time samples have 130816 baselines and ~1.58 TiB visibility payload alone (before metadata), versus a 64 GiB default disk cap. An admitted deck with sufficiently modest cube can exceed the intended cap by orders of magnitude.

Repair: after station/provider admission, compute checked upper bounds for every output family, headers, batching repetitions, staging and OSKAR text/manifest; enforce explicit policy before starting and bound actual bytes while streaming. Distinguish disk quota from RAM. Test multi-station low cap, overflow, cleanup and user-raised cap. Do not lower channels or resolution silently.

### A04-06 — High: output staging is not yet a durable accepted-epoch transaction

`src/observables/observable_pipeline.cpp:167–205,292–296`; `src/workflows/analysis_runtime.cpp:176–199,413–425`.

Deferral until next step/finalize is a real improvement. But publication renames family members one at a time, then writes manifest. A crash between renames leaves partial final-path files; there is no recovery/resume from the manifest/staging state, which is held only in the live object. A prior manifest for the same step is not invalidated before members are replaced, so repeated publication into an existing directory can expose mixed old/new files under a seemingly complete manifest. Directory-valued OSKAR members cannot in general replace existing nonempty directories. A later failure in publish can leave the next attempt trying to rename an already moved member. This is distinct from initial prevention of rejected-step publication.

Repair: one accepted epoch directory transaction with atomic publication of a unique generation or manifest referencing immutable files; committed state/epoch/config provenance; recovery policy after restart/crash, safe idempotency and failure cleanup. Publish immediately at explicit accepted boundary where feasible, with independent error handling for output. Tests: forced rejection, crash/failure after first member, replay same epoch, prior manifest, restart after last accepted step, OSKAR directory.

### A04-07 — High: RT topology CSR planning needs complete construction checks

`src/radiation/radiation_transport.cpp:99–135,138–170`; `src/radiation/radiation_runtime.cpp:140–165`.

Pre-construction reservation and spatial bucket lookup are real repairs. `constructionBytes` counts one offsets vector, but construction also allocates `fill` copied from offsets; prove actual construction peak rather than summing final layout only. The early check bounds bucket count but not total bucket-record incidences; offsets and cumulative counts are uint32_t, and the prefix sum has no explicit overflow guard. Even if other planned lanes cover the fill temporary, that must be demonstrated by phase-aware accounting. Index build/lookup scales with incidences and bucket occupancy, not guaranteed O(P) in arbitrary geometry. No distributed topology yet.

Repair: checked counts for records, ghosts, incidences and prefix sums, size_t/uint64_t if required, plan separate construction and retained peaks, verify capacities, test pathological AMR tiling and sparse/dense buckets, add MPI remote topology without unbounded replication.

### A04-08 — High: regrid rollback ends before all acceptance checks

`src/workflows/hydro_amr_runtime.cpp:82–135,5778–5836`.

Preimage captures canonical gas, composition, magnetic faces, registers and temporal history; real improvement. It is destroyed at :5821, before global leaf-tiling proof :5827–5828 and persist_v02_regrid_state :5831–5836. A failure in these later operations cannot use that preimage. Whether an outer coordinator transaction protects every affected field must be proven; the new local all-or-nothing contract alone does not encompass these calls. In addition, copied std::vector capacities need not equal original capacities; restore of a stored numeric process baseline without recomputing retained capacity can leave stale accounting. Preimage copies use full state memory-report bound rather than exact captured owners, potentially unnecessarily restrictive on desktops. Existing per-operation rollback and newly added inbound checks should be preserved.

Repair: keep preimage through all collective validation and sidecar publication; include authoritative metadata, directory/cache generations and reconciled actual capacities; perform collective verdict before dropping rollback. Add 2/4-rank coordinator tests, rank with zero operations, later-op and final-proof rejection, regrid/migration/restart repeat, low memory, preexisting reserved capacities.

### A04-09 — High: config time inverse fixed, runtime discrete authority still differs

`src/core/config.cpp:60–64`, `src/core/cosmology.cpp:387–455`, `src/core/time_integration.cpp:3469–3514`; default midpoint_samples=64 in `include/cosmosim/core/time_integration.hpp`.

Config uses adaptive Simpson and safeguarded inverse, but runtime uses fixed midpoint quadrature in its own bisection. They solve the same continuous FLRW problem, not exactly the same discrete problem. Strong radiation-era or wide step may introduce endpoint disagreement; magnitude not measured. Original matter+Lambda-only bug repaired. Also initial inverse bracket evaluates exp(ln_begin+hi) before its overflow check for very large requested elapsed times.

Repair: share one time authority or define and prove numerical equivalence against explicit tolerance; guard initial bracket and nonfinite H; code-time vs a/ln a full timeline tests in radiation-, matter- and Lambda-dominated cases, restart and short/long intervals. Do not claim divergence without execution.

### A04-10 — High: neutrino restart provenance and serialization accounting remain incomplete

`src/neutrinos/neutrino_linear_response.cpp:248–268,270–347,702–829`; `src/workflows/gravity_runtime.cpp:729–759`.

Startup ordering, mandatory history and semantic first-pass checks are meaningful repairs. The v2 identity hashes h, Omega_m, Tcmb, temperature ratio, masses, table digests and k bins, but not all expansion inputs (e.g. curvature, Lambda, massless N_eff) and no check relates last history epoch to accepted PM epoch at startup. Outer checkpoint config hash can mitigate identity differences; do not assume it covers every public restore use or epoch inconsistency. v1 compatibility lacks the new identity. Serialization uses incremental vector insert without reserve, so two nominal maximum payload sizes are not a proof of peak capacity during reallocation alongside retained sidecar. Transfer-table memory was already constructed/moved before source reservation; prove separate ownership. Direct history quadrature O(BH) per solve / O(BH²) campaign remains a scalability limitation, not a correctness failure.

Repair: complete canonical physics/provenance fingerprint or enforce outer authoritative identity, compare accepted PM epoch/history time, exact byte reservation and one-pass serialization into preallocated buffer, reconcile registry and live owner accounting. Tests: altered curvature/N_eff, v1 migration policy, valid-but-future/stale history, exact-limit memory and restart+rollback. Keep 2-pass reader.

## 5. Full specification matrix (56 rows)

The table below preserves the agent's detailed blocker/next-action evidence, with independently adjusted classification. Unchanged requirements inherit Audit03; no new runtime support inferred from kernel-only changes. S01 downgraded to partial because runtime time integration uses a distinct numerical authority. N01 background principal source present (not qualified). Counts: 1 principal source present, 40 partial, 10 fail-closed, 5 not started; 0 qualified. P0: 1/27/4/0; P1: 0/13/6/5 (verify counts from row table). The categories are not effort or measured accuracy percentages.

| Row | Tier | Audit04 | Evidence / blocker (from Pass04 ledger, subject to findings above) |
|---|---|---|---|
| F01 | P0 | PARTIAL | A01-10 topology O(P) index + pre-admission. Open: RT MPI halo exchange, distributed topology, reflux. Next: rank-exchange of ghost slabs via parallel::MpiContext variable collectives. |
| F02 | P0 | PARTIAL | A01-11 source-specific group shape (stellar SED), mixed sed_table refused, Z=0 refused; A03-04 fail-closed. Open: per-group photon-number transport and photoionization budgets. |
| F03 | P0 | PARTIAL | A03-01/02/03/05 repaired (governor, capacities, leases, collective rollback, inbound validation). Open: dynamic radiation regrid, recursive magnetic subcycling, joint RT/MHD. |
| F04 | P0 | PARTIAL | Unchanged. Open: radiation science export, combined RMHD/chemistry restart schema. |
| S01 | P0 | PARTIAL | Config inverse repaired; runtime midpoint quadrature still distinct (A04-09). |
| S02 | P0 | PARTIAL | A01-04 consumer no longer substitutes zero (UNAVAILABLE), authoritative masses/charges. Open: primary-source verification of recalled rates. |
| S03-a | P0 | PARTIAL | Observable sightlines governed/streamed (A01-02). Open: distributed leaf-ray geometry and governed lightcone index. |
| S03-b | P1 | PARTIAL | Unchanged. Open: distributed streaming lightcone driver, rank exchange, resumable products. |
| N01 | P0 | SOURCE_PRESENT | Endpoint defect (S01) closed. Open: CLASS/CAMB comparison (qualification). |
| N02 | P0 | PARTIAL | A01-09 cold-mass closure check for external ICs. Open: canonical neutrino species IC/phase authority. |
| N03 | P0 | PARTIAL | A01-07/08/09, A02-01..04 addressed (startup import, schema 2 validation, pre-allocation, unfiltered neutrino excess, focused zoom refused). Open: degenerate-mass only; analytic single-mode force tests. |
| N04 | P1 | FAIL_CLOSED | Unchanged: particle/delta-f runtime, signed PM estimator, migration/restart. |
| N05-a | P0 | PARTIAL | Unchanged: species/cross P(k) not a runtime diagnostic. |
| N05-b | P1 | PARTIAL | Unchanged. |
| R01 | P0 | PARTIAL | A01-10 admission/topology. Open: photoionization coupling, MPI/reflux, recursive AMR. |
| R02-a | P0 | PARTIAL | A01-11. Open: photon-number/chemistry consistency per group. |
| R02-b | P1 | NOT_STARTED | No FUV/LW/optical/IR/X-ray cross-section provider set (external data blocker). |
| R03 | P1 | PARTIAL | Unchanged. |
| R04 | P1 | PARTIAL | Unchanged. |
| R05 | P1 | PARTIAL | Unchanged. |
| CR01 | P0 | FAIL_CLOSED | Runtime CR-MHD stage absent (config refuses CR). Kernel progress A01-12. |
| CR02-a | P0 | FAIL_CLOSED | Unchanged (needs CR01 stage + CT field provider). |
| CR02-b | P1 | FAIL_CLOSED | Unchanged. |
| CR03 | P1 | FAIL_CLOSED | Kernel reused per bin by the spectral solver; no runtime stage. |
| CR04-a | P0 | PARTIAL | Realizability closure for number/energy bins (A01-12); runtime absent. |
| CR04-b | P1 | PARTIAL | Spectral two-moment kernel with independent N/E flux vectors (8 lanes) implemented; runtime/AMR/MPI absent. |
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
| O01 | P0 | PARTIAL | Spectral OSKAR export, FITS metadata, staged publication (A01-03/14, A02-05). Open: celestial WCS, full-sky interop. |
| O02 | P1 | PARTIAL | Streamed batches, Jones provenance (A01-02/14). Open: per-station beams/gains from config. |
| O03 | P1 | FAIL_CLOSED | Accelerated backend absent. |
| O04 | P1 | NOT_STARTED | UVH5/MS adapters absent (external library blocker: HDF5 UVH5 schema / casacore). |
| I01 | P0 | PARTIAL | Accepted-epoch observable publication (A02-05), collective regrid. Open: CR/radiation coupling stages. |
| I02 | P0 | PARTIAL | Focused zoom refusal, max_product_mib, sed_table mixed refusal, inert stellar SED consumed. |
| I03 | P0 | PARTIAL | Neutrino sidecar lifecycle, inbound magnetic validation. Open: 2/4-rank coordinator tests, CR/RT lifecycle. |
| I04 | P0 | PARTIAL | Magnetic baseline, composition lease, RT/observables/neutrino pre-admission. Open: measured peaks (NOT_RUN). |
| I05 | P0 | PARTIAL | No new admitted combinations beyond repairs. |
| I06 | P0 | PARTIAL | Null-governor fixture fixed; new tests authored; ledgers reconciled. NOT_RUN. |

## 6. Next implementation priorities and acceptance

1. Repair A04-01–03 before integrating spectral CR in MHD. Retain the grey reference and physically distinct number/energy equations; verify published method contracts. Add regression sources, do not execute.
2. Repair A04-04–10 in targeted slices; ensure exact ownership, output/disk policy, collective commit, shared cosmological time, complete restart authority. Keep A03-04 and A01-08 refused until the exact implementations exist.
3. Continue WP3: RT MPI remote ghost slabs with bounded peer communication, reflux and conservative photon-number/chemistry reconciliation, dynamic RT regrid, combined RT/MHD/chemistry checkpoint and science output. Do not implement MPI by replicating the whole mesh.
4. WP4: complete grey CR-MHD and spectral CR-MHD with correct pressure work, injection/loss budgets, AMR/MPI/restart; canonical neutrino particles/delta-f and signed gravity. Species-aware diagnostics. No guard removal until end-to-end contracts are implemented.
5. WP5: distributed lightcones, VET and causal rays, resonant Ly-alpha, correlated primary CMB and lens planes, full Stokes and magnetic provider, spectral synchrotron, accelerated RIME and UVH5/MS adapters. Distinguish external-data dependencies from implemented functionality.
6. WP6: reconcile all old and new audit IDs, full 56 requirements, source anchors, numerical derivations and authored verification cases. Source-only. Explicitly label NOT_RUN and NOT_QUALIFIED. No merge or CI triggering. Subsequent compilation/scientific qualification requires separate owner authorization.

## 7. Decisions and limits

Severity and classifications are independent recommendations, not measured failures. A04-01/02 are direct equation/remap defects in the new source; A04-03/04/05 are source-derived accounting/policy gaps; A04-06/08/09/10 include conditional lifecycle or numerical risks. No tests or code executed; no claim of compile success or empirical performance; no full mathematical audit of all kernels or primary-literature verification. The uploaded archive is the evidence authority for this report; the reported feature branch was not fetched. Preserve prior audit 03 as historical detail and this report as latest corrective delta. Scientific parity remains rejected.
