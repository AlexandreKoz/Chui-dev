# CHUI extended physics corrective pass 04 — continuation ledger

## Resume summary (keep current)

- Campaign: CHUI-EXT-PHYS-REF-v1, corrective pass 04. Mode: feature implementation incl. corrective work. SOURCE ONLY.
- Base: `64ba6353142fd1997b5348580dc29381128d002d` (== audited revision; HEAD at session start, clean tree).
- Branch: `claude/nifty-newton-tn5875` (cloud-session-enforced isolated branch; replaces the preferred `feature/extended_physics_corrective_pass04`).
- CI: `.github/workflows/ci.yml` triggers on `pull_request`, push to `main`, schedule, manual dispatch. A push of this branch triggers nothing; no PR is opened.
- Rule: no configure/build/compile/test/run/benchmark. Every result below is **NOT_RUN / NOT_QUALIFIED**.
- Defect authority: `docs/architecture/chui_extended_physics_independent_audit_pass03_v01.md` (preserved unchanged). Requirement authority: bulk charter §4–15.
- Next action: see "Queue" — first item not marked done.

Status vocabulary: `SOURCE_ADDRESSED_UNVALIDATED`, `PARTIAL`, `FAIL_CLOSED`, `NOT_STARTED`, `NOT_APPLICABLE_WITH_EVIDENCE`. Validation is orthogonal and is NOT_RUN for every row.

## Queue (dependency order)

1. WP1: A03-01, A03-02, A03-03, A03-04, A03-05, A03-06, A01-01, A01-02, A01-03, A01-04.
2. WP2: A01-05, A01-06, A01-07, A01-08, A01-09, A01-10, A01-11, A01-13, A01-14, A02-01..A02-05.
3. WP3: F01–F04, S01–S03, I01–I05, A02-06.
4. WP4: N01–N06, CR01–CR08, A01-12.
5. WP5: R01–R06, L01–L04, C01–C04, RA01–RA06, O01–O05.
6. WP6: A02-07, I01–I06 reconciliation.

## Audit IDs (27)

| ID | Status | Anchors (file:symbol) | Tests authored | Commit |
|---|---|---|---|---|
| A03-01 | SOURCE_ADDRESSED_UNVALIDATED | tests/integration/test_mhd_production_lifecycle.cpp: testMagnetizedRegridThroughBridge (real governor, baseline from state before seed, attached to bridge + options), requireGovernorOwnsState, testMagnetizedRegridRejectedOnLowHeadroom | same file | slice 1 |
| A03-02 | SOURCE_ADDRESSED_UNVALIDATED | mhd_runtime_bridge.cpp: magneticFaceOwnedBytes, commitMagneticCandidate, applyMagnetizedRegridPlan (shared-governor guard, admitted-bound check before gas commit, baseline handoff old->new at commit) | testTwoRefinementsInOnePlan, low-headroom/foreign-governor fixture | slice 1 |
| A03-03 | SOURCE_ADDRESSED_UNVALIDATED | hydro_amr_runtime.cpp magnetized kHydroUpdate: stage_a_reservation declared before stage_a, stage-A lease moved out of the loop with its accumulator; per-stage lease covers delta + record bound (6 records/cell x 48 B), checked after build; core::checkedMemoryBytesMultiply | (memory-order regression: see I04 test row, pending) | slice 1 |
| A03-04 | FAIL_CLOSED (exact combination) | MhdRuntimeBridge::setCompositionTransport refuses table (T-dependent) coefficients + active composition; constant coefficients unchanged | pending | slice 1 |
| A03-05 | PARTIAL | hydro_amr_runtime.cpp: RegridPreImage (governed pre-image of cells/gas/identity/patches/faces/composition/flux registers/temporal history), collective verdict + rollback on every rank, MhdRuntimeBridge::invalidateHierarchyBinding. Open: 2/4-rank MPI test sources; migration-wire full geometry/level/generation validation | pending | slice 1 |
| A03-06 | SOURCE_ADDRESSED_UNVALIDATED | runtime_capabilities.cpp observables refusal reason; hydro_amr_runtime.cpp composition comments | n/a | slice 1 |
| A01-01 | SOURCE_ADDRESSED_UNVALIDATED | cosmology.cpp: LambdaCdmBackground::scaleFactorAfterCosmicTimeSi (bracketed ln-a Newton/bisection over cosmicTimeIntervalSi); config.cpp resolveFlatLambdaCdmScaleFactorAfterTime uses it unless flat legacy matter+Lambda. Runtime timeline already used advanceScaleFactorByCosmicTime on the same background (midpoint quadrature; unchanged) | test_cosmological_background.cpp: testCosmicTimeInverse, testCodeTimeDeckEquivalence | slice 2 |
| A01-02 | SOURCE_ADDRESSED_UNVALIDATED | observable_pipeline.{hpp,cpp}: planObservableMemory (checked), governor reservation before allocation, row-batch streaming, FitsStreamWriter/readFitsDoubles, streamed sky provider; interferometry: simulateVisibilitiesDirectStreamed (channel batches, fixed component batches), visibilityBatchBytes/skyBatchBytes; config observables.max_product_mib (explicit output-size policy) | test_observables_kernels: testObservableMemoryPlan, testFitsStream; test_instrument_rime: testStreamedRimeEquivalence | slice 2 |
| A01-03 | SOURCE_ADDRESSED_UNVALIDATED | interferometry.cpp exportOskarInputs refuses multichannel; exportOskarSpectralInputs (per-channel sky models, channels.txt, observation.txt); pipeline uses it | testOskarSpectralExport | slice 2 |
| A01-04 | SOURCE_ADDRESSED_UNVALIDATED | gas_science_view.cpp: authoritative ChemicalSpeciesInfo masses/charges, exact layout (8/10 species), every lane validated, chargeMoment (species + C02 metal-ion ladders, C+ double count removed), ladder row without history -> UNAVAILABLE | accessor fixture pending (needs CompositionLayout state fixture) | slice 2 |
| A01-05 | SOURCE_ADDRESSED_UNVALIDATED | line_transfer: ForestEnsembleEstimator (common mean, two pass via staged FITS read-back, undefined zero mean, labelled per-skewer statistic); pipeline summary v2 | testForestEnsembleEstimator | slice 2 |
| A01-06 | SOURCE_ADDRESSED_UNVALIDATED | line_transfer: ChannelQuadrature, channelSubintervals (<= b_min/4), lymanAlphaChannelFlux (<exp(-tau)>), hiChannelBrightnessTemperature (<T_b>), periodic nearest-image Voigt domain documented | testChannelIntegratedNarrowLine | slice 2 |
| A01-07 | SOURCE_ADDRESSED_UNVALIDATED | inherited journal kept; restore moved to GravityRuntime::initializeModuleStateAtStartup (reference_workflow.cpp, collective); lazy solve-time restore replaced by a logic_error guard; restore refused inside open transaction/solve | test_neutrino_methods: testRestoreSemanticValidation | slice 3 |
| A01-08 | FAIL_CLOSED | config_extended_physics.cpp validateNeutrinos refuses focused zoom PM; tree_pm_coupling.cpp owner guard refuses copying the hook into the isolated correction. Open: global response vs cold-only focused residual decomposition | test_extended_physics_config testRefusals | slice 3 |
| A01-09 | PARTIAL | pm_solver.cpp: neutrino excess f R applied unfiltered ([S + (M-1)]) so the split no longer drops the short-range neutrino force; initial_condition_runtime.cpp: external-IC cold mass closure vs Omega_cb (total-vs-cold message); RMS phase-coherence approximation labelled in neutrino_linear_response.cpp. Open: single-mode analytic force test + split-scale sweep sources, CLASS IC matching | pending | slice 3 |
| A01-10 | SOURCE_ADDRESSED_UNVALIDATED | radiation_transport: RadiationTopology::constructionBytes (no-allocation count), bucket CSR index replacing the O(P) record scan; radiation_runtime advanceInterval reserves topology+work+offsets+group scratch BEFORE construction; rt_bh_agn_bridge: canonical moments admitted and reconciled into baseline, deposit list reserved; governor stored in bridge | pending (tight-capacity + tiling fixtures) | slice 4 |
| A01-11 | SOURCE_ADDRESSED_UNVALIDATED | rt_bh_agn_bridge: stellar SED consumed as group spectral authority for stellar-only sed_table; config_rt_bh_agn refuses sed_table with stellar+AGN; radiation_stellar_sources refuses Z=0 explicitly. Open: photon-number transport per group (F02), photon/energy reconciliation of SSP energy vs group mean energy | pending | slice 4 |
| A01-12 | PARTIAL | cosmic_ray_spectrum: crBinRealizable, reconstructPowerLaw (N=0,E>0 and out-of-bin means unrealizable; out-of-configured-range slopes exact, counted, never clamped), advanceMomentumSpace refuses unrealizable in/out; NEW cosmic_ray_spectral_two_moment.{hpp,cpp}: 8 lanes/bin/species state (32 GiB at 256^3 x2x16), per-bin N and E with independent face fluxes via the CR03 operator, momentum-dependent kappa(p_N), kappa(p_E), spectral gamma_b, dry-run/commit atomicity, flux-limit realizability, conservative momentum remap with flux drift preserved. Open: CR runtime stage/AMR/MPI/checkpoint (CR01/CR07 FAIL_CLOSED), stiff/free-streaming limit qualification | test_cosmic_ray_transport: testBinRealizability, testSpectralTwoMoment | slice 5 |
| A01-13 | SOURCE_ADDRESSED_UNVALIDATED | cmb_secondaries: PSD covariance admission per row, clEE/clTE, correlatedPrimaryRealizationFlatSky (Cholesky T/E, Q/U, B=0, lensed/unlensed provenance label), kSZ screening (slice 2). Open (C01/C02 rows): CLASS/CAMB-driven lightcone, lensed realization | testCorrelatedPrimaryRealization, testKszScreening | slice 4 |
| A01-14 | PARTIAL | FITS: LUNITM, WCSCLASS=LINEAR_SIMULATION_FRAME, RESTFRQ/SPECSYS/VELDEF, SCALEFAC/ZSNAP; OSKAR observation.txt with beam/phase centre. Open: celestial WCS, per-station beams/gains from config, Jones state in native header | pending | slice 2 |
| A02-01 | SOURCE_ADDRESSED_UNVALIDATED | gravity_runtime.cpp initializeModuleStateAtStartup: fresh start with sidecar refused; restart with accepted PM epoch (step_index>0 or valid PM field) requires sidecar and non-empty history; restoreFrom result checked ([[nodiscard]]) | pending workflow restart fixture | slice 3 |
| A02-02 | SOURCE_ADDRESSED_UNVALIDATED | neutrino_linear_response.cpp restore: schema v2 identity hash (tables SHA/redshift, background, binning), v1 compat; first-pass semantic validation (complete initial rows, finite positive increasing a and s, a0 <= a_1, positive amplitudes/multipliers, finite ratios) before any mutation | testRestoreSemanticValidation | slice 3 |
| A02-03 | SOURCE_ADDRESSED_UNVALIDATED | restore happens before any transaction (startup), so rollback can never revert a first-use import nor re-publish an empty state over a not-yet-imported sidecar | pending hierarchical rollback fixture | slice 3 |
| A02-04 | SOURCE_ADDRESSED_UNVALIDATED | NeutrinoSpectralSource ctor: complete checked footprint (grids, rows, journal, history, workspace, 2x payload) reserved BEFORE first allocation; per-solve workspaces are reserved members; O(B H)/O(B H^2) cost documented | pending tight-capacity fixture | slice 3 |
| A02-05 | SOURCE_ADDRESSED_UNVALIDATED | observable_pipeline: staging dir per epoch, publishStaged (members then manifest), discardStaged; analysis_runtime.cpp executeDiagnostics publish-if-later/discard-if-same-step, finalizePending publish | pending (workflow retry fixture) | slice 2 |
| A02-06 | PARTIAL (inherited) | | | |
| A02-07 | NOT_STARTED | | | |

## Requirement rows (56) — see audit 03 §5 for contract text

Rows carry the Audit 03 classification until changed here. Changed rows:

| Row | Status | Evidence / blocker |
|---|---|---|
| (none yet) | | |

## Consequential decisions

- D1 (A03-05): regrid all-or-nothing via a governed rank-local pre-image instead of per-operation inverse journals. Cost: one extra copy of the gas/AMR/magnetic/composition lanes while a multi-operation or multi-rank plan is applied (counted in the governor as `hydro.amr_regrid.collective_preimage`, kPhaseResident). Single-rank single-operation plans keep the existing per-operation atomicity without a pre-image.
- D2 (A03-04): fail-close table coefficients + composition rather than approximating mu; constant coefficients remain admitted.
- D3 (A01-02/A02-05): observables are staged per epoch and published at the next analysis boundary (accepted step) or at finalizePending; HI cube FITS axis order changed to [VRAD, x, y] so sightlines stream; schemas bumped (summary v2, visibilities v2/CHUIVIS2, manifest v1, OSKAR spectral export v1). New key observables.max_product_mib (default 64 GiB).
- D5 (A01-09): PM operator for the neutrino term changed from S(k)M(k) to S(k)+(M(k)-1) (bug fix of the split; changes forces of neutrino runs only).
- D6 (A02-02): neutrino sidecar schema 2 (identity hash); schema 1 still readable.
- D4 (A01-06): channel products are channel averages of the emergent quantity; default quadrature resolves b_min/4 (compute grows for wide channels, memory does not).

## Conditional risks (not confirmed defects)

- R1: `replaceMagneticFacePatches` reserves exact element counts; the new admitted-bound check assumes `std::vector::reserve` yields exactly the requested capacity (true for libstdc++/libc++). An implementation over-allocating would fail closed, never silently.
