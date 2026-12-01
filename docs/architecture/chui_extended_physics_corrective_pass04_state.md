# CHUI extended physics corrective pass 04 — continuation ledger

## Resume summary (keep current)

- Campaign: CHUI-EXT-PHYS-REF-v1, corrective pass 04. Mode: feature implementation incl. corrective work. SOURCE ONLY.
- Base: `64ba6353142fd1997b5348580dc29381128d002d` (== audited revision; HEAD at session start, clean tree).
- Branch: `claude/nifty-newton-tn5875` (cloud-session-enforced isolated branch; replaces the preferred `feature/extended_physics_corrective_pass04`).
- CI: `.github/workflows/ci.yml` triggers on `pull_request`, push to `main`, schedule, manual dispatch. A push of this branch triggers nothing; no PR is opened.
- Rule: no configure/build/compile/test/run/benchmark. Every result below is **NOT_RUN / NOT_QUALIFIED**.
- Defect authority: `docs/architecture/chui_extended_physics_independent_audit_pass03_v01.md` (preserved unchanged). Requirement authority: bulk charter §4–15.
- Continuation v02 (2026-12-01): branch fast-forwarded to f302cd7 (main merge of 5acb968, identical tree), work continues on claude/nifty-newton-tn5875. Audit 04 preserved under docs/architecture.
- Status: A04-01..10 SOURCE_ADDRESSED_UNVALIDATED; historical IDs per Audit 04 classification with updates below; WP3 F01 (distributed RT), F03 (RT migration/regrid), F04 (RT science export) source added.
- Next action (exact): prove/enforce the in-step ordering for F02 (RT epoch before both chemistry halves or split the cached rates per half); then WP4 CR01 grey CR-MHD runtime stage (canonical CR lane in SimulationState, MHD bridge stage, checkpoint/migration), integrating the repaired spectral kernel afterwards; then N04 neutrino particles; WP5 items per the 56-row table.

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
| A03-05 | PARTIAL | hydro_amr_runtime.cpp RegridPreImage collective rollback (slice 1); simulation_state_species.cpp commitAmrPatchMigration inbound magnetic record level/origin/width/generation vs descriptor and intra-patch solenoidality checked before publication (slice 6). Open: authored 2/4-rank coordinator regrid/rebalance tests with forced rejection, empty ranks, restart+repeat | pending | slices 1, 6 |
| A03-06 | SOURCE_ADDRESSED_UNVALIDATED | runtime_capabilities.cpp observables refusal reason; hydro_amr_runtime.cpp composition comments | n/a | slice 1 |
| A01-01 | PARTIAL (Audit 04) | cosmology.cpp: LambdaCdmBackground::scaleFactorAfterCosmicTimeSi (bracketed ln-a Newton/bisection over cosmicTimeIntervalSi); config.cpp resolveFlatLambdaCdmScaleFactorAfterTime uses it unless flat legacy matter+Lambda. Runtime timeline already used advanceScaleFactorByCosmicTime on the same background (midpoint quadrature; unchanged) | test_cosmological_background.cpp: testCosmicTimeInverse, testCodeTimeDeckEquivalence | slice 2 |
| A01-02 | PARTIAL (Audit 04) | observable_pipeline.{hpp,cpp}: planObservableMemory (checked), governor reservation before allocation, row-batch streaming, FitsStreamWriter/readFitsDoubles, streamed sky provider; interferometry: simulateVisibilitiesDirectStreamed (channel batches, fixed component batches), visibilityBatchBytes/skyBatchBytes; config observables.max_product_mib (explicit output-size policy) | test_observables_kernels: testObservableMemoryPlan, testFitsStream; test_instrument_rime: testStreamedRimeEquivalence | slice 2 |
| A01-03 | SOURCE_ADDRESSED_UNVALIDATED | interferometry.cpp exportOskarInputs refuses multichannel; exportOskarSpectralInputs (per-channel sky models, channels.txt, observation.txt); pipeline uses it | testOskarSpectralExport | slice 2 |
| A01-04 | SOURCE_ADDRESSED_UNVALIDATED | gas_science_view.cpp: authoritative ChemicalSpeciesInfo masses/charges, exact layout (8/10 species), every lane validated, chargeMoment (species + C02 metal-ion ladders, C+ double count removed), ladder row without history -> UNAVAILABLE | accessor fixture pending (needs CompositionLayout state fixture) | slice 2 |
| A01-05 | SOURCE_ADDRESSED_UNVALIDATED | line_transfer: ForestEnsembleEstimator (common mean, two pass via staged FITS read-back, undefined zero mean, labelled per-skewer statistic); pipeline summary v2 | testForestEnsembleEstimator | slice 2 |
| A01-06 | SOURCE_ADDRESSED_UNVALIDATED | line_transfer: ChannelQuadrature, channelSubintervals (<= b_min/4), lymanAlphaChannelFlux (<exp(-tau)>), hiChannelBrightnessTemperature (<T_b>), periodic nearest-image Voigt domain documented | testChannelIntegratedNarrowLine | slice 2 |
| A01-07 | SOURCE_ADDRESSED_UNVALIDATED | inherited journal kept; restore moved to GravityRuntime::initializeModuleStateAtStartup (reference_workflow.cpp, collective); lazy solve-time restore replaced by a logic_error guard; restore refused inside open transaction/solve | test_neutrino_methods: testRestoreSemanticValidation | slice 3 |
| A01-08 | FAIL_CLOSED | config_extended_physics.cpp validateNeutrinos refuses focused zoom PM; tree_pm_coupling.cpp owner guard refuses copying the hook into the isolated correction. Open: global response vs cold-only focused residual decomposition | test_extended_physics_config testRefusals | slice 3 |
| A01-09 | PARTIAL | pm_solver.cpp: neutrino excess f R applied unfiltered ([S + (M-1)]) so the split no longer drops the short-range neutrino force; initial_condition_runtime.cpp: external-IC cold mass closure vs Omega_cb (total-vs-cold message); RMS phase-coherence approximation labelled in neutrino_linear_response.cpp. Open: single-mode analytic force test + split-scale sweep sources, CLASS IC matching | pending | slice 3 |
| A01-10 | PARTIAL (Audit 04) | radiation_transport: RadiationTopology::constructionBytes (no-allocation count), bucket CSR index replacing the O(P) record scan; radiation_runtime advanceInterval reserves topology+work+offsets+group scratch BEFORE construction; rt_bh_agn_bridge: canonical moments admitted and reconciled into baseline, deposit list reserved; governor stored in bridge | pending (tight-capacity + tiling fixtures) | slice 4 |
| A01-11 | SOURCE_ADDRESSED_UNVALIDATED | rt_bh_agn_bridge: stellar SED consumed as group spectral authority for stellar-only sed_table; config_rt_bh_agn refuses sed_table with stellar+AGN; radiation_stellar_sources refuses Z=0 explicitly. Open: photon-number transport per group (F02), photon/energy reconciliation of SSP energy vs group mean energy | pending | slice 4 |
| A01-12 | PARTIAL (A04-01..03 repaired; runtime absent) | cosmic_ray_spectrum: crBinRealizable, reconstructPowerLaw (N=0,E>0 and out-of-bin means unrealizable; out-of-configured-range slopes exact, counted, never clamped), advanceMomentumSpace refuses unrealizable in/out; NEW cosmic_ray_spectral_two_moment.{hpp,cpp}: 8 lanes/bin/species state (32 GiB at 256^3 x2x16), per-bin N and E with independent face fluxes via the CR03 operator, momentum-dependent kappa(p_N), kappa(p_E), spectral gamma_b, dry-run/commit atomicity, flux-limit realizability, conservative momentum remap with flux drift preserved. Open: CR runtime stage/AMR/MPI/checkpoint (CR01/CR07 FAIL_CLOSED), stiff/free-streaming limit qualification | test_cosmic_ray_transport: testBinRealizability, testSpectralTwoMoment | slice 5 |
| A01-13 | PARTIAL (Audit 04) | cmb_secondaries: PSD covariance admission per row, clEE/clTE, correlatedPrimaryRealizationFlatSky (Cholesky T/E, Q/U, B=0, lensed/unlensed provenance label), kSZ screening (slice 2). Open (C01/C02 rows): CLASS/CAMB-driven lightcone, lensed realization | testCorrelatedPrimaryRealization, testKszScreening | slice 4 |
| A01-14 | PARTIAL | FITS: LUNITM, WCSCLASS=LINEAR_SIMULATION_FRAME, RESTFRQ/SPECSYS/VELDEF, SCALEFAC/ZSNAP; native visibility header (v2) carries beam parameters/scope, phase-centre RA, longitude, solver subset label, Jones chain and per-station gains/leakage/delay/TEC/RM; OSKAR observation.txt. Open: celestial WCS, per-station direction-dependent beams and gain config keys | pending | slice 6 |
| A02-01 | SOURCE_ADDRESSED_UNVALIDATED | gravity_runtime.cpp initializeModuleStateAtStartup: fresh start with sidecar refused; restart with accepted PM epoch (step_index>0 or valid PM field) requires sidecar and non-empty history; restoreFrom result checked ([[nodiscard]]) | pending workflow restart fixture | slice 3 |
| A02-02 | PARTIAL (Audit 04) | neutrino_linear_response.cpp restore: schema v2 identity hash (tables SHA/redshift, background, binning), v1 compat; first-pass semantic validation (complete initial rows, finite positive increasing a and s, a0 <= a_1, positive amplitudes/multipliers, finite ratios) before any mutation | testRestoreSemanticValidation | slice 3 |
| A02-03 | SOURCE_ADDRESSED_UNVALIDATED | restore happens before any transaction (startup), so rollback can never revert a first-use import nor re-publish an empty state over a not-yet-imported sidecar | pending hierarchical rollback fixture | slice 3 |
| A02-04 | PARTIAL (Audit 04) | NeutrinoSpectralSource ctor: complete checked footprint (grids, rows, journal, history, workspace, 2x payload) reserved BEFORE first allocation; per-solve workspaces are reserved members; O(B H)/O(B H^2) cost documented | pending tight-capacity fixture | slice 3 |
| A02-05 | PARTIAL (Audit 04) | observable_pipeline: staging dir per epoch, publishStaged (members then manifest), discardStaged; analysis_runtime.cpp executeDiagnostics publish-if-later/discard-if-same-step, finalizePending publish | pending (workflow retry fixture) | slice 2 |
| A02-06 | PARTIAL | Observables+MHD refusal reason updated (A03-06); table coefficients+composition fail-closed (A03-04). Open (blocker): joint RT/MHD, CR/MHD stages and combined restart schema (F01-F04, CR01) | n/a | slice 6 |
| A02-07 | SOURCE_ADDRESSED_UNVALIDATED | pass-01 ledger superseded banner; MHD pass-06 ledger cross-campaign note; this ledger with 27 IDs and 56 rows; repair_state_recap/open_issues, validation_plan, restart_checkpointing, output_schema, configuration, runtime_truth_map updated | n/a | slice 6 |

## Audit 04 findings (continuation v02)

| ID | Status | Anchors | Tests authored | Commit |
|---|---|---|---|---|
| A04-01 | SOURCE_ADDRESSED_UNVALIDATED | cosmic_ray_spectral_two_moment.cpp momentStep: own conservative kernel (d M/dt + div F = 0 for N and E, F relaxes to M w - K grad M); NO transfer term on the CR side; adiabatic + streaming work moved to the momentum operator (fillMomentumRates: A = -div u/3 + v_st.grad P/(3P)); gas force (phi_b/3) K^-1 (F^E - E w) accumulated only for the gas | testSpectralSpatialConservation (moving compressive/expanding, streaming, periodic + reflecting, gas-present vs gas-null identical) | WP-A |
| A04-02 | SOURCE_ADDRESSED_UNVALIDATED | cellMomentum: donor flux-moment edge transport (Phi(edge) x donor drift), in-bin work x drift for F^E, empty receivers inherit donor flux; validation pass checks pair realizability and face limits with BOTH cells' new moments before commit | testSpectralMomentumFluxTransport (cooling into empty bin, compression/expansion, refusal leaves state+ledger) | WP-A |
| A04-03 | SOURCE_ADDRESSED_UNVALIDATED | CrSpectralWorkspace (12 lanes x cells + 26 x bins, governed kScratchArena, allocated before mutation); solver allocates nothing; dry run + deterministic commit; gas accumulator sizes validated before mutation | testSpectralWorkspaceDescriptor | WP-A |
| A04-04 | SOURCE_ADDRESSED_UNVALIDATED | ray_geometry LeafGeometry::constructionBytes (exact, no allocation); observable_pipeline planObservableMemory resident owners (geometry, providers, accessor, forest estimator) in every phase; forest phase lanes counted; provider admitted before loading; exact segment capacities; forest_pdf_bins <= 65536 | testObservableMemoryPlan (resident) | 187213d |
| A04-05 | SOURCE_ADDRESSED_UNVALIDATED | estimateObservableDiskBytes (actual stations, batch metadata, OSKAR text, headers) enforced before writing; staged bytes verified before publication; config check documented as lower bound | testObservableMemoryPlan (512-station bound) | 187213d |
| A04-06 | SOURCE_ADDRESSED_UNVALIDATED | ObservablePipeline::publishStaged: one-rename immutable generation dir, atomically replaced manifest v2 (generation, members, step, a, config hash), idempotent resume (m_staged_moved), recoverOrphans at construction | pending (filesystem fixture) | a7893f0 |
| A04-07 | SOURCE_ADDRESSED_UNVALIDATED | radiation_transport: 64-bit CSR offsets, checked incidences/prefix sums, cursor fill without temporary copy (construction peak = retained layout = constructionBytes) | pending (pathological tiling) | 1f5c30e+1 |
| A04-08 | SOURCE_ADDRESSED_UNVALIDATED | workflows/internal/collective_regrid_transaction.{hpp,cpp}: pre-image kept through apply AND acceptance (tiling proof + V02), any local operation captures, restore reconciles measured capacity, includes radiation | tests/integration/test_collective_regrid_transaction_mpi.cpp (np 2/4: accept, apply rejection rank 0 and zero-work rank, final-proof rejection, admission refusal, repeat) | 5f35fc6 |
| A04-09 | SOURCE_ADDRESSED_UNVALIDATED | time_integration advanceScaleFactorByCosmicTime + estimateDeltaTimeFromScaleFactorStep delegate to LambdaCdmBackground (single authority); midpoint quadrature removed; overflow guarded before exp | testRuntimeTimeAuthority | 2841c06 |
| A04-10 | SOURCE_ADDRESSED_UNVALIDATED | neutrino schema 3 identity (Lambda, curvature, radiation lanes, N_ur); legacy 1/2 only via restoreFrom(.., config-hash verified); startup refuses history beyond restored a; serializedBytes exact single allocation; tables charged to owner | testRestoreSemanticValidation (legacy, curvature identity) | 1f5c30e |

## Requirement rows (56) — see audit 03 §5 for contract text

Source status after pass 04 (validation NOT_RUN / NOT_QUALIFIED for every row). "Audit03" is the
inherited classification; rows not touched keep it, with the exact blocker/next action.

| Row | Tier | Audit03 | Pass 04 | Evidence / blocker / next action |
|---|---|---|---|---|
| F01 | P0 | PARTIAL | PARTIAL | Distributed RT: neighbour-metadata directory, halo slots + bounded per-peer exchange per stage, cross-rank reflux, collective stage decisions (f9bce6f); test_rt_distributed_halo_mpi np 2/4. Open: photon-number/chemistry reconciliation (F02), recursive RT AMR. |
| F02 | P0 | PARTIAL | PARTIAL | Photon-conserving RT photoionization -> thermochemistry (d48de63): absorbed photons/heating ledgered per absorber, staged with Heun weights, Gamma = N/(n dt) via RadiationPhotoRateCache bound to ThermochemistryOperator; stellar SED authority (A01-11). Open/conditional: exact conservation requires the chemistry to integrate the cached rates over the same synchronized interval (in-step ordering of Strang halves vs RT epoch to be proven); mixed stellar+AGN sed_table refused. |
| F03 | P0 | PARTIAL | PARTIAL | Collective regrid (A04-08), RT moments migrate (wire v7) and remap conservatively on regrid (7cb8cc4), RT admitted with rebalance/regrid. Open: recursive magnetic subcycling, joint RT/MHD (refused). |
| F04 | P0 | PARTIAL | PARTIAL | /Radiation/Moments science export (chui_rt_science_moments_v1, 91683eb). Open: combined RMHD/chemistry restart schema (RT+MHD refused). |
| S01 | P0 | PARTIAL | SOURCE_ADDRESSED_UNVALIDATED | One cosmic-time authority for config and runtime (A04-09). |
| S02 | P0 | PARTIAL | PARTIAL | A01-04 consumer no longer substitutes zero (UNAVAILABLE), authoritative masses/charges. Open: primary-source verification of recalled rates. |
| S03-a | P0 | PARTIAL | PARTIAL | Observable sightlines governed/streamed (A01-02). Open: distributed leaf-ray geometry and governed lightcone index. |
| S03-b | P1 | PARTIAL | PARTIAL | Unchanged. Open: distributed streaming lightcone driver, rank exchange, resumable products. |
| N01 | P0 | SOURCE_PRESENT | SOURCE_ADDRESSED_UNVALIDATED | Endpoint defect (S01) closed. Open: CLASS/CAMB comparison (qualification). |
| N02 | P0 | PARTIAL | PARTIAL | A01-09 cold-mass closure check for external ICs. Open: canonical neutrino species IC/phase authority. |
| N03 | P0 | PARTIAL | PARTIAL | A01-07/08/09, A02-01..04 addressed (startup import, schema 2 validation, pre-allocation, unfiltered neutrino excess, focused zoom refused). Open: degenerate-mass only; analytic single-mode force tests. |
| N04 | P1 | FAIL_CLOSED | FAIL_CLOSED | Unchanged: particle/delta-f runtime, signed PM estimator, migration/restart. |
| N05-a | P0 | PARTIAL | PARTIAL | Unchanged: species/cross P(k) not a runtime diagnostic. |
| N05-b | P1 | PARTIAL | PARTIAL | Unchanged. |
| R01 | P0 | PARTIAL | PARTIAL | Distributed transport (F01), RT regrid/migration (F03), photoionization coupled to chemistry (F02). Open: recursive AMR RT, qualification. |
| R02-a | P0 | PARTIAL | PARTIAL | Group photon-number/energy identity used for photon-conserving chemistry coupling (F02). Open: per-group photon-number transport for multi-source shapes. |
| R02-b | P1 | NOT_STARTED | NOT_STARTED | No FUV/LW/optical/IR/X-ray cross-section provider set (external data blocker). |
| R03 | P1 | PARTIAL | PARTIAL | Unchanged. |
| R04 | P1 | PARTIAL | PARTIAL | Unchanged. |
| R05 | P1 | PARTIAL | PARTIAL | Unchanged. |
| CR01 | P0 | FAIL_CLOSED | FAIL_CLOSED | Runtime CR-MHD stage absent (config refuses CR). Kernel progress A01-12. |
| CR02-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Unchanged (needs CR01 stage + CT field provider). |
| CR02-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Unchanged. |
| CR03 | P1 | FAIL_CLOSED | FAIL_CLOSED | Kernel reused per bin by the spectral solver; no runtime stage. |
| CR04-a | P0 | FAIL_CLOSED | PARTIAL | Realizability closure for number/energy bins (A01-12); runtime absent. |
| CR04-b | P1 | PARTIAL | PARTIAL | Spectral two-moment kernel repaired (A04-01..03): conservative moments, momentum-space work, donor flux transport, governed workspace. Runtime/AMR/MPI absent. |
| CR05-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Unchanged: injection debit/losses not wired to feedback budget. |
| CR05-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Provider data absent (external blocker). |
| CR06 | P1 | PARTIAL | PARTIAL | Unchanged. |
| CR07-a | P0 | FAIL_CLOSED | FAIL_CLOSED | Unchanged. |
| CR07-b | P1 | NOT_STARTED | NOT_STARTED | Unchanged. |
| L01 | P0 | PARTIAL | PARTIAL | A01-02/04/05/06 closed in source. Open: distributed forest/lightcone. |
| L02 | P1 | PARTIAL | PARTIAL | Unchanged. |
| L03 | P1 | PARTIAL | PARTIAL | Unchanged. |
| C01 | P0 | PARTIAL | PARTIAL | Correlated TT/TE/EE realization + PSD admission (A01-13). Open: CLASS/CAMB-driven full-sky/lightcone primary. |
| C02-a | P0 | PARTIAL | PARTIAL | Unchanged: lens-plane builder. |
| C02-b | P1 | PARTIAL | PARTIAL | Unchanged. |
| C03-a | P0 | PARTIAL | PARTIAL | kSZ screening + electron authority (A01-04/13). Open: ISW/RS history. |
| C03-b | P1 | FAIL_CLOSED | FAIL_CLOSED | Relativistic tSZ kernel not provided. |
| RA01 | P0 | PARTIAL | PARTIAL | Channel integration, chemistry, memory, metadata (A01-02/04/06/14). Open: spin-colour coupling (Ly-a). |
| RA02 | P1 | NOT_STARTED | NOT_STARTED | Unchanged. |
| RA03-a | P0 | PARTIAL | PARTIAL | Electron authority closed; B provider absent (observables+MHD refused with updated reason). |
| RA03-b | P1 | PARTIAL | PARTIAL | Unchanged. |
| RA04 | P1 | PARTIAL | PARTIAL | Unchanged. |
| RA05-a | P0 | PARTIAL | PARTIAL | DM electron accounting closed (A01-04). Open: RM field provider. |
| RA05-b | P1 | NOT_STARTED | NOT_STARTED | Unchanged. |
| O01 | P0 | PARTIAL | PARTIAL | Spectral OSKAR export, FITS metadata, staged publication (A01-03/14, A02-05). Open: celestial WCS, full-sky interop. |
| O02 | P1 | PARTIAL | PARTIAL | Streamed batches, Jones provenance (A01-02/14). Open: per-station beams/gains from config. |
| O03 | P1 | FAIL_CLOSED | FAIL_CLOSED | Accelerated backend absent. |
| O04 | P1 | NOT_STARTED | NOT_STARTED | UVH5/MS adapters absent (external library blocker: HDF5 UVH5 schema / casacore). |
| I01 | P0 | PARTIAL | PARTIAL | Accepted-epoch publication (A04-06), collective regrid with RT remap, RT->chemistry coupling. Open: CR coupling stage. |
| I02 | P0 | PARTIAL | PARTIAL | Focused zoom refusal, max_product_mib, sed_table mixed refusal, inert stellar SED consumed. |
| I03 | P0 | PARTIAL | PARTIAL | Neutrino startup/epoch checks, inbound magnetic + radiation migration validation, collective regrid MPI test source. Open: CR lifecycle. |
| I04 | P0 | PARTIAL | PARTIAL | A04-03/04/05/07/10 accounting, RT halo/regrid/migration admission, RT GasWork formula corrected. Open: measured peaks (NOT_RUN). |
| I05 | P0 | PARTIAL | PARTIAL | No new admitted combinations beyond repairs. |
| I06 | P0 | PARTIAL | PARTIAL | Null-governor fixture fixed; new tests authored; ledgers reconciled. NOT_RUN. |

Counts (rows): SOURCE_ADDRESSED_UNVALIDATED 2 (S01, N01); PARTIAL 39; FAIL_CLOSED 10; NOT_STARTED 5;
total 56. Qualified: 0.

## Consequential decisions

- D1 (A03-05): regrid all-or-nothing via a governed rank-local pre-image instead of per-operation inverse journals. Cost: one extra copy of the gas/AMR/magnetic/composition lanes while a multi-operation or multi-rank plan is applied (counted in the governor as `hydro.amr_regrid.collective_preimage`, kPhaseResident). Single-rank single-operation plans keep the existing per-operation atomicity without a pre-image.
- D2 (A03-04): fail-close table coefficients + composition rather than approximating mu; constant coefficients remain admitted.
- D3 (A01-02/A02-05): observables are staged per epoch and published at the next analysis boundary (accepted step) or at finalizePending; HI cube FITS axis order changed to [VRAD, x, y] so sightlines stream; schemas bumped (summary v2, visibilities v2/CHUIVIS2, manifest v1, OSKAR spectral export v1). New key observables.max_product_mib (default 64 GiB).
- D5 (A01-09): PM operator for the neutrino term changed from S(k)M(k) to S(k)+(M(k)-1) (bug fix of the split; changes forces of neutrino runs only).
- D6 (A02-02): neutrino sidecar schema 2 (identity hash); schema 1 still readable.
- D4 (A01-06): channel products are channel averages of the emergent quantity; default quadrature resolves b_min/4 (compute grows for wide channels, memory does not).

## Conditional risks (not confirmed defects)

- R1: `replaceMagneticFacePatches` reserves exact element counts; the new admitted-bound check assumes `std::vector::reserve` yields exactly the requested capacity (true for libstdc++/libc++). An implementation over-allocating would fail closed, never silently.
