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
| A01-07 | PARTIAL (inherited journal) | | | |
| A01-08 | NOT_STARTED | | | |
| A01-09 | NOT_STARTED | | | |
| A01-10 | NOT_STARTED | | | |
| A01-11 | NOT_STARTED | | | |
| A01-12 | NOT_STARTED | | | |
| A01-13 | PARTIAL | cmb_secondaries integrateSz: exp(-tau(<s)) kSZ screening + labelled thin comparator; FITS note labels snapshot projection. Open: correlated TT/TE/EE realization + covariance checks | testKszScreening | slice 2 |
| A01-14 | PARTIAL | FITS: LUNITM, WCSCLASS=LINEAR_SIMULATION_FRAME, RESTFRQ/SPECSYS/VELDEF, SCALEFAC/ZSNAP; OSKAR observation.txt with beam/phase centre. Open: celestial WCS, per-station beams/gains from config, Jones state in native header | pending | slice 2 |
| A02-01 | NOT_STARTED | | | |
| A02-02 | NOT_STARTED | | | |
| A02-03 | NOT_STARTED | | | |
| A02-04 | NOT_STARTED | | | |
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
- D4 (A01-06): channel products are channel averages of the emergent quantity; default quadrature resolves b_min/4 (compute grows for wide channels, memory does not).

## Conditional risks (not confirmed defects)

- R1: `replaceMagneticFacePatches` reserves exact element counts; the new admitted-bound check assumes `std::vector::reserve` yields exactly the requested capacity (true for libstdc++/libc++). An implementation over-allocating would fail closed, never silently.
