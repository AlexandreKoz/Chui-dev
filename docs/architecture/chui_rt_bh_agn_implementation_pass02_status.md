# CHUÍ RT/BH/AGN + RMHD — implementation ledger, corrective pass 02

**NO BUILD, TEST EXECUTION, SIMULATION, BENCHMARK OR SCIENTIFIC QUALIFICATION WAS PERFORMED.** No compiler (not even
syntax-only), CMake configure, CTest, pytest or CI was run (user charter §0.1). Compile viability of every changed file
is unverified. Every test listed below is `NOT_RUN`. Statuses: `SOURCE_CLOSED_UNVALIDATED` (the specific defect is
repaired at source level), `PARTIAL`, `FAIL_CLOSED`, `NOT_IMPLEMENTED`, `ALREADY_ADDRESSED` (re-verified at live HEAD),
`EXCLUDED_RESEARCH`. Source closure is NOT qualification. The pass-01 ledger
(`chui_rt_bh_agn_implementation_pass01_status.md`) is preserved as the historical record.

## 1. Baseline

| Field | Value |
|---|---|
| Repository / remote | `AlexandreKoz/Chui-dev` (`origin`) |
| Base | `origin/main` @ `76961464842ce70cca07451b97b05e1834130121` (fetched; MHD pass 09 merged) |
| Branch | `claude/upbeat-newton-d2usix` (session-mandated isolated branch; pushed, no PR, no merge) |
| Preflight | `chui_rt_bh_agn_corrective_pass02_preflight.md` (input hashes, owners, schema versions) |
| Amendment | `chui_rt_bh_agn_compatibility_amendment_v02.md` (C02-01…C02-20) |
| RMHD spec | `chui_rmhd_integration_specification_v01.md` (normative extension; standalone MHD spec untouched) |
| CI | not triggered (workflow runs on `main` pushes / PRs only) |
| Static checks run | `git diff --check` per commit (clean). No other tool was executed against the code. |

## 2. Historical findings A01–A16 (audit 2026-11-26, re-assessed 2026-12-02)

| ID | Spec | Defect evidence (live) | Repair / code path | Caller | Tests authored (NOT_RUN) | Status | Remaining / dependency |
|---|---|---|---|---|---|---|---|
| A01 | master §7 | `config.cpp` dumped legacy-only BH keys unconditionally; parse rejected presence under reference_v1 | dump guarded by `bh_engine.model == kLegacyHostCell` (`buildNormalizedText`) | `loadFrozenConfigFromString` | `unit_rt_bh_agn_pass02::testA01NormalizedRoundTripPerModel` (reference/legacy/disabled/grey round trip + hash) | SOURCE_CLOSED_UNVALIDATED | hash migration for pre-pass-02 reference checkpoints (documented) |
| A02 | RT §3, master §7 | `constant_reference` admitted with ionizing3; bridge selected `kNone` | `rtMatterCouplingCapability` (`config_rt_bh_agn.cpp`), called in admission and bridge construction | `validateRadiation`, `RtBhAgnSourceBridge` ctor | `testA02CapabilityMatrix` | SOURCE_CLOSED_UNVALIDATED | full multi-key cross-product fixture not exhaustive |
| A03 | BH §8, master §5 | removed IDs used only for mirror sync; expected IDs kept retired particles | `appendRetiredParticleIds` at merger (`bh_engine.cpp`), `StepContext::retired_particle_ids`, `applyRetiredParticleIdsToExpectedShard` (`time_coordinator.cpp`), registry occupancy (`DistributedParticleIdRegistry::precommit`) | source runtime → time coordinator | `testA03RetiredLineageLedger` | SOURCE_CLOSED_UNVALIDATED (local mergers) | cross-rank mergers FAIL_CLOSED (C02-11); restart-with-retired-IDs and migration-around-merger integration fixtures NOT authored |
| A04 | BH §3.1 | seeded BH drift metadata default (t=0, a=1) | `BhSeedingParameters::event_scale_factor`; stamps in `applyHaloSeeding`; growth before donor commit | bridge seeding | (config-level only) | SOURCE_CLOSED_UNVALIDATED | mid-run birth integration fixture NOT authored; time bin = next tick (pre-existing scheduler rule) |
| A05 | AGN §4.2–4.3 | independent kick/jet amplitudes; post-commit residual | staged order + cross term `X±` (`agn_injection.cpp` stats slots 35/36), overlap deferral (slot 40, priority hash), owner closure gate inside vote | bridge | — (integration fixture NOT authored) | SOURCE_CLOSED_UNVALIDATED | overlap/rotation fixture, irregular AMR lobe fixture NOT authored |
| A06 | AGN §2, §4.3 | wind budget included `−v_bh·P` | budget `E_rest + |P|²/2M'`, boost with post-kick v_b (`q.velocity_peculiar`) | bridge | — | SOURCE_CLOSED_UNVALIDATED | boosted-frame fixture NOT authored |
| A07 | AGN §5, RT §7 | pending energy cleared before RT | `planAgnRadiationSources` / `fillAgnRadiationSources` / `commitAgnRadiationReceipts` (`radiation_sources.cpp`) | bridge RT section | `testA07QuoteFillReceipt` (no donor mutation before receipt, deposit integral, replay, reservation refusal) | SOURCE_CLOSED_UNVALIDATED | forced-RT-failure retry fixture NOT authored |
| A08 | RT §6 | RSLA source credit; diag reuse | `credit = rate·ĉ/c`, `emitted_physical_comoving_energy`, accepted-path weights, gate `k_rsla_invariant_gate` (`radiation_runtime.cpp`) | runtime | `testA08RslaSourceCredit`, `testD05AcceptedBoundaryLedger` | PARTIAL | flux/momentum emission and escape transformations for anisotropic sources, cosmological RSLA (refused), QUOKKA review of reconstruction/diffusion limit NOT done |
| A09 | master §5 | tautological closure, no replay/version/element/J | `DonorImage`, `donorImageCloses`, cursor/version providers, element/J closure, no-alloc commit (`source_transaction.cpp`); owner gates in AGN and RT receipts | engine, AGN, seeding, RT receipts | `testA09IndependentDonorAuthorization` | PARTIAL | BH withdrawal and seeding plans do not yet declare donor images (disk/BH owner side); replay cursors enforced at AGN/RT source collection, not wired as batch providers |
| A10 | master §4 | stale T/u before RT | AGN `thermodynamic_touches` → `refreshGasThermodynamics` in bridge before RT | source runtime policy → bridge | — | SOURCE_CLOSED_UNVALIDATED | composition change by wind mixing uses u-ratio rescaling until the post-epoch refresh (documented approximation) |
| A11 | AGN §4.3 | jet velocity inert | `agn_jet_model`; mass-loaded jet commit path | admission, AGN | `testA11A14A15Admission`, `unit_rt_bh_agn_config` | SOURCE_CLOSED_UNVALIDATED | jet propagation qualification |
| A12 | perf §2–3 | live-set/admission omissions | 9-double scratch, record volumes, RT peak in source estimate (`radiationPeakEstimateBytes`) | source runtime estimate | `testD04WorkspaceScaleLaw` | PARTIAL | per-owner/phase HWM telemetry, regrid/migration peak accounting audit, topology global metadata |
| A13 | RT §7 | identity without widths/generation | `radiationRecordsMatchPatches` + `verifyRadiationState` | bridge, joint regrid accept | `testD06GeometryIdentityIncludesWidths` | PARTIAL | higher-order conservative remap with joint limiter NOT implemented (first order retained) |
| A14 | AGN §7 | finest width, no consumer | coarsest width + unresolved fraction; `agnRefinementRequestPoints` → regrid predictive forced refinement (`hydro_amr_runtime.cpp`); `agn_unresolved_policy` | AGN → source runtime → AMR | `testA11A14A15Admission` (admission) | PARTIAL | hysteresis/min residence, memory-reserved mandatory class, tracer/enthalpy/cooling-length outflow criteria NOT implemented |
| A15 | BH §§4–6 | inert keys, duty cycle | refusals + time-weighted duty (`bh_engine.cpp`) | admission, engine | `testA11A14A15Admission` | PARTIAL | kernel_adequate enforcement policy and hot-only Bondi definition unchanged (decision pending); diagnostics export |
| A16 | master §§6–7 | chronology end-of-interval, restart verification | v28, capability dispatch, receipts, cursors; chronology documented (RMHD spec §5) | — | `testRestartSchemaCapabilities` | PARTIAL | restart equivalence fixtures, BH science fields, symmetric split |

## 3. N01–N05 (audit 2026-11-28)

| ID | Status | Evidence / remaining |
|---|---|---|
| N01 | PARTIAL | three RT work states preserved; D04 accounting fixed; full lease audit open (A12) |
| N02 | ALREADY_ADDRESSED (narrow) / NOT_IMPLEMENTED (mixed spectra) | stellar SED loaded and checked (bridge ctor); mixed stellar+AGN `sed_table` guard retained (one group shape cannot carry both); a documented simultaneous policy is not implemented |
| N03 | PARTIAL | `integratedPhotons` knot-exact (`radiation_stellar_sources.cpp`), `testN03PhotonIntegralAcrossKnots`; joint recombination/photoionization stage and admission FAIL_CLOSED (production gate retained) |
| N04 | FAIL_CLOSED | ray/VET/MC kernels exist; no runtime backend; `rt_transport != m1` refused |
| N05 | PARTIAL | v28, science moments coexist with MHD output; BH science fields not exported; v28 HDF5 round-trip/corruption tests NOT authored |

## 4. D01–D06 (audit 2026-12-02)

| ID | Status | Repair | Tests |
|---|---|---|---|
| D01 | SOURCE_CLOSED_UNVALIDATED | exact planned deposit count, reservation before fill, length_error on overflow | `testA07QuoteFillReceipt` |
| D02 | SOURCE_CLOSED_UNVALIDATED | bridge collective PREPARE (allocation, identity, spectral hash, reservations, stellar evaluation) with agreed verdicts; stellar zero-work rank no longer throws | (multi-rank fixture NOT authored) |
| D03 | SOURCE_CLOSED_UNVALIDATED | routed globally normalized AGN kernel; stellar containing-leaf routing (lowest owning rank) | 2/4-rank equivalence NOT authored |
| D04 | PARTIAL | touched-row capacity before vote; 9 doubles/group; record volumes; regrid pre-image already reserved | global patch metadata discovery (`radiation_transport.cpp`) still O(global patches) per rank — scalability gate |
| D05 | SOURCE_CLOSED_UNVALIDATED | accepted-path stage-weighted ledger; invariant gate | `testD05AcceptedBoundaryLedger` |
| D06 | SOURCE_CLOSED_UNVALIDATED | full geometric identity (widths, generation) | `testD06GeometryIdentityIncludesWidths` |

## 5. RMHD R01–R10

| ID | Status | Code path | Tests | Remaining |
|---|---|---|---|---|
| R01 | SOURCE_CLOSED_UNVALIDATED | `chui_rmhd_integration_specification_v01.md` | — | primary-source verification of mixed-frame terms |
| R02 | SOURCE_CLOSED_UNVALIDATED | increment lanes + well-conditioned thermal recovery (`radiation_runtime.cpp`); u is thermal-only | `testMagnetizedColdHighMachExchange` | — |
| R03 | PARTIAL | grey exchange on magnetized gas; magnetic gate (`rt_bh_agn_bridge.cpp`) | `testZeroRadiationLimitIsIdentity`, `testRadiationPressureOnMagnetizedGas` | ionizing RMHD refused; non-ideal refused; v/c terms unverified |
| R04 | PARTIAL | chronology documented; RT subcycles exact interval | — | first-order MHD↔RT split; Strang symmetric placement and combined recursive subcycling NOT implemented; scheduler trace tests NOT authored |
| R05 | PARTIAL | joint regrid: magnetized plan + radiation remap + radiation acceptance (`hydro_amr_runtime.cpp`) | — | higher-order RT remap; joint regrid fixtures NOT authored |
| R06 | PARTIAL | joint migration wire (pre-existing), routed sources | — | load-balance weights for RT subcycles/Newton; 2/4-rank tests NOT authored |
| R07 | FAIL_CLOSED | `agn_magnetic_injection` refused | — | CT edge-EMF wiring, budget with cross term, AMR/MPI acceptance |
| R08 | SOURCE_CLOSED_UNVALIDATED | v28 + capability table (`restart_checkpoint.cpp`), resume admission (`output_restart_runtime.cpp`) | `testRestartSchemaCapabilities` | HDF5 round trip, corruption/missing-group fixtures NOT authored |
| R09 | SOURCE_CLOSED_UNVALIDATED | `validateRadiationMhdCombination`, `rt_rmhd_coupling`, RT peak estimate | `testAdmissionMatrix` (assumes the minimal MHD deck section validates; unverified) | — |
| R10 | PARTIAL | `unit_rmhd_integration` (label `rmhd`), decks `configs/rmhd/` | 5 tests | radiative MHD shock with feedback, radiation-modified magnetosonic wave, joint AMR/restart/MPI fixtures NOT authored |

Combined capability (source integration, not qualification): ideal grey RMHD (full c, isolated/cosmological;
RSLA isolated) — **source-integrated**; ionizing RMHD — **blocked** (photoionization gate); RSLA cosmological —
**blocked**; non-ideal RMHD — **blocked**; synchronized static/dynamic AMR — **source-integrated**; recursive combined
subcycling — **blocked**; MPI — **source paths present, untested**; magnetic AGN — **blocked**; GPU — **absent**.

## 6. P0/P1 specification families (requirement level; no certification)

| Spec § | Req | Status | Note |
|---|---|---|---|
| Master §§1–4 | ownership, baseline separation | PARTIAL | authorities documented in truth map |
| Master §5 | transactions, exactly once | PARTIAL | A07/A09 |
| Master §6 | scheduler coupling | PARTIAL | first-order split |
| Master §7 | typed config/restart/provenance | PARTIAL | A01, v28, BH schema 2 |
| RT §2–3 | M1 multigroup, spectral contract | PARTIAL | hard spectra refused |
| RT §4 | cosmology, redshift, RSLA | PARTIAL | cosmological RSLA refused |
| RT §5 | HLL/GLF, reconstruction | ALREADY_ADDRESSED (source) | qualification outstanding |
| RT §6 | PD-ARS, local solve, RSLA | PARTIAL | A08/D05 repaired |
| RT §6 | radiation–chemistry | FAIL_CLOSED | N03 |
| RT §7 | AMR/MPI static & dynamic, sources | PARTIAL | D01–D06 repaired; subcycling refused |
| RT §7 P1 | direct rays, VET, MC | FAIL_CLOSED | N04 |
| RT §§3,7 P1 | hard UV/X-ray, dust IR | FAIL_CLOSED | no qualified data |
| BH §3.1 | halo seeding | PARTIAL | serial; distributed FAIL_CLOSED |
| BH §3.2 | orbit, unresolved DF | PARTIAL | rank-local; MPI FAIL_CLOSED |
| BH §4 | Bondi, torque supply | PARTIAL | coefficient verification outstanding |
| BH §5 | withdrawal, scalar reservoir | PARTIAL | donor image not declared on withdrawal |
| BH §6 | Eddington, mass ledgers | PARTIAL | unchanged |
| BH §7 P1 | vector disk, Kerr spin, states, BZ | FAIL_CLOSED | helpers only; admission refused |
| BH §8 | mergers, lineage | PARTIAL | A03 local; cross-rank FAIL_CLOSED; P1 remnant/recoil NOT_IMPLEMENTED |
| BH §3–4 P1 | local seeds, resolved flux | FAIL_CLOSED | no qualified criteria |
| AGN §2–3 | budgets, transactions, MPI deposition | PARTIAL | A05/A06/A09 |
| AGN §4 | thermal, kicks, winds, jets | SOURCE_CLOSED_UNVALIDATED | A05/A06/A11 |
| AGN §5 | radiation exactly once | SOURCE_CLOSED_UNVALIDATED | A07/A08 |
| AGN §7 | refinement | PARTIAL | A14 |
| AGN §4.4, §6 P1 | nozzle, magnetic jets | FAIL_CLOSED | R07 |
| Memory §§1–3 | governed state/scratch | PARTIAL | A12/D04 |
| Memory §4 | OpenMP/SIMD/NUMA | NOT_IMPLEMENTED | no threading added in RT/AGN paths |
| Memory §5 | MPI, empty ranks | PARTIAL | D02/D03; global metadata gate |
| Memory §6 | GPU, large HPC | NOT_IMPLEMENTED | no device RT backend |
| Memory §§7–8 | telemetry, benchmarks | PARTIAL | `bench_rmhd_source_exchange` authored |
| Research rows | adaptive angle/spectral, global implicit, PN, GRMHD, relativistic jets, CRs | EXCLUDED_RESEARCH | untouched |

## 7. Coefficient / data provenance (not verified from memory)

He I photoionization fit (Verner et al. 1996), mixed-frame O(v/c) terms (Krumholz et al. 2007 / He et al. 2024),
BZ jet-power fit, torque normalization (Hopkins & Quataert 2011 / SIMBA), Kerr/ISCO formulas, Eddington/slim-disk,
remnant/recoil fits: **all UNVERIFIED in pass 02** (no primary-source access was used). Associated modes keep their
admission guards. No coefficient or dataset was added or changed in this pass.

## 8. Verification inventory (all NOT_RUN)

| Target | Label | Discriminates |
|---|---|---|
| `unit_rt_bh_agn_pass02` | `rt_bh_agn unit` | A01, A02, A03, A07, A08, A09, A11, A14 (admission), A15, D01, D04, D05, D06, N03, BH schema upgrade |
| `unit_rmhd_integration` | `rmhd rt_bh_agn unit` | R02, R03, R08, R09 |
| `unit_rt_bh_agn_config` (updated) | `rt_bh_agn unit` | A11 migration |
| `bench_rmhd_source_exchange` | (bench) | D01 scale law, RMHD exchange throughput (later) |

Future commands: see `docs/validation_plan.md` (pass-02 section). Static command actually run: `git diff --check`
(clean at every commit).

## 9. Critical remaining dependency order

1. Execution campaign: build all presets, fix compile errors, run `-L rt_bh_agn` and `-L rmhd`, full suite (disabled-
   path regressions).
2. Author and run the missing integration fixtures: multi-rank (2/4) deposition equivalence and empty-rank collective
   failure; AGN overlap/recoil/jet; mid-run BH birth/merger/migration/restart; v28 HDF5 round trip and corruption.
3. Declare donor images on BH withdrawal/seeding plans (A09 completion); wire replay cursor providers into batches.
4. Photoionization joint recombination stage → admission → stellar RT and ionizing RMHD.
5. Strang-symmetric MHD↔RT placement; RT load-balance weights; distributed RT neighbour directory (D04).
6. P1: R07 magnetic CT injection, nozzle, spin/disk/BZ/binary production paths, ray/VET runtime backends, GPU.
7. Primary-literature coefficient audit (§7) before any qualification claim.
