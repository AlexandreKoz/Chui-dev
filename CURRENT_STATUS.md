# Current repository status

## External scientific data separated from the repository — 2026-12-20

**DATA-ONLY WORKFLOW EXECUTED — no CHUI code, schema, config key or numerical
method changed.** The six converted third-party tables under `chui_data/` are
no longer tracked by Git (history is not rewritten) and are excluded from
releases and source packages, because their redistribution rights are
unresolved. `tools/chui_data/fetch_and_convert.sh` was run end to end and
regenerated all seven registered products byte-identically from pinned
upstream sources. C02 now has a committed builder
(`tools/chui_data/build_c02_metal_ion_rates.py`), and FG20 comes from the
authors' official package. The registry moved to `chui_dataset_registry_v2`,
which classifies the licensing evidence. See `docs/chui_data_staging.md`,
`THIRD_PARTY_NOTICES.md` and ADR-DATA-EXTERNAL-SEPARATION-001 in
`docs/architecture/decision_log.md`.

## Root README rewrite: retired status notes — 2026-12-20

**DOCUMENTATION ONLY — no code, schema or config change.** The root
`README.md` was rewritten as a public project overview. The 128³ DMO run and
its preliminary AREPO power-spectrum comparison (about 1.8%, presented at
RASAB 2026) are recorded there as owner-reported results. Their run artifacts
are not archived in the repository, and the matched-IC acceptance gate in
`docs/validation_plan.md` is not recorded as closed. The project is now
MIT-licensed (`LICENSE`), with third-party data scope in
`THIRD_PARTY_NOTICES.md`. The README text it replaced is preserved below so
that no status information is lost.

Retired README banners (their full records are the 2026-10-12 and P6 entries
below):

- 2026-10-12 TreePM recovery: drift resource contract repair, bounded periodic
  arithmetic, early descent, optional homogeneous residual/SIMD kernels,
  block/leaf tuning, source/toolchain provenance. Compilation, tests, MPI,
  benchmarks and convergence were not run, by request. New arithmetic modes are
  opt-in. See the [source handoff](docs/repair/treepm_deep_hotpath_attempt1_closure_20261012.md).
  Experiment decks: `cosmosim_treepm_experiment_configs BASE.param.txt NEW_DIRECTORY`.
  The evolved-snapshot example is conditional external-IC replay, not checkpoint
  continuation.
- P6 optional performance/integration architecture: SOURCE-IMPLEMENTED /
  VALIDATION PENDING; see the
  [implementation report](docs/repair/p6_preproduction_performance_architecture_implementation_20261006.md)
  and the unexecuted [qualification campaign](docs/repair/p6_validation_campaign_plan_20261006.md).
- The [20261010 TreePM recovery handoff](docs/repair/treepm_unified_performance_recovery_20261010.md)
  (deterministic traversal, analytic Gaussian residual, experimental direct-pair
  lookup, frozen-source sweep, hierarchical qualification tests) was not
  compiled, tested or benchmarked in that campaign; lookup stays disabled.

Retired README milestone text (32³ first light): CHUÍ completed a real short
32³ periodic cosmological DMO first-light smoke run through the normal
config-driven `cosmosim_harness` path, using an unmodified monofonIC/GADGET-style
PartType1 HDF5 IC. It covered external IC ingestion, runtime composition, TreePM
gravity, adaptive rung-zero cosmological stepping, scale-factor endpoint
integration, HDF5 science snapshots, final artifact flush and clean exit. This
established an operational DMO path, not scientific production certification.
The listed next DMO stages were: external-IC clean-tree replay with the repaired
normalized artifact, multi-rank equivalence, linear-growth validation,
power-spectrum validation/convergence, and larger-target memory/runtime
qualification before any 512³ production claim.

Retired README validation-gate table (as of 2026-11-27):

| Gate | Status then |
|---|---|
| Operational 32³ single-rank DMO first light | Achieved |
| Focused configuration and HDF5 IC regressions | Passing on exercised CPU/HDF5 paths |
| Normalized-config floating-point roundtrip | Passing focused regression |
| Normalized config reusable for HDF5 IC compatibility checks | Passing focused regression |
| Optional HDF5 `NumPart_Total_HighWord` absent/present-malformed handling | Passing focused regression |
| MPI distributed IC / rank equivalence | Pending dependency-complete execution |
| Linear growth validation | Pending |
| Power-spectrum scientific validation/convergence | Pending |
| 512³ production qualification | Not certified |
| Full-physics production certification | Not certified |
| Extended physics pass 01 | Source only, not built or run |

## Extended physics bulk implementation, pass 01 — 2026-11-27

**SOURCE ONLY — NOT BUILT, NOT TESTED, NOT BENCHMARKED, NOT QUALIFIED.**

Added in source (branch `feature/extended_physics_bulk_pass01`, CHUI-EXT-PHYS-REF-v1):

* S01/N01 relativistic background in `LambdaCdmBackground` (photons, massless N_eff, Fermi-Dirac massive neutrinos, distances) behind `cosmology.radiation_background`;
* N03 PM neutrino source (`neutrinos.method = transfer_ratio | linear_response`) through a PM spectral hook, response history in a module sidecar;
* S02 Boltzmann/atomic data adapters, S03 leaf-ray and lightcone services;
* F02 stellar RT sources from an SSP group-luminosity table; R03-R05 reference RT backends (not runtime-dispatched);
* CR01-CR07 cosmic-ray kernels (runtime refused at admission);
* inline observables (Ly-a forest, HI cube, SZ, DM; FITS) and a direct full-polarization RIME instrument with native/OSKAR export.

Defaults are unchanged (every new section disabled, config hash unchanged).
See the [pass-01 ledger](docs/architecture/chui_extended_physics_implementation_pass01_status.md).

## RT / BH / AGN bulk implementation, pass 01 — 2026-11-26

**SOURCE ONLY — NOT BUILT, NOT TESTED, NOT VALIDATED.**

Added in source (branch `claude/funny-volta-bcqf37`):

* reference BH engine (`physics.bh_engine_model = reference_v1`): neighbourhood Bondi/torque supply, conservative withdrawal, scalar disk reservoir, legacy/relativistic ledgers, unresolved friction, bound-pair mergers, single-rank halo seeding;
* AGN channels (thermal, kicks, bipolar jets, mass-loaded winds) on conservative transactions;
* multigroup M1 radiation module with PD-ARS IMEX, restart schema v27;
* P1 building blocks (Kerr/BZ, rays/VET/Monte Carlo, CT magnetic injection), refused at admission.

Defaults are unchanged (legacy BH, RT off). Photoionization RT, stellar RT sources, multi-rank RT and distributed seeding are FAIL_CLOSED.
See the [pass-01 ledger](docs/architecture/chui_rt_bh_agn_implementation_pass01_status.md).


## Final data and closure, pass 2 — 2026-11-04

**SOURCE ONLY — CHUI NOT BUILT OR RUN.**

The data workflow ran (Python converters and validators only):

* NuGrid/W7 yields, VALID;
* SB99 winds (Z = 0.014);
* the 49-redshift WSS09 element cooling, VALID;
* FG20 TREECOOL, VALID.

Added in source:

* physics-aware AMR indicators with a mandatory/optional budget;
* event-aware predictive AMR;
* a cooling-time criterion for adaptive chemistry;
* benchmark sources.

Still PARTIAL:

* T02 level-local source coupling;
* H01 CTU interface stencils;
* V02 coordinated controller;
* V1–V3 end-to-end tests.

See the [pass-2 ledger](docs/repair/chui_final_data_and_closure_20261104.md).

## Final design v1.0 implementation closure — 2026-11-04

**IMPLEMENTED IN SOURCE — NOT COMPILED, NOT RUN — USER-RESERVED.** The
following now exist in source:

* distributed recursive AMR subcycling;
* level-relaxed hydro CFL with a recorded limiter;
* distributed element-resolved diffusion (unique flux authority);
* global FoF stellar associations merged before the remote stencil query;
* sidecar-authoritative adaptive-chemistry control;
* complete diffusion memory admission;
* split-interface reflux fix;
* octet-family co-location in migration;
* source-controller rollback checkpoint;
* structurally monotone SSP returns;
* operational zoom-contamination reporting.

Still PARTIAL:

* G3.1 CTU at remote boundaries (H02 remote dual-energy is now in source);
* G4 adaptive indicators and predictor;
* V01 snapshot import;
* several MPI end-to-end tests and benchmarks.

See the [closure ledger and handoff](docs/repair/chui_final_design_closure_20261104.md).

## Design conformance A1/A2 checkpoint — 2026-11-04

**SOURCE REPAIRED — NOT RUN — USER-RESERVED.** Recursive AMR driver rows and
descriptor copies are admitted before allocation. Temporal start/end capture
publishes complete candidates, and retirement reconciles freed nested capacity.
Allocation/refusal/late-validation tests are written and registered. No build,
test, simulation, benchmark or CI workflow was run. **Milestone A remains
PARTIAL:** diffusion full-path accounting, association safety and private
chemistry-controller rollback (A3–A5) are next; distributed multirate integration
remains OPEN. See the [requirement ledger and continuation](docs/repair/chui_conformance_closure_20261104.md).

## CHUI Part 3 distributed AMR / remote sources / science output — 2026-11-04

**IMPLEMENTED IN SOURCE — NOT COMPILED, NOT TESTED (user-reserved).** The
following now exist in source only:

* periodic cross-patch and cross-rank AMR topology, with multi-layer ghosts;
* automatic conservative regrid (F6), carrying composition;
* distributed composition transport;
* element-resolved diffusion (single rank);
* cross-rank stellar feedback and SF gradients;
* a table-driven wind channel (data-blocked) and research associations;
* collective global-step rollback (rung zero);
* a TreePM–AMR force fixture and a zoom contamination diagnostic;
* a global adaptive-chemistry bias and predictive refinement;
* composition and stellar-population science snapshots;
* four-mode decks.

Still open:

* recursive ≥3-level gas/source multirate;
* multi-rank diffusion;
* MPI integration tests.

See the [Part 3 handoff](docs/repair/chui_part3_distributed_amr_multirate_20261103.md).

## CHUI Part 1 foundation + hydro suite — 2026-11-03

**IMPLEMENTED IN SOURCE — NOT COMPILED, NOT TESTED (user-reserved).** Audit
F1 (Hancock predictor sign and `1/a`), F3 (HLL passive lanes), F4
(post-feedback thermodynamic refresh before CFL) and F7 (effective-ISM ledger
volume) are repaired in source; PPM, CTU, HLLE selection, optional dual
energy, node-aware memory admission, bounded owner telemetry and a stage
transaction substrate are added; fixed-grid periodic boxes no longer apply
boundary fluxes twice; AMR periodic box faces no longer act as zero-flux
walls (cross-patch periodic topology is refused). F2/F5 (Part 2) and F6
(Part 3) remain open. Default
configuration keeps the historical method selection, but results change
through the bug fixes. See the
[Part 1 record](docs/repair/chui_part1_foundation_hydro_20261103.md) and
[`docs/hydro_numerics.md`](docs/hydro_numerics.md).

## Attempt 1 TreePM recovery — 2026-10-12

**IMPLEMENTED IN SOURCE — NOT VALIDATED.** The confirmed drift velocity
permission mismatch is repaired, with actual composed-graph regression
coverage. Production now has bounded periodic arithmetic and early descent,
optional governed full-residual/worker SIMD/shared radial kernels, typed
block/leaf controls, separated experiments and build/archive provenance.
All compilation, scientific/MPI tests, benchmarks and long-run convergence
remain **NOT RUN — deferred by user**. Strict/full-diagnostic/global-KDK
defaults remain; no speedup or 48 GiB fit is claimed. See the
[disposition table and exact manual gates](docs/repair/treepm_deep_hotpath_attempt1_closure_20261012.md).
Historical passing evidence below does not qualify these source changes.

## P6 source architecture — campaign label 20261006

**SOURCE-IMPLEMENTED / VALIDATION PENDING.** This campaign executed no build,
compilation, tests, benchmarks, MPI runs, or scientific validation. Historical
P1–P4/M48 evidence below does not qualify the new P6 code.

Source changes add force observability, bounded operational history, trusted
source-generation plumbing, optional adaptive residual acceptance, bounded
64-bin spatial decomposition feedback, independent tree/PM OpenMP loops,
optional certified tree motion refit, and optional collisionless DMO block KDK.
The strict TreePM policy, global KDK (`hierarchical_max_rung=0`), full rebuild,
and existing decomposition feedback remain defaults. Hierarchical mode has
explicit Tree/PM force epochs and permits migration/snapshot/checkpoint only
at closed coarse synchronization points; it does not support gas/source
multirate evolution.

Implementation landed; qualification pending. See
[implementation and limitations](docs/repair/p6_preproduction_performance_architecture_implementation_20261006.md)
and the [required second campaign](docs/repair/p6_validation_campaign_plan_20261006.md).

P6.1 (2026-10-07) removes per-target TreePM clock reads in favor of existing
64-target block timing and separates optional P5-W worker histograms from
aligned hot counters. Force mathematics, P5-W weighting and all configuration
defaults are unchanged. **SOURCE IMPLEMENTED; BUILD NOT RUN; TESTS NOT RUN;
BENCHMARKS NOT RUN; VALIDATION PENDING.** See the
[cleanup note](docs/repair/p6_1_treepm_hotpath_instrumentation_cleanup_20261007.md).

**Authority date:** 2026-10-05 (P6 campaign label: 20261006)
**Status scope:** this source snapshot; historical campaign reports are not current truth

This file is the concise current-status entry point. Build-specific dependency
truth is generated by CMake as `cosmosim_feature_summary.txt` and
`cosmosim_build_metadata.json`; run-specific capability truth is written as
`runtime_capabilities.json`.


## P5-Q3 runtime backlog closure — 2026-10-02

The remaining source-level P5-Q2 CPU backlog is closed in the current tree.
Top-domain leaf construction/refit now publishes deterministic compact unwrapped
periodic intervals, while TreePM local-coverage checks use the same minimum-image
semantics as owner discovery; seam-crossing clusters therefore remain compact
without changing the leaf wire schema or force mathematics. Homogeneous-DMO
rung-zero schedulers now perform a governed one-time transition to generic
hierarchical state when source-term births require future activation, preserving
the compact path for ordinary all-active DMO evolution. Newborn source drift
epochs are stamped at step end, post-kick force-cache rebuilds predict sources to
step end rather than step begin, and final ownership validation derives its
expected scalar digest from the evolved expected-ID authority instead of the
initial IC population. Stale Stage-6 memory, H2 ID-certificate, and diagnostic
governor fixtures were updated to current contracts. Focused CPU regressions and
all seven star-formation/AMR aliases pass. Serial-HDF5 DMO and TreePM exact
restart-equivalence tests also pass, so no speculative restart patch was made.
Real MPI/Parallel-HDF5/P3 multi-rank qualification remains environment-blocked
on this host because `mpi-cxx` / `MPI_CXX` are unavailable. Full report:
`docs/repair/p5q3_runtime_backlog_closure_20261002.md`.

## P5-Q source-error follow-up — 2026-09-26

Three production defects isolated from the 2026-09-25 P5-Q residual inventory
have source patches prepared; **validation is intentionally pending**. First,
authoritative top-domain leaf IDs now mix the stable within-rank leaf ordinal in
all rich/compact/source-view builders, preventing deterministic pseudo-node ID
collisions when tied Morton keys create multiple leaves with identical SFC
begin/end ranges while preserving identity across geometry-only refits. Second,
collective single-file science snapshot publication now requires every MPI rank
to agree on the same normalized absolute shared run directory before entering
Parallel-HDF5, converting divergent per-rank output roots from a potential
collective hang into a coordinated preflight failure. Third, final-endpoint
snapshot de-duplication is now runtime-local: a cadence snapshot written by the
same `OutputRestartRuntime` instance satisfies endpoint closure, while a
pre-existing committed namespace from another invocation reaches the existing
overwrite-refusal preflight instead of being silently accepted. No force model,
configuration key, snapshot schema, or restart schema was changed. OpenCode is
still required to run the relevant MPI/Parallel-HDF5 and P5-Q validation gates
before any closure or readiness claim.

## P5-Q integrated P1–P4 qualification — 2026-09-25

The TreePM scalability repairs from PR #106 passed their deferred validation
floor: CPU floor **150/150**, non-OpenMP floor **150/150**
(`-DCOSMOSIM_ENABLE_OPENMP=OFF`), MPI-only compile fixed and green
(`mpi-hdf5-fftw-debug`, `feature_hdf5_parallel=true`), the two-rank TreePM
qualification test green under Parallel HDF5 (geometry freshness, pair
identity, OpenMP worker telemetry, startup-planner budget rejection), and the
compact dense-index / startup transient-admission unit gates registered and
passing. Qualification exposed and repaired nine fixture/build defects
(compile break `persistent_limit` capture in `src/parallel/distributed_memory.cpp`,
collective single-file per-rank output roots in the two-rank TreePM test,
time-cadence/catchup/red-pressure/budget-reject fixture drift, OpenMP-off
thread-team guards, and `chui` mode `100755`). Full report:
`docs/repair/p5q_integrated_p1_p4_qualification_20260925.md`.

The integrated MPI suite is **not release-ready on this host**: 76 residual
failures (of 308) are pre-existing — every cluster reproduces identically on
baseline `108abfe` in the same environment; zero P1–P4 regressions were found
in the suite. Dominant clusters: distributed IC reader (40), TreePM
split/pm-only consistency under FFTW (5), star-formation MPI split-scale
configs (6), DMO validation hang/digest failures (7), environment probes
(installed-package consumer, configure presets). `validation_convergence`
passes standalone (contention artifact only). CI equivalence cannot be
verified without `gh`/network. No config, schema, restart, or force-model
changes were made.

## P4 compact startup decomposition + shared source-memory estimate — 2026-09-24

Initial gravity-aware placement no longer materializes `DecompositionItem[N]`:
`applyInitialGravityAwareDecomposition` streams ≤64-byte compact SFC records
(dense `local_index`, precomputed keys, no stored coordinates or work
components) and plans with the shared `buildMortonSfcDecompositionFromCompact`
core; components are recomputed transiently in a pass-2 profiler accumulation.
The rich `buildMortonSfcDecomposition` remains a reference/test wrapper over
the same planner (config validation, total-order sort, and the dense-index
permutation contract are shared; bounded distributed cut samples belong to
runtime rebalance only — startup sorts its complete local population and cuts
locally). Before allocating any planner population, startup now reserves the
shared `parallel::estimateCompactStartupPlannerTransientBytes` transient live
set through the single `MemoryGovernor`, spanning every planner temporary
through ownership write-back; this admission is additional to, not a
replacement for, cut feasibility checks (startup still applies no
`max_rank_memory_bytes` ceiling). The compact planner core enforces
`{local_index}` as a permutation of `[0, N)` via an `-1` sentinel owner
(duplicate rejection plus full-coverage verification; `-1` cannot be a valid
MPI rank). Runtime rebalance and top-domain
seed admissions share `parallel::estimateRuntimeDecompositionSourceStorage`:
checked arithmetic with one gas-incidence condition, so DMO admits zero gas
estimate bytes, and seed admission adds caller-specific seed/leaf memory
instead of duplicated cell/patch terms.
`startupParticleMemoryBytes` stays the distinct startup per-entity weighting
capacity authority (`estimateParticleMemoryBytesForDecomposition` is the
source-view species table for storage admissions). New unit coverage (estimator-versus-storage consistency,
DMO zero-gas fields, rich-vs-compact plan equivalence across shapes/ranks/weight
modes, error-path message identity, contract validation, explicit-component
weighted-load authority) is registered in `test_parallel_distributed_memory`
and passes when compiled directly (g++ link + run, exit 0); the dense-index
guard and startup planner admission added by the P4 source-closure pass are
not yet covered — validation is deferred to P5. The standard
`cmake --preset cpu-only-debug` / `ctest --preset test-cpu-debug` floor was
blocked by environment permission rules this session; no production
qualification claim is made.

## Parallel-HDF5 / MPI diagnostics qualification closure — 2026-09-22

The normal small/moderate-rank MPI science product remains one ordinary
`snap_NNN.hdf5` written directly by distributed ownership through Parallel
HDF5, with transactional publication and an independent rank-local restart
topology. Build truth now distinguishes the HDF5 C API from the unused HDF5
C++ bindings and requires an actual compile/link probe of `H5Pset_fapl_mpio`
and `H5Pset_dxpl_mpio` before advertising `feature_hdf5_parallel=true`. The
`mpi-hdf5-fftw-{debug,release}` production presets fail configure when that
capability is absent; explicit serial-HDF5/sharded compatibility remains a
separate non-production path.

Distributed diagnostics now have explicit communicator-global semantics:
additive health counts and SFR bins are summed, boolean invariants use global
AND with failing-rank counts, angular-momentum vectors are summed component by
component before norms, quicklook fields are globally reduced, and memory
retains rank-local plus rank-sum/rank-max/imbalance truth. Only rank 0 publishes
shared diagnostic files after collective preparation succeeds. A scientifically
correct distributed power spectrum is intentionally deferred under MPI until a
global density/FFT contract exists; rank-local spectra are never averaged and
reported as global. Dependency-complete MPI/Parallel-HDF5/FFTW execution and
the real 64^3 three-rank first-light rerun remain qualification gates, not
claims made by this status entry.

## M2D coding status

The 2026-09-08 final-coding follow-up has focused CPU/source and HDF5 schema
passes for its ID, I/O-copy, and AMR active-index changes. Full M2D coding and
production acceptance are **not certified**: complete AMR geometry/ghost and
source/output metadata ownership, real MPI runtime, and whole-process envelope
evidence remain outstanding. The serial dispatcher and fail-closed incomplete
contracts remain mandatory. See `docs/repair/m2d_final_coding_closure_20260908.md`.

## M2D owner-lifetime continuation — 2026-09-09

The new authoritative source includes the prior M2D patch plus bounded retained source-cell staging, fixed-key AMR flux accumulation, contiguous admitted step-start ghost snapshots, and streamed distributed restart metadata/HDF5 writing/integrity hashing. See `docs/repair/m2d_owner_lifetime_continuation_20260909.md`. Focused CPU and HDF5 source/scientific/restart tests pass. Full stage-wide source, AMR, and I/O owner-lifetime contracts remain incomplete; this continuation is not a certification of M2D or of a 48 GiB workstation envelope. The dispatcher stays serial and incomplete tasks remain non-overlappable. Real MPI and FFTW configuration is blocked by missing development dependencies in the repair environment. Full build and package-completeness inventories are not yet accepted.

## DMO first-light correctness closure — 2026-09-16

The current repair closes four first-run DMO hazards: flat cosmology density
normalization is validated so `H(a=1)=H0`; standard GADGET/AREPO cosmological
stored velocities have an explicit `gadget_arepo_stored_peculiar` convention
with `v_peculiar=v_stored*sqrt(a)` while the legacy custom convention is
preserved; restart exact-equivalence covers authoritative particle drift
history; and invariant PM spectral operators no longer rebuild solely because
`scale_factor` changes. This is DMO first-light closure, not full-physics
scientific certification.

## DMO first-light runtime/I/O recovery — 2026-09-17

The current source repairs the failed config-driven first-light path: rung-zero
uses a collective physical timestep minimum before KDK construction;
`integrator_time_variable` resolves the authoritative endpoint; scale-factor
runs derive code time from FLRW and endpoint-clip the final step; periodic drift
and external IC wrapping share modulo semantics; monofonIC-compatible uint64
totals, extent-one scalar attributes, and checked zero-based IDs are accepted;
and new science snapshots use one `snapshots/` directory with stem-scoped
transactional completion markers. The native HDF5 science schema remains v6.
Focused CPU and HDF5 tests pass in this repair environment. MPI and FFTW-backed
production runtime acceptance remain dependency-blocked and are not promoted.

## Post-first-light reproducibility closure — 2026-09-18

The post-first-light cleanup closes three source-level reproducibility and I/O
defects without changing the accepted first-light numerical method. FL-016 now
propagates the authoritative `ModePolicy` periodic/open gravity geometry into
the distributed IC routing/validation contract instead of relying on an
obsolete validator call. FL-017 serializes finite normalized-configuration
doubles with a shortest round-trip-safe representation and repairs the shipped
32^3 first-light bridge/box constants; regression coverage reparses normalized
text, reproduces the frozen config hash, and re-runs IC-manifest validation.
FL-018 probes optional HDF5 attributes with `H5Aexists` before opening them, so
a legitimately absent `NumPart_Total_HighWord` is silent while a present
malformed attribute still fails closed. The root README is refreshed around
the demonstrated DMO first-light milestone and its scientific maturity boundary.

Focused CPU configuration-normalization and HDF5 IC-ingestion tests pass in
this repair environment, and the repository hygiene check passes after generated
build artifacts are removed. The dedicated config-driven DMO first-light smoke
executable also builds, but its execution exceeded the local command window and
is not reported as a pass. The external 32^3 monofonIC file is not part of this
source tree, so the real first-light run was not repeated here. The
HDF5+FFTW preset is **BLOCKED** by a missing FFTW3 development library, and MPI
runtime acceptance is **BLOCKED** because CMake cannot find the MPI C++
toolchain (`mpi-cxx` / `MPI_CXX`); no rank-equivalence result is promoted. The
previously demonstrated operational DMO first light therefore remains
established, while scientific production acceptance, dependency-complete MPI
rank equivalence, long-interval growth validation, power-spectrum validation,
and 512^3 qualification remain separate gates.

## Configuration policy

Simulation inputs, examples, release profiles, fixtures, and normalized copies
use lower-snake-case `.param.txt`. YAML and JSON are not accepted simulation
configuration formats. JSON remains valid for generated metadata and reports.
The authoritative decision is
`docs/architecture/adr_param_txt_configuration_format.md`.

## Supported paths in this snapshot

- C++20 CPU Debug and Release builds, with optional CMake-discovered OpenMP shared-memory execution.
- Adaptive global physical timestep selection on the scheduler-driven rung-zero
  reference workflow (`hierarchical_max_rung=0`); hierarchical local timesteps remain disabled.
- CPU TreePM/hydrodynamics/AMR and current subgrid modules at the validation
  levels documented by their module pages.
- HDF5-enabled canonical/multifile IC ingestion, science snapshots, and
  same-world-size restart continuation when built with HDF5.
- Snapshot schema `chui_science_snapshot_v6`, with explicit AREPO Format-3 export semantics, one-file Parallel-HDF5 MPI science snapshots when capability-probed, explicit legacy sharded compatibility, authoritative gas-cell rows,
  stable `gas_cell_id`, optional parent-particle identity, and owning-patch
  identity.
- `.param.txt` normalization to `normalized_config.param.txt`, provenance, and
  typed runtime capability emission.
- Production FOF candidate search uses periodic cell-linked spatial hashing; the
  direct all-pairs implementation is retained only as a small-N oracle.
- Production power-spectrum analysis uses FFTW when enabled or the built-in
  radix-2 3-D FFT on power-of-two meshes; direct DFT is a validation oracle.
- Installed CMake package/export support includes generated public build
  configuration headers and `CosmoSim::` imported targets.

## Provisional or unavailable capabilities

- Production hierarchical local timesteps (`hierarchical_max_rung > 0`) remain
  unsupported in the reference workflow; rung-zero adaptive global stepping is supported.
- Rank-count-changing restart and asynchronous output are unsupported.
- Distributed IC import is provisional when MPI+HDF5 are enabled and still
  requires its dependency-complete rank matrix.
- Scientifically provisional diagnostics require explicit opt-in. MPI run-health/light-science products use communicator-global reductions and single-publisher shared artifacts; the distributed power spectrum is explicitly unavailable until a correct global density/FFT path exists. The serial FFT-backed estimator remains scientifically provisional until the validation ladder is closed.
- Distributed FOF rank-boundary correctness has a provisional MPI root-merge
  path; root catalog assembly remains a scaling limit and is reported as such.
- No physical bound-subhalo finder is claimed; catalogs do not fabricate host
  halos as subhalos.
- Large-rank scaling, publication-grade cosmology validation, GPU production
  certification, calibrated AGN, element-resolved metals, and cross-rank or
  coarse-fine metal mixing are not claimed.
- Optional MPI, FFTW, CUDA, and Python gates are only valid when their
  dependencies are present; a disabled or unavailable dependency is not a pass.

## Acceptance commands for this repair

```bash
bash scripts/ci/check_repo_hygiene.sh
cmake --preset cpu-only-debug
cmake --build --preset build-cpu-debug
ctest --preset test-cpu-debug --output-on-failure
cmake --preset hdf5-debug
cmake --build --preset build-hdf5-debug
ctest --preset test-hdf5-debug --output-on-failure
cmake --preset cpu-only-release
cmake --build --preset build-cpu-release --target test_unit_assertions_enabled
ctest --test-dir build/cpu-only-release -R '^unit_assertions_enabled$' --output-on-failure
```

Focused HDF5 acceptance additionally covers IC metallicity, snapshot/restart
round trips, authoritative gas-cell row ordering, hydro restart equivalence,
the bounded runtime application smoke, and phase-3 power-spectrum validation.


### 2026-09-05 M2B sparse-AMR acceptance cleanup
Production AMR regrid remains governor-admitted, synchronization-safe, and
capacity-accounted as established by M2B/M2B-1. The remaining scaffold
`PatchHierarchy` retired-gas identity archive is now bounded to the most recent
derefinement transaction instead of growing across repeated refine/derefine
cycles. The MPI+HDF5 validation inventory now contains a genuine two-rank AMR
patch migration test that transfers patch/gas state together with pending reflux
and temporal-boundary history through the production bounded byte transport,
commits on the destination by stable identity, checkpoints/reloads the migrated
state, and verifies that the migration contract can continue after restart.
This source snapshot does not promote the MPI result unless that registered test
is actually executed on a dependency-complete host.

### 2026-08-09 core audit-lineage closure
The residual `src/core` integrity campaign closes the metadata/provenance escape gaps, introduces backward-compatible `provenance_v7` SHA-256 integrity, completes checked local-index narrowing, removes comparison sorting from active-set ordering via deterministic radix staging, and establishes measured scheduler/migration/memory-accounting envelopes. Previously closed P0 allocator/ownership/KDK/migration/timestep/profiler repairs remain regression constraints. MPI/CUDA runtime evidence is still environment-dependent and is not promoted without execution.

## 2026-09-06 M2D-1 memory scheduling closure status

The current source includes the focused M2D-1 repair for feasible hard-memory SFC partitioning, distributed cut refinement/progress, retained-capacity-aware batching, explicit task-admission ownership, and coalesced optional-diagnostic lifecycle. Focused CPU tests pass, including 86,016 exhaustive synthetic cut-feasibility cases. Full M2D acceptance remains provisional: real MPI+FFTW and broader scientific/topology validation are unavailable or unfinished, and complete major-task peak contracts are still required before nonserial production overlap. See `docs/repair/m2d1_memory_scheduling_closure_20260906.md`.

## M2D final admission repair — 2026-09-07

A focused repair now governs optional FFT diagnostics and their population-
scale validation scratch, preserves collective deferral/catch-up semantics and
adds required-health owner preflight. The source-level SFC repair remains
present. Full M2D acceptance is still provisional: remaining major-owner peak
contracts, complete CPU/HDF5 and MPI+FFTW validation, and measured full-process
resource/scaling evidence have not all been established. Independent M2E work
may proceed, but unrestricted full-physics concurrency is not certified.
See `docs/repair/m2d_final_admission_closure_20260907.md`.

## M2D acceptance-gates update — 2026-09-07

The post-final-admission source repair adds state-dependent major-owner memory
contracts and explicit completeness to the existing runtime registry. Gravity
reuses its conservative phase estimate; sources, hydro/AMR, and output/restart
publish known bounds without claiming unmodeled terms are safe. Production
remains serial and locally governed. The previous SFC and heavy-analysis
repairs remain present. **M2D is not yet fully acceptance-certified.** The
remaining complete owner models, distributed fault/scaling matrix, whole-process
memory evidence, and topology/scientific acceptance are tracked in
`docs/repair/m2d_acceptance_gates_20260907.md`. Independent M2E work may
proceed, but unrestricted full-physics concurrency and workstation-scale memory
certification remain prohibited. This dated update supersedes the older M2D
status only; the rest of this document's historical scope is unchanged.

## M2D coding closure continuation — 2026-09-07 (provisional)

The source now includes the verified M2D acceptance-gates changes, governed
retained-capacity population growth for source births, and additional SFC
collective-preparation fault handling/regressions. The existing numerical stage
order and accepted physics remain unchanged. Focused source validation is
recorded in `docs/repair/m2d_coding_closure_20260907.md`. This entry is not a
claim that every source/AMR/output allocation has a complete peak contract, or
that MPI/FFTW, whole-process memory, and topology acceptance have passed.
Unrestricted full-physics overlap and production memory certification remain
outside the accepted envelope pending those gates.

## M2D surgical closure pass — 2026-09-13 (provisional, not certified)

Focused source-level ownership repairs were applied on top of the prior dirty
worktree without resetting it: failure-atomic pending reflux with prevalidation
before canonical mutation, governed active-level row workspace with exact-count
coexistence admission and retained-capacity reuse, allocation-free contiguous
regrid ID-range checks with corrected coexisting scratch accounting, a
caller-owned governed stellar-evolution budget buffer used by production
(step-local, admitted before growth, moved not copied into commit), and a real
restart-readback preflight/admission path via `RestartReadPolicy::memory_governor`
with overflow and dimension-consistency rejection before allocation. Focused
regressions (`unit_m2d_gate1_flux_staging`, `unit_m2d_gate2_reflux_atomic`,
`unit_m2d_gate3_regrid`, `unit_m2d_gate4_evolution`, `unit_m2d_gate5_restart`)
and the related AMR/source/restart suites pass; HDF5 roundtrip and AMR
flux-register restart equivalence pass. Full M2D coding closure is NOT
certified: remote flux peer-staging production governance and workflow
duplicate reduction remain partial under the tight 1 GiB reference envelope,
owner contracts stay `complete=false`, the `integration_reference_workflow`
tight-envelope sweep admission and an MPI two-rank patch-migration scheduler
mismatch remain outstanding, and dependency-complete distributed runtime
acceptance remains pending. The dispatcher stays serial.

## 2026-09-21 first-light science-I/O closure status

The current source includes the 64^3 three-rank first-light production-closure repair: external zero-containing ParticleIDs are normalized source-wide and independent of storage order; distributed mass conservation uses consistent compensated local accumulation; science-output topology is typed and defaults to one ordinary HDF5 file for MPI only on a Parallel-HDF5 build; publication is transactional with exact distributed partition readback; final endpoint output is deduplicated; and the launcher can infer configured rank count through the authoritative C++ parser. Restart/checkpoint schema and same-topology rank-local continuation are unchanged. The fixed-count aggregated science backend remains reserved/unimplemented. This source snapshot must not be called MPI/Parallel-HDF5/FFTW production-qualified until the registered distributed matrix runs on a dependency-complete host.

## 2026-09-22 — 64^3 / 3-rank smoke defect closure status

The source now closes the three discrete smoke defects without changing TreePM, cosmological integration, snapshot schema v6, or restart schema. The Parallel-HDF5 capability flag is controlled only by an executed MPIO compile/link probe whose cached result is invalidated before each check. External zero-containing ParticleIDs use a typed source-set `IcExternalIdMapping` that survives distributed fragment assembly and broadcast; `warnings[]` is provenance text rather than semantic authority. The single-file publication preflight creates and validates the shared `snapshots/` directory on rank zero and coordinates failure before collective HDF5 creation, while committed output still fails closed.

This status is source closure, not a new claim that the full `z=24 -> 0` campaign or the exact original 64^3 zero-based IC has been requalified on every host. Those remain execution evidence gates and must use the unmodified original IC rather than an `_id1` workaround.

## P5-Q2 / M48-Q runtime-validation repair — 2026-10-02

A bounded repair pass has closed several confirmed P5-Q2 source/fixture defects while preserving the accepted P1-P4 and M48 representation architecture. TreePM LET geometry fallback is now a communicator-coherent decision: if any participating rank cannot safely publish authoritative top-domain geometry, all ranks use the conservative derived root frame for that force event and healthy ranks report `collective_peer_fallback`. Tied SFC intervals no longer collapse deterministically onto the first seed during geometry-only refit; seed leaf identities remain unchanged and a focused CPU regression preserves multiple tied leaves. Periodic TreePM split-scale validation now accepts floating-point-equal boundary values using a scale-aware epsilon guard while continuing to reject materially undersized split scales.

Several stale distributed fixtures were also corrected: distributed-IC logical collective counts are treated as communicator-global rather than summed again; PM routing requires global traffic rather than traffic on every rank; MPI transport fault/fragmentation fixtures no longer configure a byte ceiling smaller than mandatory protocol records; and collective output fixtures use a shared run root.

Repository hygiene, the full CPU Debug build, focused `unit_config_parser`, `unit_parallel_distributed_memory`, and `integration_pm_periodic_mode` tests pass. The attempted full CPU CTest inventory exposed pre-existing/current-tree failures outside this bounded closure (including uniform rung-zero append fixtures, stage-6 memory-report expectations, unique-ID fixture semantics, and governed analysis-memory expectations) before the command window expired; those failures are not reported as passes. Dependency-complete MPI/HDF5/FFTW qualification remains BLOCKED on this host because CMake cannot find `MPI_CXX` / `mpi-cxx`.

This pass does **not** close the periodic-seam compact top-domain geometry design, restart digest divergence diagnosis, MPI restart artifact qualification, P3 MPI+OpenMP force-equivalence matrix, event-by-event P2 telemetry sequence, or the HDF5 provider-family matrix. Repository readiness therefore remains **NOT READY** under the P5-Q2/M48-Q campaign acceptance criteria until those gates are closed and the MPI dependency-complete suite is executed.

### 2026-11-16 experimental source work (not qualified)

C04 now has an off-by-default, per-rank memory-governed independent CTU/PPM
shadow-hydro reference wired into fixed-grid and production AMR patch advances.
The exact AMR assurance collectively rejects mixed populated legacy/geometric
patches, and the snap span is limited to `2^35`. The supplied source and test
fixtures have **not been compiled or run**. The shadow remains restricted to
source-free stationary-background interior transport; full-physics coupled
shadow and narrow-patch multi-patch AMR references are not complete.
