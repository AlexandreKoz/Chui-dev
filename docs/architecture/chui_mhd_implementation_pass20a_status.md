# CHUI MHD — Pass 20A status: composition mode before the first forecast, private publication, cache and collective safety

Date: 2026-12-23. Base: `5e31baa` (the snapshot audited as Pass 20). On branch `claude/quirky-edison-n2qg8a`, awaiting review.
Scope: audit findings R20-01, R20-02 and R20-03. Nothing else of the audit is closed here.

Status vocabulary: **SOURCE** (implemented), **PASS / FAIL** (observed in a run), **NOT_RUN**, **OPEN**, **BLOCKED**,
**NOT_QUALIFIED**. No statement below is a scientific qualification.

## 1. Result per finding

| Finding | Source | Evidence | What stays open |
|---|---|---|---|
| R20-01 first forecast with the wrong closure/mode | SOURCE | PASS through the production `HydroAmrRuntime`, fresh and restarted, without a manual mode call (ungoverned) | The governed table + composition run is **BLOCKED** by MP02 (21A, then 21B) |
| R20-02 lease lifetimes, preparation votes, terminal faults | SOURCE | PASS on 1, 2 and 4 MPI ranks (injected local failures, mock terminal fault) | Untyped legacy MPI sites (§6); distributed production donor completion (20B) |
| R20-03 publication boundary and mu/T ownership | SOURCE | PASS: bitwise rollback, bitwise retry, cache re-derivation | `equilibrium_primordial` closure (21B); whole-step retry without a hierarchical force endpoint (F8, unchanged, fails closed) |

M07-09 and M07-10 are **not** closed by this pass: their production route is still blocked by MP02 on one rank and
refused on several.

## 2. R20-01 — one agreed mode at the earliest entry

**Defect.** The only production call of `setCompositionTransport` was inside the hydro update. The first timestep
candidate, and the first one after a restart, could sample a temperature-dependent table with the reference
mu = 0.59 on a stepper without closure lanes. On a restart the composition itself did not exist yet: it was still in
the checkpointed module block.

**Change.**

| File / function | Change | Why |
|---|---|---|
| `mhd_runtime_bridge.cpp` `prepareCompositionMode` (new, collective) | Called first in `ensureMagneticState`, which every forecast, advance and restart path enters. Active composition is the maximum over ranks | One entry, one answer, including ranks without gas |
| `applyCompositionMode` | Closure weights, lane flag, model mu and rate operator are built in a private candidate under the lease `mhd_runtime.composition_mode`; one vote; `noexcept` publication. Unchanged mode builds nothing | No allocation between a vote and the next MPI operation; no rebuild per interval |
| `requireCompositionRows` | Refuses in that vote: gas rows without a sidecar while another rank has one, misaligned rows, foreign layout, and table coefficients of a Part-2 run without any composition | No default mu for an active stored species |
| `hydro_amr_runtime.cpp` `prepareGasComposition`, `initializeMagneticState` | A fresh run creates its composition, a restart restores it, both voted, **before** the magnetic state is bound | The first forecast sees the run's composition |
| `loadAttempt` (replaces `loadGas`) | Gas load, options and missing-hook check share one vote | A rank cannot enter an attempt its peers refuse |

The refusals of `equilibrium_primordial` + table and of table + composition on several ranks are kept and now happen
before any seed, bind or exchange.

**Units.** The table is sampled at physical cgs log10 rho, T and B, with rho_phys = rho_c/a^3, p_phys = p_c/a^3,
B_phys = B_c/a^2, T = p_phys/(n_phys k_B) and mu_mp = mu_amu m_u/m_p. None of these relations changed.

**Discriminating test.** Neutral helium-rich gas has mu about 2.3 amu. A table whose temperature axis covers only
mu in [1.8, 2.8] must accept the first forecast; one that covers only [0.5, 0.7] must refuse it.

## 3. R20-02 — leases, private failures, terminal faults

**Lease before storage, storage freed before its lease.**

| Buffer | Before | Now |
|---|---|---|
| Accepted mass (`runPostIdealComposition`) | Old lease released while the old vector lived; a refused growth left it uncharged | Old buffer freed, then its lease; the replacement is admitted, then allocated; actual capacity checked |
| Neighbour caches | `clear()` kept outer capacity after the lease was gone | Exact counts; retained lease shrunk to capacity; the wire image has its own transient lease |
| Stage accumulator (`mhd_composition_attempt.cpp`) | `flux` declared before its reservation; capacity checked before the deferred allocations; estimate of six records per cell | Reservation declared first; bound = delta + exact records, remote donors, corrections and scratch (`compositionTransferStorageBytes`); checked **after** preparation; dead buffers freed and lease shrunk |
| Mode storage | Unleased | §2 |

- **Sparse activation.** Growing the C+/CO row capacity happens before acceptance. If the attempt is rejected later,
  the values are bitwise those of the start, but the capacity stays and stays charged to the process baseline. It is
  not rolled back, and no exact baseline is claimed.
- **Votes.** The attempt owner and its callbacks are built and agreed before the bridge's next collective. The star
  formation report lease is committed inside its vote (`source_runtime.cpp`), not after it.
- **Terminal faults.** `core::TerminalCommunicatorFault` is the base of `parallel::MpiCommunicatorFault`. The
  stepper's `agree()` and `advance()`, the bridge, the attempt hooks and `HydroAmrRuntime` pass it through unvoted;
  the coordinator catches only `StageTransactionRejected`. Scalar reductions, the bounded transport and the
  composition exchange now throw this type. There is no recovery from the loss of a rank, and none is claimed.
- **Diagnostics.** The stepper decides about a retry by vote before it builds any text, and every rank reports the
  voted error code.

## 4. R20-03 — prepare, accept, publish

**Order inside one interval.**

1. D/H/I/H/D and the private SSPRK2 composition (M_new = M^n + D_A/2 + D_B, stage-B donors M^n + D_A). Unchanged.
2. `preparePublication`, installed as the stepper's new `pre_accept_stage`: boundary budget into locals, prepared
   composition present, every published gas value checked (`validateMhdGasPublication`), lane alignment, one vote, then
   the normative divergence of the candidate faces. Any failure rejects the attempt on every rank with the exact
   rollback.
3. The stepper accepts.
4. `publishAcceptedInterval` (`noexcept`): gas, composition, metal mirror, mu, then T and P, then divergence and
   telemetry. It allocates nothing and votes on nothing.
5. Profiler counters. A failure there is a counted dropped diagnostic, not a stage error.

Before this pass the normative divergence and the gas store ran after the stepper had already kept the new faces, so a
refusal there left new faces with old gas.

**Retry scope.** A rejected attempt can be repeated on the same bridge and reproduces a clean run bitwise. That is not a
whole-step retry: with gas and no hierarchical force endpoint the scheduler still stops with an explicit error (F8).
Gravity and source terms are not rolled back by this pass and no such claim is made.

**mu and T.** There is still no authoritative mu. The cache and the temperature mirror are functions of the committed
lanes:

| Event | Who re-derives, and when |
|---|---|
| MHD interval | `publishAcceptedInterval`, before T |
| Fixed-grid and AMR composition commits, final distributed stage | `refreshCommittedCompositionCaches`: mu, T, metals (T lagged by one sweep before) |
| Source feedback, star formation, chemistry, dust | the refresh policy names the closure (`GasThermodynamicRefreshPolicy::mean_molecular_weight`) |
| Element diffusion | directly after its commit |
| Migration (three call sites in `time_coordinator.cpp`), automatic regrid, restart | `GasCompositionCacheGuard`: scans only after a layout generation change, re-derives only unknown (NaN) rows |

One definition of T is left, `hydro::gasTemperatureFactor`. No lane, dataset or schema was added.

**Strict sampling.** `CompositionParticleClosure::sample` reports a defect instead of a value for: layout or shape
mismatch, any non-finite carried lane, negative lanes, a chemistry tag other than 0/1, H/He nuclei in the species that
disagree with the element lanes by more than 1e-2 of M_c, negative or non-finite electron content, M_c <= 0, P <= 0.
The only tolerated negative is transport round-off inside the commit's own clip band, evaluated as the zero the commit
publishes. The commit's row normalization scales M_c and P alike, so mu is the same before and after it.
`scaleRow` [0,1], the bounded normalization and the strict discrepancy refusal are unchanged.

**Equilibrium closure: refusal kept.** The root solve in `thermochemistry.cpp` needs density, internal energy, H, He and
metal content, redshift, the UV background with shielding, and the dust and interstellar field terms. The stepper's
closure lanes and ghosts carry only P and M_c, so a stage-consistent T(u) needs new ghost inputs, their MP02/MP03 cost
and a checked bracket and residual at every stage. That belongs to 21B, after 21A.

## 5. Persistence, ownership, reproducibility

- **Schema.** Checkpoint v25–v28, science v6/v7, `.param.txt` and the composition module block are unchanged.
- **Authorities.** Unchanged. `runtime_truth_map.md` gains the mu cache, the T mirror, the mode and the publication plan.
- **Memory limits.** 512 B per active cell (MP02), 64 MiB per rank (MP03), the host limit and the I/O staging limit are
  unchanged, and no fixture bypasses an admission and calls it production evidence.
- **Results change** for:
  - restarted, migrated and regridded Part-2 runs: mu and T of recreated rows (fallbacks 0.59 / 1.22 before);
  - AMR runs with composition: the T mirror no longer lags;
  - fixed-grid runs with composition: last-bit differences in T from the single formula;
  - MHD runs with Part-2 physics: composition exists before the first timestep, so it is in the step-0 output;
  - stored-species chemistry commits: the mu cache comes from the closure of the committed lanes.
- Runs without composition, and constant-coefficient runs without composition, are unchanged.

## 6. Known limits and exact dependencies

- **BLOCKED (21A).** Governed table + composition exceeds MP02 on the 16^3 fixture (3,069,824 B requested, 2,097,152 B
  allowed). Ideal MHD + composition is admitted for one 48^3 leaf and refused at 16^3, 32^3 and 40^3, and for two
  48^3 leaves.
- **OPEN (20B).** The distributed donor completion of `HydroAmrRuntime` is not bounded and has no fixture inside an MHD
  interval. The MPI tests use a reference completion written in the test, so they are evidence for the transaction and
  the stage algebra, not for that exchange. Constant coefficients + composition on several ranks stays admitted in
  production with that gap.
- **OPEN (21B).** Table + composition on several ranks; equilibrium closure; production AMR, sparse and restart cases;
  the first forecast through the whole `TimeCoordinator` under real admission.
- **OPEN (23).** Legacy hydro, AMR and PM exchanges (`distributed_memory_amr.cpp`, `distributed_memory_hydro.cpp`,
  `distributed_memory.cpp`) still throw untyped errors on an MPI failure, so a peer can vote after them.
- **OPEN (minor).**
  - A memory refusal inside an attempt vote reaches the scheduler as `kInvalidState`, because the vote carries text
    only. Both kinds end the step the same way.
  - `requireRowMap` builds an unleased set per call; the initial and the restored composition storage is not admitted
    by the governor. Both predate this pass.
- **NOT_RUN.** The full CTest suite (owner's decision), other presets except as listed in §8, GPU, real tables, long runs.
- **NOT_QUALIFIED.** N05, N06, MP02, MP03, MP06.

## 7. Public interface (additive unless stated)

| Header | Change | Migration |
|---|---|---|
| `core/terminal_fault.hpp` | new: `TerminalCommunicatorFault`, `isTerminalCommunicatorFault`, `rethrowTerminalCommunicatorFault` | Code that votes over local failures should rethrow it first |
| `parallel/distributed_memory.hpp` | `MpiCommunicatorFault` derives from it | none, still a `std::runtime_error` |
| `mhd/mhd_level_stepper.hpp` | `MhdLevelAdvanceOptions::pre_accept_stage`; the final rejection carries the voted code on every rank | none if unused |
| `mhd/mhd_runtime_adapter.hpp` | `validateMhdGasPublication`, `publishValidatedMhdGas` | `storeMhdGasToState` is both in sequence |
| `hydro/gas_thermodynamic_refresh.hpp` | `GasMeanMolecularWeightClosure`, policy field `mean_molecular_weight`, `gasTemperatureFactor`, `refreshGasTemperatureMirror` | null closure keeps the old behaviour |
| `physics/composition_particle_closure.hpp` | `CompositionParticleDefect`; stricter `sample()` | rows that were accepted with malformed lanes are now refused |
| `physics/composition_transport.hpp` | `ownedCapacityBytes()` counts every buffer; release and size helpers | callers that compared it with records + delta must admit the rest |
| `workflows/hydro_amr_runtime.hpp` | virtual `rederiveGasCompositionCaches` (default: nothing) | none |

## 8. Tests and results

Preset `mpi-hdf5-fftw-debug` (GCC 13, Open MPI 4.1.6, parallel HDF5), one OpenMP thread, 4 cores, run as root with the
Open MPI overrides and oversubscription enabled.

**Results on the final tree.**

| Run | Result |
|---|---|
| Baseline `5e31baa`, 51 focused tests | 50 PASS, 1 Skipped (`integration_mhd_composition_production_path`, exit 77, MP02) |
| This tree, the same 51 tests (two of them extended by this pass) | the same 50 PASS, the same 1 Skipped |
| New CTest names (6) | PASS |
| Related tests, no baseline run (39): sources, dust, diffusion, regrid, restart, governed all-to-all, reference workflow, MHD references | PASS |
| `integration_source_package_completeness` | PASS after installing `rsync`; failed before because the command was missing |
| `integration_core_dependency_direction` | PASS |
| Build of every target of the preset | no error, no warning |
| Preset `cpu-only-debug`, 10 focused targets built | 9 PASS; the composition transaction test is Skipped (needs HDF5) |
| `check_repo_hygiene.sh` | PASS on a clean export of the working tree; in place it reports the git-ignored `build/` and `integration_outputs/` |

Rank counts: serial, 2 and 4 ranks (3 in the inherited gravity and collective-safety tests). There is no FAIL, and
nothing was compared with an older failure list. The full CTest suite of the preset (469 tests) is NOT_RUN.

**Commands.**

```bash
cmake --preset mpi-hdf5-fftw-debug
```

```bash
cmake --build --preset build-mpi-hdf5-fftw-debug
```

```bash
OMP_NUM_THREADS=1 OMPI_MCA_rmaps_base_oversubscribe=1 ctest --test-dir build/mpi-hdf5-fftw-debug -j4 --output-on-failure -R "composition|particle_closure|gas_publication|mhd_(level_stepper|production_lifecycle|hierarchy|amr_mpi|state|memory)|hydro_shadow|thermo|regrid|amr_history|migration_failure|collective_safety|star_formation|effective_ism|gravity_gas|rmhd|gas_composition"
```

The session ran exact name lists. The last command selects all baseline and new names, plus 12 tests that were not run.
The governed transaction test takes about 70 s, the four-rank stepper test about two minutes.

**What the new tests cover.**

| Test | Covers |
|---|---|
| `integration_mhd_composition_transaction` | mode agreed without a manual call; unchanged mode allocates nothing (allocation hook); first forecast and restart through `HydroAmrRuntime` with the discriminating tables; MP02 refusal asserted; stage A, stage B, closure, publication and missing-hook failures; attempt leases; sparse growth after a later rejection; table lane |
| `..._mpi_np2`, `..._mpi_np4` | the same failures on one rank only, a rank without gas, a rank without its sidecar, table refusal before seeding, terminal-fault typing |
| `..._governed` | governed ideal MHD + composition; refused growth of the live accepted-mass buffer with exact accounting |
| `integration_mhd_particle_closure_lane` (extended) | terminal fault at a sweep of the communication calls and inside both owner stages: no later transport call; pre-accept refusal on one of two ranks |
| `unit_mhd_gas_publication` | published values; every refusal before any write |
| `unit_gas_composition_cache` | mu before T; migration repack; restart; unresolved rows stay unknown |
| `unit_composition_particle_closure` (extended) | mixed hybrid/detailed rows against an independent particle census; every sampling defect; the clip band |

**Mutation check.** In a scratch copy each of these was removed in turn, and at least one new test failed each time: the
unvoted rethrow in `agree()`, the per-row publication check, the mode preparation in `ensureMagneticState`, the cache
guard. The first two escaped the first version of the tests and led to `unit_mhd_gas_publication` and the owner-stage
fault cases.

## 9. Files

- **New source:** `include/cosmosim/core/terminal_fault.hpp`, `src/workflows/internal/gas_composition_cache.{hpp,cpp}`.
- **Changed source:**
  - `src/workflows/internal/mhd_runtime_bridge.{hpp,cpp}`, `src/workflows/internal/mhd_composition_attempt.{hpp,cpp}`
  - `src/workflows/hydro_amr_runtime.cpp`, `src/workflows/source_runtime.cpp`, `src/workflows/time_coordinator.cpp`
  - `src/mhd/mhd_level_stepper.cpp`, `src/mhd/mhd_runtime_adapter.cpp`, `src/hydro/gas_thermodynamic_refresh.cpp`
  - `src/physics/composition_particle_closure.cpp`, `composition_transport.cpp`, `baryonic_source_stage.cpp`
  - `src/parallel/distributed_memory_mpi.cpp`, `distributed_memory_transport.cpp`, `composition_exchange.cpp`
  - the public headers of §7
- **New tests:** `tests/integration/test_mhd_composition_transaction_mpi.cpp`, `tests/unit/test_gas_composition_cache.cpp`,
  `tests/unit/mhd/test_mhd_gas_publication.cpp`, `tests/support/mhd_composition_fixture.hpp` (extracted from the
  production-path test; its assertions are unchanged).
- **Changed tests:** `test_mhd_particle_closure_lane.cpp`, `test_composition_particle_closure.cpp`,
  `test_mhd_composition_production_path.cpp` (the manual mode call is gone; the mode is asserted instead).
- **Build and docs:** `CMakeLists.txt`, `tools/ctx/doc_routes.json`, `runtime_truth_map.md`, `decision_log.md`,
  `restart_checkpointing.md`, `validation_plan.md`, `repair_state_recap.md`, `repair_open_issues.md`.
