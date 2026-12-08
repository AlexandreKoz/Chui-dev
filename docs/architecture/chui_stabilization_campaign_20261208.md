# CHUÍ emergency integration and build-recovery campaign — 2026-12-08

Branch `claude/eloquent-ride-sv41yv`, baseline `4b98262` (merge of PR #158).

> Final ledger. Commit list in section 17; the ledger commit itself follows the last listed commit.
Session mode: **Repair**. Toolchain: GCC 13.3, CMake 3.28, Ninja; OpenMPI 3.1,
HDF5 1.10.10 (serial and OpenMPI-parallel packages), FFTW 3 (+MPI), 4 cores.
Unlike the recent "static, NOT RUN" passes, every result below was compiled and
executed in this environment. Raw machine-readable artifacts (CTest JUnit XML,
build logs, warning inventory) are listed in section 9.

Status vocabulary: *Implemented* (source exists) · *Build verified* (compiles
and links) · *Component verified* (unit tests ran and passed) · *Integration
verified* (integration tests ran and passed) · *Scientifically validated*
(benchmark meets predefined acceptance criteria) · *Unverified*.

## 1. Executive summary

- At `4b98262` **no configuration compiled.** 10 compile-defect clusters (B1–B10)
  and 1 MPI include-order cluster (M1) broke CPU, HDF5 and MPI builds alike.
- All are repaired. CPU-only Debug, HDF5 Debug, CPU-only Release, HDF5 Release
  and MPI + Parallel-HDF5 + FFTW Debug are **Build verified** at the campaign head.
- CPU Debug tests went from not runnable to **190/236 pass** (46 fail, 3 of them skips
  counted separately in section 8). The MPI Debug suite rose from 326/428 to the
  figure in section 8.
- Root cause of the breakage: the CI hygiene job, which every build/test job
  `needs:`, had been red on two tracked files. All downstream jobs were therefore
  skipped, so merges never ran a compiler. That is fixed (`78d8915`), and CI now also
  builds Release and the serial-HDF5 MPI surface and runs ASan/UBSan (`fd24258`).
- An MPI correctness defect was found and fixed: rank-local early returns
  before collective failure votes in TreePM desynchronized the collective
  sequence (`d6abaae`). That is the root of the `MPI_ERR_TRUNCATE`
  and `pm_sync_stage` consensus failures.
- No test, assertion, tolerance or physics module was disabled or weakened. One
  test (MHD lifecycle) now reports SKIP in non-HDF5 builds, because production
  refuses MHD there by contract.

## 2. Initial repository state

`cmake --build` failed in every preset. Representative first errors:
`mhd_state.hpp` `unique_ptr::operator[]`; `config_rt_bh_agn.cpp` "case label not
within a switch"; `config.cpp` `NormalizedConfigStream` → `std::ostream&`;
`simulation_state_species.cpp` `AlignedVector` vs `std::vector`; `span::at`;
missing `k_chemistry_tag_*`, `PhysicsConfig`, `floors`, `m_config`; stale test
sources; MPI tests that evaluated `COSMOSIM_ENABLE_MPI` before including
`build_config.hpp` (skipping `<mpi.h>` while calling `MPI_Init`).

## 3. Root-cause analysis

1. **Gate failure, not one bad patch.** `scripts/ci/check_repo_hygiene.sh` rejected
   `docs/research/shai_hulud/…_2026-11-16(1).zip` (unsafe filename) and
   `configs/extended_physics/synthetic_eight_station_layout.txt` (not a `.param.txt`).
   The job therefore failed, and `build_test_matrix`, `infrastructure_gates`,
   `core_strict_warnings` etc. never ran. Several large source passes were also
   explicitly "static, NOT RUN" (`docs/repair_state_recap.md`), and 14 commits
   dated 2026-11-04 carried `[skip ci]`. Among them are both sides of the
   adaptive-chemistry conflict in section 13.
2. **Partial API migrations.** Examples: the 64-byte `AlignedVector` storage
   migration and the `MhdDoubleArray` aligned owner; `NormalizedConfigStream`
   replacing `std::ostream`; `PhysicsConfig` routing for BH floors. Consumers and
   tests were not all migrated.
3. **Merge damage**, e.g. a stray `}` closing a `switch`, or a struct inserted
   between `[[nodiscard]]` and its function.
4. **Feature-macro contract undefined.** Generated `build_config.hpp` is the only
   definition site, but nothing required including it before `#if COSMOSIM_*`.
   Eight TUs silently compiled the disabled branch, including
   `src/core/cuda_runtime.cpp`, which would always report "no CUDA".
5. **Rank-local control flow ahead of collectives** in TreePM (section 6).

## 4. Defect inventory

| ID | Defect | Class | New/known | Fix |
|---|---|---|---|---|
| B1 | `MhdDoubleArray::operator[]` on `unique_ptr`; `resize()` recursed infinitely | production | new | `659cb65` |
| B2 | stray `}` ended the AGN jet `switch` | production (merge damage) | new | `be12c7d` |
| B3 | `NormalizedConfigStream` passed as `std::ostream&` | production (partial migration) | new | `be12c7d` |
| B4 | `AlignedVector` vs `std::vector` lambda; `span::at`; missing includes/decls; `floors`; `m_config` | production | new | `4e16a5c` |
| B5 | stale tests/bench (escapes, APIs, constants) | obsolete test interface | new | `dbfb7b6` |
| M1 | 27 TUs tested feature macros before `build_config.hpp` (8 compiled the wrong branch) | production + test | new | `6f397f3` + check script |
| M2 | `mpi-serial-hdf5-fftw-debug` silently selected Parallel HDF5 | build configuration | new | `f9877da` |
| B6 | isolated-gravity decks/tests missing `treepm_enable_window_deconvolution=false` | obsolete test interface | new | `05dbadb` |
| B7 | implicit cooling rejected a floor-bounded root | production | new | `a65496b` |
| B8 | AMR ghost source set omitted descriptor-named donor patches | production | new | `5e664ef` |
| B9 | standalone AMR tests never declared the hierarchy domain (P1-55-02) | test infrastructure | new | `c933764`, `ee135bd` |
| B10 | parallel-HDF5 consumers lacked MPI usage requirements (`mpi.h` not found); Voigt test literal | build / test | new | `2950682` |
| S1 | Chabrier IMF integrated across the 1 M☉ kink with one Simpson rule | numerical | new | `70c089e` |
| S2 | stage-dispatch test predated the Strang source split | obsolete test interface | new | `39eac81` |
| S3 | cosmic-time inverse lost precision via `exp(ln a0 + x)` | numerical | new | `d08d227` |
| CI1 | hygiene gate red → all CI build/test jobs skipped | CI | new | `78d8915` |
| P1 | TreePM refit and scratch admission skipped collectives on rank-local predicates | production (MPI) | new | `d6abaae` |
| W1–W4 | `[[nodiscard]]` lost by merge, `noexcept` throw → terminate, unchecked `to_chars`, unused `[[nodiscard]]` result | production | new | `d61ee3a` |
| T1 | MHD lifecycle test failed instead of SKIP in non-HDF5 builds | test infrastructure | new | `2fc8ede` |

## 5. Files modified and justification

See `git show --stat <commit>` for each commit in section 17. Every change is the
minimum needed for the defect in its row of section 4. Production files touched:
`include/cosmosim/mhd/mhd_state.hpp`, `src/mhd/mhd_state.cpp`,
`src/core/config_rt_bh_agn.cpp`, `src/core/config.cpp`,
`src/core/internal/normalized_config_stream.hpp` (new; class moved, not
changed), `src/core/internal/config_extended_physics*.{hpp,cpp}`,
`src/core/simulation_state_species.cpp`, `src/hydro/hydro_shadow_reference.cpp`,
`src/physics/baryon_composition.cpp`,
`include/cosmosim/physics/black_hole/bh_engine.hpp`,
`src/physics/black_hole/bh_engine.cpp`, `src/workflows/internal/rt_bh_agn_bridge.hpp`,
`src/workflows/source_runtime.cpp`, 27 feature-macro include sites,
`src/physics/cooling_heating.cpp`, `src/amr/amr_hydro_orchestrator.cpp`,
`src/physics/stellar_population.cpp`, `src/core/cosmology.cpp`,
`src/workflows/gravity_runtime.cpp`, `include/cosmosim/io/mhd_restart_state.hpp`,
`src/core/gas_composition_sidecar.cpp`, `src/physics/thermochemistry_operator.cpp`,
`CMakeLists.txt`, `CMakePresets.json`. Data/governance:
`resources/instruments/synthetic_eight_station_layout.txt` (moved), the dossier
zip rename, and three `.param.txt` decks (`[numerics]` window deconvolution).

## 6. Architectural and numerical implications

- **Physics semantics unchanged except** in these numerical corrections:
  - S1: the IMF normalization and the number/mass integrals change by ~1e-5 relative.
  - S3: the cosmic-time inverse is now accurate to round-off.
  - B7: the implicit cooling step now accepts a floor-bounded root that it
    previously refused. This is the bound-constrained solution of the same
    backward-Euler equation.
  - B8: ghost cells sourced from donor patches named by descriptors are now filled
    from those patches, which is the documented fill contract.
  Each correction is backed by its test.
- **P1 (MPI).** One 8-byte `MPI_Allreduce` now precedes each of two TreePM
  phases on multi-rank runs. Non-MPI and single-rank paths make identical
  decisions. Leaf bounds and scratch contents are unchanged, so results are
  bitwise identical wherever the old code did not desynchronize.
  Reproducibility: no change to deterministic ordering.
- **Feature-macro contract** (new, enforced by
  `scripts/ci/check_feature_macro_includes.py` via the hygiene script): every file
  that tests `COSMOSIM_ENABLE_*`, `COSMOSIM_HAVE_*` or `COSMOSIM_HDF5_PARALLEL` must
  `#include "cosmosim/core/build_config.hpp"` directly, before the test.
- **Build option** `COSMOSIM_SELECT_SERIAL_HDF5` (CMake only, not a simulation
  config key) is documented in `docs/build_instructions.md`. Production MPI
  presets are unchanged.
- No snapshot, restart or provenance schema change. No `.param.txt` key added or
  renamed. The three reference decks and the HI-cube deck changed values only:
  an explicit `[numerics]` flag that their validated semantics already required,
  and a data path.

## 7. Before/after compilation

| Configuration | Before (`4b98262`) | After (campaign head) |
|---|---|---|
| cpu-only-debug | FAIL (B1–B5) | Build verified |
| hdf5-debug | FAIL | Build verified |
| cpu-only-release | FAIL | Build verified |
| HDF5 Release (`cpu-only-release` + `-DCOSMOSIM_ENABLE_HDF5=ON`; no preset exists) | FAIL | Build verified (791/791) |
| mpi-hdf5-fftw-debug | FAIL (+ M1, B10) | Build verified |
| mpi-serial-hdf5-fftw-debug | FAIL; also selected Parallel HDF5 | Build verified with serial HDF5 (`h5cc`, `feature_hdf5_parallel=false`) |

## 8. Build matrix and test results

Builds: GCC 13.3, Ninja, 4 cores. "Warnings" counts unique warning sites before
`d61ee3a`; after it, only the GCC false positive remains (Release builds).
OpenMP is enabled (`feature_openmp=true`) in every configuration below, so the
OpenMP build is covered by each of them.

| Configuration | Configure | Build | Unique warning sites | Tests |
|---|---|---|---|---|
| cpu-only-debug | OK | OK (380 steps incremental at head) | 7 → 0 | 190 pass / 46 not passing of 236 (incl. 3 SKIP) |
| hdf5-debug | OK | OK | 7 → 0 | covered by the HDF5 Release and MPI+HDF5 runs; not rerun at head |
| cpu-only-release | OK | OK | 9 → 1 (false positive) | not run separately (CI job added) |
| HDF5 Release (no preset) | OK | OK, 791/791 | 9 → 1 | 207 pass / 46 not passing of 253 |
| mpi-hdf5-fftw-debug (Parallel HDF5, FFTW-MPI, OpenMPI 3.1) | OK | OK | 7 → 0 | **337 pass / 91 not passing of 428** (before this round: 326/99) |
| mpi-serial-hdf5-fftw-debug (serial HDF5 via `h5cc`) | OK, `feature_hdf5_parallel=false` | OK, 847/847, 0 warnings | 0 | snapshot/restart subset: 9/9 pass (`snapshot_set_mpi_{2,3,4,8}_rank`, `parallel_two_rank_restart`, `restart_checkpoint_roundtrip`, `snapshot_hdf5_schema`, `unit_parallel_distributed_memory`, `tree_pm_coupling_periodic_mpi_two_rank`); full suite not run |
| asan-debug (ASan+UBSan) | OK | OK | 0 | unit label: 113 pass / 26 fail of 139 (all shared with cpu-only-debug) |
| cuda-*, mpi-cuda-* | not possible (no CUDA toolkit) | — | — | Unverified |

**M4: MPI runtime by rank count** (mpi-hdf5-fftw-debug, single host,
oversubscribed, bounded CTest timeouts of 120–600 s, every job terminated):

| Ranks | Representative passing tests | Notes |
|---|---|---|
| 1 | serial suite under the MPI build; release smoke decks via `mpiexec -n 1` | smoke datasets bitwise reproducible |
| 2 | `integration_reference_workflow_distributed_treepm_mpi_two_rank` (fixed), `integration_runtime_app_mpi_treepm_smoke_two_rank`, `integration_chui_launcher_mpi_runtime_two_rank`, `validation_phase2_mpi_gravity_two_rank` | the TreePM desynchronization (`d6abaae`) was the dominant 2-rank failure |
| 3 | `validation_phase2_mpi_gravity_three_rank` (fixed) | IC-reader 3-rank tests: counter +1 (section 13) |
| 4 | `validation_phase2_mpi_gravity_four_rank` (fixed) | IC-reader 4-rank tests: counter +1 |
| 8 | `integration_tree_pm_coupling_periodic_mpi_eight_rank`, `integration_pm_slab_halo_exchange_mpi_eight_rank`, `integration_snapshot_set_mpi_8_rank`, `integration_distributed_ic_reader_{type_policy,scaling}_mpi_8_rank` | `validation_phase2_mpi_gravity_eight_rank` fails: gas-cell payload with `preserve_gas_cell_state` |

Rank equivalence: `integration_tree_pm_coupling_periodic_mpi_{two,three,four,eight}_rank` and the gravity validation at 2, 3 and 4 ranks pass their built-in
cross-rank-count acceptance checks. `integration_star_formation_one_vs_two_rank_equivalence`
fails before stepping (leaf-tiling contract), so 1-vs-2-rank star-formation
equivalence is **Unverified**.

Before the campaign: 0 tests runnable in any configuration (no build).


## 9. Machine-readable artifacts

Session scratch (not committed; regenerate with the listed commands):
`ctest-cpu-head.xml` (`ctest --output-junit`, cpu-only-debug),
`ctest-mpi-head.xml` (mpi-hdf5-fftw-debug), `ctest-hdf5-release.xml`,
`warning-inventory.json` (unique warning sites per build log),
`cpu-head-failures.json` (first failure signature per test), plus build logs.
In CI, the same artifacts are uploaded by `build_test_matrix`,
`release_and_serial_hdf5_builds` and `sanitizers`.

## 10. Compiler warnings

The apparent 33–45 warnings per build are **9 unique sites**, repeated across translation units.

| Site | Flag | Disposition |
|---|---|---|
| `include/cosmosim/io/mhd_restart_state.hpp:94` | `-Wattributes` | **defect**: `[[nodiscard]]` stranded by merge; fixed `d61ee3a` |
| `src/core/gas_composition_sidecar.cpp:200,207,226,238,260` | `-Wunused-result` | bounds check called for its throw; made explicit `(void)`; `d61ee3a` |
| `src/mhd/mhd_state.cpp:19` | `-Wterminate` | **defect**: throw inside `noexcept` → `std::terminate`; fixed `d61ee3a` |
| `src/physics/thermochemistry_operator.cpp:473` (Release) | `-Wstringop-overflow` | **latent defect**: unchecked `to_chars`; fixed `d61ee3a` |
| `src/radiation/radiation_causal_transport.cpp:126` via `stl_algobase.h:437` (Release) | `-Wstringop-overflow` | GCC 13 false positive on `vector<byte>::insert`; no change |

## 11. Sanitizers

`asan-debug` preset (`-fsanitize=address,undefined`, benchmarks off). It compiled
and linked with 0 failures. The unit label (139 tests) was run with
`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1` and
`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`.

- AddressSanitizer: **one finding.** `unit_memory_governor` requested
  `0xffffffffffffffff` bytes because `GovernedScratchArena` compared against
  `SIZE_MAX`, a bound that never fires on LP64. Fixed in `9c5cd00` by rejecting
  sizes above `PTRDIFF_MAX` with `std::length_error`; the test now passes under ASan.
- UndefinedBehaviorSanitizer: **0 runtime errors** across all unit tests.
- LeakSanitizer: **0 leak reports.** It ran inside ASan (`detect_leaks=1`), so this
  is not a separate configuration.
- The other unit-test failures under ASan are the same as in cpu-only-debug.
  None is sanitizer-specific: 112/139 passed before the fix, 113/139 after.
- Not run: ASan/UBSan over the integration and validation labels (time),
  ThreadSanitizer (needs a TSan-instrumented libgomp; it must not be combined with
  ASan), and sanitizers on the MPI build.


## 12. Scientific smoke tests

Harness `build/mpi-hdf5-fftw-debug/cosmosim_harness` (FFTW + Parallel HDF5), 1 rank:

| Deck | Result |
|---|---|
| `configs/release/release_smoke_isolated_galaxy.param.txt` | completed, 1 step, snapshot committed |
| `configs/release/release_smoke_cosmo_cube.param.txt` | completed, 4 steps, a: 1 → 1.0407, 4 snapshots + 4 restarts |
| `configs/release/release_smoke_zoom_in.param.txt` | completed, 4 steps |
| `configs/minimal_cosmosim.param.txt`, `configs/chui_firstlight_32_smoke.param.txt` | refused: IC files not in repository (environmental) |
| any deck with `cpu-only-debug` harness | correctly refused: production TreePM requires FFTW (fail-closed) |
| release decks at `-n 2` | correctly refused: `parallel.mpi_ranks_expected=1` |

Reproducibility: `release_smoke_cosmo_cube` was run twice. `h5diff` reports **zero
differences in every physics dataset** of `snapshot_004.hdf5` and
`restart_004.hdf5`. Only `/Provenance/timestamp_utc` and the restart
payload-integrity hashes that cover the provenance record differ.
Status: Integration verified (serial smoke). **Not** Scientifically validated:
no acceptance criteria were evaluated.

## 13. Remaining failures and blockers

Categories: (1) production-code defect, (2) test infrastructure defect, (3) obsolete
test interface, (4) numerical regression, (5) scientific-model inconsistency,
(6) environmental limitation, (7) pre-existing documented failure.
*Confirmed* = root cause established by execution; *hypothesis* = signature-based.

**Serial failures (same in cpu-only-debug, HDF5 Release and the MPI tree):**

| Tests | Signature | Cat. | Basis |
|---|---|---|---|
| `integration_star_formation_amr_{covered_coarse,level_equivalence,patch_reorder,refine_derefine,reflux_ordering}`, `integration_star_formation_source_runtime`, `integration_effective_ism_amr_{eos_restriction,threshold_invariance}` | exact leaf-tiling proof: populated leaves overlap | 5 | confirmed: the fixtures build covered-coarse hierarchies, which the patch-58 exact-cover contract (`749ef80`) rejects. **Owner decision.** |
| `unit_amr_recursive_subcycling`, `integration_amr_synchronization_stress` | fine sources do not cover the coarse ghost volume | 5 | hypothesis: P1-55-02 fail-closed ghost rule vs fixture hierarchies |
| `unit_amr_production_regrid`, `integration_hydro_shadow_c04_workflow_strang` | `GasCompositionSidecar::scaleRow` factor outside [0,1] | 1 | hypothesis: regrid restriction scales composition by >1 |
| `unit_amr_hydro_geometry` | conserved state requires density > 0 | 1 | hypothesis |
| `unit_amr_history_atomicity` | `invalid` requirement | 1 | hypothesis |
| `integration_amr_distributed_remote_patch_boundary` | dual-energy workspace not planned | 3 | hypothesis: fixture does not plan the batch with `requiredWorkspaceFeatures()` |
| `integration_reference_workflow` | final time 0.0101946 vs exact 0.01025 | 4 | hypothesis: timestep limiter changed the endpoint |
| `unit_baryonic_source_stage_rollback` | adaptive fidelity requires `fixed_detailed` | 5 | confirmed: test uses `fixed_hybrid`; both sides authored in `[skip ci]` commits. **Owner decision.** |
| `unit_config_chui_part3` | deck now rejected by strict SSP table-coverage keys | 3 | hypothesis |
| `integration_mhd_hierarchy_runtime`, `unit_mhd_discrete_complex`, `unit_mhd_memory_governance`, `integration_mhd_production_lifecycle` (HDF5 builds), `unit_rhd_reference_backends` | MHD/RHD per-cell memory cap (MP02) vs fixture expectations | 3 | hypothesis: memory-accounting constants changed after the tests |
| `unit_mhd_uct_face_consistency`, `integration_mhd_ideal_reference`, `integration_mhd_amr_mpi_restarts` | periodic face-flux mismatch; `value == 0`; `result.ok` | 1 | hypothesis |
| `unit_spectral_data` | Voigt reference quadrature does not converge to 1e-9 | 2 | confirmed by probe: the reference integral, not `voigtH`, is the limiting accuracy |
| `unit_cosmological_background` | non-finite estimate at t = 1e300 s | 1 | confirmed: the linear-a quadrature overflows; the precision part was fixed in `d08d227` |
| `unit_rt_bh_agn_pass02` | AGN deposit capacity not reserved for the planned count | 1 | confirmed by signature (production collective stage) |
| `unit_neutrino_methods`, `unit_observables_kernels`, `unit_radiation_core`, `unit_rt_photochemistry_runtime`, `unit_bh_agn_numerics`, `unit_rt_bh_agn_pass03`, `unit_thermochemistry_backends`, `unit_ism_dust_sgs_adaptive`, `unit_composition_transport`, `unit_cosmic_ray_transport`, `unit_chui_part3_remote_sources`, `unit_hydro_shadow_c04_{chronology,final}` | numerical assertions | 4 | hypothesis: code from passes recorded as "static, NOT RUN", never executed before this campaign. Per-pass triage required. |
| `integration_mhd_nonideal_reference`, `integration_pm_in_place_fft_layout` (Debug), `validation_gravity_invariant_suite`, `validation_convergence` (MPI tree, under load) | timeout | 6 | 4 shared cores, Debug, parallel suites; `pm_in_place_fft_layout` passes in Release |
| `integration_source_package_completeness` | `rsync` missing | 6 | confirmed |
| `python_*` (2), `integration_convert_ic` | SKIP: numpy/h5py missing | 6 | confirmed |
| `unit_treepm_amr_force_resolution` (non-FFTW builds) | SKIP 77 by design | — | expected |

**MPI-only failures (mpi-hdf5-fftw-debug):**

| Tests | Signature | Cat. | Basis |
|---|---|---|---|
| `integration_distributed_ic_reader_*_mpi_{3,4,8}_rank` (24) | non-routing collective count 57 vs 56 | 1 or 3 | confirmed: exactly +1, identical on every rank, so no desynchronization. Either the 37-call protocol constant (`ic_reader.hpp:355`) or one call is wrong; a per-call trace is needed. |
| `integration_distributed_gas_cell_migration_mpi_two_rank`, `integration_effective_ism_eos_hash_mpi_two_rank`, `integration_star_formation_{empty_rank,id_registry,restart_source_runtime,source_runtime}_mpi_two_rank`, `integration_star_formation_one_vs_two_rank_equivalence` | leaf-tiling lattice representability | 5 | same contract as the serial leaf-tiling cluster |
| `integration_distributed_element_diffusion_mpi_np{2,4}` | directed AMR exchange: non-positive thermodynamic state | 1 | hypothesis |
| `integration_mhd_face_flux_collective_mpi_np{2,4}` | restart lacks `/MHD/FaceFlux` | 1 | hypothesis: writer/reader group-path disagreement |
| `integration_hydro_shadow_c04_mpi_{two,four}_rank` | peer failed in snapshot publication | 1 | hypothesis (the peer's root error is the c04 serial cluster) |
| `integration_runtime_app_mpi_snapshot_smoke_{2,3}_rank`, `integration_runtime_app_mpi_restart_smoke_two_rank`, `integration_reference_workflow_distributed_isolated_pm_mpi_two_rank` | run aborted / completed_steps / missing restart | 1 | hypothesis |
| `integration_hierarchical_treepm_workflow{,_np2,_np4}` | ORTE "Out of resource" / errorcode 1 | 6 | hypothesis: oversubscribed launch limits on a 4-core host |
| `validation_phase2_mpi_gravity_eight_rank` | gas-cell payloads forbidden with `preserve_gas_cell_state` | 1 | hypothesis (the 2-, 3- and 4-rank variants now pass) |
| `integration_restart_equivalence_amr_hydro` | undeclared AMR domain | 2 | **fixed in `ee135bd`**; this suite ran before that commit |


## 14. CI improvements

- `78d8915`: hygiene gate green again, so the gated build and test jobs run.
- `6f397f3`: feature-macro include check inside the hygiene gate.
- `fd24258`: new `release_and_serial_hdf5_builds` job (full `cpu-only-release` build
  plus its unit label; full `mpi-serial-hdf5-fftw-debug` build) and a
  `sanitizers` job (`asan-debug`, unit label, `halt_on_error`). Both upload logs
  and JUnit as artifacts.
- Existing jobs kept: `build_test_matrix` (CPU full suite; HDF5/PM/MPI selected
  sets), `infrastructure_gates`, `reproducibility_gate`, nightly `optional_mpi_smoke`.
- These jobs will be **red** until the failures in section 13 are resolved. That is
  intended: a build that compiles but fails tests must not report green.

**Requires a repository administrator (not changed here):**
1. Branch protection or a ruleset on `main` requiring the status checks
   `hygiene`, `build_test_matrix (cpu-only-debug, …)`,
   `release_and_serial_hdf5_builds (cpu-only-release, …)` and `sanitizers`.
   While the hygiene job was red its dependants showed "skipped", and a skipped
   required check must not be treated as passing.
2. "Require branches to be up to date before merging", so the gate runs on
   the merge result.
3. Optionally, a merge queue, so that tree merges like PR #158 are gated on the
   combined result.

## 15. Unverified configurations and capabilities

- **CUDA** (`cuda-*`, `mpi-cuda-*`): no CUDA toolkit or GPU here. Unverified.
- `mpi-release`, `mpi-hdf5-fftw-release`, `cpu-only-release-{native,lto,native-lto}`, `mpi-hdf5-fftw-release-{native,lto,native-lto}`, `pm-hdf5-fftw-debug`: **not built** in this campaign (time on a 4-core host). They share all sources with the verified Debug/Release builds, but optimized/LTO-specific diagnostics are Unverified. CI covers `pm-hdf5-fftw-debug` and nightly `mpi-release`.
- `python-debug` and Python tests: numpy and h5py are not installed. The 2 Python tests SKIP. Unverified.
- ThreadSanitizer: not run (needs a TSan-instrumented OpenMP runtime). Unverified.
- Multi-node MPI: only single-host, oversubscribed runs of 1–8 ranks were made.
- All physics modules exercised only by failing tests (section 13) remain
  **Implemented** or **Build verified**, not Component verified.
  Nothing here is *Scientifically validated*.

## 16. Recommended follow-up

1. Owner decision: AMR leaf-tiling contract vs covered-coarse hierarchies.
   This affects 8 star-formation/effective-ISM tests (`749ef80` exact-cover proof).
2. AMR ghost-coverage and `scaleRow` regrid failures (subcycling,
   synchronization stress, production regrid, c04 workflow).
3. MHD memory-budget cap (MP02) vs test fixtures (4 tests).
4. The "static, NOT RUN" extended-physics passes: triage each numerical assertion
   failure in section 13 against its pass ledger.
5. Add an HDF5 Release preset, if HDF5 Release is meant to be a supported
   configuration.

## 17. Commits

Campaign commits on `claude/eloquent-ride-sv41yv` since `4b98262`, oldest first. Not merged into `main`.

- `659cb65` fix(mhd): make MhdDoubleArray compile and stop resize() recursing forever
- `be12c7d` fix(core/config): repair AGN jet validation switch and normalized-text stream type
- `4e16a5c` fix: restore compilation of core, hydro, physics and workflow sources
- `dbfb7b6` fix(tests,bench): migrate stale test sources to current APIs
- `6f397f3` fix(build): include build_config.hpp before evaluating feature switches
- `05dbadb` fix(configs,tests): set window deconvolution off for isolated-gravity inputs
- `a65496b` fix(cooling): accept the floor-bounded implicit solution instead of rejecting the interval
- `5e664ef` fix(amr): load every descriptor-named donor patch as a ghost source
- `c933764` fix(tests/amr): declare the hierarchy domain in standalone AMR hydro tests
- `2950682` fix(build): give parallel-HDF5 consumers MPI usage requirements; fix Voigt core test literal
- `70c089e` fix(stellar): integrate the Chabrier IMF piecewise across its 1 Msun break
- `39eac81` fix(tests): stage-dispatch test follows the Strang source contract
- `d08d227` fix(cosmology): evaluate a(x) = a_begin * exp(x) in the cosmic-time inverse
- `f9877da` fix(build): make the serial-HDF5 MPI preset select a serial provider
- `78d8915` fix(ci): unblock the repository-hygiene gate that every CI job depends on
- `fd24258` ci: build cpu-only-release and the MPI + serial-HDF5 preset, and run unit tests under ASan/UBSan
- `d6abaae` fix(gravity/mpi): decide rank-local TreePM phase skips collectively
- `d61ee3a` fix(warnings): resolve the four genuine compiler-warning defects
- `2fc8ede` fix(tests/mhd): report SKIP for the MHD lifecycle test in non-HDF5 builds
- `ee135bd` fix(tests/amr): declare the hierarchy domain in the AMR restart-equivalence test
- `848d462` docs: record the 2026-12-08 build-recovery campaign, feature-switch contract and MPI-as-root test setup
- `92ed7af` docs: add the stabilization campaign ledger (draft) and ignore RIME test output
- `85fa1b7` docs: classify every remaining test failure in the stabilization ledger
- `9c5cd00` fix(core/memory): reject governed scratch above PTRDIFF_MAX before allocating
- `2fc1ca9` docs: record build matrix, MPI rank-count results and sanitizer findings in the ledger
