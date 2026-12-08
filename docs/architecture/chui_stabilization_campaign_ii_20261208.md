# CHUÍ stabilization campaign II — numerical integrity, architectural reconciliation and regression recovery — 2026-12-08

Branch `claude/eloquent-ride-sv41yv`. Baseline: the end of campaign I (`7f802cf`,
ledger `docs/architecture/chui_stabilization_campaign_20261208.md`). Toolchain as in
campaign I: GCC 13.3, OpenMPI 3.1, HDF5 1.10.10, FFTW 3, on a 4-core / 15 GiB
container. Everything below was compiled and executed. Every claim names the
command or the measurement it rests on.

Mode: repair (AGENTS.md §2). No new physics model, no solver rewrite, no
configuration key, no snapshot/restart schema change. The memory cap MP02
(512 B per active cell) and every numerical tolerance are unchanged. A test
expectation or fixture was changed only where the evidence in §13 shows that
the fixture, not production, violated the contract.

## 1. Executive summary

All twelve work packages were executed. P0 (WP01–WP05) was completed first.
Every fix rests on a measured root cause. No test, assertion, physics module or
diagnostic was disabled, no tolerance was relaxed, and the MP02 cap is unchanged.

Final matrix, clean `--fresh --clean-first` builds of every configuration at
`f703678`:
- all six presets configure and build with 0 errors;
- the only warning is the known GCC 13 `-Wstringop-overflow` false positive in Release (campaign I §11).

Against the campaign-II start:

| preset | before (pass / fail / skip) | after | recovered | new failures |
|---|---|---|---|---|
| cpu-only-debug (236 → 237) | 187 / 46 / 3 | 207 / 28 / 2 | 19 | 0 |
| mpi-hdf5-fftw-debug (428 → 437) | 334 / 91 / 3 | 389 / 48 / 0 | 46 | 0 |
| hdf5-release (253 → 254) | 203 / 46 / 4 | 226 / 27 / 1 | 22 | 0 |
| asan-debug `-L unit` (139 → 140) | 111 / 27 / 1 | 119 / 20 / 1 | 7 | 0 |

The ASan run of the matrix found one more defect, an incomplete set of replaced
allocators in a test-support header (`a5c3edf`, §16). The asan row is the re-run
after that fix.

The failures that remain are all classified in §9. The largest open item is a P0
unit defect: `cosmology.box_size_*` is stored in Mpc but consumed as a code length.
It blocks 7 MPI star-formation/AMR tests and needs an owner decision on its unit
contract (§18). No validation claim is made beyond the tests listed.

## 2. Mandate and constraints

Honoured as written in the brief:

- No merge into `main`. No `[skip ci]`. No repository-administrator change.
- No test, assertion, physics module or diagnostic disabled. No tolerance weakened.
- No undocumented physical constant. The Weideman term count (§8) is a
  numerical-method parameter, documented in the numerical contract.
- "56 → 57" was not changed until a per-call trace established which explanation
  applied (§7). The fix corrects two stale protocol constants; no collective was
  added or removed.
- The MP02 cap was not raised (§6). The coverage validator was not weakened:
  invalid legacy fixtures were rebuilt through production refinement, or kept as
  negative tests (§5, §13).
- Decision A (exact AMR leaf tiling) and Decision B (adaptive chemistry requires
  detailed storage and `fixed_detailed`) are implemented as stated.
- P0 work packages (WP01–WP05) were completed before the infrastructure packages.

## 3. Baseline state

At `7f802cf` every preset compiled. The campaign-I ledger (§13 there) listed the
remaining failures. Those that campaign II addresses:

| Area | Baseline symptom |
|---|---|
| MHD allocation | `MhdDoubleArray` rounding overflow returned 0 bytes; `resize` to an impossible size called `std::terminate` (WP01) |
| Cosmic time | `scaleFactorAfterCosmicTimeSi(0.9, 1e20 s)` threw "non-finite estimate"; 1e21/1e300 s reported non-convergence (WP02) |
| AMR star formation | 8 SF/effective-ISM tests used covered-coarse hierarchies rejected by the leaf-tiling proof (owner decision A) |
| AMR ghosts | `unit_amr_recursive_subcycling`, `integration_amr_synchronization_stress`: "fine source patches do not cover the complete coarse ghost volume" |
| Chemistry | `unit_baryonic_source_stage_rollback` configured `fixed_hybrid` with adaptive fidelity (owner decision B) |
| TreePM MPI | rank-local throws after the scratch-admission vote (desynchronization hazard, WP05) |
| MHD memory | `unit_mhd_discrete_complex:188`, `unit_mhd_memory_governance:96` (MP02), `integration_mhd_hierarchy_runtime` (MP03) |
| IC reader | 24 `integration_distributed_ic_reader_*` tests: 57 non-routing collectives vs 56 expected |
| Spectral | `unit_spectral_data:39` (Voigt accuracy) |
| CI / tooling | hygiene gated every job; artifacts lost on failure; no HDF5 Release; serial-HDF5 MPI build-only; feature-macro checker false negatives; Python/rsync tests skipped |

## 4. Root-cause summary

| WP | Root cause | Class |
|---|---|---|
| WP01 | alignment rounding not overflow-checked; `noexcept` helper calling a throwing one | production defect |
| WP02 | cosmic-time quadrature in `a` with an absolute floor; fixtures assumed pre-afd75fd scheduler steps, omitted a documented neutrino correction and a migrated config key | production defect + fixture defects |
| WP03 | coarse ghost restriction donors not preselected; SF neighbour walls at the configured box, not the proven domain; sign error at the upper wall; covered-coarse fixtures | 3 production defects + invalid fixtures |
| WP04 | fixture used a forbidden storage/backend combination and a physically inconsistent neutral 1e9 K row | invalid fixture |
| WP05 | throwing local work after the collective vote | production defect (MPI) |
| WP06 | standalone MP02 estimator kept the pre-pass-05/06 lane model; two admission fixtures never executed | estimator defect + invalid fixtures |
| WP07 | two stale protocol constants (fixed 37 → 39, per-round 10 → 9) | stale contract constants |
| WP08 | Weideman N = 32 truncation floor above the contract; reference quadrature false convergence; ln a grid inconsistent with advertised endpoints | 2 production defects + comparator defect |
| WP10–12 | CI topology and environment | infrastructure |

## 5. P0 work packages (WP01–WP05)

### WP01 — MHD aligned allocation (`315abb5`)
`alignedBytesFor()` checked `count*8` but not the `+63` alignment rounding, so
`count = SIZE_MAX/8` returned 0. `allocatorSizeBytes()` was `noexcept` but called
the throwing helper, so `resize` to an impossible size terminated (exit 134). Fix:
`core::checkedAlignedObjectBytes()` with `k_max_object_size_bytes = PTRDIFF_MAX`,
built on the existing checked helpers. MHD and `GovernedScratchArena` delegate to
it, and `resize` evaluates the size before mutating anything (strong guarantee).
New `unit_mhd_state_allocation` covers zero, boundary, multiply/rounding overflow,
max-object, impossible construct/resize with state preserved, reuse, copy and
move, without attempting a huge allocation. Passes under ASan/UBSan.

### WP02 — cosmic time (`f65138e`)
`cosmicTimeIntervalSi` now integrates `dt = du / H(a e^u)` over `u = ln(a_end/a_begin)`
(`log1p` for short intervals) with a purely relative 1e-11 tolerance. An `a^-n`
overflow is reported as `std::overflow_error`. Then 1e20 s gives a = 3.19e78 with
a 1.7e-13 round trip, and 1e21/1e300 s throw `overflow_error`. New independent
references: the EdS closed form (`expm1`/`log1p`, a0 ∈ [1e-8, 100]), the flat-ΛCDM
asinh identity, forward/inverse to 1e20 s, and the overflow boundary. Fixture
corrections are listed in §13.

### WP03 — AMR star-formation hierarchy (`b23d359`)
Decision A: the positive fixture is now produced by production refinement
(`refineProductionPatchInSimulationState`). The covered-coarse legacy hierarchy is
kept as a negative test and must be rejected in both row orders. The valid
hierarchy exposed three production defects, all fixed:
1. Coarse ghosts next to finer leaves are filled by restriction of every fine cell
   in their volume, but only face/edge-touching patches were preselected. The new
   `fineRestrictionDonorOverlapsHalo` admits strictly finer overlapping patches
   (read-only, same memory admission) at both preselection sites. This also fixed
   `unit_amr_recursive_subcycling` and `integration_amr_synchronization_stress`.
2. SF neighbour walls were [0, configured box). They are now the faces of the proven
   leaf-tiling bounding box. Coarse leaves bordering a finer region use the complete
   2×2×2 finer block average (formerly NaN).
3. The upper-wall one-sided gradient had the wrong sign; an expanding fixture
   spawned stars at its upper wall.

Evidence: 9 populated leaves; mass and metals conserved to 1e-12; one star per leaf
in both row orders; deterministic replay digest; HDF5 gas+stars = 2e6 to 1e-9; and
refined stellar mass equals the unrefined result.

### WP04 — adaptive chemistry fidelity (`5d91e60`)
Decision B is enforced by production at operator construction and at `.param.txt`
admission. The rollback test now uses detailed storage with `fixed_detailed`. New
tests cover:
- explicit rejection of the three forbidden combinations;
- adaptive failure injection: every lane, tag, dwell and μ bit-identical after
  rejection, with no staged promotion leaking;
- adaptive success: element (gas + dust) mass conserved to 1e-14, with tags equal
  to the pure decision function.

### WP05 — TreePM collective exception boundary (`3b83152`)
`internal::admitAllParticleIndexScratchCollective` runs every throwing local step
(governed admission, uint32 representability, extent check, fill) before one
`FailureCoordinator` verdict; nothing after the verdict can throw. New
`integration_gravity_scratch_admission_fault_injection_mpi_{2,4,8}_rank` injects
governor refusal, index overflow and a missing workspace on the first and last
rank, including a sole-needing rank and recovery. The ctest timeout is the
deadlock oracle. Negative control: re-inserting the post-vote check fails the
4-rank case. The refit path was audited and needs no change. The MPI gravity
regression subset matches the baseline failure set exactly.

## 6. WP06 — MHD memory accounting (`1b40385`)

**Which explanation applies.** Production enforces MP02 through
`MhdLevelStepper::planMemory`, which is also the allocation authority:
`measuredCapacity` equals the plan lane for lane in
`integration_mhd_hierarchy_runtime`. The standalone estimator `estimatePatchMemory`,
used by `scratchBytesPerActiveCell` and `selectMhdBatchPatches`, still modelled the
lanes from before passes 05/06:

- it charged the three non-ideal coefficient lanes (n+2)³ in addition to the face-signal lanes they are folded into;
- it charged the RKL2 L(Y₀) EMF as level-resident, although a patch with its own slot lends it from the slot;
- it omitted the stage-0 energy lane, the rate lane and the boundary energy records.

The 654/540/491 B/cell figures were therefore an estimator artefact, not a
production over-allocation.

Per-cell accounting (bytes per active cell, PPM, one patch with its own slot):

| shape | mode | primitives | staggered | signals | EMF | records | rollback | stage 0 | non-ideal | **total before** | **total after** | production plan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16³ | ideal | 187.2 | 39.8 | 129.2 | 27.1 | 18.0 | 73.5 | 73.5 | 0 | 548.3 | 548.3 | > 512 (refused) |
| 32³ | ideal | 120.6 | 31.3 | 111.8 | 25.5 | 9.0 | 72.8 | 72.8 | 0 | 443.7 | 443.7 | 443.69 |
| 64³ | ideal | 94.2 | 27.5 | 103.7 | 24.8 | 4.5 | 72.4 | 72.4 | 0 | 399.4 | 399.4 | — |
| 16³ | non-ideal + RKL2 | 187.2 | 39.8 | 131.1 | 27.1 | 18.0 | 73.5 | 81.5 | 55.5 | 654.1 | **613.7** | > 512 (refused) |
| 32³ | non-ideal + RKL2 | 120.6 | 31.3 | 112.6 | 25.5 | 9.0 | 72.8 | 80.8 | 51.8 | 540.2 | **504.3** | 504.28 |
| 64³ | non-ideal + RKL2 | 94.2 | 27.5 | 104.1 | 24.8 | 4.5 | 72.4 | 80.4 | 49.9 | 491.6 | **457.7** | — |

("Before" columns list the post-fix lane split; the old estimator's non-ideal term
was 105.8/96.6/92.2 and its stage-0 term 73.5/72.8/72.4.)

**Fix.** The batch-slot non-ideal lane descriptor (coefficient lanes, donor
signal lanes, `nonIdealSlotCounts`, `foldCoefficientLanesIntoSignals`) moves to
`src/mhd/internal/mhd_nonideal_slot_layout.hpp`, shared by the stepper and the
estimator. The estimator models one patch with its own slot exactly as the
stepper plans it. The new `testEstimatorMatchesLevelPlan` requires estimate ==
plan for 8³/16³/32³ × ideal/Hall/Ohmic-RKL2. The cap is unchanged: 16³ RKL2
(613.7) is still refused.

**Fixtures** (`integration_mhd_hierarchy_runtime`, never executed before; see §13):
- The MP03 round-split budget goes from 4096 to 8192 B. Since pass 11/13 the
  round-planning live set (12752 B on this fixture) is part of MP03. At 8192 B the
  phases still split heavily: 112 rounds vs 40 unsplit, over 40 phases.
- Two admission shapes exceed MP02 in production's own plan: 2 × 32³ RKL2 sharing
  one slot (520.75) and 4 × 16³ in 2 slots (568.55). Both are now explicit
  MP02-refusal cases. The positive paths use 2 × 64×32×32 shared-slot (503.17)
  and 4 × 32³ in 2 slots.

The test then stops at a separate pre-existing defect in the magnetised-shock
initial condition (§18).

## 7. WP07 — IC collective trace (`8833084`)

A temporary rank-0 backtrace in `ic_mpi_collectives.cpp`, symbolised with
`addr2line` and since reverted, recorded every non-routing collective. Repeated with
the audit batch at 21/8/4/2 particles (1/3/5/10 global duplicate-ID audit rounds),
the audit region costs **9 r + 1** calls (10/28/46/91). Per round:
- the bucket phase;
- the four calls of `alltoallBytes`;
- the accounting phase;
- the sorted-run phase;
- the duplicate MAX reduction;
- the capacity phase.

The remainder is **39** fixed calls at every r, and the totals 57/75/93/138 all
match 39 + 1 (cosmology) + 2 (files) + 9r + bcast(6).

Explanation: the header constants were stale. `e86fe99` changed 40 → 37 with no
code change; the per-round value had been documented as 10. The two errors cancel
except for +1 at r = 1. No collective is missing or spurious, and counts agree on
every rank. Fix: fixed = 39 and per-round = 9, with the enumeration in
`ic_reader.hpp`. New `multi_round_audit` mode (5 rounds) at 1/2/3/4/8 ranks pins the
per-round coefficient. All 83 IC reader tests pass.

## 8. WP08 — Voigt accuracy (`c800bb5`)

Measured against 30-digit mpmath references (550-point test grid plus 3000 random
points, a ∈ [1e-6, 10], |x| ≤ 60; mpmath used locally as evidence, not a project
dependency):

| quantity | before | after |
|---|---|---|
| `voigtH` (Weideman) worst absolute error | 3.9e-14 (N = 32) | ≤ 1.0e-15 (N = 40) |
| `voigtH` contract violations (1e-9 rel + 1e-14) | 12 grid / 100 random | 0 / 0 |
| `voigtHQuadrature` worst relative error | 0.60 (432/550 wrong or non-convergent) | 4.4e-14 |

1. N = 32 has a truncation floor above the contract in the near wings of weakly
   damped lines (a = 1e-4, |x| ≈ 4–10, up to 2.6e-8 relative). N = 36/40/48/64
   were measured; N = 40 has a 14× margin and sits at the double-precision floor.
   The coefficients are still computed from the formula.
2. The comparator's tan-substitution put a peak of width ~a/x² within ~a/|x| of
   ±π/2. The coarse Gauss estimate of the wide side missed it and accepted 0 ≈ 0,
   dropping half of H (e.g. a = 1e-4, x = −40: 1.71e-8 vs the true 3.53e-8 =
   a/(√π x²)), or failed to converge. It now integrates the defining convolution on
   |y| ≤ 10 with panels at the integers and at x ± a·2^k.
3. The same test then exposed `BoltzmannTransferSet` building ln a from
   `−log1p(z)`, while queries use `log(a)` and `scaleFactorMax()` returns
   `1/(1+z)`. The advertised endpoint a = 0.1 (z = 9) was outside the domain by one
   ulp. The grid now uses `log(1/(1+z))`.

`unit_spectral_data` passes. The test tolerance is unchanged.

## 9. WP09 — failure inventory at the final commit

Failure inventory: 28 in cpu-only-debug and 48 in mpi-hdf5-fftw-debug, of which
27 are common. Every one was already failing at the campaign-II start. Grouped by
root-cause family; "signature" is the first failing requirement.

**A. Box-unit P0 (MPI, 7 tests, open, §18).** These tests stop with "source-stage AMR leaf-tiling
proof (pre-hydro) (AMR lattice representability)":
- `integration_star_formation_{source_runtime,restart_source_runtime,empty_rank,id_registry}_mpi_two_rank`;
- `integration_star_formation_one_vs_two_rank_equivalence`;
- `integration_effective_ism_eos_hash_mpi_two_rank`;
- `integration_distributed_gas_cell_migration_mpi_two_rank` (also in the serial-HDF5 tree).

`integration_distributed_element_diffusion_mpi_np{2,4}` ("AMR patch cell payload
requires positive …") is in the same AMR distributed-payload area; it is not
established that it shares the cause.

**B. MHD (8 test names).**
- `integration_mhd_ideal_reference:88`.
- `integration_mhd_nonideal_reference`: times out at 120 s in Debug. In Release it fails `:224`, the Hall dispersion |ω| outside 2 %.
- `integration_mhd_amr_mpi_restarts:138` (`result.ok`).
- `integration_mhd_hierarchy_runtime:1474`: the magnetised-shock IC `b_cell[1]`, reached only after WP06.
- `integration_mhd_production_lifecycle`: fails in HDF5 builds; skipped by contract without HDF5.
- `unit_mhd_uct_face_consistency`: periodic patch face fluxes differ between planes.
- `integration_mhd_face_flux_collective_mpi_np{2,4}`: restart lacks `/MHD/FaceFlux`.

**C. AMR / hydro / composition (9).**
- `unit_amr_production_regrid` and `integration_hydro_shadow_c04_workflow_strang`: `GasCompositionSidecar::scaleRow` factor ∉ [0, 1].
- `unit_amr_history_atomicity:133`.
- `unit_amr_hydro_geometry`: non-positive density.
- `integration_amr_distributed_remote_patch_boundary`: dual-energy workspace not planned.
- `unit_hydro_shadow_c04_{chronology,final}`.
- `integration_hydro_shadow_c04_mpi_{two,four}_rank`: non-positive `Masses` in the snapshot.

**D. Extended-physics numerics (14).** These passes were authored in `[skip ci]` commits
and never executed before campaign I:
- `unit_chui_part3_remote_sources:266`
- `unit_config_chui_part3:124`
- `unit_neutrino_methods:89`
- `unit_rhd_reference_backends:244`
- `unit_cosmic_ray_transport` (unrealizable bin moments)
- `unit_observables_kernels:358`
- `unit_bh_agn_numerics:109`
- `unit_radiation_core:295`
- `unit_rt_photochemistry_runtime:168`
- `unit_rt_bh_agn_pass02` (AGN deposit capacity not reserved)
- `unit_rt_bh_agn_pass03:168`
- `unit_composition_transport:129`
- `unit_thermochemistry_backends` (HII fraction)
- `unit_ism_dust_sgs_adaptive` (dust lane)

**E. Gravity / workflow / runtime app (11).**
- `integration_hierarchical_treepm_workflow{,_np2,_np4}`.
- `validation_phase2_mpi_gravity_eight_rank`: gas-cell payloads forbidden with `preserve_gas_cell_state`.
- `integration_reference_workflow_distributed_isolated_pm_mpi_two_rank` (`completed_steps == 2`).
- `integration_runtime_app_mpi_snapshot_smoke_{2,3}_rank` and `integration_runtime_app_mpi_restart_smoke_two_rank`.
- cpu-only only:
  - `integration_pm_in_place_fft_layout` and `validation_gravity_invariant_suite` time out (120 s / 300 s) in cpu-only-debug; the latter passes in 4.1 s in the FFTW tree.
  - `unit_treepm_amr_force_resolution` is skipped by contract without FFTW.

None of these is claimed fixed or classified as a test defect without the
evidence that §13 requires.

## 10. WP10 — CI (`4c38f8e`)

- No build or test job `needs: hygiene` any more (7 jobs). Hygiene stays a
  separate job.
- `if: always()` on the preset-matrix, infrastructure-gate, reproducibility and
  MPI-smoke artifact uploads.
- New `hdf5-release` configure/build/test presets. The release job builds it and
  runs its `unit` and `hdf5` labels.
- The `mpi-serial-hdf5-fftw-debug` job now runs `ctest -L mpi -L hdf5` (85 tests);
  it was build-only.
- Release assertions: every `test_` translation unit must carry `-UNDEBUG`. A CI
  step checks `compile_commands.json`. 219 (cpu-only-release) and 236
  (hdf5-release) TUs pass, and a negative control with one `-UNDEBUG` removed
  fails.

## 11. WP11 — feature-macro checker and `-Wundef` (`aa978f9`)

The checker missed three cases, each reproduced as a fixture that the old checker
passes:
- an include under `#if 0`;
- an include under `#ifdef X`;
- `#if \` with the macro on the continuation line.

It now strips comments (string-aware), joins continuations, and accepts only an
include outside every conditional block; an include guard is not a condition.
`--self-test` runs 10 fixtures (`bad_*` flagged, `good_*` pass), and hygiene runs
it. First-party C++ gets `-Wundef -Werror=undef`: the full
`mpi-hdf5-fftw-debug` (854 targets) and `cpu-only-debug` (760) trees build with 0
errors, and a probe `#if COSMOSIM_ENABLE_NOT_A_REAL_SWITCH` fails to compile.

## 12. WP12 — test environment

numpy 2.5, h5py 3.16 (pip wheel; the Debian `h5py` is built for the system Python,
not the `/usr/local` 3.13 interpreter CMake selects) and rsync were installed. In
both `cpu-only-debug` and `mpi-hdf5-fftw-debug`, these pass:
- `python_treepm_snapshot_tools` and `python_compare_dmo_arepo_identity` (they
  skipped before);
- `integration_source_package_completeness` (it failed on missing rsync);
- `validation_convergence`, standalone at 0.35 s. Campaign I's timeout was load
  contention.

CI's full-suite `cpu-only-debug` job now installs `rsync python3-numpy python3-h5py`.

## 13. Test fixture and expectation corrections (with evidence)

| Test | Change | Evidence that the fixture, not production, was wrong |
|---|---|---|
| `unit_cosmological_background` | neutrino reference adds the first relativistic FD correction | omitted term 5.08e-5 at y = 357 > tolerance 1e-5; remainder O(y⁻⁴) ≈ 1e-9; tolerance unchanged |
| `unit_cosmological_background` | code-time deck declares `neutrinos.method = background_only` | the test's own admission check requires it of massive-neutrino decks |
| `unit_cosmological_background` | isolated decks set `treepm_enable_window_deconvolution = false` | documented migration note in `docs/configuration.md` |
| `integration_reference_workflow` | endpoint 0.01025 → 0.01017 | limiter events: steps are 1.48368e-4 (cosmology) then 4.61904e-5 (hydro CFL); 0.01025 unreachable in two steps; 0.01017 is still clipped exactly |
| `integration_reference_workflow` (HDF5) | time-cadence budget 5 → 12 steps | measured: 5 steps stop at 0.0102733; 0.0104 reached in 10; every cadence assertion unchanged |
| `integration_reference_workflow` (HDF5) | H2 patch tiles the configured periodic box | a [0,0.3]×[0,0.1]² sub-box of a 50³ periodic box violates Decision A |
| `integration_star_formation_source_runtime` | covered-coarse hierarchy → production-refined; legacy kept as negative | Decision A |
| `unit_baryonic_source_stage_rollback` | detailed storage + `fixed_detailed`; hot row ionized | Decision B; a neutral 1e9 K row has n_e = 0, so every hybrid loss is exactly 0 and the row can never be promoted |
| `integration_mhd_hierarchy_runtime` | MP03 budget 4096 → 8192 | the pass-11/13 planning live set is 12752 B; still splits 112 vs 40 rounds |
| `integration_mhd_hierarchy_runtime` | two shapes become MP02-refusal cases; valid positive shapes added | production plan: 520.75 and 568.55 B/cell > 512 |
| `integration_distributed_ic_reader_*` | constants 37/10 → 39/9 (header) | per-call trace at 1/3/5/10 rounds (§7) |

No tolerance was loosened in any of them.

## 14. Files modified

- `.github/workflows/ci.yml`
- `CMakeLists.txt`
- `CMakePresets.json`
- `docs/architecture/chui_extended_physics_implementation_pass01_status.md`
- `docs/architecture/chui_extended_physics_numerical_contracts_pass01.md`
- `docs/build_instructions.md`
- `include/cosmosim/core/checked_arithmetic.hpp`
- `include/cosmosim/core/governed_scratch_arena.hpp`
- `include/cosmosim/io/ic_reader.hpp`
- `include/cosmosim/mhd/mhd_state.hpp`
- `include/cosmosim/spectral/atomic_data.hpp`
- `scripts/ci/check_feature_macro_includes.py`
- `scripts/ci/check_repo_hygiene.sh`
- `scripts/ci/fixtures/feature_macros/bad_elif.cpp`
- `scripts/ci/fixtures/feature_macros/bad_include_commented.cpp`
- `scripts/ci/fixtures/feature_macros/bad_include_conditional.cpp`
- `scripts/ci/fixtures/feature_macros/bad_include_in_if0.cpp`
- `scripts/ci/fixtures/feature_macros/bad_multiline_if.cpp`
- `scripts/ci/fixtures/feature_macros/bad_test_before_include.cpp`
- `scripts/ci/fixtures/feature_macros/good_comment_and_string.cpp`
- `scripts/ci/fixtures/feature_macros/good_include_first.cpp`
- `scripts/ci/fixtures/feature_macros/good_include_guard.cpp`
- `scripts/ci/fixtures/feature_macros/good_multiline_after_include.cpp`
- `src/amr/amr_hydro_orchestrator.cpp`
- `src/core/cosmology.cpp`
- `src/mhd/internal/mhd_nonideal_slot_layout.hpp`
- `src/mhd/mhd_level_stepper.cpp`
- `src/mhd/mhd_memory.cpp`
- `src/mhd/mhd_state.cpp`
- `src/spectral/atomic_data.cpp`
- `src/spectral/boltzmann_tables.cpp`
- `src/workflows/gravity_runtime.cpp`
- `src/workflows/internal/gravity_scratch_admission.cpp`
- `src/workflows/internal/gravity_scratch_admission.hpp`
- `src/workflows/internal/star_formation_gradients.hpp`
- `src/workflows/source_runtime.cpp`
- `tests/integration/test_distributed_ic_reader_mpi.cpp`
- `tests/integration/test_gravity_scratch_admission_fault_injection_mpi.cpp`
- `tests/integration/test_mhd_hierarchy_runtime.cpp`
- `tests/integration/test_reference_workflow_end_to_end.cpp`
- `tests/integration/test_star_formation_source_runtime.cpp`
- `tests/unit/mhd/test_mhd_discrete_complex.cpp`
- `tests/unit/mhd/test_mhd_state_allocation.cpp`
- `tests/unit/test_baryonic_source_stage_rollback.cpp`
- `tests/unit/test_cosmological_background.cpp`
- `tests/unit/test_star_formation_gradients.cpp`
- `tests/support/scoped_allocation_failure.hpp`

47 files, plus this ledger, `docs/repair_state_recap.md` and `docs/repair_open_issues.md`.

## 15. Build matrix and final test results

Run by a local, untracked driver script at `f703678`, with `cmake --preset P --fresh`,
`cmake --build --clean-first -j4`, and `ctest -j4 --timeout 1500` (asan 1800).
Per-test `TIMEOUT` properties take precedence. The tool's exit codes, JUnit XML and
`time -v` were recorded.

| preset | build | tests | passed | failed | timeout | skipped | disabled | not run |
|---|---|---|---|---|---|---|---|---|
| cpu-only-debug | rc 0, 0 warnings | 237 | 207 | 25 | 3 | 2 | 0 | 0 |
| mpi-hdf5-fftw-debug | rc 0, 0 warnings | 437 | 389 | 47 | 1 | 0 | 0 | 0 |
| hdf5-release | rc 0, 1 warning (known false positive) | 254 | 226 | 26 | 1 | 1 | 0 | 0 |
| cpu-only-release | rc 0, 1 warning (same) | 237 | 209 | 26 | 0 | 2 | 0 | 0 |
| mpi-serial-hdf5-fftw-debug (`-L mpi -L hdf5`) | rc 0, 0 warnings | 90 | 89 | 1 | 0 | 0 | 0 | 0 |
| asan-debug (`-L unit`), matrix run | rc 0, 0 warnings | 140 | 118 | 21 | 0 | 1 | 0 | 0 |
| asan-debug (`-L unit`), after `a5c3edf` | incremental | 140 | 119 | 20 | 0 | 1 | 0 | 0 |

Skips are all `SKIP_RETURN_CODE 77` capability contracts:
- `integration_mhd_production_lifecycle` without HDF5;
- `unit_treepm_amr_force_resolution` without FFTW.

Timeouts:
- `integration_mhd_nonideal_reference` (120 s, Debug only);
- `integration_pm_in_place_fft_layout` and `validation_gravity_invariant_suite` (cpu-only-debug).

The release failure set is the debug set without those timeouts.

Comparison with the JUnit baselines taken at the campaign-II start (by test name):
- 0 newly failing tests in any preset;
- recovered: 19 (cpu-only-debug), 46 (mpi-hdf5-fftw-debug), 22 (hdf5-release), 7 (asan unit);
- the 24 `integration_distributed_ic_reader_*` tests, the 8 SF/effective-ISM AMR tests, `validation_convergence`, `integration_convert_ic` and `integration_restart_equivalence_amr_hydro` all now pass in the MPI tree.

A test passing proves only the invariant it checks; the scientific claims are
those of §5–§8.

## 16. Sanitizers

`asan-debug` (ASan + UBSan, `-L unit`, 140 tests). The matrix run showed one new
signature: `unit_amr_recursive_subcycling` hit `alloc-dealloc-mismatch (operator
new vs free)`. The test now reaches the code path because WP03 removed its
earlier ghost-fill abort.

Cause: `tests/support/scoped_allocation_failure.hpp` replaced the throwing
`operator new` and every `operator delete`, but not the `std::nothrow` forms of
`new`. `std::stable_sort`'s temporary buffer (from `mergeFluxRegisterEntriesByKey`)
was therefore allocated by the runtime's nothrow `new` and released with `std::free`.

Fix (`a5c3edf`): replace the nothrow `new`/`new[]`/aligned forms and their nothrow
deletes. They are not injection points, so the failure-injection sequence of the
three tests that use the header is unchanged. Results:
- `unit_amr_recursive_subcycling` and `unit_amr_pending_flux_registers` pass in all six presets;
- `unit_amr_history_atomicity` keeps its pre-existing `:133` failure.

The re-run of all 140 unit tests contains no ASan, UBSan or LeakSanitizer report
in `Testing/Temporary/LastTest.log`, and the remaining 20 failures are ordinary
requirement failures. WP01's `unit_mhd_state_allocation` passes under ASan/UBSan.
ThreadSanitizer, and sanitizers on integration or MPI tests, were not run in this
campaign.

## 17. Scientific smoke tests and resource metrics

**Smoke tests and scientific checks** (mpi-hdf5-fftw-debug).

Passing:
- `integration_runtime_app_smoke`;
- `integration_runtime_app_mpi_{diagnostics,treepm}_smoke_two_rank`;
- `integration_dmo_config_driven_firstlight_smoke_single_rank`;
- `integration_dmo_empty_rank_smoke_{single_rank,mpi_np4,mpi_np8}`;
- `validation_dmo_zeldovich_workflow_{single_rank,mpi_np2,np3,np4,np8,rank_equivalence}`;
- `validation_hierarchical_dmo_growth_{single_rank,mpi_np2,np4}` and `validation_hierarchical_dmo_rank_equivalence`;
- `validation_tree_pm_{ewald_accuracy,recovery_ewald_accuracy,ewald_accuracy_first_light_softening}`;
- `validation_periodic_ewald_reference`;
- `validation_phase2_mpi_gravity_{single,two,three,four}_rank`;
- `validation_gravity_invariant_suite`, `validation_convergence` (51 s under -j4 load), `validation_hydro_classics`, `validation_power_spectrum_mesh_consistency`;
- `integration_reference_workflow` with its hydro row-order and restart-equivalence variants;
- the distributed TreePM, hydro and AMR reference workflows (two ranks).

Failing (baseline, §9 E):
- `integration_runtime_app_mpi_snapshot_smoke_{2,3}_rank`;
- `integration_runtime_app_mpi_restart_smoke_two_rank`;
- `validation_phase2_mpi_gravity_eight_rank`;
- `integration_reference_workflow_distributed_isolated_pm_mpi_two_rank`.

**Resources** (GNU `time -v`; 4 cores / 15 GiB; `-j4`):

| preset | configure | build wall | build max RSS | ctest wall | ctest max RSS (largest child) |
|---|---|---|---|---|---|
| cpu-only-debug | 1.9 s | 3:18 | 746 MiB | 8:44 | 746 MiB |
| mpi-hdf5-fftw-debug | 4.5 s | 4:15 | 775 MiB | 9:37 | 746 MiB |
| hdf5-release | 2.0 s | 4:15 | 683 MiB | 6:23 | 746 MiB |
| cpu-only-release | 1.6 s | 3:35 | 683 MiB | 6:07 | 745 MiB |
| mpi-serial-hdf5-fftw-debug | 4.2 s | 4:05 | 775 MiB | 0:35 | 36 MiB |
| asan-debug | 1.6 s | 4:47 | 1111 MiB | 0:35 | 516 MiB |

No test was run with a raised memory cap, and resource governance was not bypassed.

## 18. Open defects and blockers

1. **P0: box-size unit contract.** `cosmology.box_size_{x,y,z}_mpc_comoving`
   is stored in Mpc, but 143 sites in 27 files use it directly as a code length.
   The two agree only when the deck's code length unit is 1 comoving Mpc. It blocks the 7 MPI tests in §9 A through the
   AMR lattice-representability proof. A fix changes how every periodic-box consumer
   reads the box, so it needs an owner decision: convert at a single accessor, or
   define the key in code units with a migration note. It was not attempted in
   repair mode.
2. **MHD magnetised-shock IC** (`integration_mhd_hierarchy_runtime:1474`): the
   `b_cell[1]` check of `magnetizedShockPotential`. It surfaced after WP06 fixed
   the admission fixtures.
3. **MHD Hall dispersion** (`integration_mhd_nonideal_reference:224`, Release):
   |ω| is outside 2 % of the analytic whistler branch. In Debug the test times out
   at 120 s first.
4. **MHD restart and periodic face flux:**
   - `/MHD/FaceFlux` is missing from the restart written by the face-flux collective fixture;
   - periodic UCT face fluxes differ between the two planes;
   - `mhd_amr_mpi_restarts:138`;
   - `mhd_ideal_reference:88`.
5. **Composition sidecar** `scaleRow` factors outside [0, 1] after regrid
   (`unit_amr_production_regrid`, shadow C04 Strang), and non-positive gas mass
   in shadow C04 snapshots.
6. The 14 never-executed extended-physics assertions (§9 D). Each needs a
   per-test analysis against its numerical contract.
7. TreePM hierarchical workflow (np1/2/4), the eight-rank phase-2 gravity
   migration policy, isolated-PM step count, and runtime-app MPI snapshot/restart smokes.
8. **Not verified:** CUDA, ThreadSanitizer, multi-node MPI, sanitizers beyond the
   unit label, and the CI changes of §10 on GitHub-hosted runners (validated only
   locally against the same presets).
9. **Admin (not changed, per mandate):** require the hygiene, build/test, release
   and sanitizer checks on `main`.

## 19. Reproducibility, schema and interface impact

- No `.param.txt` key, snapshot, restart or provenance schema changed.
- Numerical results change in these places:
  - cosmic-time intervals, at ~1e-11 relative (WP02);
  - AMR runs with coarse/fine interfaces, which load more ghost donors (no change where the old fill succeeded);
  - SF eligibility at open walls and coarse/fine interfaces, and the upper-wall gradient sign (WP03);
  - Voigt profiles, at ≤ 4e-14 absolute (WP08, N = 40);
  - Boltzmann-table interpolation exactly at epoch endpoints (WP08).
- Public headers touched:
  - `core/checked_arithmetic.hpp`: new helper (WP01);
  - `io/ic_reader.hpp`: protocol constants 37/10 → 39/9, with documented enumeration (WP07);
  - `spectral/atomic_data.hpp`: comment only, N = 40 (WP08);
  - `mhd/mhd_state.hpp`: `allocatorSizeBytes` no longer `noexcept` (WP01).

  Consumers that hard-coded the IC constants must use the header values.
- Build: first-party C++ now compiles with `-Werror=undef`. A new preset,
  `hdf5-release`, was added.

## 20. Commits

| commit | WP | subject |
|---|---|---|
| `315abb5` | WP01 | checked aligned-allocation arithmetic and catchable rejection |
| `f65138e` | WP02 | log-space cosmic-time quadrature, independent references |
| `b23d359` | WP03 | valid production-refined SF hierarchy; restriction donors; SF gradient walls |
| `5d91e60` | WP04 | adaptive fidelity fixtures on detailed storage |
| `3b83152` | WP05 | collective exception boundary for TreePM all-particle scratch |
| `1b40385` | WP06 | estimator mirrors the MP02 authority; honest admission fixtures |
| `8833084` | WP07 | IC collective protocol constants from a per-call trace |
| `c800bb5` | WP08 | Voigt accuracy; robust reference quadrature; epoch-edge ln a |
| `aa978f9` | WP11 | feature-macro checker false negatives; `-Werror=undef` |
| `4c38f8e` | WP10/12 | CI topology, HDF5 Release, serial-HDF5 runtime tests, Release assertion guard, test deps |
| `f703678` | WP02/A | HDF5 reference-workflow fixtures follow the scheduler and leaf tiling |
| `a5c3edf` | sanitizer | nothrow allocation forms in the failure-injection header |

Pushed to `claude/eloquent-ride-sv41yv`. Nothing was merged into `main`, and no
commit uses `[skip ci]`.

**Follow-up, in priority order:**
1. owner decision and repair for the box-unit contract;
2. the MHD IC, Hall and restart cluster;
3. the composition sidecar after regrid;
4. per-test numerical analysis of group D;
5. a CI run on GitHub to confirm §10;
6. enable branch protection (admin).
