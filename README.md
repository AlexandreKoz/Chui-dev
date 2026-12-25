# CHUÍ

CHUÍ is a cosmological simulation code written in C++20. It is designed to run
useful cosmological simulations on a single workstation or a small cluster,
under explicit memory budgets and with full reproducibility, while keeping a
path open to larger MPI systems.

The long-term scientific target is galaxy formation from cosmological initial
conditions: gravity, gas dynamics, and the baryonic processes that shape
galaxies, in one code with auditable numerics. The most mature part of the
code today is the dark-matter-only (DMO) TreePM path.

> **Status: pre-release research code.** CHUÍ is under active development and
> has not been certified for production science. The [status section](#current-status)
> below states what has been run, what has been tested, and what is still
> experimental.

## Why CHUÍ

Most production cosmology codes are built for large supercomputers first.
CHUÍ starts from the opposite end:

- **Desktop-first, small-cluster-first.** A single workstation with tens of
  gigabytes of memory, or a handful of nodes, is the primary target. Every large allocation has a named owner,
  a scale law and a budget. The code refuses to start a run that does not fit,
  rather than failing out-of-memory halfway through.
- **Reproducibility as a runtime contract.** Inputs are typed and validated,
  normalized, hashed and written next to every output. Snapshot and restart
  schemas are versioned. Output is published transactionally, so a partial
  file is never mistaken for a complete one.
- **Explicit conventions.** Units, frames, velocity conventions and periodic
  or open boundaries are stated in the configuration and checked. They are
  never guessed from file names.
- **Fail closed.** A capability that is incomplete or unvalidated is refused
  at startup with a clear message. It does not run silently with degraded
  physics.
- **Interoperability.** CHUÍ reads GADGET/AREPO-style and monofonIC HDF5
  initial conditions and writes HDF5 snapshots with the canonical GADGET/AREPO
  group and dataset names, so existing analysis tools can read them.

## Current status

The code is large (about 217,000 lines of C++ across 17 modules), and its
parts are at different levels of maturity. This README uses four levels:

| Level | Meaning |
|---|---|
| **Validated** | Compared against reference solutions or other codes under the acceptance criteria of the [validation plan](docs/validation_plan.md), with the evidence recorded. |
| **Operational** | Run end-to-end on real cosmological inputs through the normal configuration-driven path. |
| **Implemented** | Compiled and covered by unit or integration tests. It has not been exercised in a science run. |
| **Experimental** | Present in source, but not yet built and tested, or refused at startup by default. |

No subsystem is yet declared **validated** under the validation plan. The
DMO results below are the closest to that bar.

### Simulations run so far

- **32³ DMO first light (September 2026).** First complete cosmological run
  through the normal `cosmosim_harness` path. It used an unmodified monofonIC
  PartType1 HDF5 initial-condition file and exercised IC ingestion, TreePM
  gravity, adaptive global timestepping to a target scale factor, HDF5
  snapshots and a clean exit. This established that the DMO pipeline works
  end to end. It was not a scientific test.
- **128³ DMO run with a preliminary AREPO comparison (2026).** A 128³ DMO
  simulation was run, and its matter power spectrum was compared with an
  AREPO run from matched initial conditions. The comparison was presented at
  RASAB 2026 and showed a discrepancy of about **1.8%**. This is a preliminary
  single-resolution comparison. It is not a convergence study, and its run
  artifacts are not archived in this repository. The formal matched-IC
  acceptance test, which uses
  [`tools/compare_dmo_arepo.py`](tools/compare_dmo_arepo.py) and checks the
  power-spectrum ratio, cross-correlation, halo mass function and particle
  displacements (see the [validation plan](docs/validation_plan.md)), is not
  yet recorded as passed.

### Build and test state

At the stabilization campaign of 2026-12-08, the main build presets compiled
with zero errors, and their test suites ran with these results:

| Preset | Tests | Passing | Not passing |
|---|---|---|---|
| `cpu-only-debug` | 237 | 207 | 28 failing, 2 skipped |
| `mpi-hdf5-fftw-debug` | 437 | 389 | 48 failing |
| `hdf5-release` | 254 | 226 | 27 failing, 1 skipped |
| `asan-debug` (unit tests, ASan + UBSan) | 140 | 119 | 20 failing, 1 skipped |

Every remaining failure is classified by root cause in the
[campaign ledger](docs/architecture/chui_stabilization_campaign_ii_20261208.md).
The most important open item is a unit-contract defect: the
`cosmology.box_size_*` keys are stored in Mpc, but some consumers read them as
code lengths. The two agree only when the code length unit is one comoving Mpc;
the shipped DMO decks use Mpc length units. CUDA, ThreadSanitizer and multi-node MPI have not
been verified.

### Capabilities by maturity

**Operational**

- Typed `.param.txt` configuration with validation, normalization, provenance
  records and a deterministic configuration hash.
- HDF5 initial-condition ingestion for GADGET/AREPO-style and monofonIC files.
- Periodic cosmological DMO evolution with TreePM gravity: a Barnes–Hut tree
  for short-range forces and an FFT particle mesh for long-range forces.
- Adaptive global (single-rung) kick–drift–kick timestepping with a
  scale-factor endpoint.
- HDF5 science snapshots with transactional completion markers.
- Serial matter power-spectrum measurement.

**Implemented** (compiled and covered by tests)

- Same-rank-count restart with exact-continuation checks.
- MPI domain decomposition, distributed TreePM, and single-file Parallel-HDF5
  snapshots.
- Godunov finite-volume hydrodynamics: MUSCL-Hancock, PPM and CTU
  reconstruction, with HLL-family Riemann solvers.
- Patch-based adaptive mesh refinement with conservative refluxing.
- Radiative cooling with a UV background, star formation, stellar feedback,
  stellar evolution and metal enrichment, and an effective multiphase ISM model.
- Friends-of-friends halo finding and run-health diagnostics.
- A Python analysis module (pybind11) for reading snapshots and running
  diagnostics.

These modules pass their own unit and integration tests, but none has been
used in a cosmological science run yet. Some have open test failures listed
in the campaign ledger.

**Experimental**

- Hierarchical (multi-rung) timestepping. It is opt-in, and the safe default
  is global stepping.
- Magnetohydrodynamics with constrained transport, including non-ideal terms
  (active development; several open defects).
- Black-hole and AGN models, and multigroup M1 radiative transfer.
- Massive neutrinos, cosmic rays, inline observables (Lyman-α forest, HI, SZ)
  and a radio-interferometer instrument model.
- CUDA acceleration.
- Restart with a different rank count, and the distributed power spectrum.
  Both are unsupported and refused at startup.

The detailed, dated record of every change and its validation evidence is
[`CURRENT_STATUS.md`](CURRENT_STATUS.md). Open defects are tracked in
[`docs/repair_open_issues.md`](docs/repair_open_issues.md).

## Architecture

```text
 .param.txt ──> typed config ──> normalized config + hash + provenance
                                        │
                                        v
 HDF5 ICs ──> IC ingestion ──> SimulationState (SoA, single owner per field)
                                        │
            ┌───────────────────────────┼───────────────────────────┐
            v                           v                           v
      TreePM gravity            hydro / AMR / MHD          baryonic source terms
            └───────────────────────────┼───────────────────────────┘
                                        v
                     scheduler-owned timestepping (KDK)
                                        │
                                        v
          HDF5 snapshots ── restart checkpoints ── analysis and diagnostics
```

Particle and cell state is stored as structures of arrays. Each runtime fact
has exactly one owner, and caches, ghost copies and diagnostic mirrors have
documented refresh rules. Code is organized by module: public headers live in
`include/cosmosim/<module>/` and implementations in `src/<module>/`. The
internal namespace is still `cosmosim`, from the project's earlier name.

| Module | Responsibility |
|---|---|
| `core` | Configuration, units, cosmology, state layout, time integration, memory governance |
| `gravity` | Tree, PM and TreePM solvers |
| `hydro`, `amr`, `mhd` | Finite-volume gas dynamics, mesh refinement, magnetic fields |
| `physics` | Cooling, star formation, feedback, stellar evolution, black holes |
| `radiation`, `neutrinos`, `cosmic_rays` | Additional physics (experimental) |
| `io` | Initial conditions, snapshots, restart checkpoints |
| `parallel` | Domain decomposition and MPI exchange |
| `analysis`, `observables`, `lightcone`, `spectral`, `instruments` | Diagnostics and synthetic observations |
| `workflows` | Runtime composition and the simulation driver |

See the [architecture overview](docs/architecture/overview.md) and the
[runtime ownership map](docs/architecture/runtime_truth_map.md).

## Building

### Requirements

- CMake 3.24 or newer and a C++20 compiler and standard library. GCC 13 is
  the tested compiler; GCC 9 is not supported.
- Python 3 (standard library only) for the `chui` launcher.

Optional dependencies, each enabled through a CMake preset:

| Dependency | Needed for |
|---|---|
| HDF5 1.10–1.14 (C API) | Initial conditions, snapshots, restart |
| FFTW 3 | Particle-mesh gravity and power spectra |
| MPI, Parallel HDF5, FFTW-MPI | Distributed runs and single-file parallel snapshots |
| OpenMP | Shared-memory threading |
| pybind11 | Python bindings |
| CUDA | GPU paths (experimental) |

### Build and test

A CPU-only build needs no optional dependencies:

```bash
cmake --preset cpu-only-debug
```

```bash
cmake --build --preset build-cpu-debug
```

```bash
ctest --preset test-cpu-debug --output-on-failure
```

For cosmological runs you need HDF5 and FFTW:

```bash
cmake --preset pm-hdf5-fftw-debug
```

```bash
cmake --build --preset build-pm-hdf5-fftw-debug
```

Release, MPI, sanitizer and native-tuned presets are listed in
[`docs/build_instructions.md`](docs/build_instructions.md).

## Quickstart

The repository ships a small 32³ DMO configuration,
`configs/chui_firstlight_32_smoke.param.txt`. Its initial-condition file is
not bundled. Generate a 32³ monofonIC file (or another GADGET/AREPO-style
HDF5 IC) whose box size, starting redshift and cosmology match the deck, and
place it at
`ics/chui_ic_32_10mpch_z24.hdf5`, then run:

```bash
./chui run configs/chui_firstlight_32_smoke.param.txt --preset pm-hdf5-fftw-debug
```

The launcher selects the built executable, starts MPI when the configuration
asks for more than one rank, and prints compact status lines
(`[CHUI][STEP]`, `[CHUI][SNAPSHOT]`, `[CHUI][DONE]`). Each run writes its
outputs under `outputs/<run_name>/`:

```text
outputs/<run_name>/
├── normalized_config.param.txt
├── provenance and runtime records
└── snapshots/
    ├── snap_001.hdf5
    ├── snap_001.complete
    └── ...
```

For the cosmological gas decks, [`tools/monofonic/`](tools/monofonic/README.md) makes the initial-condition
file with monofonIC.

The `.hdf5` files are standard HDF5 and can be opened with h5py or any
GADGET/AREPO-aware tool. The `.complete` files mark finished snapshots.
DMO runs need no other data. Runs with baryonic physics can use published
tables (stellar yields and winds, UV backgrounds, metal cooling), which are
not shipped with the code. Download and rebuild them, checked against pinned
SHA-256 values, with:

```bash
python3 tools/chui_data/chui_data.py fetch chui_data
```

See [`docs/chui_data_staging.md`](docs/chui_data_staging.md).
Launcher options, MPI usage and direct harness execution are covered in
[`docs/build_instructions.md`](docs/build_instructions.md); the snapshot
layout is described in [`docs/snapshot_hdf5_io.md`](docs/snapshot_hdf5_io.md).

## Documentation

| Topic | Document |
|---|---|
| Build, presets and launcher | [`docs/build_instructions.md`](docs/build_instructions.md) |
| Configuration keys | [`docs/configuration.md`](docs/configuration.md) |
| Snapshot and output schema | [`docs/output_schema.md`](docs/output_schema.md), [`docs/snapshot_hdf5_io.md`](docs/snapshot_hdf5_io.md) |
| Restart and checkpointing | [`docs/restart_checkpointing.md`](docs/restart_checkpointing.md) |
| Gravity | [`docs/tree_pm_coupling.md`](docs/tree_pm_coupling.md), [`docs/pm_gravity_solver.md`](docs/pm_gravity_solver.md), [`docs/tree_gravity_solver.md`](docs/tree_gravity_solver.md) |
| Hydrodynamics | [`docs/hydro_numerics.md`](docs/hydro_numerics.md) |
| Time integration | [`docs/time_integration.md`](docs/time_integration.md) |
| Memory governance | [`docs/memory_governance.md`](docs/memory_governance.md) |
| Validation plan | [`docs/validation_plan.md`](docs/validation_plan.md) |
| Profiling and benchmarks | [`docs/profiling.md`](docs/profiling.md) |
| Status and change history | [`CURRENT_STATUS.md`](CURRENT_STATUS.md), [`docs/repair_state_recap.md`](docs/repair_state_recap.md) |
| Known issues | [`docs/repair_open_issues.md`](docs/repair_open_issues.md), [`docs/releases/known_issues.md`](docs/releases/known_issues.md) |

## Roadmap

In order:

1. Close the open defects from the December 2026 stabilization campaign,
   starting with the box-size unit contract.
2. Complete DMO validation: the formal matched-IC comparison with AREPO,
   linear-growth tests, power-spectrum convergence, and MPI rank-equivalence.
3. Qualify memory and runtime at 256³ and 512³ on the target workstation and
   small-cluster hardware.
4. Validate hydrodynamics and AMR on standard test problems, then in
   cosmological boxes.
5. Calibrate and validate the galaxy-formation physics: cooling, star
   formation, feedback and enrichment.
6. Bring MHD, radiative transfer and the other extended physics through the
   same ladder.

## Contributing

Contributions are welcome: bug reports, test cases, validation comparisons,
documentation fixes and code. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md)
first. The project holds changes to a strict standard of numerical
correctness, documented interfaces and command-backed test evidence.
[`AGENTS.md`](AGENTS.md) records the same rules for automated contributors.

## Citing CHUÍ

No refereed paper describing CHUÍ has been published yet. If you use the code,
please cite the software repository. Citation metadata is in
[`CITATION.cff`](CITATION.cff), and GitHub's "Cite this repository" button
generates BibTeX from it. Please also cite the original authors of any
physics data tables your runs use; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

CHUÍ's source code and documentation are released under the
[MIT License](LICENSE). Copyright © 2026 Alexandre Kozlowski.

The repository contains no third-party data. The physics tables that some
runs need (stellar yields and winds, UV backgrounds, metal cooling and ion
rates) come from published datasets. They are managed separately from the
code and are **not** covered by the MIT License. Their sources, citations and
licensing status are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
