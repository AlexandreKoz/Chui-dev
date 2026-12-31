# Build instructions

This page is the authoritative build and dependency workflow for CosmoSim.

## Supported toolchain baseline

Attempt 1 recovery is source-only and unvalidated. The
[20261012 handoff](repair/treepm_deep_hotpath_attempt1_closure_20261012.md)
contains the manual first-light, numerical, MPI and performance gates.

- CMake >= 3.24
- C++20 compiler **and standard library** with the facilities used by CHUÍ. Configure probes `#include <span>` / `std::span` instead of trusting `CMAKE_CXX_STANDARD` alone. GCC 9 / libstdc++ 9 is therefore unsupported for the current tree; newer toolchains are accepted by capability rather than by a hard-coded compiler brand/version.
- Ninja (recommended generator)

Optional dependencies are feature-gated and preset-driven:

- MPI (`COSMOSIM_ENABLE_MPI`)
- HDF5 (`COSMOSIM_ENABLE_HDF5`)
- FFTW (`COSMOSIM_ENABLE_FFTW`)
- CUDA/cuFFT (`COSMOSIM_ENABLE_CUDA`)
- Python + pybind11 (`COSMOSIM_ENABLE_PYTHON`)

## Preset matrix (recommended)

| Preset | Intended use |
|---|---|
| `cpu-only-debug` | Default local development and most CI-facing checks |
| `cpu-debug` | Compatibility configure alias for `cpu-only-debug`, matching the `build-cpu-debug`/`test-cpu-debug` shorthand |
| `cpu-only-release` | Performance sanity on CPU-only builds |
| `hdf5-debug` | Snapshot/restart/provenance schema and I/O work |
| `hdf5-release` | Optimized snapshot/restart/IC I/O paths (built and tested in CI since Campaign II) |
| `pm-hdf5-fftw-debug` | PM/TreePM validation with HDF5+FFTW |
| `mpi-hdf5-fftw-debug` | Required distributed feature-complete validation surface (MPI+HDF5+FFTW/FFTW-MPI) |
| `mpi-hdf5-fftw-checked` | Same features and assertions as `mpi-hdf5-fftw-debug`, compiled with `-O2 -g` so the test suite runs faster; harder to step through in a debugger. Its test preset runs up to 4 CPUs of tests at once (override with `ctest -j`) |
| `cuda-debug` | Single-rank CUDA PM development surface |
| `mpi-cuda-hdf5-fftw-debug` | Distributed gravity + CUDA infrastructure surface |
| `asan-debug` | Address-sanitizer safety checks |
| `mpi-release` | MPI-only release smoke; not HDF5/FFTW/TreePM restart coverage |
| `cuda-release` | GPU-capable build path |

## Standard developer path (CPU-only)

```bash
cmake --preset cpu-only-debug
cmake --build --preset build-cpu-debug
ctest --preset test-cpu-debug --output-on-failure
```

## Running CHUÍ

The repository-root `chui` launcher is the normal POSIX/Linux/WSL operator interface. It uses only the Python 3 standard library and remains a thin orchestration layer over the existing `cosmosim_harness`; scientific configuration stays exclusively in the typed `.param.txt` path.

After building one runnable preset, use:

```bash
./chui run configs/chui_firstlight_32_smoke.param.txt
```

That deck reads `ic_file = ../ics/chui_ic_32_10mpch_z24.hdf5`. IC paths are
resolved relative to the config file, so place the IC at
`ics/chui_ic_32_10mpch_z24.hdf5` in the repository root. The external monofonIC
file is not bundled; its box size, starting redshift and cosmology must match
the deck.

If multiple preset build trees contain `cosmosim_harness`, the launcher fails with the available choices rather than executing an arbitrary binary. Select one deterministically with `--preset`, or bypass preset discovery with `--exe`. For non-quiet launches, a single `[CHUI][LAUNCH]` line records the selected executable, build directory, serial/MPI mode, and requested rank count before `exec` replaces the wrapper process:

```bash
./chui run CONFIG --preset pm-hdf5-fftw-debug
./chui run CONFIG --exe /absolute/path/to/cosmosim_harness
```

For a known CMake build, `./chui run CONFIG` asks the C++ harness preflight to parse the authoritative `.param.txt` and return `parallel.mpi_ranks_expected`. If the value is greater than one, the launcher composes the MPI command automatically; Python does not implement a second scientific parser and never rewrites the config. An explicit `--mpi N` remains supported but must agree with the typed config. The MPI launcher is taken from the selected build's `CMakeCache.txt` when available, otherwise `mpiexec`/`mpirun` is resolved from `PATH`. If the selected build explicitly has `COSMOSIM_ENABLE_MPI=OFF`, automatic or explicit multi-rank launch fails before starting multiple independent serial processes. Arguments after `--` remain expert MPI-launcher passthrough:

```bash
./chui run CONFIG --preset mpi-hdf5-fftw-release --mpi 8
./chui run CONFIG --preset mpi-hdf5-fftw-debug --mpi 2 -- --bind-to core
```

### MPI/OpenMP placement

Open MPI binds each rank to one core by default. For a hybrid MPI+OpenMP
rank that silently confines all OpenMP threads of the rank to a single
physical core (the October 2026 TreePM investigation measured ~199% CPU for
four threads, i.e. half the expected throughput). When the selected launcher
reports `Open MPI` from `--version`, `./chui run` therefore adds an explicit
placement before any passthrough arguments:

| Launch | Added arguments |
|---|---|
| one rank | `--bind-to none` |
| N > 1 ranks with `OMP_NUM_THREADS=T` | `--map-by slot:PE=T --bind-to core` |
| N > 1 ranks without `OMP_NUM_THREADS` | `--bind-to none` |

Any placement flag after `--` (`--bind-to`, `--map-by`, `--cpu-set`,
`--rankfile`, ...) replaces this policy, and `--no-auto-binding` disables it.
The chosen arguments are printed as `auto_binding=` in the `[CHUI][LAUNCH]`
record. Other MPI implementations (for example MPICH/Hydra, which does not
bind by default) are launched unchanged. Verify placement with
`-- --report-bindings` or by checking that the process CPU usage approaches
`100% x OMP_NUM_THREADS` per rank.

Native progress reporting is owned by the C++ runtime, not the launcher. The default direct harness and launcher paths emit bounded rank-0 status. Under MPI, `run_directory` is the shared/logical run location while `rank_directory` identifies rank 0's rank-local artifacts. With the normal Parallel-HDF5 science layout a committed snapshot record names the one ordinary `snap_###.hdf5` analysis product plus its transactional `.complete` marker. Explicit legacy `sharded` mode instead reports the logical member count and labels rank 0's member as a member, never as the complete science state. Presentation controls are:

```text
--quiet
--status-every N
--status-seconds SEC
```

For example:

```bash
./chui run CONFIG --status-every 5 --status-seconds 20
./chui run CONFIG --quiet
```

The direct executable remains fully supported:

```bash
./build/<preset>/cosmosim_harness CONFIG
```

`./chui run CONFIG --resume PATH` continues from a checkpoint; see "Resuming from the command line" in
`docs/restart_checkpointing.md`.

`./chui --help` and `./chui run --help` document the complete launcher surface. The root launcher is currently POSIX/Linux/WSL-first; platforms that do not support it can invoke `cosmosim_harness` directly. External `chui_telemetry.py` process telemetry remains optional diagnostic tooling and is never launched implicitly.

## HDF5 path

The supported HDF5 source/API range is **1.10.x through 1.14.x** and CHUÍ consumes the **HDF5 C API**; the unused HDF5 C++ bindings are not a source or installed-package dependency. Object inspection uses stable handle/type queries rather than version-sensitive unversioned `H5Oget_info_by_name` signatures. CMake fails closed below 1.10 and on unqualified HDF5 2.x.

`HDF5_IS_PARALLEL` is recorded only as provider metadata. Production capability truth comes from a compile/link probe against the exact selected headers/libraries and MPI stack using `H5Pset_fapl_mpio` and `H5Pset_dxpl_mpio`. On distro systems that install serial and OpenMPI HDF5 together, CHUÍ prefers the parallel C wrapper (`h5pcc`, `h5pcc.openmpi`, or `h5pcc.mpich`) unless the user explicitly selected `HDF5_ROOT`, `HDF5_DIR`, or `HDF5_C_COMPILER_EXECUTABLE`. `feature_hdf5_parallel=true` therefore means the MPIO calls actually linked, not merely that aggregate CMake metadata claimed parallel support. Serial HDF5 is valid for serial output and the explicit legacy `output.snapshot_layout=sharded` MPI compatibility backend.

The MPIO `CheckCXXSourceCompiles` result is deliberately invalidated immediately before each configure-time capability check. This prevents a cached `TRUE`/`FALSE` from a previously selected HDF5 prefix or MPI toolchain from suppressing the new proof. The configure regression poisons the cached result to `FALSE`, requires the `Performing Test COSMOSIM_HDF5_MPIO_CAPABILITY_PROBE` test to execute and succeed on a known Parallel-HDF5 preset, and—where a serial HDF5 C wrapper is installed—verifies that `COSMOSIM_REQUIRE_PARALLEL_HDF5=ON` rejects it.

`COSMOSIM_REQUIRE_PARALLEL_HDF5=ON` turns that capability into a configure-time hard requirement. The production `mpi-hdf5-fftw-debug` and `mpi-hdf5-fftw-release` presets enable it, so they cannot configure successfully against serial HDF5 and later fail during a normal `snapshot_layout=auto` run. `mpi-serial-hdf5-fftw-debug` is the explicitly named compatibility configure surface when sharded output is intentionally being tested.

`COSMOSIM_SELECT_SERIAL_HDF5=ON` (set by `mpi-serial-hdf5-fftw-debug`) makes that compatibility surface actually select a serial provider. Previously every MPI configure preferred the parallel wrapper, so on hosts with both `libhdf5-dev` and `libhdf5-openmpi-dev` installed the "serial" preset silently built and tested Parallel HDF5. With the option on, CHUÍ does not auto-prefer `h5pcc`; it selects `h5cc.serial`/`h5cc` unless `HDF5_ROOT`, `HDF5_DIR` or `HDF5_C_COMPILER_EXECUTABLE` is given explicitly, and configure fails if the selected provider passes the MPIO probe. The option conflicts with `COSMOSIM_REQUIRE_PARALLEL_HDF5=ON`. Reconfigure an existing serial-preset build directory from scratch, because the previously cached wrapper path takes precedence.

### Feature-switch inclusion contract

Feature switches (`COSMOSIM_ENABLE_*`, `COSMOSIM_HAVE_*`, `COSMOSIM_HDF5_PARALLEL`) are
defined only in the generated `cosmosim/core/build_config.hpp`, never on the compiler
command line. Any file that tests one in a preprocessor directive must
`#include "cosmosim/core/build_config.hpp"` directly, before the test. Otherwise the
macro is undefined, evaluates to 0, and the disabled branch is compiled silently. For
example, `<mpi.h>` gets skipped while `MPI_Init` is still called, or a CUDA runtime
reports no device. `scripts/ci/check_feature_macro_includes.py` enforces the rule from
`scripts/ci/check_repo_hygiene.sh`.

Since Campaign II (WP11) the checker strips comments first, joins `\`-continued
directives, and only accepts an include that is outside every conditional block (an
include guard is not a condition). Before this, an include under `#if 0`, an include
under `#ifdef X`, and a `#if \` test whose macro sat on the next line all passed.
`check_feature_macro_includes.py --self-test` runs the fixtures under
`scripts/ci/fixtures/feature_macros/` (`bad_*` must be flagged, `good_*` must pass), and
hygiene runs it before the repository scan. Every first-party C++ translation unit is
also compiled with `-Wundef -Werror=undef` (GCC/Clang), so a feature switch reached
through another macro, which the script cannot trace, still fails to compile.

### Running the MPI test suite as root (containers)

OpenMPI refuses to start as root and, on small hosts, to oversubscribe cores. In a
disposable container, export before `ctest`:

```bash
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_btl_vader_single_copy_mechanism=none
```

```bash
cmake --preset hdf5-debug
cmake --build --preset build-hdf5-debug
ctest --preset test-hdf5-debug --output-on-failure
```

## PM/TreePM + HDF5 + FFTW path

```bash
cmake --preset pm-hdf5-fftw-debug
cmake --build --preset build-pm-hdf5-fftw-debug
ctest --preset test-pm-hdf5-fftw-debug --output-on-failure
```

When `libfftw3_omp` is found (Debian/Ubuntu: part of `libfftw3-dev`) and
OpenMP is enabled, PM FFT plans run on `omp_get_max_threads()` threads; the
configure log prints `CHUI dependency: FFTW OpenMP threads=ON`. Pass
`-DCOSMOSIM_ENABLE_FFTW_THREADS=OFF` to keep serial FFTW, for example when PM
forces must be independent of `OMP_NUM_THREADS` at round-off level.

## Distributed gravity development path (MPI + HDF5 + FFTW)

```bash
cmake --preset mpi-hdf5-fftw-debug
cmake --build --preset build-mpi-hdf5-fftw-debug
ctest --preset test-mpi-hdf5-fftw-debug --output-on-failure
```

This preset is the required CI lane for accepted distributed PM/TreePM, workflow restart, gas migration,
hydro interface, AMR boundary/reflux, and multi-rank gravity validation. It requires MPI C++ tooling, HDF5,
serial FFTW, and FFTW-MPI (`fftw3_mpi`; Debian/Ubuntu package `libfftw3-mpi-dev`). To qualify the default
analysis-ready one-file MPI science snapshot backend, the HDF5 selected by this preset must additionally be
MPI-enabled Parallel HDF5; a serial-HDF5 MPI build is reported explicitly and cannot silently masquerade as
that capability. The `mpi-release` preset is intentionally MPI-only smoke coverage and must not be cited as
FFT-PM, HDF5, restart-topology, or Parallel-HDF5 evidence.


## Toolchain and dependency provenance

### GCC 13 with one system provider family on Linux Mint/Ubuntu

Use a fresh build directory/preset variant when changing compilers or providers.
These commands assume GCC 13, Ninja, system MPI, Parallel HDF5 C and
FFTW/FFTW-MPI development packages are already installed. Inspect `command -v`
results; select wrappers from the intended system/module stack.

```bash
command -v gcc-13 g++-13 mpicc mpicxx h5pcc
env -u CONDA_PREFIX -u CMAKE_PREFIX_PATH -u CPATH -u CPLUS_INCLUDE_PATH -u LIBRARY_PATH -u LD_LIBRARY_PATH \
  cmake --preset mpi-hdf5-fftw-release \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
  -DMPI_C_COMPILER="$(command -v mpicc)" \
  -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
  -DHDF5_C_COMPILER_EXECUTABLE="$(command -v h5pcc)"
cmake --build --preset build-mpi-hdf5-fftw-release
ctest --preset test-mpi-hdf5-fftw-release --output-on-failure
```

Run from a shell whose PATH resolves those wrappers to the intended provider;
unsetting `CONDA_PREFIX` alone does not change PATH. Where the distro uses
`h5pcc.openmpi` or `h5pcc.mpich`, substitute that selected wrapper. For a module
stack, retain its required library paths instead of removing them. Check
compiler path/version, MPI libraries, HDF5 wrapper/includes/libraries, MPIO
capability and FFTW-MPI target in configure output and generated
`cosmosim_build_metadata.json`. Replace a cache selecting GCC 9 with a fresh
build directory. CMake never silently replaces the user's compiler or shell.

The refreshed C++20 probe checks the standard library. Parallel-HDF5 admission
requires parallel headers and linked MPIO APIs. Known Conda/system HDF5 header
and library mixtures fail with selected paths; native configure also executes
an exact header/runtime-version check. Cross builds explicitly defer that
runtime check. FFTW-MPI is compile/link checked against selected MPI. Identical
versions alone cannot prove arbitrary custom providers have compatible ABIs.

### Portable and native experiments

Portable `cpu-only-release` and `mpi-hdf5-fftw-release` remain unchanged.
Each has optional `-native`, `-lto` and `-native-lto` configure/build/test variants,
for example `mpi-hdf5-fftw-release-native-lto` and
`build-mpi-hdf5-fftw-release-native-lto`. `COSMOSIM_ENABLE_NATIVE_CPU=ON` checks
GCC/Clang support and applies `-march=native -ffp-contract=off` to C++ targets
only: fused multiply-add would otherwise change rounding relative to the portable
build and break bitwise order-independence contracts. These are
host-specific experiments; use the portable variant for heterogeneous nodes.
LTO uses existing `COSMOSIM_ENABLE_LTO`/IPO capability checks. No fast-math
option is added. Compare builds with identical normalized scientific settings,
inputs, target IDs, thread/rank placement and warmup policy.

Metadata records actual Git HEAD when available and a separate sorted source
manifest SHA-256. Archives label `source-archive-manifest-sha256:...`; their Git
identity remains `unavailable`. `source_manifest.sha256` lists included source,
documentation and config paths with hashes. Compiler/provider identity and run
configuration remain separate from source identity. Reconfigure after applying
an archive patch or changing Git HEAD before collecting provenance.

The tracked `chui` launcher is executable. Archive extraction can lose mode
bits; use `python3 ./chui run CONFIG --preset PRESET`, or `chmod +x chui`.

Every configure reports the selected C++ compiler path/version and the resolved MPI, HDF5, FFTW, and FFTW-MPI providers that are relevant to the chosen preset. `cosmosim_build_metadata.json` also records `feature_hdf5_parallel`, so launcher/runtime diagnostics can distinguish a normal HDF5 build from a build capable of the one-file MPI science backend. If a Conda MPI wrapper is combined with a system compiler/HDF5 stack, CMake emits a mixed-prefix warning instead of silently overriding the user's selection. This is a risk diagnostic, not a blanket Conda prohibition.

For a normal native Linux stack, prefer one coherent compiler/MPI/HDF5/FFTW provider family (distribution packages or one HPC module stack). If an explicit custom stack is required, use local `CMakeUserPresets.json` overrides and verify the configure provenance before building.

## MPI and GPU paths

`parallel.gpu_devices > 0` now acts as an explicit runtime request for the CUDA PM assignment/interpolation path. This request is **not** silently downgraded: the runtime validates visible devices and raises a clear error if CUDA was requested but no compatible runtime devices are present.

```bash
cmake --preset mpi-release
cmake --build --preset build-mpi-release
ctest --preset test-mpi-release --output-on-failure

cmake --preset cuda-release
cmake --build --preset build-cuda-release
ctest --preset test-cuda-release --output-on-failure
```

> GPU preset availability depends on CUDA toolkit/compiler/runtime environment.

## Python bindings path

```bash
cmake -S . -B build/py \
  -DCOSMOSIM_ENABLE_PYTHON=ON \
  -DCOSMOSIM_ENABLE_HDF5=ON \
  -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
cmake --build build/py --target cosmosim_python_package
ctest --test-dir build/py --output-on-failure
```

## Generated build metadata

Every configure run emits:

- `cosmosim_feature_summary.txt`
- `cosmosim_build_metadata.json`

in the build directory. Keep these artifacts for reproducibility and incident debugging.

## Common troubleshooting

- Missing HDF5: set `-DHDF5_ROOT=/path/to/hdf5`.
- Missing FFTW in feature preset: set `-DPKG_CONFIG_PATH=/path/to/fftw/lib/pkgconfig`.
- Custom toolchain paths: copy `CMakeUserPresets.json.example` to `CMakeUserPresets.json` and edit locally (do not commit).


## OpenMP shared-memory execution

OpenMP is enabled by default when CMake can find `OpenMP::OpenMP_CXX` and may be
disabled explicitly with `-DCOSMOSIM_ENABLE_OPENMP=OFF`. In an OpenMP build,
`parallel.omp_threads = N` controls the actual runtime team size; `0` requests
the runtime default. A non-OpenMP build remains functional but rejects thread
requests above one. Runtime capability output reports the compiled, requested,
and active thread state. Current real OpenMP work includes the active Tree
gravity traversal and production FFT analysis.

## Install/export consumer

CosmoSim installs public headers, the generated `build_config.hpp`, libraries,
and CMake package metadata. A downstream CMake project can use:

```cmake
find_package(CosmoSim CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE CosmoSim::core CosmoSim::analysis)
```

A typical local validation is:

```bash
cmake --install build/cpu-only-debug --prefix /tmp/cosmosim-install
cmake -S /path/to/consumer -B /tmp/cosmosim-consumer \
  -DCMAKE_PREFIX_PATH=/tmp/cosmosim-install
cmake --build /tmp/cosmosim-consumer
```

## P6 follow-up qualification

The P6 source campaign deliberately executed no configure/build/compiler,
tests, MPI runs, benchmarks or scientific validation. Existing build/test floors
remain required for the second campaign. The exact staged matrix and evidence
requirements are in [p6_validation_campaign_plan_20261006.md](repair/p6_validation_campaign_plan_20261006.md).
Optional modes must not become defaults until those gates are accepted.

## Unified TreePM recovery manual validation — 20261010

No configure, build, or test command was executed during this implementation.
Run the following on a host with the corresponding preset dependencies:

```bash
./scripts/ci/check_repo_hygiene.sh
cmake --preset cpu-only-debug
cmake --build --preset build-cpu-debug
ctest --preset test-cpu-debug --output-on-failure
cmake --preset pm-hdf5-fftw-debug
cmake --build --preset build-pm-hdf5-fftw-debug
ctest --preset test-pm-hdf5-fftw-debug --output-on-failure -R 'tree_pm|treepm|hierarchical|dmo_zeldovich'
cmake --preset mpi-hdf5-fftw-release
cmake --build --preset build-mpi-hdf5-fftw-release
ctest --preset test-mpi-hdf5-fftw-release --output-on-failure -R 'tree_pm|treepm|hierarchical|dmo_zeldovich'
```

OpenMP is enabled when available. Verify observed workers in benchmark records;
an environment request does not prove that OpenMP was compiled or that the OS
provided the requested team. The Release MPI preset requires the repository's
Parallel-HDF5/FFTW-MPI dependency contract. `bench_tree_pm_sweep` is deliberately
a single-owner diagnostic, including in that build; run distributed scientific
checks through the registered MPI tests. Exact frozen-snapshot, Ewald, sweep,
perf and hierarchical diagnostic commands are in the
[campaign handoff](repair/treepm_unified_performance_recovery_20261010.md).

## Offline TreePM qualification tools

`treepm_sweep.py`, `hierarchical_dmo_qualification.py` and their shared snapshot
reader support Python 3.8 with compatible NumPy/h5py installations. The CMake
Python interpreter discovery previously declared no repository-wide numeric
minimum; this scoped workflow requirement does not change binding requirements.
`python_treepm_snapshot_tools` is registered when Python >=3.8 is found,
independently of `COSMOSIM_ENABLE_PYTHON`. Its missing-package exit 77 is an
explicit dependency skip, never a scientific pass. The MPI/HDF5/FFTW presets
require Parallel HDF5; CI installs `libhdf5-openmpi-dev` accordingly. Recovery
Ewald qualification requires FFTW and is not registered as a CPU-only success.
See the [source-only repair commands](repair/treepm_p1p5_qualification_and_test_reliability_repair_20261010.md).
