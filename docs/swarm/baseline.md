# Phase 0 baseline

Code under test: `906f810` (`2d3f359` plus the swarm kit; `git diff 2d3f359 906f810` touches no source, test or CMake file).
Later commits made on this branch during the run change only this file.
Machine: cloud container, 4 CPUs, 16 GB, no GPU, Ubuntu 24.04, run as root. GCC 13, CMake 3.28.3, Open MPI 4.1.6,
parallel HDF5 1.10.10, FFTW 3.3.10, `python3` with numpy 2.5.5 and h5py 3.16.0. No pybind11.
OMPI variables: `OMPI_ALLOW_RUN_AS_ROOT=1`, `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`, `OMPI_MCA_rmaps_base_oversubscribe=1`.

## Commands

Each preset, one at a time:

```bash
cmake --preset <preset>
tools/swarm/swarm.sh build <build preset> -j4 -- -k 0      # no build preset: cmake --build build/<preset> -j4 -- -k 0
tools/swarm/swarm.sh test <test preset>                    # no test preset: ctest --test-dir build/<preset> --output-on-failure
```

Build trees are removed after each preset to save disk.

## Results

| Preset | Configure | Build | Passed | Skipped | Failed | Build time | Test time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu-only-debug` | ok | ok | 248 of 252 | 4 | 0 | 299 s | 1750 s |
| `mpi-hdf5-fftw-debug` | ok | ok | 478 of 481 | 1 | 2 | 336 s | 2960 s |
| `hdf5-debug` | ok | ok | 275 of 277 | 2 | 0 | 302 s | 1592 s |
| `pm-hdf5-fftw-debug` | ok | ok | 284 of 285 | 1 | 0 | 278 s | 1840 s |
| `mpi-serial-hdf5-fftw-debug` | ok | ok | 467 of 468 | 1 | 0 | 356 s | 3183 s |
| `python-debug` | ok | ok | 249 of 253 | 4 | 0 | 278 s | 1410 s |
| `asan-debug` | ok | ok | 247 of 252 | 4 | 1 | 443 s | 5814 s |
| `cpu-only-release` | ok | ok | 248 of 252 | 4 | 0 | 373 s | 456 s |
| `hdf5-release` | ok | ok | 275 of 277 | 2 | 0 | 450 s | 432 s |
| `mpi-release` | ok | ok | 295 of 303 | 8 | 0 | 364 s | 478 s |
| `mpi-hdf5-fftw-release` | ok | ok | 478 of 481 | 1 | 2 | 395 s | 937 s |
| `cpu-only-release-native` | ok | ok | 248 of 252 | 4 | 0 | 331 s | 377 s |
| `cpu-only-release-lto` | ok | ok | 248 of 252 | 4 | 0 | 1128 s | 390 s |
| `cpu-only-release-native-lto` | ok | ok | 248 of 252 | 4 | 0 | 1139 s | 397 s |
| `mpi-hdf5-fftw-release-native` | ok | ok | 478 of 481 | 1 | 2 | 406 s | 980 s |
| `mpi-hdf5-fftw-release-lto` | ok | ok | 478 of 481 | 1 | 2 | 2310 s | 917 s |
| `mpi-hdf5-fftw-release-native-lto` | ok | ok | 478 of 481 | 1 | 2 | 2921 s | 947 s |

`python-debug` was run later, at `fd82c21` on `swarm/integration`, with Python 3.13.18 and pybind11 3.1.0
(`python3 -m pip install --break-system-packages "pybind11[global]==3.1.0"`), so the machine description above (no
pybind11) does not apply to that row. Phase 0 recorded it as blocked because configure could not find pybind11.

## Skipped tests

- `cpu-only-debug`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `mpi-hdf5-fftw-debug`: `integration_mhd_composition_production_path`
- `hdf5-debug`: `integration_mhd_composition_production_path`, `unit_treepm_amr_force_resolution`
- `pm-hdf5-fftw-debug`: `integration_mhd_composition_production_path`
- `mpi-serial-hdf5-fftw-debug`: `integration_mhd_composition_production_path`
- `python-debug`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `asan-debug`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `cpu-only-release`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `hdf5-release`: `integration_mhd_composition_production_path`, `unit_treepm_amr_force_resolution`
- `mpi-release`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `integration_mhd_composition_transaction_mpi_np2`, `integration_mhd_composition_transaction_mpi_np4`, `integration_mhd_composition_donor_stream_mpi_np2`, `integration_mhd_composition_donor_stream_mpi_np4`, `unit_treepm_amr_force_resolution`
- `mpi-hdf5-fftw-release`: `integration_mhd_composition_production_path`
- `cpu-only-release-native`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `cpu-only-release-lto`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `cpu-only-release-native-lto`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `mpi-hdf5-fftw-release-native`: `integration_mhd_composition_production_path`
- `mpi-hdf5-fftw-release-lto`: `integration_mhd_composition_production_path`
- `mpi-hdf5-fftw-release-native-lto`: `integration_mhd_composition_production_path`

## Failures

### `integration_hierarchical_treepm_workflow_np2` and `_np4`

Both fail in all five presets with MPI and parallel HDF5: `mpi-hdf5-fftw-debug`, `mpi-hdf5-fftw-release`,
`-release-native`, `-release-lto` and `-release-native-lto`. A rank other than 0 aborts with
`RESTART_SET_NOT_ACCEPTED: no completion marker '/tmp/cosmosim_tests/hierarchical_treepm_qualification/restart_001.complete'`.
The one-rank variant passes. They failed again in `mpi-hdf5-fftw-debug` with nothing else running:

```bash
ctest --test-dir build/mpi-hdf5-fftw-debug -R hierarchical_treepm_workflow_np --output-on-failure
```

Cause not investigated. The restart-set marker is also the subject of order C1; no link is established.

### `asan-debug`: `integration_mhd_nonideal_reference_hall` times out at 1800 s

The test ran with no other test or build in progress. After the preset run, the same binary was rebuilt and run
directly, without the ctest time limit. It passed (exit 0) in 1727 s, 73 s under the limit, so the limit is marginal
for this build. The limit was not changed.

```bash
cmake --preset asan-debug
cmake --build build/asan-debug -j4 --target test_integration_mhd_nonideal_reference
./build/asan-debug/test_integration_mhd_nonideal_reference hall
```

## Blocked presets

`cuda-debug`, `cuda-release`, `mpi-cuda-hdf5-fftw-debug`: no GPU. Not run.
`cpu-debug` is an alias of `cpu-only-debug` and is not run twice.
