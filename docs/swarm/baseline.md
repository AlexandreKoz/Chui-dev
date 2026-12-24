# Phase 0 baseline

Code under test: `906f810` (`2d3f359` plus the swarm kit; `git diff 2d3f359 906f810` touches no source, test or CMake file).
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
| `python-debug` | failed (exit 1) | not run | - | - | - | 0 s | 0 s |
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

## Skipped tests

- `cpu-only-debug`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`
- `mpi-hdf5-fftw-debug`: `integration_mhd_composition_production_path`
- `hdf5-debug`: `integration_mhd_composition_production_path`, `unit_treepm_amr_force_resolution`
- `pm-hdf5-fftw-debug`: `integration_mhd_composition_production_path`
- `mpi-serial-hdf5-fftw-debug`: `integration_mhd_composition_production_path`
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

## Failures

### `mpi-hdf5-fftw-debug`: `integration_hierarchical_treepm_workflow_np2` and `_np4`

A rank other than 0 aborts with
`RESTART_SET_NOT_ACCEPTED: no completion marker '/tmp/cosmosim_tests/hierarchical_treepm_qualification/restart_001.complete'`.
The one-rank variant passes. Both failed again when rerun with no other test running (a build was in progress):

```bash
ctest --test-dir build/mpi-hdf5-fftw-debug -R hierarchical_treepm_workflow --output-on-failure
```

Cause not investigated. The restart-set marker is also the subject of order C1; no link is established.

## Blocked presets

`cuda-debug`, `cuda-release`, `mpi-cuda-hdf5-fftw-debug`: no GPU. Not run.
`cpu-debug` is an alias of `cpu-only-debug` and is not run twice.
