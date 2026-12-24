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
| `cpu-only-debug` | ok | ok | 248 of 252 | 4 | 0 | 299 s | 1749 s |

## Skipped tests

`cpu-only-debug`: `integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`,
`integration_mhd_composition_transaction_governed`, `unit_treepm_amr_force_resolution`.

## Blocked presets

`cuda-debug`, `cuda-release`, `mpi-cuda-hdf5-fftw-debug`: no GPU. Not run.
`cpu-debug` is an alias of `cpu-only-debug` and is not run twice.
