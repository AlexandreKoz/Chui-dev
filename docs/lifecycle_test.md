# Lifecycle test

`tests/support/lifecycle_harness.hpp` runs one `.param.txt` deck through the lifecycle a requirement needs. A test
fills a `LifecycleCase` and calls `runLifecycle`. It registers with one line in `CMakeLists.txt`:

```cmake
chui_add_lifecycle_test(lifecycle_my_row tests/integration/test_lifecycle_my_row.cpp)
```

This gives `integration_lifecycle_my_row_mpi_np1`, `np2`, `np4` and `integration_lifecycle_my_row_ranks`.
`tests/integration/test_lifecycle_amr_gas.cpp` with `tests/decks/lifecycle/amr_gas.param.txt` is the worked example.
`lifecycle_amr_gas_three_level` is the same source with two refinements (`CHUI_LIFECYCLE_THREE_LEVEL`). It sets
`treepm_rcut_cells = 6.2`, because the default 6.25 cells is exactly a distance between cell centres on the second
refined level, and `hydro_dual_energy = thermal_fraction`, because the gas is nearly pressureless. It allows cell
forces to differ by 1e-4 between rank counts (owner, 2026-12-30).

## Stages

| Stage | What must hold |
| --- | --- |
| direct | the deck runs all its steps and writes a snapshot and a checkpoint each step |
| regrid | `regrid_step` adds a finer level, at least `min_amr_level`, and every split cell keeps its mass, momentum, total energy, metals and composition lanes, measured against the same step with regrid off |
| readback | the snapshot read from disk equals the state |
| restart | a run resumed at `restart_step` equals the direct run |
| retry | a step rejected at each `retry_points` entry equals a clean step at the accepted dt |
| refusal | each `refusals` entry fails on every rank with its message and writes no snapshot or checkpoint |
| ranks | 1, 2 and 4 ranks give the same result |

The retry uses `ReferenceWorkflowOptions::global_step_test_reject_point`, so the deck needs
`numerics.global_step_max_retries = 1` or more, and global time steps.

## What is compared

Everything the run stores, unless the case names it: particles and their sidecar, gas cells, patches, composition,
magnetic faces, radiation moments, star, black hole and tracer records, flux registers, AMR time history, module
sidecars and state metadata (`tests/support/lifecycle_record.cpp`). Restart, retry and ranks add the checkpoint:
integrator, PM cadence, time-step schedulers, force cache, output cadence, random number state and distributed gravity
state. The record code names every member of each type, so a new member stops it compiling until someone decides how
it is compared.

A gas composition is compared cell by cell as `composition.*` (a checkpoint holds it as a module sidecar, which the
harness restores), and in readback against the `CHUI_*` composition datasets. `lifecycle_amr_gas_species` is the
example with tracked species. `CHUI_MeanMolecularWeight` is derived and not in a checkpoint, so a case names it.

Readback compares the state with what the snapshot reader loads. The composition lanes, `OwningPatchIDs` and
`/MHD/FaceFlux` are read from the files directly. Any other dataset the reader does not load appears as
`dataset:<path>` and fails until the case names it. Checkpoint-only state is not part of a snapshot.

Counts, IDs and digests are always exact.

Two things are not covered. Regrid conservation does not check magnetic flux, magnetic energy or radiation, so a case
that holds them must check them in `check`. Readback does not compare HDF5 attributes.

## Leaving something out

Every one of these needs a reason, and the log prints it at the start and again before `PASS`:

| Case field | Effect |
| --- | --- |
| `regrid_omits`, `restart_omits`, `retry_omits`, `readback_omits`, `rank_omits` | a field, or a prefix ending in `*`, that stage does not compare. A name that matches nothing fails |
| `regrid`, `restart`, `retry`, `readback`, `ranks` | tolerances. All are exact by default. A requirement takes its numbers from its specification or measures them, and never loosens an existing one |
| `not_applicable` | a stage, with the quoted specification reason. The reviewer must agree |
| `no_check_reason` | the case has no `check` of its own |
| `retry_points_reason` | a default retry point is left out |

A case with no refusal must mark the refusal stage not applicable. `min_amr_level` below 1, an empty refusal message
and an empty `retry_points` are refused. `regrid_dt_time_code`, `initial_state` and `damage_for_self_test` are printed
too. `initial_state` is only for a deck that cannot build its state, and a run that needs it does not show
source-complete condition 1.

The `override` lines in the log show how the runs differ from the deck file.

## Plugging in

- `overrides`: deck changes.
- `write_inputs`: writes the ICs or tables the deck names.
- `check`: budgets and fields after every run. It gets the report, this rank's checkpoint, the merged snapshot, the
  run's output directory and the gathered record.
- `record_extra`: more state to compare. A rank adds only what it owns.
- `refusals`: an override (for example `parallel.process_memory_budget_bytes`) or a `phase:rank` fault for
  `COSMOSIM_MPI_TEST_FAULT`, with the message every rank must report.
- `regrid_dt_time_code`: the step of the two runs the conservation sums come from. Gravity acts on fine and coarse
  cells differently over a finite step, so the example uses `1e-24` to leave only the refinement between them.

The rank comparison refuses a record left by another build or case, and deletes the records it has compared.

## Showing that it fails

`CMakeLists.txt` registers, for the example, tests that pass only when the harness reports a failure:

- `integration_lifecycle_break_*`: one value of one run is changed, in each stage.
- `integration_lifecycle_weak_*`: the case is weakened without a reason.
- `integration_lifecycle_stale_records`: the records are from another case.

These change what a run produced, not the solver. A change to solver code that alters no stored result, for example
state that the next step recomputes, is not seen.
