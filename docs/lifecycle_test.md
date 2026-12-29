# Lifecycle test

`tests/support/lifecycle_harness.hpp` runs one `.param.txt` deck through the lifecycle a requirement needs. A test
fills a `LifecycleCase` and calls `runLifecycle`. It registers with one line in `CMakeLists.txt`:

```cmake
chui_add_lifecycle_test(lifecycle_my_row tests/integration/test_lifecycle_my_row.cpp)
```

This gives `integration_lifecycle_my_row_mpi_np1`, `np2`, `np4` and `integration_lifecycle_my_row_ranks`.
`tests/integration/test_lifecycle_amr_gas.cpp` with `tests/decks/lifecycle/amr_gas.param.txt` is the worked example.

## Stages

| Stage | What must hold |
| --- | --- |
| direct | the deck runs all its steps and writes a snapshot and a checkpoint each step |
| regrid | the direct run ends with patches at `min_amr_level` or finer |
| readback | the merged snapshot read from disk equals the state: particles (gas through its cells) and gas cells |
| restart | a run resumed at `restart_step` equals the direct run |
| retry | a step rejected at each `retry_points` entry equals a clean step at the accepted dt |
| refusal | each `refusals` entry fails on every rank with its message and writes no snapshot or checkpoint |
| ranks | 1, 2 and 4 ranks give the same result (IDs and patch layout are excluded, cell levels are not) |

The retry uses `ReferenceWorkflowOptions::global_step_test_reject_point`, so the deck needs
`numerics.global_step_max_retries = 1` or more, and global time steps.

## Plugging in

- `overrides`: deck changes, each printed in the log.
- `write_inputs`: writes the ICs or tables the deck names. `initial_state`: only when the deck cannot build its state;
  a run that needs it does not show source-complete condition 1.
- `check`: budgets and fields after every run. It gets the report, this rank's checkpoint, the merged snapshot, the
  run's output directory and the gathered record.
- `record_extra`: more state to compare. A rank adds only what it owns.
- `restart`, `retry`, `readback`, `ranks`: tolerances per field. All are exact by default. A requirement takes its
  numbers from its specification or measures them, and never loosens an existing one.
- `refusals`: an override (for example `parallel.process_memory_budget_bytes`) or a `phase:rank` fault for
  `COSMOSIM_MPI_TEST_FAULT`, with the message every rank must report.
- `not_applicable`: a stage and the quoted specification reason. The log prints it and the reviewer must agree.

Not covered: `/MHD/FaceFlux` in the snapshot is not merged by the snapshot reader, so read it from
`output_directory` in `check`. Magnetic faces in the checkpoint are compared by every stage.

## Showing that it fails

`integration_lifecycle_break_{regrid,retry,restart,readback,ranks}` break one stage of the example on purpose and pass
only when that stage reports the failure.
