#!/usr/bin/env python3
"""`cosmosim_harness CONFIG --resume PATH` continues a one-rank run from its checkpoint."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

CONFIG = """schema_version = 1

[mode]
mode = cosmo_cube
ic_file = generated

[numerics]
time_begin_code = 0.01
time_end_code = 1.0
max_global_steps = 1
hierarchical_max_rung = 0
treepm_pm_grid_nx = 16
treepm_pm_grid_ny = 16
treepm_pm_grid_nz = 16
treepm_update_cadence_steps = 1

[physics]
enable_cooling = false
enable_star_formation = false
enable_feedback = false
enable_stellar_evolution = false

[output]
run_name = harness_resume
output_directory = out
output_stem = snapshot
restart_stem = restart
snapshot_interval_steps = 1
write_restarts = true
"""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    harness = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="chui_harness_resume_") as temp:
        root = Path(temp)
        (root / "run.param.txt").write_text(CONFIG, encoding="utf-8")

        def run(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([str(harness), "run.param.txt", *args], cwd=root,
                                  capture_output=True, text=True, check=False)

        first = run()
        require(first.returncode == 0, "first segment failed:\n" + first.stdout + first.stderr)
        checkpoints = sorted(root.glob("out/**/restart_001*.hdf5"))
        require(len(checkpoints) == 1, f"expected one step-1 checkpoint, got {checkpoints}")

        resumed = run("--resume", str(checkpoints[0]))
        require(resumed.returncode == 0, "resume failed:\n" + resumed.stdout + resumed.stderr)
        require(len(list(root.glob("out/**/restart_002*.hdf5"))) == 1,
                "the resumed run must continue at step 2:\n" + resumed.stdout)

        missing = run("--resume", str(root / "absent.hdf5"))
        require(missing.returncode != 0, "a missing checkpoint must not start a fresh run")
        require("absent.hdf5" in missing.stderr, "the refusal must name the file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
