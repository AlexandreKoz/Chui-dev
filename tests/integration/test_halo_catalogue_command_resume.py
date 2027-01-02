#!/usr/bin/env python3
"""Halo catalogues across `chui run DECK --resume PATH` into a new directory (P-04, item 9).

The halo lifecycle inputs are run straight through the command for four steps,
then resumed from the step-2 checkpoint in a second directory. The catalogues
and tracer files of steps 3 and 4 must be equal, links included.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_command_resume import import_error, require  # noqa: E402


def main() -> int:
    if import_error is not None:
        print(f"skipped: {import_error}")
        return 77
    chui, harness, ranks, inputs = sys.argv[1:5]
    ranks = int(ranks)
    suffix = "hdf5" if ranks == 1 else "complete"
    with tempfile.TemporaryDirectory(prefix="chui_halo_resume_") as temp:
        straight, resumed = Path(temp) / "straight", Path(temp) / "resumed"

        def run(root: Path, extra: list) -> None:
            root.mkdir()
            shutil.copy(Path(inputs) / "amr_gas_ics.hdf5", root)
            # The command takes its own CFL limited steps; the far end time leaves
            # the four-step cap to end the run.
            deck, count = re.subn(r"(?m)^time_end_code = .*$", "time_end_code = 1.0",
                                  (Path(inputs) / "deck.param.txt").read_text())
            require(count == 1, "the deck holds one time_end_code line")
            deck, count = re.subn(r"(?m)^mpi_ranks_expected = .*$", f"mpi_ranks_expected = {ranks}", deck)
            require(count == 1, "the deck states the rank count once")
            (root / "deck.param.txt").write_text(deck)
            command = [sys.executable, chui, "run", "deck.param.txt", "--exe", harness, *extra]
            if ranks > 1:
                command += ["--mpi", str(ranks)]
            done = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            require(done.returncode == 0, f"{command} failed:\n" + done.stdout[-4000:] + done.stderr[-4000:])

        def catalogue(root: Path, step: int, kind: str) -> str:
            found = list(root.rglob(f"halo_catalog_step_{step}.{kind}"))
            require(len(found) == 1, f"{root.name}: expected one step-{step} {kind} file, got {found}")
            return found[0].read_text()

        run(straight, [])
        checkpoints = sorted(straight.rglob(f"restart_002.{suffix}"))
        require(len(checkpoints) == 1, f"expected one step-2 checkpoint, got {checkpoints}")
        run(resumed, ["--resume", str(checkpoints[0])])

        for step in (3, 4):
            for kind in ("json", "tracers"):
                require(catalogue(straight, step, kind) == catalogue(resumed, step, kind),
                        f"step {step} {kind} differs after the resume")
        linked = catalogue(resumed, 3, "json")
        require('"previous_step_index":2,' in linked, "the first resumed catalogue does not link to step 2")
        print(f"command resume reproduces the linked halo catalogues on {ranks} rank(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
