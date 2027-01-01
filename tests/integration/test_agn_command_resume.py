#!/usr/bin/env python3
"""The four AGN channels across `chui run DECK --resume PATH` (RBA-K08).

The lifecycle AGN inputs (refinement at step 2) are run straight through the
command for four steps, then resumed from the step-2 checkpoint in a second
directory. Every dataset of the step-4 checkpoints and the per black hole AGN
history of the two resumed steps must be equal, and the history must show energy in all
four channels.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_command_resume import datasets, import_error, require  # noqa: E402

CHANNELS = ("thermal_code", "kinetic_budget_code", "jet_budget_code", "wind_budget_code")


def main() -> int:
    if import_error is not None:
        print(f"skipped: {import_error}")
        return 77
    chui, harness, ranks, inputs = sys.argv[1:5]
    ranks = int(ranks)
    suffix = "hdf5" if ranks == 1 else "complete"
    with tempfile.TemporaryDirectory(prefix="chui_agn_resume_") as temp:
        straight, resumed = Path(temp) / "straight", Path(temp) / "resumed"

        def run(root: Path, extra: list) -> None:
            root.mkdir()
            shutil.copy(Path(inputs) / "amr_gas_ics.hdf5", root)
            # The command takes its own CFL limited steps; the far end time leaves
            # the four-step cap to end the run.
            deck, count = re.subn(r"(?m)^time_end_code = .*$", "time_end_code = 1.0",
                                  (Path(inputs) / "deck.param.txt").read_text())
            require(count == 1, "the deck holds one time_end_code line")
            (root / "deck.param.txt").write_text(deck)
            command = [sys.executable, chui, "run", "deck.param.txt", "--exe", harness, *extra]
            if ranks > 1:
                command += ["--mpi", str(ranks)]
            done = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            require(done.returncode == 0, f"{command} failed:\n" + done.stdout[-4000:] + done.stderr[-4000:])

        run(straight, [])
        checkpoints = sorted(straight.rglob(f"restart_002.{suffix}"))
        require(len(checkpoints) == 1, f"expected one step-2 checkpoint, got {checkpoints}")
        run(resumed, ["--resume", str(checkpoints[0])])

        pairs = list(zip(sorted(straight.rglob("restart_004*.hdf5")), sorted(resumed.rglob("restart_004*.hdf5"))))
        require(len(pairs) == ranks, f"step-4 checkpoints: {pairs}")
        levels = []  # over all ranks: a rank may own no patch
        for straight_path, resumed_path in pairs:
            a, b = datasets(straight_path), datasets(resumed_path)
            require(a.keys() == b.keys(), f"{resumed_path.name}: datasets differ")
            levels.extend(a["state/patches/level"].tolist())
            differ = [name for name in a if name != "provenance_record" and a[name].tobytes() != b[name].tobytes()]
            require(not differ, f"{resumed_path.name}: {differ}")
        require(bool(levels) and max(levels) >= 1, f"the run did not refine: {levels}")

        def history(root: Path, step: int) -> list:
            found = sorted(root.rglob(f"agn_source_history_step{step:08d}.csv"))
            return [(path.name, path.read_text()) for path in found]

        released = dict.fromkeys(CHANNELS, 0.0)
        for path in straight.rglob("agn_source_history_step*.csv"):
            with path.open() as file:
                for row in csv.DictReader(file):
                    for name in CHANNELS:
                        released[name] = max(released[name], float(row[name]))
        require(all(value > 0.0 for value in released.values()), f"a channel released nothing: {released}")
        for step in (2, 3):  # the two resumed steps; the files count from zero
            require(bool(history(straight, step)), f"no AGN history at step {step}")
            require(history(straight, step) == history(resumed, step), f"AGN history differs at step {step}")
        print(f"command resume reproduces the four-channel AGN run on {ranks} rank(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
