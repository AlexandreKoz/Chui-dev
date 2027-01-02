#!/usr/bin/env python3
"""A25 (BAR-C03): `chui run CONFIG --resume PATH` with adaptive chemistry and recursive AMR.

Uses the deck and the ICs the lifecycle test wrote for the same rank count. A run
of the deck's steps is made, then resumed from its step-2 checkpoint. The run
records of the resumed steps must equal those of the run that was never stopped:
the evidence event and the accepted thermochemistry events of every rank.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

KINDS = ("sources.chemistry_shadow_evidence", "sources.thermochemistry")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def events(path: Path, steps: int) -> list[tuple[int, str, dict]]:
    records = json.loads(path.read_text(encoding="utf-8"))["events"]
    return [(e["step_index"], e["event_kind"], e["payload"]) for e in records
            if e["event_kind"] in KINDS and 2 <= e["step_index"] < steps]


def main() -> int:
    chui, harness, inputs, ranks = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    with tempfile.TemporaryDirectory(prefix="chui_adaptive_resume_") as temp:
        root = Path(temp)
        for name in ("deck.param.txt", "amr_gas_ics.hdf5"):
            require((inputs / name).is_file(), f"the lifecycle test did not leave {inputs / name}")
            shutil.copy(inputs / name, root / name)
        # The lifecycle test sets the step through its options. Without one the deck
        # would reach its end time in two steps, so keep the steps short.
        deck = root / "deck.param.txt"
        text = deck.read_text(encoding="utf-8")
        require("[numerics]\n" in text and "gravity_timestep_eta" not in text, "unexpected deck")
        deck.write_text(text.replace("[numerics]\n", "[numerics]\ngravity_timestep_eta = 1.0e-4\n"), encoding="utf-8")

        steps = int(re.search(r"^max_global_steps = (\d+)$", text, re.MULTILINE).group(1))

        def run(*args: str) -> None:
            done = subprocess.run([sys.executable, str(chui), "run", "deck.param.txt", "--exe", str(harness), *args],
                                  cwd=root, capture_output=True, text=True, check=False)
            require(done.returncode == 0, "run failed:\n" + done.stdout[-4000:] + done.stderr[-4000:])

        run()
        suffix = "hdf5" if ranks == 1 else "complete"
        checkpoints = sorted(root.rglob(f"restart_002.{suffix}"))
        require(len(checkpoints) == 1, f"expected one step-2 checkpoint, got {checkpoints}")
        records = sorted(root.rglob("operational_events.json"))
        require(len(records) == ranks, f"expected one run record per rank, got {records}")
        straight = {path: events(path, steps) for path in records}

        # Leave the run as if it had stopped after step 2: a run refuses to overwrite
        # the accepted snapshots and checkpoints of later steps.
        later = [path for stem in ("snapshot", "restart") for step in range(3, steps + 1)
                 for path in root.rglob(f"{stem}_{step:03d}*") if path.is_file()]
        require(later, "the first run left nothing after step 2")
        for path in later:
            path.unlink()

        run("--resume", str(checkpoints[0]))
        for path, expected in straight.items():
            resumed = events(path, steps)
            evidence = [payload for _, kind, payload in resumed if kind == KINDS[0]]
            require(len(evidence) == steps - 2,
                    f"{path}: expected the evidence event of every step from 2, got {len(evidence)}")
            for payload in evidence:
                require(payload["chosen_cells"] == "64" and payload["distinct_cells"] == "64" and
                        payload["evidence_decision"] == "updated", f"{path}: unexpected evidence {payload}")
            require(resumed == expected, f"{path}: the resumed steps differ:\n{expected}\n{resumed}")
        print(f"resumed steps equal the run that was never stopped on {ranks} rank(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
