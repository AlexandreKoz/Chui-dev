#!/usr/bin/env python3
"""The four AGN channels across `chui run DECK --resume PATH` (RBA-K08).

The lifecycle AGN inputs (refinement at step 2) are run straight through the
command for four steps, then resumed from the step-2 checkpoint in a second
directory. Every dataset of the step-4 checkpoints and the per black hole AGN
history of the two resumed steps must be equal, and the history must show energy in all
four channels.

With `two_holes` the box holds two black holes whose supports overlap. At every
step one of them holds its kick, jet and wind budgets while the other releases,
a held budget is released at the next step its hole is free, and on 2 and 4 ranks the history
agrees with a one-rank run to 1e-11.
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

if import_error is None:
    import h5py
    import numpy

CHANNELS = ("thermal_code", "kinetic_budget_code", "jet_budget_code", "wind_budget_code")
PENDING = ("pending_kick_code", "pending_jet_code", "pending_wind_code")
# Differences of nearly equal sums: only their size is meaningful.
RESIDUALS = ("energy_residual", "momentum_residual")
RECOIL = ("recoil_velocity_x", "recoil_velocity_y", "recoil_velocity_z")


def add_second_hole(path: Path) -> None:
    """Two holes along x, closer than twice the kernel radius."""
    with h5py.File(path, "r+") as file:
        box = float(numpy.ravel(file["Header"].attrs["BoxSize"])[0])
        holes = file["PartType5"]
        for name in list(holes):
            values = holes[name][()]
            del holes[name]
            holes[name] = numpy.concatenate([values, values])
        holes["ParticleIDs"][1] = holes["ParticleIDs"][0] + 1
        holes["Coordinates"][:, 0] = [0.31 * box, 0.69 * box]
        for name in ("NumPart_ThisFile", "NumPart_Total"):
            count = file["Header"].attrs[name]
            count[5] = 2
            file["Header"].attrs[name] = count


def history_rows(root: Path) -> dict:
    """(step, black hole ID) -> row of the per black hole history."""
    rows = {}
    for path in root.rglob("agn_source_history_step*.csv"):
        step = int(path.stem.rsplit("step", 1)[1])
        with path.open() as file:
            for row in csv.DictReader(file):
                rows[step, row["bh_id"]] = row
    return rows


def require_overlap_sequence(rows: dict) -> None:
    ids = sorted({bh for _, bh in rows})
    steps = sorted({step for step, _ in rows})
    require(len(ids) == 2 and steps == [0, 1, 2, 3], f"expected two holes over four steps: {ids} {steps}")
    for step in steps:
        held = [bh for bh in ids if float(rows[step, bh]["held"]) != 0.0]
        require(len(held) == 1, f"step {step}: expected one hole held, got {held}")
        row = rows[step, held[0]]
        require(all(float(row[name]) > 0.0 for name in PENDING), f"step {step}: a held budget is missing")
    released = 0
    for bh in ids:
        for step in steps[1:]:
            before, now = rows[step - 1, bh], rows[step, bh]
            if float(before["held"]) == 0.0 or float(now["held"]) != 0.0:
                continue
            require(all(float(now[name]) == 0.0 for name in PENDING), f"step {step}: {bh} kept a budget")
            require(float(now["kinetic_budget_code"]) >= float(before["pending_kick_code"]),
                    f"step {step}: {bh} released less than it held")
            released += 1
    require(released >= 2, f"expected both holes to release a held budget, saw {released} releases")


def require_same_history(one: dict, split: dict) -> None:
    require(one.keys() == split.keys(), "one-rank and split runs list different holes")
    for key, want in one.items():
        have = split[key]
        recoil = max(abs(float(want[name])) for name in RECOIL)
        for name, text in want.items():
            if name in RESIDUALS:
                require(max(abs(float(text)), abs(float(have[name]))) <= 1.0e-11, f"{key} {name}: not closed")
                continue
            try:
                a, b = float(text), float(have[name])
            except ValueError:
                require(text == have[name], f"{key} {name}: {text} != {have[name]}")
                continue
            scale = recoil if name in RECOIL else abs(a)
            require(abs(a - b) <= 1.0e-11 * scale, f"{key} {name}: {a!r} on one rank, {b!r} split")


def main() -> int:
    if import_error is not None:
        print(f"skipped: {import_error}")
        return 77
    chui, harness, ranks, inputs = sys.argv[1:5]
    ranks = int(ranks)
    two_holes = sys.argv[5:] == ["two_holes"]
    # The instantaneous disk comparator runs without the wind and jet channels.
    absent = ("wind_budget_code", "jet_budget_code") if sys.argv[5:] == ["no_wind_jet"] else ()
    suffix = "hdf5" if ranks == 1 else "complete"
    with tempfile.TemporaryDirectory(prefix="chui_agn_resume_") as temp:
        straight, resumed = Path(temp) / "straight", Path(temp) / "resumed"

        def run(root: Path, extra: list, ranks: int = ranks) -> None:
            root.mkdir()
            shutil.copy(Path(inputs) / "amr_gas_ics.hdf5", root)
            if two_holes:
                add_second_hole(root / "amr_gas_ics.hdf5")
            # The command takes its own CFL limited steps; the far end time leaves
            # the four-step cap to end the run.
            deck, count = re.subn(r"(?m)^time_end_code = .*$", "time_end_code = 1.0",
                                  (Path(inputs) / "deck.param.txt").read_text())
            require(count == 1, "the deck holds one time_end_code line")
            deck, count = re.subn(r"(?m)^mpi_ranks_expected = .*$", f"mpi_ranks_expected = {ranks}", deck)
            require(count <= 1, "the deck states the rank count once")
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
        require(all(value > 0.0 for name, value in released.items() if name not in absent),
                f"a channel released nothing: {released}")
        for step in (2, 3):  # the two resumed steps; the files count from zero
            require(bool(history(straight, step)), f"no AGN history at step {step}")
            require(history(straight, step) == history(resumed, step), f"AGN history differs at step {step}")
        if two_holes:
            require_overlap_sequence(history_rows(straight))
            if ranks > 1:
                one = Path(temp) / "one_rank"
                run(one, [], ranks=1)
                require_same_history(history_rows(one), history_rows(straight))
        print(f"command resume reproduces the four-channel AGN run on {ranks} rank(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
