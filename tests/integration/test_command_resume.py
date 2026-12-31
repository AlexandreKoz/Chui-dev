#!/usr/bin/env python3
"""`chui run DECK --resume PATH` against a run that never stopped.

The integration test binary (called with the trailing arguments, `{root}` being
the work directory) writes the deck, a run that never stopped and a checkpoint
one step short of its end. The command then takes that step from the checkpoint,
and every dataset of its checkpoint must equal the straight run's, on every rank.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import_error = None
try:
    import h5py
    import numpy
except ImportError as error:  # pragma: no cover - depends on the machine
    import_error = error


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def datasets(path: Path) -> dict:
    found: dict = {}
    with h5py.File(path, "r") as file:
        def visit(name, item):
            if isinstance(item, h5py.Dataset):
                found[name] = numpy.asarray(item[()])
        file.visititems(visit)
    return found


def main() -> int:
    if import_error is not None:
        print(f"skipped: {import_error}")
        return 77
    chui, harness, writer, mpiexec, ranks = sys.argv[1:6]
    step = int(sys.argv[6])
    writer_args = sys.argv[7:]
    ranks = int(ranks)
    with tempfile.TemporaryDirectory(prefix="chui_command_resume_") as temp:
        root = Path(temp)

        def run(command: list) -> None:
            done = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            require(done.returncode == 0, f"{command} failed:\n" + done.stdout[-4000:] + done.stderr[-4000:])

        run([mpiexec, "-n", str(ranks), writer, *(arg.replace("{root}", str(root)) for arg in writer_args)])
        suffix = "hdf5" if ranks == 1 else "complete"
        checkpoints = sorted((root / "opening").rglob(f"restart_{step:03d}.{suffix}"))
        require(len(checkpoints) == 1, f"expected one checkpoint to resume from, got {checkpoints}")
        command = [sys.executable, chui, "run", "deck.param.txt", "--exe", harness, "--resume", str(checkpoints[0])]
        if ranks > 1:
            command += ["--mpi", str(ranks)]
        run(command)

        straight = sorted((root / "straight").rglob(f"restart_{step + 1:03d}*.hdf5"))
        resumed = sorted(path for path in root.rglob(f"restart_{step + 1:03d}*.hdf5")
                         if "straight" not in path.parts and "opening" not in path.parts)
        require(len(straight) == ranks and len(resumed) == ranks, f"next-step checkpoints: {straight} {resumed}")
        for expected_path, got_path in zip(straight, resumed):
            expected, got = datasets(expected_path), datasets(got_path)
            require(expected.keys() == got.keys(), f"{got_path.name}: datasets differ")
            # The provenance record carries the time of writing; every other line must match.
            def lines(value) -> list:
                return [line for line in value.tobytes().split(b"\n") if not line.startswith(b"timestamp_utc=")]
            require(lines(expected["provenance_record"]) == lines(got["provenance_record"]),
                    f"{got_path.name}: provenance differs")
            different = [name for name in expected
                         if name != "provenance_record" and expected[name].tobytes() != got[name].tobytes()]
            require(not different, f"{got_path.name}: {different}")
        print(f"the command's resumed step equals the straight run on {ranks} rank(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
