#!/usr/bin/env python3
"""Feature-macro inclusion contract check.

CHUI feature switches (COSMOSIM_ENABLE_*, COSMOSIM_HAVE_*,
COSMOSIM_HDF5_PARALLEL) are defined only in the generated header
cosmosim/core/build_config.hpp, not on the compiler command line. A
preprocessor test such as `#if COSMOSIM_ENABLE_MPI` evaluated before that
header is included sees an undefined macro, evaluates to 0, and silently
compiles the disabled branch (e.g. skips `#include <mpi.h>` while later code
calls MPI_Init).

Contract enforced here: every C++/CUDA source or header that evaluates one of
those macros in a preprocessor directive must contain a direct
`#include "cosmosim/core/build_config.hpp"` on an earlier line. Transitive
inclusion is not accepted, because include order inside other headers is not
part of their interface.

Exit status 1 lists each violating file and the first offending line.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOTS = ("include", "src", "tests", "bench", "python", "apps", "tools", "validation")
SUFFIXES = {".cpp", ".hpp", ".h", ".cc", ".cu", ".cuh"}
MACRO = re.compile(r"\bCOSMOSIM_(?:ENABLE_[A-Z0-9_]+|HAVE_[A-Z0-9_]+|HDF5_PARALLEL)\b")
DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|elifdef|elifndef)\b(.*)$")
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](?:cosmosim/core/)?build_config\.hpp[">]')


def check(path: Path) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:  # pragma: no cover - unreadable file is a failure
        return f"{path}: unreadable ({exc})"
    for number, line in enumerate(lines, start=1):
        if INCLUDE.match(line):
            return None
        match = DIRECTIVE.match(line)
        if match and MACRO.search(match.group(2)):
            return f"{path}:{number}: '{line.strip()}' evaluated before #include \"cosmosim/core/build_config.hpp\""
    return None


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    violations = []
    for root in ROOTS:
        base = repo / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix in SUFFIXES and path.is_file() and path.name != "build_config.hpp":
                problem = check(path)
                if problem:
                    violations.append(problem.replace(str(repo) + "/", ""))
    if violations:
        print("[feature-macros] ERROR: feature switch evaluated before build_config.hpp is included:", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("[feature-macros] OK: every feature-switch test follows a direct build_config.hpp include")
    return 0


if __name__ == "__main__":
    sys.exit(main())
