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
those macros in a preprocessor directive must contain a direct, UNCONDITIONAL
`#include "cosmosim/core/build_config.hpp"` on an earlier line. Transitive
inclusion is not accepted, because include order inside other headers is not
part of their interface.

Campaign II WP11 hardening (each was a false negative before):
  * comments are stripped first, so a commented-out include does not satisfy
    the contract and a macro named in a comment is not a test;
  * backslash-continued directives are joined into one logical line, so
    `#if \\` followed by `COSMOSIM_ENABLE_MPI` on the next line is a test;
  * the include only counts when it is outside every conditional block (an
    `#if 0` / `#ifdef X` include is not unconditional). A classic include
    guard (`#ifndef G` / `#define G` as the first directives, closed by the
    last `#endif`) is not a condition.

Known limitation (documented, not silently ignored): a feature macro reached
through another macro (`#define X COSMOSIM_ENABLE_MPI` then `#if X`) is not
traced; -Wundef on CHUI targets reports such a test at compile time.

Usage:
  check_feature_macro_includes.py            scan the repository
  check_feature_macro_includes.py --self-test run the fixture suite
Exit status 1 lists each violating file and the first offending line.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOTS = ("include", "src", "tests", "bench", "python", "apps", "tools", "validation")
SUFFIXES = {".cpp", ".hpp", ".h", ".cc", ".cu", ".cuh"}
MACRO = re.compile(r"\bCOSMOSIM_(?:ENABLE_[A-Z0-9_]+|HAVE_[A-Z0-9_]+|HDF5_PARALLEL)\b")
DIRECTIVE = re.compile(r"^\s*#\s*([a-z_]+)\b(.*)$")
INCLUDE_TARGET = re.compile(r'^\s*[<"](?:cosmosim/core/)?build_config\.hpp[">]')
CONDITIONAL_OPEN = {"if", "ifdef", "ifndef"}
CONDITIONAL_TEST = {"if", "ifdef", "ifndef", "elif", "elifdef", "elifndef"}
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "feature_macros"


def stripComments(text: str) -> str:
    """Remove // and /* */ comments, keeping newlines and string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n and text[i + 1] == "\n":
                    out.append("\n")
                    i += 2
                    continue
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append(" " + "\n" * text.count("\n", i, end))
            i = end
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            while i < n and text[i] != quote and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n:
                    out.append(text[i : i + 2])
                    i += 2
                    continue
                out.append(text[i])
                i += 1
            if i < n and text[i] == quote:
                out.append(quote)
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def logicalLines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; return (first physical line number, text)."""
    result: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for number, line in enumerate(text.split("\n"), start=1):
        if not buffer:
            start = number
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        result.append((start, buffer + line))
        buffer = ""
    if buffer:
        result.append((start, buffer))
    return result


def directives(lines: list[tuple[int, str]]) -> list[tuple[int, str, str]]:
    found = []
    for number, line in lines:
        match = DIRECTIVE.match(line)
        if match:
            found.append((number, match.group(1), match.group(2)))
    return found


def includeGuard(found: list[tuple[int, str, str]]) -> tuple[int, int] | None:
    """Indices (in `found`) of a classic include guard's #ifndef and #endif."""
    if len(found) < 3 or found[0][1] != "ifndef" or found[1][1] != "define":
        return None
    guard = found[0][2].split()
    defined = found[1][2].split()
    if not guard or not defined or guard[0] != defined[0] or found[-1][1] != "endif":
        return None
    depth = 0
    for index, (_, name, _) in enumerate(found):
        if name in CONDITIONAL_OPEN:
            depth += 1
        elif name == "endif":
            depth -= 1
            if depth == 0:
                return (0, index) if index == len(found) - 1 else None
    return None


def checkText(text: str, label: str) -> str | None:
    found = directives(logicalLines(stripComments(text)))
    guard = includeGuard(found)
    depth = 0
    for index, (number, name, rest) in enumerate(found):
        if guard is not None and index in guard:
            continue
        if name in CONDITIONAL_TEST and MACRO.search(rest):
            return (f"{label}:{number}: '#{name}{rest.rstrip()}' evaluated before an unconditional "
                    f"#include \"cosmosim/core/build_config.hpp\"")
        if name in CONDITIONAL_OPEN:
            depth += 1
        elif name == "endif":
            depth = max(depth - 1, 0)
        elif name == "include" and INCLUDE_TARGET.match(rest) and depth == 0:
            return None
    return None


def check(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:  # pragma: no cover - unreadable file is a failure
        return f"{path}: unreadable ({exc})"
    return checkText(text, str(path))


def selfTest() -> int:
    """Every fixtures/feature_macros/bad_* must be flagged, every good_* not."""
    failures = []
    fixtures = sorted(FIXTURE_DIR.glob("*.cpp"))
    if not fixtures:
        print(f"[feature-macros] ERROR: no fixtures under {FIXTURE_DIR}", file=sys.stderr)
        return 1
    for fixture in fixtures:
        flagged = check(fixture) is not None
        expected = fixture.name.startswith("bad_")
        if not fixture.name.startswith(("bad_", "good_")):
            failures.append(f"{fixture.name}: fixture name must start with good_ or bad_")
        elif flagged != expected:
            failures.append(f"{fixture.name}: expected {'violation' if expected else 'pass'}")
    if failures:
        print("[feature-macros] SELF-TEST FAILED:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"[feature-macros] self-test OK ({len(fixtures)} fixtures)")
    return 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return selfTest()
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
