#!/usr/bin/env python3
"""Consistency check of tools/chui_data/dataset_registry.json (data-only).

Default mode: validate that every registered dataset carries a complete,
well-formed licensing and acquisition classification, and that no dataset
with unresolved redistribution permission is declared as tracked by Git.

``--tracked-datasets``: print every Git-tracked path that is an external
dataset (anything under chui_data/ or chui_data_local/, or any file whose
name equals a registered dataset file). Prints nothing when clean.

Exit status: 0 clean, 1 registry defect. Needs only the Python standard
library (and ``git`` for --tracked-datasets). Never reads dataset bytes.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
REGISTRY = HERE / "dataset_registry.json"

SCHEMA = "chui_dataset_registry_v2"
EVIDENCE_CLASSES = {
    "verified_software_license",
    "explicit_data_license",
    "publicly_available_scientific_data",
    "unresolved_redistribution_permission",
}
REDISTRIBUTION_STATUSES = {"unresolved", "permitted"}
REGENERATION_STATES = {"byte_identical_verified", "manual_acquisition_required"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def fail(errors: list[str], where: str, message: str) -> None:
    errors.append(f"{where}: {message}")


def check(registry: dict) -> list[str]:
    errors: list[str] = []
    if registry.get("schema") != SCHEMA:
        fail(errors, "registry", f"schema must be {SCHEMA}")
    seen: set[str] = set()
    for d in registry.get("datasets", []):
        where = d.get("id", "<no id>")
        for key in ("id", "file", "sha256", "bytes", "citations", "licensing", "distribution"):
            if key not in d:
                fail(errors, where, f"missing '{key}'")
        if not HEX64.match(str(d.get("sha256", ""))):
            fail(errors, where, "sha256 must be 64 lowercase hex digits")
        name = d.get("file", "")
        if name in seen:
            fail(errors, where, f"duplicate file name {name}")
        seen.add(name)
        if "/" in name:
            fail(errors, where, "file must be a bare file name (resolved against the data directory)")

        lic = d.get("licensing", {})
        evidence = lic.get("evidence", [])
        if not evidence:
            fail(errors, where, "licensing.evidence must list at least one item")
        for item in evidence:
            if item.get("class") not in EVIDENCE_CLASSES:
                fail(errors, where, f"unknown evidence class {item.get('class')!r}")
            if not item.get("subject") or not item.get("basis"):
                fail(errors, where, "each evidence item needs 'subject' and 'basis'")
            if item.get("class") in {"verified_software_license", "explicit_data_license"}:
                if not item.get("license") or not HEX64.match(str(item.get("license_text_sha256", ""))):
                    fail(errors, where, "a verified/explicit licence needs 'license' and a pinned 'license_text_sha256'")
        status = lic.get("redistribution_status")
        if status not in REDISTRIBUTION_STATUSES:
            fail(errors, where, f"licensing.redistribution_status must be one of {sorted(REDISTRIBUTION_STATUSES)}")
        has_unresolved = any(i.get("class") == "unresolved_redistribution_permission" for i in evidence)
        if (status == "unresolved") != has_unresolved:
            fail(errors, where, "redistribution_status 'unresolved' must coincide with an "
                                "'unresolved_redistribution_permission' evidence item")
        if bool(d.get("facts", {}).get("license_to_redistribute_confirmed")) != (status == "permitted"):
            fail(errors, where, "facts.license_to_redistribute_confirmed must equal (redistribution_status == permitted)")

        dist = d.get("distribution", {})
        if dist.get("git_tracked") is not False and status != "permitted":
            fail(errors, where, "a dataset with unresolved redistribution permission must have git_tracked = false")
        if dist.get("in_source_distributions") is not False and status != "permitted":
            fail(errors, where, "a dataset with unresolved redistribution permission must have in_source_distributions = false")
        acq = dist.get("acquisition", {})
        if acq.get("regeneration") not in REGENERATION_STATES:
            fail(errors, where, f"distribution.acquisition.regeneration must be one of {sorted(REGENERATION_STATES)}")
        if not acq.get("command"):
            fail(errors, where, "distribution.acquisition.command is required")
        hist = dist.get("git_history", {})
        if hist and (not HEX40.match(str(hist.get("commit", ""))) or not hist.get("path")):
            fail(errors, where, "distribution.git_history needs a full 40-hex 'commit' and a 'path'")
    return errors


def tracked_datasets(registry: dict) -> list[str]:
    names = {d["file"] for d in registry.get("datasets", []) if d.get("file")}
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True,
                         capture_output=True).stdout.decode("utf-8", "surrogateescape")
    hits = []
    for path in filter(None, out.split("\0")):
        top = path.split("/", 1)[0]
        if top in {"chui_data", "chui_data_local"} or Path(path).name in names:
            hits.append(path)
    return hits


def main(argv: list[str]) -> int:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if argv[1:] == ["--tracked-datasets"]:
        for path in tracked_datasets(registry):
            print(path)
        return 0
    if argv[1:]:
        print(__doc__, file=sys.stderr)
        return 1
    errors = check(registry)
    for error in errors:
        print(f"[chui_data] registry ERROR {error}", file=sys.stderr)
    if not errors:
        print(f"[chui_data] registry OK: {len(registry['datasets'])} datasets classified")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
