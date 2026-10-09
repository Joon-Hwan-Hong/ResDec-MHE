"""Stage/apply the approved framework-led revision through the native Word gate.

Reuse the established field/package preservation implementation with the current
baseline and a separate staging directory. Ordered insertions are translated to
the native addnext operation explicitly; scientific procedures are unchanged.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import apply_six_figure_revision_20261006 as native_revision

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "d6ed17b681ef3a6b158cf28323a0c16ac40572b93789dee4bb4a1813eedc10fe"
RIS_BASELINE = "3409fda7a217372e6bddd7f8d15d0635c1a8dfea1da6bc17c1476483f794cf64"
WORK = ROOT / ".scratchpad/framework_reframing_20261006/implementation/native"
native_assemble = native_revision.assemble


def assemble(spec, manifest):
    if spec["baseline_sha256"] != BASELINE:
        raise native_revision.EditRefused(
            "Framework specification does not bind the current author master"
        )
    grouped = defaultdict(list)
    for entry in spec.get("insertions", []):
        grouped[entry["after"]].append(entry)
    translated = dict(spec)
    translated["insertions"] = [
        entry for group in grouped.values() for entry in reversed(group)
    ]
    doc, audit = native_assemble(translated, manifest)
    audit["intended_insertion_reading_order"] = [
        entry["key"] for entry in spec.get("insertions", [])
    ]
    audit["native_addnext_execution_order"] = audit["insertions"]
    audit["editorial_plan"] = (
        "docs/plans/2026-10-06-framework-led-manuscript-implementation.md"
    )
    return doc, audit


def main():
    audit_path = WORK / "revision_audit.json"
    prior = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    native_revision.BASELINE = BASELINE
    native_revision.RIS_BASELINE = RIS_BASELINE
    native_revision.WORK = WORK
    native_revision.assemble = assemble
    native_revision.main()
    current = json.loads(audit_path.read_text())
    if "saved_master_sha256" in current:
        for key in ("candidate", "candidate_sha256"):
            if key not in prior:
                raise native_revision.EditRefused("The exact staged candidate identity is missing")
            current[key] = prior[key]
        audit_path.write_text(json.dumps(current, indent=2) + "\n")


if __name__ == "__main__":
    main()
