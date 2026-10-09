"""Say that this study read the same accessibility resource, against its own estimand.

Introduction 8 cites Liu et al., 2025 for chromatin state across six brain regions linking
resilience to preserved epigenomic integrity. Results 56 assays chromatin accessibility in 111
donors across those same six regions and reaches cognitive resilience in none of them, while the
same block reads global pathology burden at 0.3441 in prefrontal cortex and 0.3749 in hippocampus.

THE TWO ARE THE SAME DATA. Methods 183 takes the accessibility matrix from the multiome resource,
whose Synapse accessions in Methods 188 are the multiregion resource's own. So a reader who knows
that paper meets Results 56 as a failed replication, when what separates them is the estimand: that
work grouped donors by pathology and cognition and read subtype abundance, and this one reads
cognition at death net of pathology. Introduction 11 already draws exactly this distinction for the
nearest blood preprint, and Introduction 8 already appends to the Berson sentence what this study
measures relative to what that work named.

The added sentence states what was done, not what was found, so it sets up the arm without fronting
a negative result.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_chromatin_prior_art_names_its_estimand.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402
from edit_gate import preview  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        8,
        "name the estimand that separates this study's chromatin arm from the work it cites",
        " In a preprint, transcription-factor programmes",
        " That same accessibility resource was read here against cognition at death net of "
        "pathology. In a preprint, transcription-factor programmes",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    ok = preview(doc, EDITS, LEDGER, ROOT)
    if not ok:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
