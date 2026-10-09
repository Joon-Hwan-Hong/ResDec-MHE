"""One statement, and the contribution the other four anchors converge on.

WHAT THE ALIGNMENT AUDIT FOUND. AUT-05 asks for title, Abstract, Introduction contract, Results
claims and Discussion opening side by side. The Abstract's close, Introduction 12 and Discussion 70
all lead with the same thing, that the cells a model of cognition relies on and the cells that change
what pathology costs are different sets. The old title carried only the moderation half, so it named
the story as it stood before the two questions were separated, which is the checklist's "earlier
planned story".

AND THE OLD "AND" READ AS ADDITIVE. "moderated by neuronal cell types ... and predicted from serum"
sets a reader up for brain plus blood, where the five-seam null is the paper's answer to the fusion
gap Introduction 11 raises. Three parallel predicates on one subject state three facts about the
residual instead.

"SEPARATE CELL TYPES" AND NOT "SEPARATE NEURONAL CELL TYPES". All seven moderators are neuronal, and
the removal ranking is not: Results 33 records a fibroblast population reaching the leading set five
times in the resilience-target arm. The word would have been false of one side.

"Predicted and moderated" keeps the calibration the old title set. "Reached" is the verb the Results
and Discussion already use for what a living measurement gets to.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_title_carries_the_dissociation.py [--dry-run]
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
        0,
        "the title states the dissociation and the blood reading as one claim",
        "Cognitive resilience to Alzheimer's disease is moderated by neuronal cell types in the "
        "single-nucleus transcriptome and predicted from serum drawn before death",
        "Cognitive resilience to Alzheimer's disease is predicted and moderated by separate cell "
        "types and reached by serum drawn before death",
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
