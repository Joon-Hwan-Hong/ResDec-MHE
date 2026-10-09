"""The seam paragraphs have a dedicated Methods subsection and never point at it.

MEASURED. All 23 "(Methods, X)" pointers in the narrative resolve to a real heading, and exactly one
Methods subsection is never pointed to from the narrative apart from data availability:
"Ante-mortem assays as model inputs", which is the procedure for the three points at which blood was
offered to the estimator, the second-seed control and the brain panel.

WHERE IT BELONGS. Results 59 to 61 are the seam block, and 61 ends it. Every other block in this
subsection closes on its pointer: 53 on the resilience target, 58 on the blood-to-brain analyses, 66
on the ante-mortem and clinical analyses. The seams were the one block without one, before and after
the split.

MET-01 asks that Methods be optimised for reconstruction. A reader who wants to rebuild the seam
arms currently has to find that subsection by scanning.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_seam_block_points_at_its_methods.py [--dry-run]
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
        61,
        "the seam block closes on its own Methods subsection",
        "That moved the R2 by 0.1526, with an interval from 0.0925 to 0.2164 and a gain in all five "
        "folds.",
        "That moved the R2 by 0.1526, with an interval from 0.0925 to 0.2164 and a gain in all five "
        "folds (Methods, Ante-mortem assays as model inputs).",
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
