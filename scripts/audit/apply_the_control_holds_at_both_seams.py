"""The brain panel was offered at the encoder seam too, and it is a bounded null there as well.

WHAT CHANGED. Results 59 and the Abstract say a brain panel measured to add to this model's own
prediction behaved like blood at the tabular seam. It was then given the encoder seam, where the
donor representation is formed knowing the panel rather than receiving it afterwards, and moved the
R2 by -0.0051 with an interval from -0.0396 to +0.0227, higher in one of five folds (EXP-408
addendum). Saying "two seams" rather than one is what the measurement now supports, and it makes the
control considerably harder to dismiss as a property of one point of entry.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_control_holds_at_both_seams.py [--dry-run]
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
        59,
        "the same panel at the encoder seam",
        "raised the R2 by 0.0077, of which their values carried 0.0029, with an interval from "
        "-0.0083 to 0.0122 and a gain in four of the five folds.",
        "raised the R2 by 0.0077, of which their values carried 0.0029, with an interval from "
        "-0.0083 to 0.0122 and a gain in four of the five folds. Conditioning the encoder on the "
        "same panel moved it by -0.0051, with an interval from -0.0396 to 0.0227.",
    ),
    (
        78,
        "the control, at both seams",
        "A brain panel whose independent contribution to this model was measured behaved the same "
        "way at the tabular seam, which places the bound on what these seams convert into "
        "accuracy.",
        "A brain panel whose independent contribution to this model was measured behaved the same "
        "way at two of those seams, the one that hands the estimator extra columns and the one "
        "that forms the representation around them, which places the bound on what a seam converts "
        "into accuracy.",
    ),
    (
        4,
        "the Abstract's control, at both seams",
        "and neither did a brain protein panel measured on the same donors to add to the model's "
        "own prediction.",
        "and neither did a brain protein panel measured on the same donors to add to the model's "
        "own prediction, at either of the two seams it was offered.",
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
