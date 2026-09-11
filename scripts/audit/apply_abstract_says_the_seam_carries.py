"""The Abstract's seam sentence is a bare null, and it no longer has to be.

AS IT STANDS it reads "Blood entered the model itself at five seams and none moved its accuracy
detectably, and neither did a brain protein panel measured on the same donors to add to the model's
own prediction, at either of the two seams it was offered." A reader has no way to tell whether that
says something about the measurements or about the model.

EXP-416 settles it. The same seam, given a block holding each donor's own outcome, moved the R2 by
0.1526 with an interval from 0.0925 to 0.2164, higher in all five folds. One clause carries that, and
it converts the Abstract's longest null into a bounded claim about what the assays carry.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_abstract_says_the_seam_carries.py [--dry-run]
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
        4,
        "say that the seam carries, so the null bounds the measurements",
        "and neither did a brain protein panel measured on the same donors to add to the model's "
        "own prediction, at either of the two seams it was offered.",
        "and neither did a brain protein panel measured on the same donors to add to the model's "
        "own prediction, at either of the two seams it was offered, while that seam moved accuracy "
        "by 0.1526 when it was given a block holding the outcome itself.",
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
