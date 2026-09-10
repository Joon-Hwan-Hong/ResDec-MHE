"""Four defects in sentences added today, found by reading them against the corpus rather than a regex.

Every sentence added today passes `check_style`, which covers em dashes, negation antithesis, stacked
hedging, semicolons and colons. These four are the classes no pattern catches.

RESULTS 59, "So these five readings bound what that block does at those seams." The sentence before it
gives the compression's reading and the panels'. This one tells the reader what that means and adds no
fact, which is class 2 and class 29 at once.

METHODS 128, "moves three quantities and all three are named here". The clause announces that the
naming is coming and the naming then arrives in the next sentence. Class 29's exact shape.

DISCUSSION 78, "Read beside the seam results, the ante-mortem measurements index..." The opener names
an evidence relation where the following sentence supplies the evidence. The claim carries itself.

RESULTS 28, "the whole model disagrees with its residual component". A personified statistic, class
14, and the paragraph goes on to discuss two arms where the opener promises three. The replacement
states what moves and what the two orderings do, and it uses the wording Methods 128 uses, so one
concept keeps one surface form.

WHAT IS DELIBERATELY LEFT ALONE. Results 61 opens "What the five-platform ante-mortem score carried
about a donor beyond their composite at death was where they started", which is the same frame as
paragraph 25's "What the prediction carried beyond the endpoint was where the donor started". It is
the parallel that lets a reader recognise the second reading as the first one's counterpart, and
breaking it would cost more than the frame does.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_selfsweep_of_todays_prose.py [--dry-run]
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
        "a closing sentence that adds no fact",
        " So these five readings bound what that block does at those seams.",
        "",
        True,
    ),
    (
        128,
        "an announcement that the naming is coming, before the naming",
        "Zeroing a cell type moves three quantities and all three are named here.",
        "Zeroing a cell type moves three quantities.",
    ),
    (
        78,
        "an opener naming an evidence relation the next sentence supplies",
        "Read beside the seam results, the ante-mortem measurements index a donor's attained level "
        "of cognition.",
        "The ante-mortem measurements index a donor's attained level of cognition.",
    ),
    (
        28,
        "a personified statistic, and an opener promising three where two follow",
        "Zeroing a cell type can be read three ways, and the whole model disagrees with its "
        "residual component.",
        "Zeroing a cell type moves three quantities, and two of them order the cell types "
        "oppositely.",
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
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
