"""Four opening sentences that carry setup where the argument should be.

THE CORPUS'S OWN PROBE, run on Results 53 to 68: read the first sentence of each paragraph in
sequence with nothing else, and if they do not form an argument the section is a list of paragraphs.
Four of them fail it.

RESULTS 59 opens "One analytic choice reverses the answer", a teaser whose subject the reader does
not yet have. Its second sentence carries the claim and states which stratification holds.

RESULTS 60, 61 and 62 open on three consecutive parameter descriptions: what was appended, what was
conditioned on, what width the signature was. The reader meets three mechanisms before meeting one
finding. Each paragraph already contains its claim further down, so the fix is promotion and not new
prose: the first two lead with what the seam did to accuracy, and the third leads with the question
it settles.

NO NUMBER MOVES AND NO CLAIM CHANGES. Every figure keeps its sentence; the sentences change order
inside their own paragraph.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_seam_paragraphs_open_on_claims.py [--dry-run]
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
        "name the stratification that holds, in place of a teaser",
        "One analytic choice reverses the answer. Stratified on the diagnosis recorded about three "
        "years before death, the panel held at r 0.2005 to 0.2457 across all three stages and 335 "
        "donors.",
        "Stratified on the diagnosis recorded about three years before death, the panel held at r "
        "0.2005 to 0.2457 across all three stages and 335 donors. One analytic choice reverses that "
        "answer.",
    ),
    (
        60,
        "the tabular seam opens on what its controls leave",
        "Appending the five-platform ante-mortem signature to the tabular base raised the R2 by "
        "0.0203 across 516 donors, and two controls place that gain.",
        "Appending the five-platform ante-mortem signature to the tabular base raised the R2 by "
        "0.0203 across 516 donors, and two controls take almost all of it back.",
    ),
    (
        61,
        "the representation seams open on the count and the outcome, stopping before the superscript",
        "Conditioning the encoder on the same signature while the donor representation forms moved "
        "the",
        "Three further seams put blood inside the model itself, and none moved its accuracy "
        "detectably. Conditioning the encoder on the same signature while the donor representation "
        "forms moved the",
    ),
    (
        61,
        "the old mid-paragraph announcement, now said in the opener",
        " Two further seams put blood inside the representation while it forms.",
        "",
    ),
    (
        62,
        "the width paragraph opens on the question it settles",
        "Every seam above was fed a compressed signature, eight components per platform at the "
        "tabular base and the conditioning vector and one out-of-fold ridge prediction per platform "
        "at the two seams inside the representation, and that compression reached the target weakly "
        "on its own,",
        "Whether the seams had simply been offered too little of the blood was asked next, since "
        "every seam above was fed a compressed signature, eight components per platform at the "
        "tabular base and the conditioning vector and one out-of-fold ridge prediction per platform "
        "at the two seams inside the representation, and that compression reached the target weakly "
        "on its own,",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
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
