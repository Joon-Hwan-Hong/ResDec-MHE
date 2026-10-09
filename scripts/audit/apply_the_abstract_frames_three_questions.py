"""The Abstract announces two questions, reports three, and closes on a restatement.

WHAT READING ITS SIXTEEN SENTENCES IN ORDER SHOWS. Sentence 2 sets the frame, "Which cell
populations account for that difference has two forms, answered one at a time", and sentence 6
closes it, "we ask both questions of them". Sentences 11 through 15 are the ante-mortem arm, five of
sixteen, and they arrive on a statement of what data exist rather than on a question. Introduction
11 states that question plainly, "a clinical decision needs a measurement from someone still alive",
and Introduction 12 counts three, "We tested all three questions in ROSMAP". The Abstract counts
two.

THE CLOSING SENTENCE RESTATES WHAT THE ABSTRACT ALREADY SAID. "an abundance-preserving comparison
decides which cell types survive" repeats sentence 9's "Against a comparison holding each cell
type's sampling depth fixed, seven cell types cleared it", four sentences earlier. The corpus names
this shape twice over: the standalone sentence that summarises, which the PI deletes, and the
restated tail. The scoping the first half of that sentence carries is already carried where it
belongs, since sentence 8 names the instrument in its own words, "Setting one cell type's expression
to zero at prediction time".

The replacement is the contribution sentence, echoing Introduction 12's phrasing so the same claim
stands at the Abstract's close, the Introduction's end and the Discussion's opening.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_abstract_frames_three_questions.py [--dry-run]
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
        "frame the third question where the ante-mortem arm begins",
        " Blood drawn before death is available in 348 of the same donors,",
        " A clinical decision needs a measurement from someone still alive, which is the third "
        "question these donors were asked. Blood drawn before death is available in 348 of the "
        "same donors,",
    ),
    (
        4,
        "close on the contribution, in place of a comparison the Abstract already described",
        " Each instrument's answer stands on its own, and an abundance-preserving comparison "
        "decides which cell types survive.",
        " All three readings were taken in one cohort, what a model of cognition depended on, what "
        "moderated the pathology-to-cognition slope, and what a living person's blood reached.",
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
