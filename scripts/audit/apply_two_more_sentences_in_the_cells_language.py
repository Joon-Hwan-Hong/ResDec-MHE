"""Two sentences that name a tool where they could name what it tells you about cells.

A SCAN OF EVERY BODY SENTENCE in the Abstract, Introduction, Results and Discussion found four that
carry a tool word and no biology at all. One is a figure-caption convention and one was a false
positive on a vocabulary list that omitted "metabolite". These are the other two.

DISCUSSION 74, sentence 2. "Two bounds on that instrument matter for reading the ordering" opens a
paragraph whose actual content is that rare and common cell types cannot be seen equally well. The
sentences after it say so with numbers; the opener hides it.

DISCUSSION 83. "What the arm supports is enrichment of a trial population" calls the ante-mortem
blood work "the arm", which is this project's internal word for a fitted analysis and means nothing
to a reader outside it.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_two_more_sentences_in_the_cells_language.py [--dry-run]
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
        74,
        "the paragraph opens on which cell types can be read, not on bounds",
        " Two bounds on that instrument matter for reading the ordering.",
        " Two things limit which cell types that reading can reach.",
    ),
    (
        83,
        "the blood work named rather than called an arm",
        "What the arm supports is enrichment of a trial population,",
        "What a blood measurement supports is enrichment of a trial population,",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
