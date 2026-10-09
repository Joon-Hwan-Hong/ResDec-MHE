"""Two sentences whose antecedent names a different assay from the one the number belongs to.

BOTH ARE CONFIRMED BY THE NUMBER LEDGER'S OWN NOTES, which record what each figure is true of.

RESULTS 59. "Stratified on the diagnosis recorded about three years before death, the panel held at
r 0.2005 to 0.2457". The ledger: "weakest of the three stratum correlations between the BRAIN-PROTEIN
panel and cognitive resilience". That paragraph follows one entirely about the 1,565-metabolite serum
panel, inside a section headed "From post-mortem tissue to the living donor", so "the panel" reads as
serum to any reader arriving in order.

RESULTS 65. "The serum score's value therefore depends on drawing near the time of interest. Read
within a person... the score at a donor's first draw and at their last agreed at 0.2657". The ledger:
"the PLASMA score at a donor's first draw against their last". The antecedent is the serum score and
the number is plasma. Methods 176 explains why it has to be plasma: the repeat-draw donors sit
outside the modelling cohort, which only the plasma arm reaches.

Naming the assay in each sentence is the whole fix. No number moves and no claim changes.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_two_paragraphs_name_their_assay.py [--dry-run]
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
        "the stratification paragraph names the brain-protein panel it is about",
        "Stratified on the diagnosis recorded about three years before death, the panel held at r "
        "0.2005 to 0.2457",
        "Stratified on the diagnosis recorded about three years before death, the targeted brain "
        "protein panel held at r 0.2005 to 0.2457",
    ),
    (
        65,
        "the within-person reading names the plasma score it was computed on",
        " the score at a donor's first draw and at their last agreed at 0.2657",
        " the plasma score at a donor's first draw and at their last agreed at 0.2657",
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
