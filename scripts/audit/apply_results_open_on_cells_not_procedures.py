"""Two Results paragraphs that open on a procedure and bury the cells they are about.

READING THE FIRST SENTENCE OF EACH RESULTS PARAGRAPH IN SEQUENCE is the corpus's own probe, and two
of them announce a method where the paragraph's finding is about neurons.

RESULTS 33 opens "Removal was repeated on the model trained to predict cognitive resilience, across
its own five seeds, whose accuracy against the other residual constructions is in Supplementary
Table 7." Its finding, four sentences later, is that the same cell type led on a different prediction
target while the set around it changed. That is the sentence a reader needs first.

RESULTS 36 opens "Removal was scored on all 516 donors while the identity was shown on a subset, so
we recomputed it on the 405 donors contributing prefrontal cortex alone." The finding is that the
population's standing held in the donors whose tissue actually carries it.

Both keep every number and every procedural detail; the procedure moves to the second clause, where
it belongs once the reader knows what is being claimed.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_results_open_on_cells_not_procedures.py [--dry-run]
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
        33,
        "the paragraph opens on the cell type surviving a change of target",
        "Removal was repeated on the model trained to predict cognitive resilience, across its own "
        "five seeds, whose accuracy against the other residual constructions is in Supplementary "
        "Table 7.",
        "The same cell type led again when the model was trained to predict cognitive resilience "
        "rather than cognition itself, across its own five seeds, whose accuracy against the other "
        "residual constructions is in Supplementary Table 7.",
    ),
    (
        36,
        "the paragraph opens on the donors whose tissue carries the population",
        "Removal was scored on all 516 donors while the identity was shown on a subset, so we "
        "recomputed it on the 405 donors contributing prefrontal cortex alone.",
        "That cell type's identity was shown in a subset of donors while its cost was scored in all "
        "516, so we recomputed that cost in the 405 donors contributing prefrontal cortex alone.",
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
