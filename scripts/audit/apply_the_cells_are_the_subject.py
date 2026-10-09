"""Two Results sentences where the method acts and the cells are acted upon.

A SCAN OF EVERY BODY SENTENCE found nineteen whose grammatical subject is a method. Most earn it: a
Methods paragraph describing a procedure should have the procedure as its subject, and so should a
sentence whose whole content is how a control was built. Two do not, and both are places where a
reader is being told a result.

DISCUSSION 91. "Removal places the sparse SST- and NPY-expressing population first" is in the paper's
closing paragraph. The finding is about the neurons; the sentence makes the technique the actor.

RESULTS 28. "Zeroing a cell type moves three quantities, and two of them order the cell types
oppositely" opens the paragraph that establishes the paper's central dissociation. What it reports is
that the same cells rank differently depending on which question is asked.

No claim or number changes. The cells become the subject of their own results.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_cells_are_the_subject.py [--dry-run]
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
        91,
        "the neurons become the subject, stopping before the italic gene symbols",
        "Removal places the sparse ",
        "The sparse ",
    ),
    (
        91,
        "and the predicate, resuming after them",
        "-expressing population first, while cross-cohort attribution and that comparison both "
        "reach LAMP5-LHX6 and Chandelier cells,",
        "-expressing population led when its expression was taken away, while cross-cohort "
        "attribution and matched-depth comparison both reach LAMP5-LHX6 and Chandelier cells,",
    ),
    (
        28,
        "the cells rank differently, rather than the zeroing moving quantities",
        "Zeroing a cell type moves three quantities, and two of them order the cell types "
        "oppositely.",
        "Taking a cell type's expression away moves three quantities, and the same cells fall in "
        "opposite orders on two of them.",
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
