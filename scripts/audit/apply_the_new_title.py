"""The title states the one claim a reader cannot anticipate.

The old title said cognitive resilience is moderated by neuronal cell types and predicted from
serum. Its first half reads as a foregone conclusion, since neurons carrying cognition surprises
nobody, and the sharp half of that finding, that no glial type cleared, cannot go in a title: five
glial types failing a comparison is a failure to detect and not a demonstrated absence.

WHAT IS LEFT IS THE COLLISION. The same quantity is reached from cell-type-resolved expression in
tissue taken after death, at an R2 of 0.4266, and from serum drawn a median of 3.00 years before
death, at r 0.3897 across 253 donors. Results 53 names what makes that strange, a living measurement
against a construct defined at autopsy, and Introduction 11 records that it is untested.

THE GRAMMAR IS THE BIBLIOGRAPHY'S. A declarative prediction claim naming both sources, as in
"Multivariate patterns of plasma biomarkers predict region-specific Alzheimer's pathology and
cognitive decline across independent cohorts". "Cell-type-resolved" carries Introduction 9's
argument that what a study can name depends on how finely it divides the tissue.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_new_title.py [--dry-run]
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
        0,
        "the title carries the two sources and drops the foregone half",
        "Cognitive resilience to Alzheimer's disease is moderated by neuronal cell types in the "
        "single-nucleus transcriptome and predicted from serum drawn before death",
        "Cognitive resilience to Alzheimer's disease is predicted from cell-type-resolved "
        "post-mortem expression and from serum drawn years before death",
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
