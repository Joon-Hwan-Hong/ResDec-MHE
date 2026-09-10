"""Two defects the style sweep found inside sentences added earlier the same day.

RESULTS 61, "carried 0.1737 OF the earliest assessment" states a FRACTION. The number is a partial
correlation WITH that assessment, so as written the sentence is false, and it is the comparator that
makes the 0.2701 before it mean anything.

METHODS 169, "the intersection over all eight groups" indexes a grouping the manuscript never
states. The paragraph said only "visits grouped by years before death" and paragraph 25 names three
lag bands, so a reader could not reconstruct what eight groups are and could not evaluate the
control. The count of donors is the right thing to give and it is why that clause earns its place, so
the fix names the count where the grouping is INTRODUCED and leaves the clause standing. Editing the
clause instead would have broken the ledger, which binds the value 13 to this artifact through the
phrase "intersection over all eight groups" because a bare 13 already means a competitor's cell-type
count elsewhere in the document.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_sweep_fixes_to_todays_sentences.py [--dry-run]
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
        61,
        "a partial correlation WITH a quantity, stated as a fraction OF it",
        "The tissue model through the same instrument on those same donors carried 0.1737 of the "
        "earliest assessment.",
        "Through the same instrument on those same donors the tissue model reached 0.1737 against "
        "the earliest assessment.",
    ),
    (
        169,
        "give the eight groups their referent where the grouping is introduced",
        "at visits grouped by years before death, one visit per donor per group",
        "at visits sorted into eight groups by years before death, one visit per donor per group",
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
