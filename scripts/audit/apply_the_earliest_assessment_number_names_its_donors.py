"""0.2701 belongs to the five-platform score across 346 donors, not to the serum metabolome.

THE ERROR AND WHO MADE IT. Results 67 is explicit: "Against their earliest assessment, a median of
7.44 years before death, the partial was 0.2701 across the 346 donors carrying an assay." Two
sentences written on 2026-09-12, one into the Abstract and one into Discussion 71, attach that figure
to "the serum metabolome of 253 donors" and to "it", where the antecedent is the serum metabolome.
Wrong assay, wrong denominator, in the paper's two most-read places. A reviewer reading for estimand
alignment found it in one pass.

This is the project's own recorded failure, that a number is true of SOMETHING and the something has
to be checked, committed while writing about not committing it.

THE ABSTRACT PAYS FOR THE CORRECTION. Naming the right assay and the right denominator costs eleven
words over a 290-word ceiling. Two sentences give them back without losing a claim: the durability
sentence drops "the tissue model" where "it" is unambiguous after the sentence before, and the close
drops the restatement of what the seams showed, which the sentence above it already carries.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_earliest_assessment_number_names_its_donors.py [--dry-run]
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
        "the earliest-assessment figure names the assay and the denominator it was measured on",
        "The serum metabolome of 253 donors predicted cognitive resilience at r 0.3897 and reached "
        "their earliest assessment at 0.2701 where the tissue model reached 0.1737, separating "
        "Braak IV to VI donors dying cognitively normal from those dying demented at an area under "
        "the curve of 0.6415.",
        "The serum metabolome of 253 donors predicted cognitive resilience at r 0.3897, separating "
        "Braak IV to VI donors dying cognitively normal from those dying demented at an area under "
        "the curve of 0.6415, and across the 346 donors carrying any assay the ante-mortem score "
        "reached their earliest assessment at 0.2701 where the tissue model reached 0.1737.",
    ),
    (
        4,
        "the durability sentence, where the subject is unambiguous",
        " Among the third carrying most pathology the tissue model tracked resilience at 0.5508 in "
        "the final year and 0.4414 ten to fifteen years earlier.",
        " Among the third carrying most pathology it tracked resilience at 0.5508 in the final year "
        "and 0.4414 ten to fifteen years earlier.",
    ),
    (
        4,
        "the close, since the sentence above it already reports what the seams did",
        " The cells the model relied on and the cells that changed what pathology costs were "
        "different sets, and blood added nothing to what the tissue model reached.",
        " The cells the model relied on and the cells that changed what pathology costs were "
        "different sets.",
    ),
    (
        71,
        "the same correction in the Discussion, where the antecedent was the serum metabolome",
        " Read against a donor's earliest assessment it reached 0.2701 where the tissue model "
        "reached 0.1737 on those same donors,",
        " Across the 346 donors carrying any assay the ante-mortem score reached a donor's earliest "
        "assessment at 0.2701 where the tissue model reached 0.1737 on those same donors,",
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
