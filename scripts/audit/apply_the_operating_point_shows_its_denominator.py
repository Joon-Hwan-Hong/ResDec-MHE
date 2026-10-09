"""The enrichment rests on 27 donors and 11 cases, and the Methods overstate how it was chosen.

TWO FINDINGS FROM `clinical_discrimination_resilient.json`, and they pull in opposite directions.

THE DENOMINATOR IS SMALL AND UNSTATED. At the quoted cut, 12.9 percent of the 209-donor stratum is
27 donors, of whom 11 are cases, giving a positive predictive value of 0.4074 and an enrichment of
1.61 over the stratum's prevalence of 0.2536. A trialist acting on this number is entitled to the
counts behind it, and Results 64 gives neither.

THE METHODS OVERSTATE THE SELECTION, WHICH HARMS THE PAPER RATHER THAN FLATTERING IT. Methods 179
says "the operating point the Results quotes is the cut with the highest enrichment of the sweep",
which describes a maximum over a continuous sweep and invites the reader to discount it for selection
bias. The artifact holds FOUR pre-targeted points, two aimed at sensitivity and two at specificity,
and the quoted one is the best of those four. That is a far weaker selection than the Methods claims
for itself.

Both corrections are numbers and a procedure. Neither is a hedge.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_operating_point_shows_its_denominator.py [--dry-run]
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
        64,
        "the counts the enrichment is computed from",
        " and flagging 12.9 percent of donors gave an enrichment of 1.61 fold,",
        " and flagging 12.9 percent of donors, which is 27 of them carrying 11 of the cases, gave "
        "an enrichment of 1.61 fold,",
    ),
    (
        179,
        "how the operating point was actually chosen",
        " and the operating point the Results quotes is the cut with the highest enrichment of the "
        "sweep.",
        " Four operating points were fixed in advance, two aimed at sensitivity and two at "
        "specificity, and the operating point the Results quotes is the highest-enrichment of those "
        "four.",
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
