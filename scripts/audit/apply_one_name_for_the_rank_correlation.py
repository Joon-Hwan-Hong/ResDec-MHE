"""One paragraph names the same statistic two ways, which is TER-05 at MUST level.

THE RULE. "TER-05 Maintain notation consistency", STATUS MUST, and TER-03 "Do not vary synonyms
merely for style". A document-wide count gives 25 uses of "Spearman" against 2 of "rho", and both
"rho" uses sit in Results 41, three sentences after that paragraph's own "centred Spearman".

BOTH ARE THE SAME STATISTIC, checked rather than assumed: 0.1853 and 0.0412 are stored under
`abundance_control.row_content_vs_{rosmap,seaad}_abundance.spearman` in
`row_content_transport_restriction.json`. So the paragraph reports one measure under two names and a
reader has to work out that they are the same.

This predates this week's work. It is fixed here because a sweep that finds a MUST-level
inconsistency and leaves it has not swept.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_one_name_for_the_rank_correlation.py [--dry-run]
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
        41,
        "one name for the rank correlation, in the paragraph that already uses Spearman",
        "at rho 0.1853 with p 0.4921 in ROSMAP and rho 0.0412 with p 0.8797 in SEA-AD.",
        "at a Spearman of 0.1853 with p 0.4921 in ROSMAP and 0.0412 with p 0.8797 in SEA-AD.",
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
