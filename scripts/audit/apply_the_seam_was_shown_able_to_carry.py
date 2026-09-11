"""The seam nulls now rest on a seam demonstrated able to carry, which changes what they bound.

THE CONCERN THIS CLOSES. Six seams returned bounded nulls and a brain panel measured to add to this
model behaved the same way at two of them. Every one of those readings assumed the seam COULD have
converted a signal into accuracy, and nothing had tested it. A reader is entitled to answer that the
architecture cannot use a side block at all.

WHAT WAS RUN. The same seam, at the same width and donor set, offered a block holding each donor's
own outcome. R2 moved from 0.4474 to 0.5999, a delta of 0.1526 with an interval from 0.0925 to
0.2164, higher in all five folds, an order above any seam delta this project has measured (EXP-416).

WHAT IT CHANGES IN THE TEXT. Results 59 gains the check itself, stated as a check. Discussion 79
loses the clause that placed the bound on "what a seam converts into accuracy", because the bound is
no longer there: the seam reaches the prediction, so what these arms bound is what the blocks
carried. That is a claim about the measurements at these powers, which is the one the paper wants.

THE BLOCK CONTAINS THE OUTCOME. Both sentences say so, and neither quotes its accuracy as the
model's.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_seam_was_shown_able_to_carry.py [--dry-run]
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
        "the check that the seam can raise accuracy at all",
        "Conditioning the encoder on the same panel moved it by -0.0051, with an interval from "
        "-0.0396 to 0.0227.",
        "Conditioning the encoder on the same panel moved it by -0.0051, with an interval from "
        "-0.0396 to 0.0227. Whether this seam could raise accuracy at all was then checked by "
        "offering it a block holding each donor's own outcome, a quantity the model is never given. "
        "That moved the R2 by 0.1526, with an interval from 0.0925 to 0.2164 and a gain in all five "
        "folds.",
    ),
    (
        79,
        "the bound sits on the blocks, since the seam reached the prediction",
        "behaved the same way at two of those seams, the one that hands the estimator extra columns "
        "and the one that forms the representation around them, which places the bound on what a "
        "seam converts into accuracy.",
        "behaved the same way at two of those seams, the one that hands the estimator extra columns "
        "and the one that forms the representation around them. The seam itself reached the "
        "prediction, since a block holding each donor's own outcome raised the R2 by 0.1526 in all "
        "five folds, so what these arms bound is what the blocks carried.",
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
