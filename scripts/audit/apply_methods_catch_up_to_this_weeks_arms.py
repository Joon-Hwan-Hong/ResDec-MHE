"""The three procedures this week added that Methods does not yet carry, plus one Results reading.

WHAT WAS CHECKED. Methods 166 already states that the targeted brain panel is on a log scale and was
left as it stands, and Methods 167 already states that future decline was read as the slope of the
composite over the visits following the draw. So the gaps are narrower than a first pass suggested,
and they are these three.

ONE, the prospective arm's donor set. Results 61 now quotes 710 held-out donors and 528 carrying a
slope, and Methods names neither, nor the positive control that makes a null on a fitted slope
readable at all.

TWO, the within-person draws. Forty-seven donors gave two or three draws a median of 10.08 years
apart and none of them is inside the modelling cohort, so each is compared with themselves on a score
fitted without them. This is the within-person form of the draw-interval question Results 61 already
asks between donors, and it belongs beside it.

THREE, the brain panel at the model-input seams. Methods 177 lists three points at which blood was
offered to the estimator; the panel went through two of them, and the reason it is there is that it
is a control on the seam rather than an ante-mortem arm. Its preprocessing differs in one rule worth
recording, since the below-detection convention that suits an abundance discards half of a panel
already centred on a log scale.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_methods_catch_up_to_this_weeks_arms.py [--dry-run]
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
        167,
        "the prospective arm's donor set, its control, and the repeat draws",
        "and to future cognitive decline by the slope of the cognitive composite over the visits "
        "following the blood draw.",
        "and to future cognitive decline by the slope of the cognitive composite over the visits "
        "following the blood draw. The plasma proteome was assayed in donors beyond this cohort, so "
        "its prospective reading was taken on the 710 held-out donors that arm scores, restricted "
        "to the 528 carrying at least three cognitive visits at or after their first draw. Whether "
        "that fitted slope carried any signal was checked against the donor's own cognition at the "
        "draw, which is the reading a null on it has to be read beside. Forty-seven donors gave two "
        "or three draws, a median of 10.08 years apart, and none of them sits inside the modelling "
        "cohort, so the same fitted score was applied to each of their draws and each donor was "
        "compared with themselves.",
    ),
    (
        178,
        "the brain panel at the same seams, and the detection rule it needed",
        "The second seed is read against the deployed arm trained at that same seed.",
        "The second seed is read against the deployed arm trained at that same seed. The first two "
        "of these seams were then offered the targeted brain panel, which is post-mortem and enters "
        "as a control on what a seam converts into accuracy. Its 67 proteins reach the block as one "
        "full-rank rotation per fold, fitted on training donors alone. That panel is centred on a "
        "log scale, with a median of zero and half its readings negative, so a non-positive reading "
        "there is a value and the half-minimum substitution above is left off it.",
    ),
    (
        61,
        "the within-person form of the draw-interval reading",
        "The serum score's value therefore depends on drawing near the time of interest.",
        "The serum score's value therefore depends on drawing near the time of interest. Read "
        "within a person, across the 47 donors who gave more than one draw a median of 10.08 years "
        "apart, the score at a donor's first draw and at their last agreed at 0.2657 where 47 "
        "donors resolve 0.3989.",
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
