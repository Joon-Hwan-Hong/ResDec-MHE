"""The brain panel at the tabular seam, and the answer to a question the Discussion left open.

WHAT CHANGED IN THE ARGUMENT. Four ante-mortem seams returned bounded nulls, and Discussion 78 said
so. A reader can take that as blood carrying little. EXP-408 removes that reading: the 67-protein
targeted brain panel, measured out-of-fold on these same folds to add to this model's prediction at a
partial r of 0.1438 over 487 donors, went through the same tabular seam and moved the R2 by 0.0077
with its values carrying 0.0029, interval -0.0083 to 0.0122. A measurement can hold information the
model lacks and leave its accuracy where it was when offered at this seam. That is the positive
control the ante-mortem arms never had, and it moves the bound from the modality to the seam.

AND ONE SENTENCE IN DISCUSSION 78 IS NOW STALE. It closes "Whether re-anchoring it earlier would
raise what tissue predicts is a question this design did not answer." EXP-405's addendum repriced that
from a boundary to a powered test and EXP-406 ran it: inside the third of donors carrying most
pathology the prediction held its reading of the residual from the last year of life back past ten
years, and inside the third carrying least it fell away. Leaving the sentence would state an absence
the project has since filled.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_seams_get_their_positive_control.py [--dry-run]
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
        "the brain panel through the same tabular seam",
        "while the full panels behind it reached 0.1841 at 3.17 standard deviations above a "
        "permutation null.",
        "while the full panels behind it reached 0.1841 at 3.17 standard deviations above a "
        "permutation null. A panel measured to carry what this model's prediction lacks went "
        "through the same tabular seam. Appending the 67 targeted brain proteins across 487 of the "
        "516 donors raised the R2 by 0.0077, of which their values carried 0.0029, with an interval "
        "from -0.0083 to 0.0122 and a gain in four of the five folds.",
    ),
    (
        78,
        "what the seam nulls bound, given a modality measured to carry independent signal",
        "Blood entered the model at five seams and none moved its accuracy detectably, the last two "
        "of them putting it inside the representation while that representation forms.",
        "Blood entered the model at five seams and none moved its accuracy detectably, the last two "
        "of them putting it inside the representation while that representation forms. A brain "
        "panel whose independent contribution to this model was measured behaved the same way at "
        "the tabular seam, which places the bound on what these seams convert into accuracy.",
    ),
    (
        78,
        "the re-anchoring question, run rather than left open",
        " Whether re-anchoring it earlier would raise what tissue predicts is a question this "
        "design did not answer.",
        " Re-anchoring that residual earlier was then run. The prediction held its reading of it "
        "from the last year of life back past ten years among the third of donors carrying most "
        "pathology, and it fell away among the third carrying least, whose residual sits close to "
        "their cognition because little pathology is subtracted from it.",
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
