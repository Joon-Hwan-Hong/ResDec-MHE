"""The twelve-year reading belongs in the paragraph that raises the concern it settles.

WHERE IT SITS AND WHY THAT IS WRONG. Results 53 opens the ante-mortem section, and the
burden-stratified reading was put there because it landed during ante-mortem work. It uses no
ante-mortem molecular assay: it is the tissue model's own out-of-fold prediction against the cohort's
repeated cognitive assessments. Nothing around it in 53 rests on it.

WHERE IT BELONGS. Results 25 opens "A second concern is that tissue taken at death reports a terminal
state rather than a durable property of the donor", and answers it against the raw composite. The
burden-stratified reading answers the same concern against the residual the paper actually models,
which is the stronger form, and 25 is where a reader meets the question. Both paragraphs already
point at the same Methods section.

WHAT MOVES AND WHAT DOES NOT. The four sentences move verbatim apart from the opening clause, which
no longer has to introduce the construct since 25 is before the resilience section. Results 53 keeps
the decline-rate transfer and the coverage census, so the ante-mortem section still opens on what it
is about.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_durability_moves_to_the_question_it_answers.py [--dry-run]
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

MOVED = (
    " The same reading against the residual this paper models divided on how much pathology a "
    "donor carried. Each donor's cognition at those earlier visits, minus the cognition their "
    "pathology at death predicted, was ranked by the model's prediction within thirds of that same "
    "burden, where the burden is held to a narrow range so each reading is against cognition among "
    "donors matched on how much pathology they carried. In the third carrying the most it ran from "
    "0.5508 in the last year of life to 0.4414 ten to fifteen years before death, clearing what "
    "each of those groups could resolve across all seven that scored, and in the third carrying the "
    "least it fell from 0.2759 to 0.0371. That residual's spread narrowed with lag in both thirds "
    "and most steeply in the high-pathology one, from 1.0861 to 0.5761, so the third whose range "
    "fell fastest is the one that held its correlation."
)

EDITS = (
    (
        25,
        "the durability reading, in the paragraph that raises the concern",
        " (Methods, Prediction against cognition before death).",
        MOVED + " (Methods, Prediction against cognition before death).",
    ),
    (
        53,
        "remove it from the ante-mortem opener, where nothing rested on it",
        " Cognitive resilience itself was legible years before death, and how far back divided on "
        "how much pathology a donor carried. Each donor's cognition at earlier visits, minus the "
        "cognition their pathology at death predicted, was ranked by the model's prediction within "
        "thirds of that same burden. Within a third the burden is held to a narrow range, so each "
        "of these is the prediction read against cognition among donors matched on how much "
        "pathology they carried. In the third carrying the most it ran from 0.5508 in the last year "
        "of life to 0.4414 ten to fifteen years before death, clearing what each of those groups "
        "could resolve across all seven that scored, and in the third carrying the least it fell "
        "from 0.2759 to 0.0371. That residual's spread narrowed with lag in both thirds and most "
        "steeply in the high-pathology one, from 1.0861 to 0.5761, so the third whose range fell "
        "fastest is the one that held its correlation.",
        "",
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
