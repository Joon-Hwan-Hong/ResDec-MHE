"""Rebuild the Abstract at 290 words on the Standard's own sequence, losing no finding.

THE CEILING IS THE OPERATOR'S, 290 WORDS, FROM 492. The first attempt reached it by deleting two
findings, which was wrong twice over. ABS-03 is a MUST and forbids hiding a primary null, and the
five-seam result is one: Introduction 11 names the untested fusion gap as what this paired design
fills, so its answer belongs here, and the 0.1526 control has to come with it or the null reads as
equivalence, which the same rule also forbids. The second error was the method. Rewriting each
sentence as a direct statement, in the active voice where the agent is this study, recovers the two
hundred words that deleting findings was going to buy.

THE SEQUENCE IS ABS-01'S DEFAULT, problem, question, approach, principal findings, answer,
significance, with closure. The old Abstract had the first four and neither of the last two: it
ended on a restatement of a comparison it had already described, so nothing answered the question it
opened on. The close now states the answer, that the cells a model leans on and the cells that
change what pathology costs are different sets, and its one constraint, that blood reached the
residual without adding to the tissue model.

WHAT THE COMPRESSION DROPPED IS SECONDARY METRICS, WHICH IS ABS-02 [3]. The level-versus-rate
partials, the second count behind the removal ranking, the glial clause that "all seven were
neuronal" already carries, the brain protein panel, and the two comparisons behind the operating
point. Every one of them stays in Results. Both R2 figures stay, the ceiling still labelled, because
the project's rule forbids one comparison and not the number.

THE ORDER OF THE LAST TWO FINDINGS SWAPS, durability before the seams, so the section runs from what
the measurements reached to what they did not add, and the close follows from the second.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_abstract_at_290_words.py [--dry-run]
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
        "problem and question, the three framed in one sentence",
        "Alzheimer's disease pathology is common in the ageing brain, and cognition varies widely "
        "among the people who carry it. Which cell populations account for that difference has two "
        "forms, answered one at a time. One asks which cell types a model of cognition relies on. "
        "The other asks which cell types change how much cognition a given pathology burden costs. "
        "That second question is a product term on the pathology-to-cognition slope, and we "
        "estimate it directly.",
        "Alzheimer's disease pathology is common in the ageing brain, and cognition varies widely "
        "among those who carry it. Which cell types a model of cognition relies on and which "
        "change what pathology costs are separate questions, and a clinical decision needs a "
        "third, from someone still alive.",
    ),
    (
        4,
        "approach, carrying the blood cohort and its draw-to-death interval",
        " Single-nucleus RNA sequencing from two resources was mapped into one whole-brain "
        "cell-type vocabulary across 516 donors of the Religious Orders Study and Rush Memory and "
        "Aging Project (ROSMAP), and we ask both questions of them.",
        " We mapped two single-nucleus RNA sequencing resources into one whole-brain cell-type "
        "vocabulary across 516 donors of the Religious Orders Study and Rush Memory and Aging "
        "Project, 348 of whom gave blood, drawn a median of 3.00 years before death.",
    ),
    (
        4,
        "the accuracy verb, stopping clear of the superscript that splits the run",
        " A cross-attention encoder predicts the global cognitive composite",
        " A cross-attention encoder predicted the global cognitive composite",
    ),
    (
        4,
        "both figures and the transport, resuming after the superscript",
        " of 0.4550 at its best achievable stopping point and 0.4266 when that point is chosen "
        "without sight of the donors being scored, and it ranks the donors of two independent "
        "post-mortem cohorts at Spearman 0.460 and 0.5789.",
        " of 0.4550 at best and 0.4266 with the stopping point chosen blind, and ranked two "
        "independent post-mortem cohorts at Spearman 0.460 and 0.5789.",
    ),
    (
        4,
        "the removal verb, stopping before the gene symbols that split the run",
        " Setting one cell type's expression to zero at prediction time places a sparse population "
        "expressing ",
        " Zeroing one cell type's expression at prediction time placed a sparse population "
        "expressing ",
    ),
    (
        4,
        "the removal ranking, resuming after the gene symbols",
        " among the leading three in all five independently trained models, and first in three of "
        "them.",
        " among the leading three in all five independently trained models.",
    ),
    (
        4,
        "moderation and the dissociation, in one sentence",
        " Against a comparison holding each cell type's sampling depth fixed, seven cell types "
        "cleared it and all seven are neuronal, where none of the five glial types did. The cell "
        "type the model relies on most is not among the seven, at two nuclei per donor.",
        " Against a comparison holding sampling depth fixed, seven cell types cleared it, all "
        "neuronal, and the type the model relied on most was not among them.",
    ),
    (
        4,
        "what the blood reached, with the third question now stated in the opening",
        " A clinical decision needs a measurement from someone still alive, which is the third "
        "question these donors were asked. Blood drawn before death is available in 348 of the "
        "same donors, and in the 253 carrying a serum metabolome that assay predicts cognitive "
        "resilience at r 0.3897. Within Braak stage IV to VI it separates those who die "
        "cognitively normal from those who die with dementia at an area under the curve of 0.6415, "
        "improving a fit that already carries the brain model's score and reaching less than a "
        "single cognitive test.",
        " The serum metabolome of 253 donors predicted cognitive resilience at r 0.3897, "
        "separating Braak IV to VI donors who died cognitively normal from those who died demented "
        "at an area under the curve of 0.6415.",
    ),
    (
        4,
        "durability moves ahead of the seams, and the level-versus-rate partials go to Results",
        " Blood entered the model itself at five seams and none moved its accuracy detectably, and "
        "neither did a brain protein panel measured on the same donors to add to the model's own "
        "prediction, at either of the two seams it was offered, while that seam moved accuracy by "
        "0.1526 when it was given a block holding the outcome itself. Both the blood score and the "
        "tissue model reached a donor's cognitive level from a median of 7.44 years earlier, at "
        "0.2701 and 0.1737 with the composite at death held fixed, where their readings against "
        "the rate of decline sat at 0.0014 and -0.0476.",
        " Among the third carrying most pathology the tissue model tracked resilience at 0.5508 in "
        "the last year of life and 0.4414 ten to fifteen years earlier.",
    ),
    (
        4,
        "the primary null with the control that keeps it from reading as equivalence",
        " Among the third of donors carrying most pathology the model tracked cognitive resilience "
        "itself at 0.5508 in the last year of life and 0.4414 ten to fifteen years before death.",
        " Blood entered the model at five seams and none moved its accuracy detectably, where a "
        "block holding the outcome itself moved it by 0.1526.",
    ),
    (
        4,
        "the answer to the question the Abstract opened on, and its one constraint",
        " All three readings were taken in one cohort, what a model of cognition depended on, what "
        "moderated the pathology-to-cognition slope, and what a living person's blood reached.",
        " The cells the model relied on and the cells that changed what pathology costs were "
        "different sets, and cognitive resilience was legible in blood without adding to what the "
        "tissue model reached.",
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
