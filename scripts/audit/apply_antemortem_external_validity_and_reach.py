"""Three additions the ante-mortem work licenses, and one correction to a control's description.

RESULTS 53 AND 54, the resilience target reaches a construction the cohort computes itself. The
cohort distributes a pathology-adjusted rate of cognitive decline of its own, anchored on how fast a
donor fell where this study's residual is anchored on their level at death, and the model's
prediction reached it at 0.5516 over 321 donors having never been fitted on it. That is external
evidence for the estimand in the cohort's own vocabulary and no sentence in the manuscript carried
it. EXP-393.

**THE SPLIT ACROSS TWO PARAGRAPHS IS THE POINT.** The model and the observed residual go in 53,
where the target is defined. The five-platform score goes in 54, after the four-assays-reached
against monocyte-did-not pair, because 53 names no ante-mortem assay until its last sentence and a
score quoted there arrives before its own referent.

RESULTS 61, what the ante-mortem score reads about a donor's earlier cognition. Paragraph 25 states
this for the tissue model in the same construction and the same words, the partial against the
earliest assessment beside the partial against the rate of decline. The blood arm went through the
same instrument on the same folds and was never reported. It carried 0.2701 of where a donor started
and 0.0014 of how fast they fell, so the two arms dissociate the same way. The tissue figure here is
0.1737 where paragraph 25 quotes 0.1319, because this one is restricted to exactly the 346 donors
carrying an assay, which is what makes the two comparable.

**THE THREE SENTENCES SIT AFTER THE PROSPECTIVE ONES, NOT BEFORE THEM.** Sentence 6 says the score's
value depends on drawing near the time of interest and sentences 7 and 8 answer the prospective
question that follows from it. Splitting that pair to insert a finding about a different axis leaves
both halves harder to follow.

**THE TWO PARTIALS ARE NOT COMPARED TO EACH OTHER AND THE PROSE MUST NOT INVITE IT.** Their
intervals overlap, the paired contrast this producer carries is built for the binned curves, and
comparing two intervals is not a test of their difference.

METHODS 169, the composition control's description overstates it. The text read "a curve over the
donors present in every group, which removes that difference at the cost of donors". That
intersection is 13 donors of 346 and resolves a correlation of 0.7094 at eighty percent power,
against a largest partial of 0.2807. It bounds nothing the curve is pointed at, and a reader takes
that sentence to mean it did. The producer now reports the whole cost curve, so the sentence can say
what the control can see.

METHODS 167, the procedure behind the Results 53 addition, which MET-01 and MET-02 require.

EVERY FINDING VERB IS PAST TENSE, which is YAS-2 and which `docx_edit` refuses on save.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_antemortem_external_validity_and_reach.py [--dry-run]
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
        53,
        "the model reaches the rate of decline the cohort computes itself",
        "with donors left on a continuous scale.",
        "with donors left on a continuous scale. The cohort distributes a pathology-adjusted rate "
        "of cognitive decline of its own, computed by its investigators and anchored on how fast a "
        "donor fell where the residual above is anchored on their level at death. The model's "
        "prediction reached it at a Spearman of 0.5516 across the 321 donors carrying both, "
        "positive in all five folds and 9.76 standard deviations above a permutation null, and it "
        "was never fitted on that quantity, where the observed residual reached it at 0.7908 and "
        "14.09.",
    ),
    (
        54,
        "the ante-mortem score reaches that same decline rate, after the four-versus-monocyte pair",
        "which we report as undetected at this power.",
        "which we report as undetected at this power. A five-platform score built from all five "
        "assays reached the cohort's own decline rate as well, at a Spearman of 0.1632 and 2.88 "
        "standard deviations above the same null across 321 donors.",
    ),
    (
        61,
        "what the ante-mortem score reads about a donor's earlier cognition",
        "How well each assay predicts a donor's future follows from how well it predicts the "
        "residual,",
        "What the five-platform ante-mortem score carried about a donor beyond their composite at "
        "death was where they started. Against their earliest assessment, a median of 7.44 years "
        "before death, the partial was 0.2701 across the 346 donors carrying an assay where that "
        "comparison resolves 0.1501, and against their own rate of decline it was 0.0014. The "
        "tissue model through the same instrument on those same donors carried 0.1737 of the "
        "earliest assessment. How well each assay predicts a donor's future follows from how well "
        "it predicts the residual,",
    ),
    (
        167,
        "the procedure behind the decline-rate comparison",
        "It was fitted by the same ridge on the same folds, over the 22,985 genes passing the same "
        "training-donor-only detection and variance filter, and on the donors held out of the "
        "modelling cohort rather than inside it.",
        "It was fitted by the same ridge on the same folds, over the 22,985 genes passing the same "
        "training-donor-only detection and variance filter, and on the donors held out of the "
        "modelling cohort rather than inside it. The pathology-adjusted rate of cognitive decline "
        "the cohort distributes with its clinical tables was related to each score by Spearman "
        "correlation computed inside each fold and combined through Fisher's transform, against a "
        "null that permutes that outcome within each fold, so the pairing is destroyed while every "
        "fold's size and marginals stand.",
    ),
    (
        169,
        "say what the composition control can resolve",
        "and a curve over the donors present in every group, which removes that difference at the "
        "cost of donors.",
        "and a curve over the donors present in every group, reported at each depth of follow-up "
        "with the correlation that set could resolve, since the intersection over all eight groups "
        "holds 13 donors of the 346 and resolves 0.7094.",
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
