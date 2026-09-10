"""The two architectural seams into Results, and the ante-mortem Discussion rewritten around them.

WHY THE DISCUSSION NEEDED A REWRITE AND NOT AN EXTENSION. Its ante-mortem paragraphs were written
when blood had been offered to the model at three seams, all of them AFTER the representation exists,
and all of them fed an eight-component compression. There are now five, two of which let blood help
FORM the representation, and one of those produced the only statement in the whole arc about HOW
blood would enter if it did. The closing sentence, "Blood at these five platforms left the model's
accuracy where it stood, with room in the interval for a gain of five percent relative", is a summary
of a smaller body of work than the one the paper now reports.

RESULTS 59 FIRST, BECAUSE A DISCUSSION CLAIM WITH NO RESULT BEHIND IT IS A DIFFERENT DEFECT. The two
seams and the mechanism go into the Results paragraph that already carries the base and conditioning
seams, and the Discussion then interprets them.

**THE MECHANISM COULD NOT ENTER UNTIL IT HAD A PRODUCER.** The rank correlation existed only as prose
in the registry, so the number ledger refused it, correctly. It is now computed by
`scripts/resdec_mhe/resilience_ops/score_token_attention_vs_gain.py` from the eight artifacts already
on disk, which also emits the across-seed accuracy aggregate and all three of its interval
constructions.

**THE LEVEL-AND-RATE READING IS THE SUBSTANTIVE ADDITION AND IT EXPLAINS A NULL.** Paragraph 25
reports that the tissue model carries a donor's earliest assessment and not their rate of decline;
paragraph 61 now reports the same of blood. Those sit in different Results sections and nothing joined
them. Joined, they say what both measurements index, and they say why the prospective arm was always
going to be reading a quantity neither assay carries. A mechanistic account of a null carries more than the null.

**WHAT IS DELIBERATELY NOT CLAIMED.** The model reaches the cohort's own pathology-adjusted decline
RATE at 0.5516, and that agreement runs through the LEVEL the two constructions share, since the
composite at death and that rate correlate at -0.7476 in these donors and the model's partial with the
rate holding the composite fixed is -0.0476. The Discussion says so, because a reader meeting 0.5516 alone would take it for
prognostic accuracy.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_antemortem_discussion_revision.py [--dry-run]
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
        "the two seams that let blood help form the representation, and the mechanism",
        "Conditioning the encoder on the same signature while the donor representation forms moved "
        "the R2 by -0.0024, with an interval from -0.0307 to 0.0244.",
        "Conditioning the encoder on the same signature while the donor representation forms moved "
        "the R2 by -0.0024, with an interval from -0.0307 to 0.0244. Two further seams put blood "
        "inside the representation while it forms. Entering it as five platform tokens on the "
        "key-value side of both cross-attentions, with each platform's missingness bit as an "
        "attention mask, moved the R2 by a four-seed mean of 0.0028 against a content-shuffled "
        "control at the matched seed, with an interval from -0.0112 to 0.0169 over those seeds. "
        "Training the attended vector and the blood block toward a shared space with a contrastive "
        "objective moved it by -0.0036, with an interval from -0.0359 to 0.0281 against a "
        "permuted-pairing control. The token arm gained in the folds where it spent most attention "
        "on the blood, at a rank correlation of 0.5250 across twenty fold-seeds with a permutation "
        "p of 0.0377, and that held at every one of the four seeds.",
    ),
    (
        75,
        "drop the narrator transition that opens the ante-mortem discussion",
        "Everything above is measured after death. All four circulating assays reached cognitive "
        "resilience",
        "All four circulating assays reached cognitive resilience",
    ),
    (
        78,
        "what the two measurements index, and what that does to the prospective null",
        "Blood at these five platforms left the model's accuracy where it stood, with room in the "
        "interval for a gain of five percent relative, so a wider ante-mortem panel remains open at "
        "this cohort size.",
        "Blood entered the model at five seams and none moved its accuracy detectably, the last "
        "two of them putting it inside the representation while that representation forms. The "
        "token arm gained in the folds where it attended to the blood most, at a rank correlation "
        "of 0.5250 across twenty fold-seeds, positive at every seed. Read beside the seam "
        "results, the ante-mortem "
        "measurements index a donor's attained level of cognition. Blood carried 0.2701 of their "
        "earliest assessment and 0.0014 of the rate at which they fell, and the tissue model on "
        "those same donors reached 0.1737 and -0.0476, both rate readings far below what their "
        "designs could resolve. A prognostic claim asks for the rate, so the prospective arm was "
        "reading a quantity neither assay carries, and a larger cohort would not by itself supply "
        "it. The model does reach the cohort's own pathology-adjusted rate of decline at 0.5516, "
        "and that agreement runs through the level the two constructions share, since the composite "
        "at death and that rate correlate at -0.7476 among these donors.",
    ),
    (
        78,
        "a correlation stated as a fraction, which is the same slip paragraph 61 already carried",
        "Blood carried 0.2701 of their earliest assessment and 0.0014 of the rate at which they "
        "fell,",
        "Blood reached 0.2701 against a donor's earliest assessment and 0.0014 against the rate at "
        "which they fell,",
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
