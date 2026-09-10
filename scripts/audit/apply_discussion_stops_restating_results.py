"""Three Discussion paragraphs that restate Results instead of interpreting them.

WHAT THE MEASUREMENT ACTUALLY SHOWED. Reading every self-limiting sentence in the manuscript, eleven
in Results, eight in Discussion and six in Methods, almost every Results caveat is tied to the design
and tells a reader what a number covers, which EPI-02 requires as a MUST and which this project's own
rule requires beside any null. The density is not the defect. **Three of the Discussion's eight
repeat a Results caveat with its numbers**, which is DIS-01 and DIS-03: the Discussion converts
observation into interpretation and does not replay the observation.

DISCUSSION 75 restates the monocyte reading and its detectable bound from Results 54, and the
mediation result from Results 56, with the same figures. Its only interpretive sentence is the middle
one. The rewrite keeps all three claims and the interpretation and drops the re-quoted numbers, and it
stays at three sentences because PAR-01 refuses a paragraph of one or two.

DISCUSSION 77 repeats Results 61's threshold sentence almost word for word. What the Discussion owes
is what the arm supports, so it now says that and leaves the observation in Results.

RESULTS 43 IS THE DIFFERENT ONE AND IT IS NOT ABOUT DUPLICATION. Its fourth sentence says the failure
to transport is left open by the design, its fifth is the paragraph's one positive claim, and its
sixth says the ranking is "neither shown to carry across nor shown to differ", which restates the
fourth and is a negation antithesis besides. The positive claim sits buried between two statements of
one limitation, and the paragraph closes on the limitation. Merging the two puts the observation
before the interpretation, which is RES-02, and lets the paragraph end on what it established.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_discussion_stops_restating_results.py [--dry-run]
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
        75,
        "interpret the blood arm instead of re-quoting its Results figures",
        "All four circulating assays reached cognitive resilience and the monocyte transcriptome "
        "did not, at r -0.1599 in a design able to resolve 0.2680. The signal this arm recovers is "
        "carried by circulating metabolites and proteins at the powers tested here, and no test "
        "compares the two directly. Serum also reads the brain, since ten of 67 brain proteins "
        "measured in 195 donors outside the cohort were predicted by the serum metabolome after "
        "correction, while mediation was not detected, so a serial pathway is unsupported at this "
        "sample size.",
        "The circulating assays reached cognitive resilience where the monocyte transcriptome "
        "showed nothing this design could detect. The signal this arm recovers is therefore "
        "carried by circulating metabolites and proteins at the powers tested here, and no test "
        "compares the two directly. Serum also reads the brain, while the serial pathway from "
        "serum through brain protein to cognitive resilience stays unsupported at the sample sizes "
        "available.",
    ),
    (
        77,
        "say what the clinical arm supports, and leave the observation in Results",
        "No threshold paired a useful sensitivity with a useful specificity, so this supports "
        "enrichment of a trial and stops short of screening.",
        "What the arm supports is enrichment of a trial population, and it stops short of "
        "screening.",
    ),
    (
        43,
        "the observation before its interpretation, in one sentence",
        "Whether the failure to transport reflects biology or the model itself is left open by this "
        "design, and the model is poorly calibrated on the external cohort once a cell type is "
        "removed.",
        "Whether the model's leading cell type carried to that cohort is unresolved in both "
        "directions, and whether that reflects biology or the model is left open by this design, "
        "since the model is poorly calibrated on the external cohort once a cell type is removed.",
    ),
    (
        43,
        "the restatement that was burying the paragraph's one positive claim",
        " Which cell type the model weights most is neither shown to carry across nor shown to "
        "differ.",
        "",
        True,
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
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
