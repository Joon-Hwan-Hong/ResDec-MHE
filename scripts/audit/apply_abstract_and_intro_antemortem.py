"""The ante-mortem arm as the paper now reports it, in the Abstract and in the Introduction's aims.

ABS-03 IS A MUST AND THE ABSTRACT WAS HIDING A PRIMARY NULL. It reported that the serum metabolome
predicts cognitive resilience at r 0.3897 and that it separates outcome inside the high-pathology
stratum at an area under the curve of 0.6415, and said nothing about blood having been offered to the
model at five seams with no detectable movement in accuracy. The Introduction states three questions
and the third is whether resilience is reachable from blood; an abstract that answers only the
favourable half of that question is what ABS-03 forbids.

THE SECOND ADDITION IS THE ONE THAT CARRIES BIOLOGY. Both measurements reach a donor's cognitive
level from years earlier and their readings against the RATE of decline sit near zero, far below what
either design resolves. That is one finding about two modalities on opposite sides of death, it is
established in Results paragraphs 25 and 61, and it says what the ante-mortem arm measures.

THE MECHANISM RESULT IS DELIBERATELY LEFT OUT OF THE ABSTRACT. ABS-02 asks for the few quantities
that establish the central contribution and ABS-03 forbids presenting a secondary outcome as primary.
The attention-to-gain correlation is a property of one seam whose accuracy did not move, so it belongs
in Results and Discussion where it now sits.

INTRODUCTION 12 states the aims and its ante-mortem sentence described the correlation study alone.
The paper now also offers the assays to the model and asks which part of a donor's cognitive record
either measurement carries, so the aim says so.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_abstract_and_intro_antemortem.py [--dry-run]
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
        "the seam null and what either measurement indexes, which ABS-03 requires",
        "improving a fit that already carries the brain model's score and reaching less than a "
        "single cognitive test.",
        "improving a fit that already carries the brain model's score and reaching less than a "
        "single cognitive test. Blood entered the model itself at five seams and none moved its "
        "accuracy detectably. Both the blood score and the tissue model reached a donor's "
        "cognitive level from a median of 7.44 years earlier, at 0.2701 and 0.1737 with the "
        "composite at death held fixed, where their readings against the rate of decline sat at "
        "0.0014 and -0.0476.",
    ),
    (
        12,
        "the ante-mortem aim as the paper now pursues it",
        "We then asked what a living person's blood reaches, using serum, plasma and cellular "
        "assays drawn before death in 348 of the same donors.",
        "We then asked what a living person's blood reaches, using serum, plasma and cellular "
        "assays drawn before death in 348 of the same donors. The same assays were offered to the "
        "model at five seams, and both measurements were read against a donor's own cognitive "
        "record to ask which part of it they carry.",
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
