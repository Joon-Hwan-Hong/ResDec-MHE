"""One residual, reached from both compartments, said where a reader will see it.

WHAT THE MANUSCRIPT HELD WITHOUT ASSERTING. Results 54 has bulk prefrontal tissue at r 0.3359 and
serum at 0.3071 on future decline, Results 67 has serum at 0.2701 against the tissue model's 0.1737
on a donor's earliest assessment, and the new Results 55 has the two sharing no representation. The
title says it. The Abstract and the Discussion's opening paragraph, which are the two places a
reader meets a paper's claim, did not.

The claim is not that one arm beats the other. It is that a quantity constructed once at autopsy was
reached from post-mortem brain and from ante-mortem blood at comparable strength, through the same
folds and the same training-donor-only preprocessing. Introduction 11 records that as untested.

THE ABSTRACT STAYS AT ITS 290-WORD CEILING and the comparability is paid for, since nothing here is
free. What leaves: PsychAD's transport magnitude 0.5789, where the cohort stays named and Results 20
keeps the figure; "in the last year of life" contracts to "in the final year"; three function words.
What arrives: 0.2701 against 0.1737 on the same donors, and the close drops "cognitive resilience was
legible in blood" because the sentence before it now says so with numbers.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_comparability_is_the_claim.py [--dry-run]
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
        "the transport magnitude that pays for the comparability, cohort still named",
        " and ranked two independent post-mortem cohorts at Spearman 0.460 and 0.5789.",
        " and ranked two independent post-mortem cohorts at Spearman 0.460.",
    ),
    (
        4,
        "the moderation sentence, one function word",
        "seven cell types cleared it, all neuronal,",
        "seven cell types cleared, all neuronal,",
    ),
    (
        4,
        "blood reached the same residual as the tissue model, on the same donors",
        " The serum metabolome of 253 donors predicted cognitive resilience at r 0.3897, separating "
        "Braak IV to VI donors who died cognitively normal from those who died demented at an area "
        "under the curve of 0.6415.",
        " The serum metabolome of 253 donors predicted cognitive resilience at r 0.3897 and reached "
        "their earliest assessment at 0.2701 where the tissue model reached 0.1737, separating "
        "Braak IV to VI donors dying cognitively normal from those dying demented at an area under "
        "the curve of 0.6415.",
    ),
    (
        4,
        "the durability sentence, two words",
        " at 0.5508 in the last year of life and 0.4414 ten to fifteen years earlier.",
        " at 0.5508 in the final year and 0.4414 ten to fifteen years earlier.",
    ),
    (
        4,
        "the seam sentence, one function word",
        " where a block holding the outcome itself moved it by 0.1526.",
        " where a block holding the outcome moved it by 0.1526.",
    ),
    (
        4,
        "the close, since the sentence above now carries blood's reading with its numbers",
        " and cognitive resilience was legible in blood without adding to what the tissue model "
        "reached.",
        " and blood added nothing to what the tissue model reached.",
    ),
    (
        71,
        "the Discussion's opening states the comparability rather than one arm at a time",
        " the serum metabolome predicting it at r 0.3897 across the 253 donors carrying that assay.",
        " the serum metabolome predicting it at r 0.3897 across the 253 donors carrying that assay. "
        "Read against a donor's earliest assessment it reached 0.2701 where the tissue model "
        "reached 0.1737 on those same donors, so a residual constructed at autopsy was reached from "
        "both compartments at comparable strength.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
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
