"""The prospective arm, run at a size that resolves it, with a control that fires.

WHAT THE PAPER SAYS NOW. Results 61 closes the prospective arm with "leaving the prospective question
open at this sample size" and Discussion 78 says "a prognostic claim asks for the rate, so the
prospective arm was reading a quantity neither assay carries, and a larger cohort would not by itself
supply it". The first is a sample-size statement, the second asserts what a larger cohort would do.

THE LARGER COHORT WAS ON DISK. The plasma proteome covers 887 ROSMAP donors where this cohort holds
516, and the RADC longitudinal file scores their cognition a median of eight times. Of the 710
held-out donors the deployed plasma arm already scores, 528 carry three or more cognitive visits from
their draw onward. EXP-410 reads the same score against that slope at **+0.0179 where the design
resolves 0.1217**, while the donor's own cognition at the draw reaches **+0.2626** on the same slope
in the same donors. The construction is the deployed one and the residual reading reproduces the
paper's own +0.1242 on those 710 donors before anything new is read off it.

WHY THIS IS STRONGER THAN WHAT IT REPLACES. A claim about what a larger cohort would show becomes a
measurement on that cohort, and a null acquires the positive control that makes it mean something.
The level-versus-rate dissociation the paper argues from several directions now holds on one donor
set at a size that resolves the rate.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_prospective_question_gets_its_sample.py [--dry-run]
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
        61,
        "the prospective arm at the size the assay's own cohort supplies",
        "and the continuous version reached a partial r of 0.1138 against a detectable 0.2160, "
        "leaving the prospective question open at this sample size.",
        "and the continuous version reached a partial r of 0.1138 against a detectable 0.2160. The "
        "plasma proteome was measured well beyond this cohort, so the same question went to the 710 "
        "held-out donors that arm scored, of whom 528 carried three or more cognitive visits from "
        "their draw onward. Against their subsequent rate that score reached 0.0179 where the design "
        "resolves 0.1217, and against their pathology-adjusted level it reached 0.1242. A single "
        "cognitive measurement taken at the draw reached 0.2626 on the same rate in the same "
        "donors.",
    ),
    (
        78,
        "what the larger cohort said, in place of what it was assumed it would say",
        "A prognostic claim asks for the rate, so the prospective arm was reading a quantity "
        "neither assay carries, and a larger cohort would not by itself supply it.",
        "A prognostic claim asks for the rate, so the prospective arm was reading a quantity "
        "neither assay carries, and the plasma proteome's own 710 held-out donors gave the same "
        "answer with the rate resolvable and a cognitive test at the draw reaching it.",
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
