"""One cohort's Spearman is attached to two cohorts, and I attached it.

THE ERROR AND ITS PROVENANCE. On 2026-09-12 the Abstract needed eleven words to carry the
comparability claim and stay under a 290-word ceiling. PsychAD's transport figure of 0.5789 was
deleted to pay for them, leaving "ranked two independent post-mortem cohorts at Spearman 0.460". The
0.460 is SEA-AD's alone: Results 19 gives it over 77 donors, Results 20 gives PsychAD at 0.5789
against the dementia rating and 0.3380 residual on residual. Trading a number away for space left
the surviving number covering a cohort it was never computed on. A reader flagged it as "one number
attached to two cohorts" without knowing how it got there.

THE FIX RESTORES THE SECOND FIGURE and pays for it from sentence 7, whose "reached their earliest
assessment" repeats "reached" from its own opening clause and can say "against" instead.

A RELATED CLAIM THAT DOES NOT NEED FIXING, checked at the same time. Results 19 already gives the
base model at 0.441 beside the full model's 0.460, and Results 21 says outright that "what travelled
here is the tabular base". The manuscript discloses that the architecture is not what transfers; only
the Abstract's figure needed correcting.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_one_figure_for_one_cohort.py [--dry-run]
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
        "each cohort carries its own figure",
        " and ranked two independent post-mortem cohorts at Spearman 0.460.",
        " and ranked two independent post-mortem cohorts at Spearman 0.460 and 0.5789.",
    ),
    (
        4,
        "one repeated verb, which pays for the restored figure",
        " the ante-mortem score reached their earliest assessment at 0.2701",
        " the ante-mortem score read their earliest assessment at 0.2701",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
