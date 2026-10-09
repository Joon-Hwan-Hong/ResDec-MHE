"""Five reseeded runs on the same folds are not five independent tests.

WHAT THE ARTIFACT SHOWS, verified 2026-09-12 against
`outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json`. Across the 110
baseline-by-seed comparisons the per-seed Wilcoxon takes only THREE values, 0.03125, 0.0625 and
0.09375, which are 1/32, 2/32 and 3/32, the discrete floor of a one-sided test on five folds. Stouffer
then divides by the square root of five and returns 1.555e-05, and FOURTEEN of the twenty-two
baselines carry that identical combined value while their own accuracies span R2 0.4189 for TabPFN
down to -0.0742 for scPhase. A p that is identical across a twelve-fold spread in effect size is
measuring the fold-win count and nothing else.

THE SEEDS ARE NOT INDEPENDENT. They share the frozen folds, the same 516 donors and the same feature
tensors, differing only in weight initialisation. Methods 151 already refuses to pool the ten SEA-AD
regions because "the shared donors make any pooled p optimistic by an amount this design cannot
quantify", and Methods 155 refuses to treat thirty attribution cells as tests. The same reasoning
forbids this pooling.

THE FIX IS DELETION AND THE HONEST NUMBERS ARE STRONGER. The encoder led all twenty-two baselines at
every one of the five seeds, 110 of 110 comparisons, winning five folds of five in 70 of them and
four of five in the remaining 40. That is a cleaner statement than an inflated p, and Results 16's
own next sentence already gives the per-seed picture in full.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_seed_combination_is_not_a_test.py [--dry-run]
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
        16,
        "the observed fold wins, appended to the plain-text sentence before the superscript",
        " so every margin there carried the selection premium.",
        " so every margin there carried the selection premium. It led all twenty-two at every one "
        "of the five seeds, 110 comparisons in all, winning five folds of five in 70 of them and "
        "four of five in the rest, while subtracting the premium from each margin leaves all "
        "twenty-two positive.",
    ),
    (
        16,
        "the pooled p and its Bonferroni clause, removed as a deletion so the superscript is safe",
        " Combining the random seeds, it led all twenty-two at p between 1.56 × 10−5 and 0.00160, "
        "uncorrected, and all twenty-two cleared both Benjamini-Hochberg and Bonferroni at a "
        "threshold of 0.00227, while subtracting the premium from each margin leaves all "
        "twenty-two positive.",
        "",
        True,
    ),
    (
        16,
        "why the per-seed floor is the resolution, in place of a reason to step over it",
        " Five folds cannot produce a per-seed p below one in thirty-two, which is why the combined "
        "figure carries the claim.",
        " Five folds cannot produce a per-seed p below one in thirty-two, and the five seeds rest on "
        "those same folds, so one in thirty-two is the finest resolution available to this comparison.",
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
        # The gate's 5th element declares a pure deletion; docx_lib needs the same fact as
        # allow_restyle, because removing a span that crosses formats restyles nothing.
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
