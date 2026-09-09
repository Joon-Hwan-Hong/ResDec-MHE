"""The withdrawn inference lived in THREE places and the first pass fixed one.

"Serum adds information the model does not have", supported by the two scores agreeing weakly, is
the step this project withdrew: two noisy readings of one quantity agree at the product of their
separate agreements with the outcome, so weak agreement plus an improved joint fit is what a single
shared route predicts. The Discussion instance was corrected first. A probe for the claim then found
it in the Results and in the Abstract as well, which is why this exists as a sweep rather than an
edit.

Results takes the past tense and the Abstract the present, following the register the manuscript
already uses.

RUN --dry-run first. RUN: .venv/bin/python scripts/audit/apply_one_route_sweep.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_numbers, check_style  # noqa: E402
from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        "Results, paragraph 58",
        "Serum added information the model did not have, at a likelihood-ratio p of 0.0224 across "
        "113 donors, with the two scores agreeing at a Spearman of only 0.2800.",
        "Adding the serum score improved the fit on those 113 donors, at a likelihood-ratio p of "
        "0.0224, where the two scores agreed at a Spearman of 0.2800 and two readings of one shared "
        "quantity would agree at 0.1860.",
    ),
    (
        "Abstract",
        "adding information the brain model lacks and reaching less than a single cognitive test",
        "improving a fit that already carries the brain model's score and reaching less than a "
        "single cognitive test",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    bad = False
    for label, old, new in EDITS:
        findings = check_style(new) + check_numbers(new, LEDGER, ROOT)
        hits = [i for i, p in enumerate(doc.paras) if old in _text(p)]
        print(f"  {label}: matches {len(hits)}, {len(findings)} gate finding(s)")
        for f in findings:
            print(f"      {f}")
            bad = True
        if len(hits) != 1:
            bad = True
    if bad:
        raise SystemExit("nothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for label, old, new in EDITS:
        i = [j for j, p in enumerate(doc.paras) if old in _text(p)][0]
        doc.edit(i, old, new)
        print(f"  [{i:3d}] {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
