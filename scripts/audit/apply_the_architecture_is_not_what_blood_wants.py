"""Given blood alone, the tabular learner beats the attention encoder.

WHERE THIS BELONGS AND WHY IT IS NOT NEW SCOPE. Discussion 85 already argues that a block of
in-context columns raises a tabular fit whatever it holds, and calls that a caution for early fusion
into a learner of this kind. EXP-421 measures the same thing from the other side: handed the five
ante-mortem panels and nothing else, a TabPFN base on their 723 components reaches the resilience
residual at a rank correlation of 0.3111, and putting the cross-attention encoder on top of that base
costs 0.1189 with an interval from -0.2331 to -0.0077, on the 272 donors carrying two or more
platforms. The paragraph's claim was about what a seam converts into accuracy; this is what the
architecture does when the seam is the whole model.

WHAT IS DELIBERATELY LEFT OUT. The same arm reads cognition at 0.3612 above its own permutation null
in five of five folds, which is a different outcome from the one this paper models. And its reading
of the residual against that null is +0.0603 with an interval crossing zero, which is unresolved at
272 donors and is not a result. Neither goes in.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_architecture_is_not_what_blood_wants.py [--dry-run]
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
        85,
        "what the architecture does when blood is the whole input",
        " The token arm gained in the folds where it attended to the blood most, at a rank "
        "correlation of 0.5250 across twenty fold-seeds, positive at every seed.",
        " The token arm gained in the folds where it attended to the blood most, at a rank "
        "correlation of 0.5250 across twenty fold-seeds, positive at every seed. Given the "
        "ante-mortem panels alone, the same caution held for the architecture itself. A tabular "
        "base on their components reached the residual at a rank correlation of 0.3111 across the "
        "donors carrying more than one platform, and adding the encoder above that base changed it by "
        "-0.1189, with an interval from -0.2331 to -0.0077.",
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
