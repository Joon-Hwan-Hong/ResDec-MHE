"""Discussion 91 names the quantity that matters and the paper never gives it. It exists.

THE SENTENCE. "cognitive resilience is partly measurable before death at a level that enriches a
trial population, where what it adds to a cognitive test is the quantity that matters." The
manuscript then stops. A reader is told which number decides the clinical case and is not given it.

IT WAS COMPUTED. `two_stage_cognition_plus_omics.json` fits cognition alone on the training donors,
then fits the molecular panel on THAT fit's training residual, so the panel is never asked to compete
with the score under a shared penalty. That design exists because pouring both into one ridge is
worse than the score alone, which is a property of the penalty and not of the biology. The increment
over the cognitive score is +0.0002 in r for the serum metabolome across 186 held-out donors and
+0.0111 for the 67-protein targeted brain panel across 333.

SO THE ANSWER IS THAT IT ADDS ALMOST NOTHING, under the design most favourable to it. That is the
clinical read, it is the paper's own measurement, and leaving the sentence unanswered while the
number sits in an artifact is the failure this edit closes.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_what_it_adds_to_a_cognitive_test.py [--dry-run]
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
        91,
        "the quantity that matters, given rather than named",
        " where what it adds to a cognitive test is the quantity that matters.",
        " where what it adds to a cognitive test is the quantity that matters. Fitting each panel "
        "on what a cognitive score alone could not explain, so that the two never compete under one "
        "penalty, that increment was 0.0002 in correlation for the serum metabolome across 186 "
        "held-out donors and 0.0111 for the targeted brain panel across 333.",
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
