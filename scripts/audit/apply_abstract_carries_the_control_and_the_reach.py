"""Two Abstract sentences that today's results make stronger.

THE SEAM SENTENCE. "Blood entered the model itself at five seams and none moved its accuracy
detectably" reads as blood carrying little, which EXP-408 shows it does not establish: the
67-protein brain panel, measured on the same folds over 487 donors to add to this model's own
prediction at a partial r of 0.1438, behaved the same way at the tabular seam. Naming that in the
same sentence moves the bound from the modality to the seam, which is the honest reading and the
more interesting one.

THE REACH SENTENCE. The Abstract reaches a donor's cognitive LEVEL from a median of 7.44 years
earlier. EXP-406 reads the paper's own target, the residual, at each lag inside tertiles of the
death-time pathology burden, and among the third carrying most pathology the prediction holds from
the last year of life out past ten years. That is a statement about cognitive resilience rather than
about cognition, in the donors the construct is about, and the Abstract has no sentence carrying it.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_abstract_carries_the_control_and_the_reach.py [--dry-run]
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
        "the seam null with the control that bounds what it says",
        "Blood entered the model itself at five seams and none moved its accuracy detectably.",
        "Blood entered the model itself at five seams and none moved its accuracy detectably, and "
        "neither did a brain protein panel measured on the same donors to add to the model's own "
        "prediction.",
    ),
    (
        4,
        "the model's reach on the resilience target, in the donors the construct is about",
        "where their readings against the rate of decline sat at 0.0014 and -0.0476.",
        "where their readings against the rate of decline sat at 0.0014 and -0.0476. Among the "
        "third of donors carrying most pathology the model tracked cognitive resilience itself at "
        "0.5508 in the last year of life and 0.4414 ten to fifteen years before death.",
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
