"""A null printed above its own reference, and a correlation attached to its fitting set.

BOTH WERE FOUND BY AN ADVERSARIAL READ AND BOTH ARE CORRECT.

RESULTS 55, WRITTEN 2026-09-12. "at 0.2222 against a family-wise 0.192" claims a null while printing
an observed value LARGER than the number it is read against. 0.192 is the artifact's `null_mean`,
the average of the permuted maximum, not a threshold. With the null's spread of 0.0454 the observed
sits about two thirds of a standard deviation above the mean, which is p 0.22178 and is genuinely
inside the null. Stating the mean without the spread makes the sentence refute itself on sight.

THE ABSTRACT AND DISCUSSION 71 ATTACH r 0.3897 TO 253 DONORS. `serum_heldout_corrected.json` keys
`metabolon|corrected` at `n_train 253, n_heldout 194, r 0.3897`, and Methods 176 states the design:
fitted on modelling donors carrying the assay, scored on donors carrying it from OUTSIDE that cohort.
The Figure 6 caption already says "194 for the serum metabolome". The correlation is on the 194; the
253 is the fitting set. Two sentences name the wrong one.

The Abstract keeps its 290-word ceiling because the corrected clause is shorter than the wrong one.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_two_numbers_named_the_wrong_thing.py [--dry-run]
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
        55,
        "the null's spread, without which the observed reads as clearing its own reference",
        " at 0.2222 against a family-wise 0.192,",
        " at 0.2222 where the permuted maximum averages 0.192 with a spread of 0.0454,",
    ),
    (
        4,
        "the serum correlation names the donors it was scored on",
        "The serum metabolome of 253 donors predicted cognitive resilience at r 0.3897,",
        "The serum metabolome reached cognitive resilience at r 0.3897 in 194 held-out donors,",
    ),
    (
        71,
        "the same correction in the Discussion",
        " the serum metabolome predicting it at r 0.3897 across the 253 donors carrying that assay.",
        " the serum metabolome predicting it at r 0.3897 across 194 donors held out of the cohort, "
        "having been fitted on the 253 inside it that carry the assay.",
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
