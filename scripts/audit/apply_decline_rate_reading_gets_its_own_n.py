"""Give the decline-rate reading in Results 61 its own denominator and its own detection bound.

THE DEFECT, AND IT IS THE CLASS THIS PROJECT HAS ALREADY MET THREE TIMES. The sentence reads "the
partial was 0.2701 across the 346 donors carrying an assay where that comparison resolves 0.1501, and
against their own rate of decline it was 0.0014". Both figures after the comma belong to the FIRST
reading. The rate comparison runs on the **317** donors with the three or more dated visits a slope
needs, and it resolves **0.1568**. A reader carries the 346 and the 0.1501 across the comma because
nothing stops them.

AND 0.0014 IS A NEAR-ZERO REPORTED WITH NO BOUND, which this project forbids outright: state the
estimate and what the design could have detected, and never let a number near zero stand as an
absence. Paragraph 25 already does it correctly for the tissue model, "against their own rate of
decline it was -0.0434 where 0.1292 was resolvable", so the correct surface form is in the document
and this sentence departed from it.

FOUND BY `scripts/manuscript/dimension_audit.py`, which reads the sibling fields of every key the
prose uses and reports what was left behind. It named the n and the detection bound on the first run.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_decline_rate_reading_gets_its_own_n.py [--dry-run]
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
        "the rate reading gets its own n and its own detection bound",
        "and against their own rate of decline it was 0.0014.",
        "and against their own rate of decline it was 0.0014 across the 317 with the three or more "
        "dated visits a slope needs, where 0.1568 was resolvable.",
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
