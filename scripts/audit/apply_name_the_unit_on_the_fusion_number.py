"""A number I wrote without its noun, which is class 30 in the editing corpus.

THE CLASS, quoted from `joon-hong-editing.md`: "giving the number and withholding what it counts.
Probe: every numeral and every spelled-out number. Name the unit."

THE HIT. "a linear combiner over their own out-of-fold predictions gained 0.0125 over the best of
them across 487 donors" gives the gain and never says 0.0125 of what. Every other figure in that
paragraph names its unit, the R2 or the rank correlation, and this one is a correlation.

The probe was run over every sentence added to the manuscript this week and this is its only hit;
"raised the R2 by", "moved the R2 by", "at a rank correlation of" and "reached a partial r of" all
carry their noun already.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_name_the_unit_on_the_fusion_number.py [--dry-run]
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
        84,
        "name what the 0.0125 counts",
        "where a linear combiner over their own out-of-fold predictions gained 0.0125 over the best "
        "of them across 487 donors,",
        "where a linear combiner over their own out-of-fold predictions gained 0.0125 in correlation "
        "over the best of them across 487 donors,",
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
