"""The combiner result has an obvious objection, and the latent answers it.

THE OBJECTION. Discussion 84 says a linear combiner over the layers' own out-of-fold predictions
gained 0.0125 in correlation over the best of them across 487 donors. A combiner needs COMPLETE
CASES, so a reader can reply that the test discarded most of the cohort and that the donors it kept
are the ones carrying several assays, who are not a random sample of the 516.

WHAT ANSWERS IT. A one-factor model fitted by EM over the observed entries only, where a donor with
one layer contributes through it and a donor with seven contributes through seven. It scores all 516
and gains 0.0094 over the best single layer, interval -0.0306 to 0.0491 (EXP-419). The complete-case
objection is answered and the answer is the same.

WHY ONE CLAUSE AND NOT A PARAGRAPH. It adds no new claim. It removes a way of dismissing a claim the
paper already makes, which is worth exactly the words that take.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_latent_answers_the_complete_case_objection.py [--dry-run]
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
        "the latent that keeps every donor's partial coverage",
        "gained 0.0125 in correlation over the best of them across 487 donors, with an interval "
        "from -0.0132 to 0.0382.",
        "gained 0.0125 in correlation over the best of them across 487 donors, with an interval "
        "from -0.0132 to 0.0382. A latent fitted over whatever measurements each donor carries, "
        "which scores all 516 where a combiner holds only the complete cases, gained 0.0094 with an "
        "interval from -0.0306 to 0.0491.",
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
