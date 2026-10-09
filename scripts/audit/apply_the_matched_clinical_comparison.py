"""The model's 0.8665 and the serum's 0.6415 are not on the same donors, and the matched figure exists.

WHAT THE ARTIFACT HOLDS. `clinical_discrimination_model_vs_blood.json` records n_common 113,
n_serum_only 209, n_model_only 214. On the 113 donors carrying both scores the serum metabolome
reaches an AUC of 0.7083 and the model 0.8665, a paired difference of 0.1575 at p 0.013. Results 63
quotes the serum's 0.6415, which is its figure over 209 donors, and then says the model reached
0.8665 "on the same contrast". The donor sets differ by roughly two to one and so does the
prevalence.

WHY THIS CORRECTION COSTS THE PAPER SOMETHING AND GOES IN ANYWAY. It narrows the model's lead from
0.2250 to 0.1575. The matched number is the one the comparison was designed to produce, it sits in
the same artifact the quoted figure comes from, and the paired test is already computed there.

The 0.6415 stays where it belongs, on its own 209 donors, in the sentence that introduces the serum
arm. What changes is the sentence that reads the two against each other.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_matched_clinical_comparison.py [--dry-run]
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
        63,
        "the model and the serum read against each other on the donors carrying both",
        " The model's own score reached 0.8665 on the same contrast, and that figure is not "
        "independent validation, because it restates the model's training target in clinical units.",
        " Across the 113 donors carrying both scores the model's own reached 0.8665 where the serum "
        "metabolome reached 0.7083, a paired difference of 0.1575 at p 0.013, and that figure is "
        "not independent validation, because it restates the model's training target in clinical "
        "units.",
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
