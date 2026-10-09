"""Two of the four circulating assays are negative on out-of-sample R2, reported only as correlations.

THE PAPER SETS THIS STANDARD FOR ITSELF at Results 19, on the external cohort: "Absolute values did
not transfer... We therefore report the ROSMAP result as an R2 and the SEA-AD result as a rank
correlation throughout." The same disclosure was never applied to its own blood arms.

`serum_heldout_corrected.json`: the oxylipin panel reads r 0.1916 with an out-of-sample R2 of
-0.0005, and the plasma proteome r 0.1242 with an R2 of -0.1412. Both predict worse than the sample
mean on the donors they are scored on, and Results 54 lists all four as having "reached cognitive
resilience" with correlations alone.

THE FIX IS ONE CLAUSE AND A POINTER, not a caveat paragraph. The correlations stand as reported; what
is added is where the calibration sits, which Supplementary Table 3 now carries per assay alongside
the held-out donor count each correlation is scored on.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_assays_report_their_r2.py [--dry-run]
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
        54,
        "where the four assays sit on calibration, and the donors each is scored on",
        " the lipidome at 0.2393, oxylipins at 0.1916 and the plasma proteome at 0.1242 (Fig. 6B).",
        " the lipidome at 0.2393, oxylipins at 0.1916 and the plasma proteome at 0.1242 (Fig. 6B). "
        "Those are rank readings on each assay's own held-out donors, and the panels differ in "
        "calibration, with the oxylipins at an out-of-sample R2 of -0.0005 and the plasma proteome "
        "at -0.1412 where the serum metabolome reached 0.1245 (Supplementary Table 3).",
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
