"""A permutation z attached to the wrong accuracy, and a corroboration that shares a level.

RESULTS 15, VERIFIED AGAINST `permutation_test_n50_full/permutation_summary.json`. That file records
`canonical_mean_r2` 0.45498 and `z_under_null` 9.6796, so the 9.68 is computed on the oracle ceiling.
The manuscript sentence introduces 0.4266 two sentences earlier, calls the ceiling an upper bound
that flatters the model, and then says "placing the observed value 9.68 standard deviations above
chance". A reader takes "the observed value" to be the figure just introduced. The arithmetic
requires the other one: (0.4550 + 0.3183) / 0.0799 is 9.68 where (0.4266 + 0.3183) / 0.0799 is 9.32.
Naming the figure costs three words.

RESULTS 53. The model's prediction reaches the cohort's own pathology-adjusted decline rate at
Spearman 0.5516 "and it was never fitted on that quantity", which is true and reads as independent
corroboration. Discussion 86 records why it is not: the composite at death and that rate correlate at
-0.7476 among these donors, so the agreement runs through the level the two constructions share. That
fact belongs where the claim is made, thirty-three paragraphs earlier, not only where it is later
conceded.

Neither edit adds a hedge. Both name what a number is true of, which is the failure this session has
now recorded four times.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_two_figures_name_what_they_belong_to.py [--dry-run]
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
        15,
        "the permutation z names the accuracy it was computed on",
        " placing the observed value 9.68 standard deviations above chance",
        " placing the 0.4550 reading 9.68 standard deviations above chance",
    ),
    (
        53,
        "the shared level, where the corroboration is claimed",
        " and it was never fitted on that quantity, where the observed residual reached it at "
        "0.7908 and 14.09.",
        " and it was never fitted on that quantity, where the observed residual reached it at "
        "0.7908 and 14.09. That agreement runs through the level the two constructions share, since "
        "the composite at death and that rate correlate at -0.7476 among these donors.",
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
