"""The Discussion summarises the confound block and drops its one positive finding.

Results 24 reports both halves. The handling and composition block reached R2 -0.0013 against the
model's 0.4266, which is the favourable half, AND "predicted the model's own output at 0.0696, above
its permutation null, so a small part of what the model reports is recoverable from handling".

Discussion 73 carries the favourable half only: the block dominated the cell-type profiles at 0.0436
to 0.7587 "while the model read variation the handling left untouched". The 0.0696 is the one number
in that analysis that runs against the paper, and it is the one the summary leaves out.

Restoring it costs a clause. A Discussion that summarises an analysis owes both directions of it.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_discussion_keeps_the_unfavourable_half.py [--dry-run]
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
        73,
        "the half of the confound analysis that runs against the model",
        " so handling dominated those profiles while the model read variation the handling left "
        "untouched.",
        " so handling dominated those profiles while the model read variation the handling left "
        "untouched, though the same block reached the model's own output at 0.0696, above its "
        "permutation null, so a small part of what the model reports is recoverable from handling.",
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
