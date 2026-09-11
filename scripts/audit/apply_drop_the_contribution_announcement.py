"""Discussion 82 opens by announcing a contribution instead of stating the thing.

"What this study adds is a pair of estimates the field has made one at a time" is a meta-clause: it
tells the reader that what follows is a contribution, which the reader can see. The corpus names this
class, and a sweep of the whole document for it, covering "what this study adds", "here we show",
"the present study", "taken together", "in summary", "notably" and "importantly", returns exactly one
hit, so the rest of the manuscript is already clear of it.

The rewrite keeps every claim and drops the announcement, splitting one sentence into two so the
prior work and this design each stand on their own.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_drop_the_contribution_announcement.py [--dry-run]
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
        82,
        "state the pair of estimates instead of announcing that they are a contribution",
        "What this study adds is a pair of estimates the field has made one at a time, on the same "
        "donors and at a granularity that separates a sparse inhibitory population from the "
        "subclass it is usually counted inside.",
        "The field has made these two estimates one at a time. This design made both on the same "
        "donors, at a granularity that separates a sparse inhibitory population from the subclass "
        "it is usually counted inside.",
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
