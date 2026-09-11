"""A Methods clause that defends its own choice with a finding.

THE CLASS. `joon-hong-editing.md` #11, the imaginary reviewer: "A sentence that argues for the choice
just stated, against an objection nobody raised." Reporting each region on its own donors is not a
choice a reader would challenge, and the clause defending it also puts an observation inside Methods,
which RES-02 and DIS-02 keep apart.

THE CLAUSE. "...and each region is reported on its own donors beside the correlation that many
resolve, since the region with the fewest carries the strongest reading of the control." The
procedure is the first half. The second half is a Results observation, and Results 56 already prints
the two figures a reader needs to see it, 0.3441 in prefrontal cortex across 92 donors and 0.3749 in
hippocampus across 31.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_methods_states_the_procedure_not_its_defence.py [--dry-run]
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
        183,
        "the procedure without its defence",
        "and each region is reported on its own donors beside the correlation that many resolve, "
        "since the region with the fewest carries the strongest reading of the control.",
        "and each region is reported on its own donors beside the correlation that many resolve.",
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
