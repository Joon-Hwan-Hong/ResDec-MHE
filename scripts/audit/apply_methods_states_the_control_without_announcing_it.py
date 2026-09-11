"""One meta-clause survives in Methods, announcing an evidential role instead of a procedure.

THE SWEEP. Every sentence added to the manuscript this week was extracted from its `apply_*.py` and
read against the four classes the save gate cannot catch: the restated tail, the unneeded closing
sentence, the meta-clause announcing evidence, and the personified statistic. Forty-five edits added
text. Three candidates had already been superseded by later edits, "So these five readings bound what
that block does at those seams" and two versions of "which places the bound on what a seam converts
into accuracy". Every paragraph split today was checked to exit on a measurement or a local
consequence, which PAR-03 asks for, and all twelve do.

THE ONE THAT SURVIVES is in the Methods paragraph on the ante-mortem arms: "Whether that fitted slope
carried any signal was checked against the donor's own cognition at the draw, which is the reading a
null on it has to be read beside." The clause after the comma tells the reader what the check is FOR.
MET-01 asks that Methods be optimised for reconstruction, and a reader rebuilding the analysis needs
the check to exist, not its rhetorical standing. Results already prints 0.2626 beside 0.0179, which
is where that argument belongs.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_methods_states_the_control_without_announcing_it.py [--dry-run]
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
        175,
        "state the check, not what the check is for",
        "was checked against the donor's own cognition at the draw, which is the reading a null on "
        "it has to be read beside.",
        "was checked against the donor's own cognition at the draw.",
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
