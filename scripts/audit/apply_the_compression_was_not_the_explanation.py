"""Results 59 ends on an explanation for the seam nulls that has now been tested.

WHAT IT SAYS NOW. "Every seam above was fed the same compression to eight components per platform,
and that compression reached the target weakly on its own, at 0.0372 across the 346 covered donors
where the design resolves 0.1501, while the full panels behind it reached 0.1841." That is a fair
caution and a reader is entitled to read every bounded null through it.

WHAT WAS THEN RUN. The same token seam, given the full panels as one full-rank rotation per platform,
723 components against 45, through the per-platform linear encoder the module already builds. Against
its content-shuffled control at the same seed it moved the R2 by -0.0021, interval -0.0288 to
+0.0215, higher in three of five folds (EXP-415). The compression was not what bounded the seams, and
saying so converts a caution the paper raises against itself into a question it answered.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_compression_was_not_the_explanation.py [--dry-run]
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
        59,
        "the same seam given the full panels",
        "while the full panels behind it reached 0.1841 at 3.17 standard deviations above a "
        "permutation null.",
        "while the full panels behind it reached 0.1841 at 3.17 standard deviations above a "
        "permutation null. Those full panels then went through the token seam in place of that "
        "compression, sixteen times as wide and read by a learned encoder for each platform, and "
        "moved the R2 by -0.0021 against the content-shuffled control at the matched seed, with an "
        "interval from -0.0288 to 0.0215.",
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
