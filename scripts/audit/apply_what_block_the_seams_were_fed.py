"""Say what the block every seam was fed actually reaches, which the paper never stated.

THE OMISSION. Results paragraph 59 reports five seams into the model and none moves the accuracy
detectably. Methods paragraph 178 says the block is eight components per platform. **Nowhere does the
paper say that this block does not reach the target.** Scored against the same residual, out of fold,
on the same 346 donors and the same folds, the compression reads 0.0372 against a correlation of
0.1501 that the design could resolve, where the stacked full panels it is derived from read 0.1841 at
3.17 standard deviations above a permutation null.

WHY THIS MATTERS MORE THAN A CAVEAT. Without it a reader takes five null seams as evidence about
blood. With it they are evidence about a lossy compression of blood, which is a narrower and better
supported claim, and it names the next experiment instead of closing the question. Leaving it out
also risks the reverse error the project forbids, reading a bounded null as an absence.

IT GOES IN RESULTS AND NOT IN METHODS, because it is a measured property of the input and not a
procedure, and because the sentence it qualifies is in Results.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_what_block_the_seams_were_fed.py [--dry-run]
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
        "what the block every seam was fed reaches on its own",
        "The token arm gained in the folds where it spent most attention on the blood, at a rank "
        "correlation of 0.5250 across twenty fold-seeds with a permutation p of 0.0377, and that "
        "held at every one of the four seeds.",
        "The token arm gained in the folds where it spent most attention on the blood, at a rank "
        "correlation of 0.5250 across twenty fold-seeds with a permutation p of 0.0377, and that "
        "held at every one of the four seeds. Every seam above was fed the same compression to "
        "eight components per platform, and that compression reached the target weakly on its own, "
        "at 0.0372 across the 346 covered donors where the design resolves 0.1501, while the full "
        "panels behind it reached 0.1841 at 3.17 standard deviations above a permutation null. So "
        "these five readings bound what that block does at those seams.",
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
