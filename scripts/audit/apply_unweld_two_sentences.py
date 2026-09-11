"""Two sentences I wrote weld two facts together, and each half is a fact.

THE CORPUS'S ONLY INSTRUCTION ON THIS, read rather than remembered: "Write the shortest sentence that
carries the fact. Then delete the sentences that carry none. Do not measure afterwards either,
because a measurement you report is a measurement you will start writing toward." The file also
removes its own figures for exactly that reason and says the investigation is "which sentences weld
two facts together", never a share to hit. So no proportion is computed here and none is reported.

THE FIRST. "Against their earliest assessment, a median of 7.44 years before death, the partial was
0.2701 across the 346 donors carrying an assay where that comparison resolves 0.1501, and against
their own rate of decline it was 0.0014 across the 317 with the three or more dated visits a slope
needs, where 0.1568 was resolvable." Two readings, two donor counts, two detectable correlations, one
sentence. A reader holds four numbers to the end before either half closes.

THE SECOND. "The seam itself reached the prediction, since a block holding each donor's own outcome
raised the R2 by 0.1526 in all five folds, so what these arms bound is what the blocks carried."
A claim, its evidence and its consequence in one span, where the consequence is what the paragraph
exists to say.

Neither split changes a word beyond the joining conjunctions.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_unweld_two_sentences.py [--dry-run]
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
        66,
        "the level reading and the rate reading each close on their own",
        "the partial was 0.2701 across the 346 donors carrying an assay where that comparison "
        "resolves 0.1501, and against their own rate of decline it was 0.0014 across the 317 with "
        "the three or more dated visits a slope needs, where 0.1568 was resolvable.",
        "the partial was 0.2701 across the 346 donors carrying an assay, where that comparison "
        "resolves 0.1501. Against their own rate of decline it was 0.0014 across the 317 with the "
        "three or more dated visits a slope needs, where 0.1568 was resolvable.",
    ),
    (
        84,
        "the seam's evidence and the consequence it licenses",
        "The seam itself reached the prediction, since a block holding each donor's own outcome "
        "raised the R2 by 0.1526 in all five folds, so what these arms bound is what the blocks "
        "carried.",
        "The seam itself reached the prediction, since a block holding each donor's own outcome "
        "raised the R2 by 0.1526 in all five folds. What these arms bound is therefore what the "
        "blocks carried.",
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
