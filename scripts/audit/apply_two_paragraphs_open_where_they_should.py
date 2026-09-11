"""Two inter-paragraph flow defects, found by the corpus's own probe.

THE PROBE, quoted: "read the first sentence of each paragraph in sequence, with nothing else. If they
do not form an argument, the section is a list of paragraphs." Run over the Introduction and the
Discussion. The Introduction's seven first sentences form a clean chain: phenomenon, construct, prior
art disagrees, granularity, what a result means, all of it post-mortem, what we did. The Discussion's
nineteen hold for most of their length and break twice.

DISCUSSION 84 OPENS ON A CAUTION AND ITS CLAIM IS SENTENCE TWO. That is my doing: splitting the old
502-word paragraph put "A block of in-context columns raises a tabular fit whatever it holds" at the
head, where mid-paragraph it had been supporting material. PAR-01 wants one dominant job per
paragraph and PAR-02 wants local context before interpretation; the paragraph's job is what the seams
bound. The two sentences are swapped and no word changes.

DISCUSSION 79 TO 80 IS THE LARGEST TOPIC BREAK IN THE SECTION, from a paragraph about atlas scale to
one about blood, with nothing in the topic position to carry the reader across. SEN-04 asks that
sentence beginnings anchor context, so the anchor goes into the existing first sentence rather than
into a new one: a transition sentence that states no fact is the signpost the PI corpus records him
deleting seven times. "Measured while the donor was alive" is the anchor and it is also a fact.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_two_paragraphs_open_where_they_should.py [--dry-run]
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
        84,
        "the seam claim opens the paragraph, the caution follows it",
        "A block of in-context columns raises a tabular fit whatever it holds, which is a caution "
        "for early fusion into a learner of this kind and the reason the gain here is read against "
        "two permutations of the block. Blood entered the model at five seams and none moved its "
        "accuracy detectably, the last two of them putting it inside the representation while that "
        "representation forms.",
        "Blood entered the model at five seams and none moved its accuracy detectably, the last two "
        "of them putting it inside the representation while that representation forms. A block of "
        "in-context columns raises a tabular fit whatever it holds, which is a caution for early "
        "fusion into a learner of this kind and the reason the gain here is read against two "
        "permutations of the block.",
    ),
    (
        80,
        "anchor the turn to the living donor in the topic position",
        "The circulating assays reached cognitive resilience where the monocyte transcriptome "
        "showed nothing this design could detect.",
        "Measured while the donor was alive, the circulating assays reached cognitive resilience "
        "where the monocyte transcriptome showed nothing this design could detect.",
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
