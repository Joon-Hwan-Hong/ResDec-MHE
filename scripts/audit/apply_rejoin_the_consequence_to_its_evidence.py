"""Reverting one of my own splits, on the PI corpus's own pattern.

WHAT I DID AND WHY IT WAS WRONG. Reading `llm-speak.md`'s instruction to write the shortest sentence
that carries the fact, I split "The seam itself reached the prediction, since a block holding each
donor's own outcome raised the R2 by 0.1526 in all five folds, so what these arms bound is what the
blocks carried" into two sentences.

`yasser-iturria-medina.md` says two things that together make that a worse sentence, and I had not
read them when I made the split. **"He joins sentences, about forty times ... The single most
frequent edit ... He reads short adjacent sentences as choppy."** And **"He deletes the sentence that
summarises the paragraph ... The test is whether a sentence adds a fact. A signpost that adds none
goes, however well it reads."**

As a subordinate clause, "so what these arms bound is what the blocks carried" is a consequence
riding on the evidence that licenses it. Standing alone it becomes the summary sentence he deletes.
The split converted the first into the second.

The same file also warns that "joining is not the rule, though; a target is", and `llm-speak.md`
removed the target's numbers outright after the operator objected to writing toward a word count. So
this reverts one sentence on a named pattern and measures nothing.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_rejoin_the_consequence_to_its_evidence.py [--dry-run]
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
        "the consequence rides on its evidence again",
        "raised the R2 by 0.1526 in all five folds. What these arms bound is therefore what the "
        "blocks carried.",
        "raised the R2 by 0.1526 in all five folds, so what these arms bound is what the blocks "
        "carried.",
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
