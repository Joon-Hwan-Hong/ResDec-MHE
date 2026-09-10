"""Three sentences that defend a choice nobody questioned, out of twenty-eight candidates read.

THE PROBE AND WHY MOST HITS SURVIVE IT. Running the corpus's own class-11 probe over all 197
paragraphs returns twenty-eight candidates. The corpus records the discrimination: a sentence saying
what a control WOULD show if it fired is design information and stays, and six of seven survivors in
its own worked sweep were of that kind. That holds here. Methods 116, "a low number would mean the
model reads a global tissue-state axis", and Methods 121's pair, "a high value would mean the target
itself is a nuisance axis" and "a high value would mean the output is largely recoverable from
handling", are the corpus's quoted survivors almost verbatim. Twenty-five of the twenty-eight are
that shape, a procedural reason, or a caveat EPI-02 requires. **They are kept.**

THREE ARE THE DEFECT.

DISCUSSION 68 ends "which is why the orderings above rest on removal and not on attribution". Results
37 already gives that justification where the decision is made, so this restates it in the section
that should be interpreting, and "on removal and not on attribution" is a negation antithesis
besides. The measurement in front of it stands on its own.

DISCUSSION 73 ends "so the consistency across all three is what the evidence rests on", which
announces an evidence relation instead of stating the fact, and repeats Results 49's identical
phrase. Saying the gap held in all three is the same content without the announcement.

METHODS 170 ends "so that no increment is quoted over a baseline carrying nothing". The clause before
it already says the baseline's own performance is reported, so the tail adds no procedure and asserts
the writer's care. That is the sub-shape the corpus names as asserting its own rigour, and rigour is
demonstrated by the procedure.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_three_imaginary_reviewers.py [--dry-run]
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
        68,
        "a justification Results already gives, carrying a negation antithesis",
        ", which is why the orderings above rest on removal and not on attribution.",
        ".",
    ),
    (
        73,
        "an announcement of an evidence relation, in place of the fact",
        "so the consistency across all three is what the evidence rests on.",
        "and the gap held in all three.",
    ),
    (
        170,
        "a tail asserting the writer's care, where the clause before states the procedure",
        " whose own performance is reported, so that no increment is quoted over a baseline "
        "carrying nothing.",
        " whose own performance is reported.",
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
