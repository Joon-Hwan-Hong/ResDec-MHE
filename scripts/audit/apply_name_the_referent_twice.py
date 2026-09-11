"""Two bare anaphors whose referent a reader has to reconstruct.

WHY THIS PROBE AND NOT A REWRITE. `joon-hong-editing.md` records that bare `these`/`those`/`it`
anaphora returned five hits in its own sweep and appeared in ZERO of the operator's quotes, while
being "the mechanical half of the flow complaint he did raise": *"most sentences I feel like in the
introduction don't flow nicely together"*. Its instruction is explicit: "When he says a section does
not flow, run the anaphora and connector probes before rewriting a single sentence."

The probe over the Introduction, Results and Discussion returns nine. Seven have a referent one
sentence back and read cleanly. Two do not.

RESULTS 26. "What the model misses is not concentrated in single genes either", then two sentences of
gene-level tests, then "It is spread across cell types too." The referent is three sentences back
across two that introduce their own subjects. Naming it costs four words.

DISCUSSION 73. "Two bounds on that instrument matter" then "It is demonstrated over part of the
abundance range", where "It" is the instrument. Six sentences later "It is also the one ordering here
that a structureless input could not reproduce", where "It" is the ordering. The same pronoun carries
two referents in one paragraph, which is the defect rather than the length.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_name_the_referent_twice.py [--dry-run]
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
        26,
        "name what is spread across cell types",
        "It is spread across cell types too.",
        "What the model misses is spread across cell types too.",
    ),
    (
        73,
        "the second It in this paragraph is a different thing from the first",
        "It is also the one ordering here that a structureless input could not reproduce.",
        "That ordering is also the one here that a structureless input could not reproduce.",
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
