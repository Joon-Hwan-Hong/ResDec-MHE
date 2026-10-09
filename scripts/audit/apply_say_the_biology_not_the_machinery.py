"""The closing paragraphs describe the tools instead of what was learned about cells.

THE OPERATOR'S POINT, 2026-09-12: "why the fuck would clinicians/biologists care about 'removal
instruments' and stuff like that?" The paper is about which cells carry cognition and which change
what pathology costs. Its last two paragraphs, which are where a reader forms their takeaway, talk
about instruments, estimates and comparisons.

DISCUSSION 91, SENTENCE 3 is the closing paragraph's core claim and it is entirely machinery: "each
instrument's ranking has to be read on its own terms, and an abundance-preserving comparison decides
which names survive". The biology underneath is that what a model leans on and what changes the cost
of pathology are separate facts about a cell type, and that cell types have to be compared at matched
sampling depth before a name means anything.

DISCUSSION 90 opens its limitations on "Five more bound the removal instrument and the taxonomy it
runs on", and states the most biologically consequential caveat in the paper, that rare and common
cell types are not seen on equal terms, as a property of an instrument rather than of the tissue.

NOTHING HERE CHANGES A CLAIM OR A NUMBER. The same facts are said in the language of the cells.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_say_the_biology_not_the_machinery.py [--dry-run]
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
        91,
        "the closing claim, in the language of the cells",
        "Two rankings of the same cell types answer different questions and give different leaders, "
        "so each instrument's ranking has to be read on its own terms, and an abundance-preserving "
        "comparison decides which names survive.",
        "Two rankings of the same cell types answer different questions and give different leaders, "
        "so what a model of cognition leans on and what changes the cost of pathology are separate "
        "facts about a cell type, and cell types compared at matched sampling depth are what decide "
        "which names survive.",
    ),
    (
        90,
        "the limitations open on what can be measured about a cell type",
        "Five more bound the removal instrument and the taxonomy it runs on.",
        "Five more bound how much of a cell type's contribution can be measured, and the taxonomy "
        "the cells were sorted into.",
    ),
    (
        90,
        "rare and common cell types are not seen on equal terms",
        " so the instrument reaches sparse and dense cell types to different degrees.",
        " so a rare cell type was taken away completely where a common one was only thinned, and "
        "the two were never measured on equal terms.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
