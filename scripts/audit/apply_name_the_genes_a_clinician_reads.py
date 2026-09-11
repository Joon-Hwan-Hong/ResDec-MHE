"""The paper's central population is named by gene symbols a clinician is never given.

MEASURED, first use against first gloss, across the whole document:

    SST    first used paragraph 4, the Abstract   first glossed paragraph 74   70 paragraphs late
    NPY    first used paragraph 4, the Abstract   never glossed
    NOS1   first used paragraph 4, the Abstract   glossed paragraph 9
    PVALB  first used paragraph 8                 never glossed
    VIP    first used paragraph 9                 never glossed

So the object the whole paper is about, "a sparse SST- and NPY-expressing population", reaches a
reader as two symbols, one explained in the Discussion and one not at all. For a cell biologist that
is free; for the clinical half of an interdisciplinary audience it is the difference between a
finding and a string.

WHAT CHANGES, and it is three sentences.

THE ABSTRACT uses the words. A reader deciding whether to read the paper meets somatostatin,
neuropeptide Y and nitric oxide synthase, not three symbols. The specialist loses nothing.

INTRODUCTION 8, the first body use, uses the words for the same reason, and paragraph 9 already
introduces SST, VIP, PVALB and LAMP5 explicitly as marker genes one sentence later, which is where
the symbols earn their place.

NOTHING IS REPLACED, because each symbol sits in its own italic run and the gate refuses a span that
crosses run formats. The words are added in the plain run BEFORE the symbols, so the italics survive
and a reader gets both. Introduction 9 then introduces SST, VIP, PVALB and LAMP5 explicitly as marker
genes, which is where the short forms earn their place, and every later use is grounded.

WHAT IS DELIBERATELY LEFT ALONE. The gene symbols in the attribution leaderboard, VAMP2, SCN3B and
the rest, which appear once each in a list where the symbol IS the unit, and LAMP5, whose expansion
is not in general use. TER-02 controls acronyms by net cognitive cost, and spelling those out costs
more than it buys.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_name_the_genes_a_clinician_reads.py [--dry-run]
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
        4,
        "the Abstract names the three in words, before the italic symbols",
        "places a sparse population expressing ",
        "places a sparse population expressing the somatostatin, neuropeptide Y and "
        "nitric-oxide-synthase genes ",
    ),
    (
        8,
        "the first body use, in words, before the italic symbols",
        "named inhibitory subclusters expressing ",
        "named inhibitory subclusters expressing the somatostatin and parvalbumin genes ",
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
