"""Reverting my own edit: gene symbols ARE the names, and spelling them out is not how this is written.

WHAT I DID. Measuring first-use against first-gloss showed SST used in the Abstract and explained 70
paragraphs later, and NPY never explained, so I wrote "expressing the somatostatin, neuropeptide Y and
nitric-oxide-synthase genes SST, NPY and NOS1".

WHY IT WAS WRONG. The operator's words: "gene symbols are okay to keep, because well, they're gene
names... like no actual biology articles tries to avoid gene names". The probe measured a real thing
and I applied the wrong remedy to it: an acronym that expands to a phrase is not the same object as a
gene symbol, which is the canonical identifier and not an abbreviation of prose. TER-02 controls
acronyms "by net cognitive cost", and the cost here is a clause that no reader of this literature
expects.

WHERE THE GLOSS ACTUALLY LIVES, and it was already adequate. Discussion 74 writes "Somatostatin
populations in this tissue are already overrepresented among the donors with the highest cognitive
function", and Introduction 9 writes "Nitric-oxide-synthase neurons were reported as relatively
spared". The words are in the paper where they do work, attached to a claim, rather than as an
expansion in front of a symbol.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_revert_the_gene_name_gloss.py [--dry-run]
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
        "the Abstract, back to the gene symbols",
        "places a sparse population expressing the somatostatin, neuropeptide Y and "
        "nitric-oxide-synthase genes ",
        "places a sparse population expressing ",
    ),
    (
        8,
        "the prior-art sentence, back to the gene symbols",
        "named inhibitory subclusters expressing the somatostatin and parvalbumin genes ",
        "named inhibitory subclusters expressing ",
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
