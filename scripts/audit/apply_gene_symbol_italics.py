"""Italicise every gene symbol, so one convention holds across the manuscript.

THE DEFECT. Human gene symbols are italic and their protein products are roman, which is how a
reader tells a transcript from the thing it encodes. This manuscript did both. The same phrase,
"the sparse SST- and NPY-expressing population", rendered italic in four paragraphs and roman in
eight, and the Abstract's first mention of all three markers was roman while the Introduction's was
italic. Measured before this ran: SST 11 italic against 15 roman, NPY 8 against 10, NOS1 3 against
2, CSF1R 2 against 1.

Every one of the 28 roman occurrences was read in context first. All are gene-symbol uses, either
the population phrase or a marker-leadership statement. None refers to a protein, so all 28 become
italic and nothing is left mixed.

WHAT DELIBERATELY STAYS ROMAN, because these are not gene symbols in their context:
    VGF                        six occurrences, the protein measured by selected-reaction
                               monitoring and tandem mass tag
    LAMP5-LHX6 and Chandelier  six occurrences, a cell-type label rather than two genes; LAMP5 is
                               separately italic in its two marker-gene uses, which is correct
    Sst Chodl                  the atlas subclass label, quoted in the case the atlas uses

WHY NOT format_span. It refuses when a target occurs more than once in a paragraph, and SST appears
three times in one Discussion paragraph. This walks the runs directly and splits each match out of
its run, which is the same operation applied to every occurrence rather than to a unique one.

RUN: .venv/bin/python scripts/audit/apply_gene_symbol_italics.py
"""

from __future__ import annotations

import re
import sys
from copy import deepcopy
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SP = "{http://www.w3.org/XML/1998/namespace}space"

SYMBOLS = ["SST", "NPY", "NOS1", "CSF1R"]
# A trailing digit or letter means a different symbol: NPY must not match inside NPY2R.
PATTERN = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(SYMBOLS) + r")(?![A-Za-z0-9])")


def italicise(run) -> None:
    rpr = run.find(W + "rPr")
    if rpr is None:
        rpr = etree.Element(W + "rPr")
        run.insert(0, rpr)
    if rpr.find(W + "i") is None:
        etree.SubElement(rpr, W + "i")


def split_run(run, text: str) -> list:
    """One run holding `text` becomes a run per alternating plain and symbol segment."""
    pieces, at = [], 0
    for m in PATTERN.finditer(text):
        if m.start() > at:
            pieces.append((text[at:m.start()], False))
        pieces.append((m.group(0), True))
        at = m.end()
    if at < len(text):
        pieces.append((text[at:], False))

    out = []
    for seg, mark in pieces:
        r = deepcopy(run)
        for old in list(r.iter(W + "t")):
            old.getparent().remove(old)
        if mark:
            italicise(r)
        t = etree.SubElement(r, W + "t")
        t.text = seg
        t.set(SP, "preserve")
        out.append(r)
    return out


def main() -> None:
    doc = Docx(DOC)
    changed = 0
    for p in doc.paras:
        for run in list(p.iter(W + "r")):
            rpr = run.find(W + "rPr")
            if rpr is not None and rpr.find(W + "i") is not None:
                continue                                    # already italic, leave it
            text = "".join(t.text or "" for t in run.iter(W + "t"))
            hits = list(PATTERN.finditer(text))
            if not hits:
                continue
            parent = run.getparent()
            at = list(parent).index(run)
            new = split_run(run, text)
            parent.remove(run)
            for k, r in enumerate(new):
                parent.insert(at + k, r)
            changed += len(hits)
    print(f"  {changed} gene-symbol occurrences italicised across {len(SYMBOLS)} symbols")

    was_ris = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
