"""Remove the indent that puts a tab before every caption and shifts every plate.

WHAT THE OPERATOR SAW. A tab-width gap before each figure and before each caption's first line.
There is no tab character anywhere in the document. Both come from paragraph styles:

    BodyText   <w:ind w:firstLine="720"/>            half an inch, exactly a tab width, and every
                                                     caption is BodyText so every caption is
                                                     indented on its first line
    BlockText  <w:ind w:left="480" w:right="480"/>   a third of an inch each side, and every image
                                                     paragraph is BlockText. The plates are 7.25
                                                     inches, the full text width, so inside a
                                                     block that narrow they overflow to one side
                                                     rather than sitting centred

WHY AN OVERRIDE RATHER THAN A STYLE CHANGE. BodyText's first-line indent is correct for body
prose and wrong only for captions, so changing the style would unindent the whole manuscript.
BlockText's margins are correct for a display equation, which is the other thing that uses it.
Each of the twelve paragraphs gets its own `w:ind` instead.

WHY THE CAPTIONS KEEP THEIR STYLE. There is an unindented `ImageCaption` style, and moving the
captions onto it would fix the indent and take them out of CHECKED_STYLES, so their numbers would
stop being traced to the ledger and their prose would stop being style-checked. The indent is
worth less than the checking.

RUN: .venv/bin/python scripts/audit/apply_figure_indentation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def set_indent(p, **vals) -> None:
    ppr = p.find(W + "pPr")
    if ppr is None:
        ppr = etree.Element(W + "pPr")
        p.insert(0, ppr)
    ind = ppr.find(W + "ind")
    if ind is None:
        ind = etree.SubElement(ppr, W + "ind")
    for k, v in vals.items():
        ind.set(W + k, v)


def main() -> None:
    doc = Docx(DOC)
    images = captions = 0
    for p in doc.paras:
        text = "".join(t.text or "" for t in p.iter(W + "t"))
        if list(p.iter(W + "drawing")):
            set_indent(p, left="0", right="0", firstLine="0")
            images += 1
        elif text.startswith("Figure ") and " | " in text[:40]:
            set_indent(p, firstLine="0")
            captions += 1

    print(f"  {images} figure paragraphs squared to the text block")
    print(f"  {captions} captions unindented on their first line")
    if (images, captions) != (6, 6):
        raise RuntimeError(f"expected six of each, found {images} images and {captions} captions")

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
