"""Expand the cell-class abbreviations the axis labels use and no caption defines.

THE GAP. scripts/manuscript/figures/style.py:75 shortens six cell-type names so they fit an axis:
IT for intratelencephalic, CT/6b for corticothalamic and 6b, NP for near-projecting, and OPC for
oligodendrocyte precursor. Those short forms are drawn on the row labels of Figures 3, 4 and 5, and
no caption expands any of them. The prose writes every one out in full and never abbreviates, so a
reader meeting "Deep-layer CT/6b" on a plate has nowhere to look it up.

Each of the three captions gets the expansion, because a figure has to be readable on its own and a
reader may meet any one of the three first.

RUN: .venv/bin/python scripts/audit/apply_caption_abbreviations.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

GLOSS = ("Row labels shorten intratelencephalic to IT, corticothalamic and 6b to CT/6b, "
         "near-projecting to NP, and oligodendrocyte precursor to OPC. ")

ANCHORS = [
    ("Figure 3 |", "Bars in A span the five models"),
    ("Figure 4 |", "The grey band in B is chance"),
    ("Figure 5 |", "The grey bar in D runs from"),
]


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    for opener, anchor in ANCHORS:
        hits = [i for i, r in enumerate(raws) if r.startswith(opener)]
        if len(hits) != 1:
            raise RuntimeError(f"{opener!r} matched paragraphs {hits}, expected one")
        at = hits[0]
        if raws[at].count(anchor) != 1:
            raise RuntimeError(f"para {at}: {anchor!r} occurs {raws[at].count(anchor)} times")
        doc.edit(at, anchor, GLOSS + anchor)
        raws[at] = raws[at].replace(anchor, GLOSS + anchor)
        print(f"  {opener} at para {at:>3}: the four axis abbreviations expanded")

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
