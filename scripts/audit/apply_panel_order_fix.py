"""Cite Figure 6's panels in the order they are lettered.

THE DEFECT. Panels are lettered in first-mention order by convention, and the Results cited Figure
6 as A, G, B, C, D, E, F. Panel G was mentioned in the section's opening paragraph, six panels
before its turn, so a reader following the letters is sent forward and back.

WHY MOVE THE SENTENCE RATHER THAN RELETTER. Relettering G touches the figure's own panel
assignment and seven callouts in the prose, and it would put a summary across all five arms in the
second position, before any arm has been reported. The sentence itself reads better at the close: it
says how each assay's correlation with the residual predicts its correlation with later decline,
which is an observation about the series and only lands once the series exists.

HOW. The sentence occupies the tail of the opening paragraph across three runs, one of which is a
formatted Methods cross-reference. Rebuilding it from text would lose that formatting, so the run
elements are moved themselves and the run that carries the sentence's start is split at the
boundary, leaving the previous sentence's closing bracket behind.

RUN: .venv/bin/python scripts/audit/apply_panel_order_fix.py
"""

from __future__ import annotations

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

OPENS = "The remaining analyses target cognitive resilience"
CLOSES = "leaving the prospective question open at this sample size."
SPLIT = "). How well each assay predicts"
KEEP = ")."


def run_text(r) -> str:
    return "".join(t.text or "" for t in r.iter(W + "t"))


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    src = next(i for i, r in enumerate(raws) if r.startswith(OPENS))
    dst = next(i for i, r in enumerate(raws) if r.rstrip().endswith(CLOSES))
    print(f"  moving from para {src} to para {dst}")

    p_src, p_dst = doc.paras[src], doc.paras[dst]
    runs = [r for r in p_src.iter(W + "r")]
    at = next(k for k, r in enumerate(runs) if SPLIT in run_text(r))
    holder = runs[at]
    text = run_text(holder)
    head, tail = text[:len(KEEP)], text[len(KEEP):]
    if head != KEEP:
        raise RuntimeError(f"expected the run to open with {KEEP!r}, found {head!r}")

    # The run keeps the previous sentence's bracket; a clone carries the sentence being moved.
    for t in list(holder.iter(W + "t")):
        t.getparent().remove(t)
    t = etree.SubElement(holder, W + "t")
    t.text = head
    t.set(SP, "preserve")

    carried = deepcopy(holder)
    for t in list(carried.iter(W + "t")):
        t.getparent().remove(t)
    t = etree.SubElement(carried, W + "t")
    t.text = " " + tail.lstrip()
    t.set(SP, "preserve")

    moving = [carried] + runs[at + 1:]
    for r in runs[at + 1:]:
        r.getparent().remove(r)
    last = [r for r in p_dst.iter(W + "r")][-1]
    for k, r in enumerate(moving):
        last.addnext(r) if k == 0 else moving[k - 1].addnext(r)
    print(f"  {len(moving)} runs carried, the Methods cross-reference among them")

    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    import re
    for i in (src, dst):
        print(f"  para {i} now cites {re.findall(r'Fig. 6[A-G]', raws[i]) or 'no panel'}")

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
