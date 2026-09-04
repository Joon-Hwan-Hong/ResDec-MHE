"""Move the mechanism paragraph into the Discussion, where it was meant to go.

THE DEFECT, AND IT IS MINE. `Docx.listing()` and `Docx.paras` do not index the same sequence:
`paras` is every `w:p` in the body and `listing()` is a filtered view. `add_paragraph(after=N)`
resolves N against `paras`. The insert that placed this paragraph passed an index taken from
`listing()`, so the paragraph landed at `paras` index 55, inside the Results and immediately before
the Figure 6 caption, six paragraphs and one section away from the identity paragraph it was
written to follow.

Nothing in the harness catches this. The document stayed valid, every number still reproduced and
every style rule still passed, because a well-formed paragraph in the wrong section is well-formed.
The check that catches it is reading the neighbours, which is what found it.

This moves the node itself, so the text is untouched and no style rule is re-litigated.

RUN: .venv/bin/python scripts/audit/fix_mechanism_paragraph_placement.py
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

MECHANISM_OPENS = "What these populations do is not settled"
IDENTITY_OPENS = "The sparse SST- and NPY-expressing population was identified"


def main() -> None:
    doc = Docx(DOC)

    def find(opener: str) -> int:
        hits = [i for i, p in enumerate(doc.paras)
                if "".join(t.text or "" for t in p.iter(W + "t")).startswith(opener)]
        if len(hits) != 1:
            raise SystemExit(f"{opener[:40]!r} matched {hits}, expected exactly one")
        return hits[0]

    src, dst = find(MECHANISM_OPENS), find(IDENTITY_OPENS)
    node = doc.paras[src]
    node.getparent().remove(node)
    doc.paras = list(doc.doc.iter(W + "p"))
    dst = find(IDENTITY_OPENS)
    doc.paras[dst].addnext(node)
    doc.paras = list(doc.doc.iter(W + "p"))
    now = find(MECHANISM_OPENS)
    after = "".join(t.text or "" for t in doc.paras[now - 1].iter(W + "t"))
    print(f"  moved from {src} to {now}, now following: {after[:70]}...")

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
