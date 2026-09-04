"""Place the rendered figure plates into the manuscript, at their existing placeholders.

The `[Figure N image]` paragraphs already sit immediately above their captions, so the position
is the document's, not this script's. Each placeholder keeps its paragraph and loses only its
runs, so the caption stays attached to the right block.

ROLLBACK. `export_ris` and the ledger run inside `save()`, and a refusal there leaves
references.ris ahead of the document, so the file is restored before the exception propagates.

RUN: .venv/bin/python scripts/audit/insert_figure_images.py [N ...]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
FIGS = ROOT / "outputs/canonical/manuscript_figures"


def main(wanted: set[int] | None = None) -> None:
    doc = Docx(DOC)
    # A figure already placed has no placeholder text left, so its slot is found by the caption
    # that follows it. Without this the script silently skips every figure it has already done,
    # and a rebuilt plate never reaches the document.
    placeholders = {}
    for i, p in enumerate(doc.paras):
        m = re.fullmatch(r"\[Figure (\d+) image\]", _text(p).strip())
        if m:
            placeholders[int(m.group(1))] = i
            continue
        c = re.match(r"Figure (\d+) \|", _text(p).strip())
        if c and i > 0:
            placeholders.setdefault(int(c.group(1)), i - 1)
    print(f"figure slots found: {sorted(placeholders)}")

    done = []
    for n in sorted(placeholders):
        if wanted and n not in wanted:
            continue
        png = FIGS / f"figure{n}.png"
        if not png.exists():
            print(f"  figure {n}: {png.name} not rendered yet, left as a placeholder")
            continue
        r = doc.insert_image(placeholders[n], png, name=f"Figure {n}")
        done.append(n)
        print(f"  figure {n} -> paragraph {r['para']}, {r['width_in']:.2f} x "
              f"{r['height_in']:.2f} in, {r['member']}")

    if not done:
        print("nothing to place")
        return
    was = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] figures {done} placed in {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
