#!/usr/bin/env python
"""Paragraph-indexed dump of a .docx, so an edit target can be named exactly.

`docx_edit` addresses paragraphs by index, and this is how an index is found.
Start here; never guess an index.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_lib import Docx, PROSE_STYLES, spanned_runs                 # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--range", nargs=2, type=int, metavar=("LO", "HI"))
    ap.add_argument("--grep", help="only paragraphs matching this regex")
    ap.add_argument("--prose-only", action="store_true",
                    help=f"only {sorted(PROSE_STYLES)}")
    ap.add_argument("--runs", action="store_true",
                    help="show the run structure, which is what makes a match ambiguous")
    ap.add_argument("--width", type=int, default=0, help="truncate text (0 = full)")
    a = ap.parse_args()

    d = Docx(a.docx)
    paras = d.listing(prose_only=a.prose_only)
    if a.range:
        lo, hi = a.range
        paras = [p for p in paras if lo <= p.index <= hi]
    if a.grep:
        rx = re.compile(a.grep, re.I)
        paras = [p for p in paras if rx.search(p.text)]

    for p in paras:
        txt = p.text if not a.width else p.text[:a.width]
        print(f"[{p.index:4d}] ({p.style or 'Body':14}) runs={p.n_runs:<3} {txt}")
        if a.runs:
            node = d.paras[p.index]
            from docx_lib import W, _rpr_key
            for k, t in enumerate(node.iter(W + "t")):
                sig = _rpr_key(t)
                print(f"        run {k:2d} fmt={hash(sig) & 0xffff:04x} {(t.text or '')!r}")
        print()
    print(f"{len(paras)} paragraphs shown of {len(d.listing())} non-empty "
          f"({len(d.paras)} total)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
