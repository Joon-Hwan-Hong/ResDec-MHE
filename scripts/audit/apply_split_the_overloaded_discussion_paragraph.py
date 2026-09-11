"""Discussion 78 carried four claims in 502 words. It becomes four paragraphs.

THE MEASUREMENT. Across the Discussion's eighteen body paragraphs the word counts run 65, 93, 97,
115, 129, 148, 164, 178, 189, 191, 193, 195, 197, 214, 223, 243, 262 and then 502. The last one is
nearly twice the next and carries sixteen sentences. It is where every ante-mortem result of this
week landed, because it was the ante-mortem paragraph, and that is how it became a list.

THE FOUR CLAIMS IT HOLDS, in the order it already tells them:

  the prospective question, and the nearest attempt at that target;
  what the seams converted, with the brain-panel control and the attention result;
  level against rate, which is what the measurements index;
  terminal decline from the literature, and the re-anchoring this design then ran.

NOTHING IS REWRITTEN. No word changes. The split reparents runs at three sentence boundaries, so
every citation field arrives whole on the side it belongs to, which `test_docx_split_paragraph.py`
pins. The splits run from the LAST point backwards so the earlier ones still address paragraph 78.

RUN: .venv/bin/python scripts/audit/apply_split_the_overloaded_discussion_paragraph.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
TARGET = 78

# last first, so each split still addresses paragraph 78
SPLITS = (
    ("terminal decline and the re-anchoring it prompted",
     "Cognitive decline before death ran as two slopes"),
    ("level against rate, which is what these measurements index",
     "The ante-mortem measurements index a donor's attained level"),
    ("what the seams converted, and the control that bounds it",
     "A block of in-context columns raises a tabular fit"),
)


def main(args) -> None:
    doc = Docx(DOC)
    whole = _text(doc.paras[TARGET])
    print(f"paragraph {TARGET}: {len(whole.split())} words, "
          f"{whole.count('. ') + 1} sentences\n")
    for label, at in SPLITS:
        if whole.count(at) != 1:
            raise SystemExit(f"REFUSED: {at[:44]!r} appears {whole.count(at)} times")
        print(f"  split before  {at[:56]!r}\n                {label}")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    # Each split inserts after TARGET, so an index recorded here is shifted by every LATER split.
    # The paragraphs are re-read from the saved document instead of from those stale indices.
    for label, at in SPLITS:
        doc.split_paragraph(TARGET, at)
    doc.save()
    print()
    for i in range(TARGET, TARGET + len(SPLITS) + 1):
        t = _text(doc.paras[i])
        print(f"  [{i:4d}] {len(t.split()):>4} words  {t[:64]}...")
    print(f"\n[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
