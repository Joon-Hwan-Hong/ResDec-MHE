"""Put the clinical and prospective methods under the heading that names them.

Methods 172 is Ante-mortem assays and clinical analyses and holds four paragraphs, all of them
assays: the five platforms and the monocyte quantification, the coverage and the draw-to-death
intervals, the preprocessing, and the ridge with its held-out scoring. No clinical analysis is
in it.

Methods 177 is Prediction against cognition before death and holds three. The first is that
reading: repeated assessment sorted into eight lag groups, the partial holding the death
composite fixed, the pathology tertiles. The second and third are not. One is the clinical
question at Braak IV to VI, the two-ended contrast, the bootstrap interval, the demographic
baseline, the likelihood-ratio test and the four operating points fixed in advance. The other is
the prospective Cox from the blood draw and its power calculation.

So the heading that promises clinical analyses has none and the heading that names one reading
carries three. The two clinical paragraphs move up under 172, which leaves 177 holding exactly
the reading it is named for, and makes the pointer Results 63 now carries land on the paragraph
that fixes its stratum. Results 25 keeps its pointer to 177 and still lands on the lag analysis.

Results 64, 65 and 66, the likelihood-ratio test, the draw-to-death interaction and the
prospective arm, are then covered by the pointer at the head of their own block at 63.

RUN: .venv/bin/python scripts/audit/apply_the_clinical_analyses_sit_under_their_own_heading.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402
from edit_gate import preview  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

MOVES = (
    ("The clinical question was asked inside a high-pathology stratum",
     "Each assay was related to cognitive resilience by a ridge"),
    ("Prospective analysis followed donors who were cognitively normal",
     "The clinical question was asked inside a high-pathology stratum"),
)


def _find(doc, prefix: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if _text(p).startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} paragraphs start with {prefix!r}, need exactly 1")
    return hits[0]


def _order(doc) -> str:
    out = []
    for i, p in enumerate(doc.paras):
        t = _text(p).strip()
        if 170 <= i <= 182 and t:
            out.append(f"    [{i:4d}] {t[:76]}")
    return "\n".join(out)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, (), LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    print("\n  Methods order before\n" + _order(doc))
    print("\n  MOVES")
    for mover, anchor in MOVES:
        print(f"    [{_find(doc, mover):4d}] {mover[:58]}\n       after [{_find(doc, anchor):4d}] {anchor[:58]}")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for mover, anchor in MOVES:
        at = doc.move_paragraph(_find(doc, mover), _find(doc, anchor))
        print(f"  [{at:4d}] moved    {mover[:58]}")
    print("\n  Methods order after\n" + _order(doc))
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
