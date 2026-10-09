"""Give the cross-cohort Results section a Methods pointer, and put the methods it needs under
the heading that names the cohort they were computed in.

Every other Results section names the Methods subsection behind it: 15, 16, 17, 19, 20, 21, 24,
25 and 26 in the prediction section, 28, 32, 34 and 37 in the removal section, 47, 48 and 49 in
the moderation section, 53, 55, 59, 62 and 67 in the translational section. Results 41 to 43,
the cross-cohort section, carry none.

The pointer they need is Transfer to the SEA-AD cohort, and two of the three quantities it has
to cover are currently filed under Transfer to the PsychAD cohort. Methods 154 defines the two
travelling quantities, per cell type profile agreement across ten regions and the ablation
ordering against the spread retraining inside ROSMAP already gives. Methods 155 defines the
attribution margin over its gene-label floor, decomposed over three scorers and ten regions.
Ten regions and thirty cells are SEA-AD. PsychAD is one region, and the only PsychAD claim in
the Results, at paragraph 20, is the cognition and residual transfer, which Methods 153 covers
in full. So the two paragraphs move up to the end of the SEA-AD subsection, and a reader who
follows the new pointer arrives at the cohort the numbers came from.

Three pointers, one per paragraph, each on the sentence whose method it names: profile agreement
at 41, the ordering against its retraining spread at 42, the margin under both reference points
at 43. Each sits inside a single plain run, clear of the italic gene symbols and the citation
fields at Fig. 4A to 4C.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce
and whether any number lost its source, and touches nothing. The gate does not model a move, so
the move is reported separately as the heading order before and after.
RUN: .venv/bin/python scripts/audit/apply_the_cross_cohort_results_find_their_methods.py [--dry-run]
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

POINTER = " (Methods, Transfer to the SEA-AD cohort)"

EDITS = (
    (
        41,
        "profile agreement between the cohorts names the transfer it was measured under",
        "0.0412 with p 0.8797 in SEA-AD.",
        f"0.0412 with p 0.8797 in SEA-AD{POINTER}.",
    ),
    (
        42,
        "the transported ordering names where its retraining spread is defined",
        "with a spread of 0.2609, which contains both.",
        f"with a spread of 0.2609, which contains both{POINTER}.",
    ),
    (
        43,
        "the attribution margin names where its floor and its two reference points are defined",
        "it fell to 0.0109 and held in a minority of regions.",
        f"it fell to 0.0109 and held in a minority of regions{POINTER}.",
    ),
)

# Each moving paragraph named by a prefix rather than an index, since the first move renumbers
# the second, and an anchor that shifts under its own edit is how a move lands in the wrong
# subsection.
MOVES = (
    ("Two quantities travel between cohorts",
     "Absolute values do not transport and rank does"),
    ("Attribution concordance between cohorts is reported as a margin",
     "Two quantities travel between cohorts"),
)


def _find(doc, prefix: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if _text(p).startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} paragraphs start with {prefix!r}, need exactly 1")
    return hits[0]


def _methods_order(doc) -> list[str]:
    out, seen = [], False
    for i, p in enumerate(doc.paras):
        t = _text(p).strip()
        if t == "Methods":
            seen = True
        if not seen or not t:
            continue
        if 149 <= i <= 160 or t.startswith(("Transfer to the", "Two quantities", "Attribution conc",
                                            "Absolute values", "External validation",
                                            "The second external cohort", "Moderation consensus")):
            out.append(f"    [{i:4d}] {t[:72]}")
    return out


def main(args) -> None:
    doc = Docx(DOC)
    ok = preview(doc, EDITS, LEDGER, ROOT)
    print("\n  Methods order before the move")
    print("\n".join(_methods_order(doc)))
    print("\n  MOVES")
    for mover, anchor in MOVES:
        print(f"    [{_find(doc, mover):4d}] {mover[:60]}")
        print(f"       after [{_find(doc, anchor):4d}] {anchor[:60]}")
    if not ok:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    for mover, anchor in MOVES:
        at = doc.move_paragraph(_find(doc, mover), _find(doc, anchor))
        print(f"  [{at:4d}] moved    {mover[:60]}")
    print("\n  Methods order after the move")
    print("\n".join(_methods_order(doc)))
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
