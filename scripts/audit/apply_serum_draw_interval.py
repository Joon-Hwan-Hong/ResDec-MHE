"""Say in the Results that the serum measurement weakens as the draw moves further from death.

WHY IT BELONGS IN THE PAPER. The title ends "predicted from serum drawn before death", and this is
the one analysis that says how far before. A reviewer who notices ROSMAP records a draw date will
ask, and answering before the question is asked is stronger than answering after. The result also
changes what the assay is for: a measurement that decays is a monitoring one whose value depends on
drawing near the time of interest, not a marker that can be banked decades early.

WHERE IT GOES. Paragraph 56, the paragraph that already asks what these associations support and
already reports the prospective analyses. The decay sits on the same temporal axis as those and
gives them context, so it precedes them rather than following the enrichment sentences.

WHAT IS CLAIMED AND WHAT IS NOT. The interaction and the tercile gradient are claimed. The middle
tercile is left out because its correlation collides in the number ledger with the VGF removal
ordering already quoted in paragraph 53, and the two extremes carry the claim. The sub-decade
restriction is stated because it is the check that discriminates: an earlier reading of this result
called it "carried by 15 donors" on the strength of a trimmed p, which is the
significant-versus-not-significant error, since the trimmed estimate sits 1.04 standard errors from
the full one and trimming a moderator's tail removes the observations an interaction is estimated
from.

RUN: .venv/bin/python scripts/audit/apply_serum_draw_interval.py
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

ANCHOR = "Serum added information the model did not have"
HOOK = "Following cognitively normal donors forward from their blood draw did not resolve."
NEW = (
    "The association also weakened as the interval from blood draw to death widened, at an "
    "interaction of -0.1198 with p 0.0104 across 441 donors, the correlation falling from 0.4383 "
    "in the third of donors drawn a median of 1.70 years before death to 0.2158 in the third drawn "
    "6.23 years before. Age at death and global pathology did not account for it, at -0.1246 and "
    "p 0.0098 with both and their products with the prediction in the model, and the same ordering "
    "appeared among the 426 donors drawn within a decade. What the assay measures is therefore "
    "closer to a state than to a trait, and its value depends on drawing near the time of interest. "
    + HOOK
)


def raws(doc: Docx) -> list[str]:
    return ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]


def main() -> None:
    doc = Docx(DOC)
    rows = raws(doc)
    hits = [i for i, r in enumerate(rows) if r.startswith(ANCHOR)]
    if len(hits) != 1:
        raise SystemExit(f"the clinical-decision paragraph matched {hits}, expected exactly one")
    at = hits[0]
    if rows[at].count(HOOK) != 1:
        raise SystemExit(f"para {at} carries the prospective sentence {rows[at].count(HOOK)} times; "
                         f"expected exactly one place to insert before. Refused.")

    doc.edit(at, HOOK, NEW)
    print(f"  para {at}: the draw-interval result, before the prospective sentences")

    rows = raws(doc)
    if "weakened as the interval from blood draw to death widened" not in rows[at]:
        raise SystemExit("the new text did not land in the paragraph it was aimed at")

    was = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
