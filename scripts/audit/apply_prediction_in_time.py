"""Answer, in the Results, whether the model is reading a terminal state.

THE OBJECTION AND WHY IT NEEDS ANSWERING IN THE PAPER. Every single-nucleus measurement here sits at
one instant, death. A reader can therefore ask whether a model fitted on that tissue reads a terminal
state rather than a durable property of the donor, and nothing in the manuscript addresses it. The
paragraph this one follows handles the sibling objection, that the model reads tissue quality, so the
two sit together.

WHY THE PARTIAL AND NOT THE RAW CORRELATION. Cognition is autocorrelated, so any predictor of the
composite at death predicts earlier composites for free. Quoting the raw correlation at five years
would be quoting a pass-through. The paragraph therefore says the raw figures, names the reason they
are partly inherited, and rests the claim on the partial holding the death composite fixed.

WHAT IS CLAIMED AND WHAT IS REFUSED. That the prediction reads the donor's earlier cognition beyond
the endpoint, and that what it reads is where they started rather than how fast they fell. The 15 to
22 year bin is NOT quoted: at 46 donors it resolves 0.4030 and its partial of 0.3642 does not clear
that, so it is in the artifact and out of the prose.

NUMBERS. Declared in section 2b of docs/results/2026-08-24-results-provenance-index.md, all twelve
free of collisions.

RUN: .venv/bin/python scripts/audit/apply_prediction_in_time.py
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

ANCHOR = "The obvious concern with an R2 of this size on autopsy tissue is that the model is reading"
FOLLOWS = "Reducing the data to its 120 strongest patterns of expression"

TEXT = (
    "A second concern is that tissue taken at death reports a terminal state rather than a durable "
    "property of the donor. ROSMAP assessed cognition repeatedly, giving these 516 donors 3975 "
    "dated visits, so the prediction can be read against their cognition years "
    "earlier. It ranked donors on the composite measured three to five years before death at 0.6591 "
    "and five to seven years before at 0.6373, against 0.6359 within the last year. Cognition is "
    "autocorrelated, "
    "so those figures are partly inherited from the endpoint the model was fitted on. Holding that "
    "endpoint fixed left a partial correlation running from 0.1480 in the second year before death "
    "to 0.3067 in the third to fifth, each above what its own donors could resolve, and education, "
    "age at death and sex did not account for it. What the prediction carried beyond the endpoint "
    "was where the donor started rather than how fast they fell. Against their earliest assessment, "
    "a median of 7.36 years before death, the partial was 0.1319 where that comparison resolves "
    "0.1231, while against their own rate of decline it was -0.0434 where 0.1292 was resolvable, "
    "the raw association there being inherited from the endpoint, which predicted the rate on its "
    "own at -0.7504 (Methods, Prediction against cognition before death)."
)

METHODS_ANCHOR = "The clinical question was asked inside a high-pathology stratum"
METHODS_HEAD = "Prediction against cognition before death"
METHODS = (
    "Whether the prediction reads a durable property or a terminal state was asked from the "
    "cohort's own repeated assessment. Each donor's out-of-fold prediction, averaged over the two "
    "seeds that hold the same donor out in the same fold, was placed against their cognitive "
    "composite at visits grouped by years before death, one visit per donor per group and drawn "
    "from inside it so that no observation is stretched to a lag it does not have. Correlations "
    "were computed within each fold and combined through Fisher's transform, never pooled across "
    "folds. Because cognition is autocorrelated, each group also carries the correlation between "
    "the composite at that time and the composite at death, and the partial correlation of the "
    "prediction with the earlier composite holding the death composite fixed, which is what the "
    "text quotes. Under a year before death the two composites are the same measurement and the "
    "partial is therefore zero by construction, which is the check that the adjustment behaves. "
    "Follow-up length differs between donors, so later groups rest on fewer of them; every group is "
    "reported on its own donors with the correlation it could resolve beside it, and none is "
    "excluded for being small. Two further controls run alongside: the same donors scored against "
    "their death composite, which separates a change over time from a change in who is present, and "
    "a curve over the donors present in every group, which removes that difference at the cost of "
    "donors. The rate of decline is each donor's own slope of composite on years before death, "
    "fitted where at least three dated visits exist."
)


def raws(doc: Docx) -> list[str]:
    return ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]


def next_prose(rows: list[str], i: int) -> str:
    for r in rows[i + 1:]:
        if r.strip():
            return r
    return ""


def one(rows: list[str], prefix: str, what: str) -> int:
    hits = [i for i, r in enumerate(rows) if r.startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f"the {what} paragraph matched {hits}, expected exactly one")
    return hits[0]


def main() -> None:
    doc = Docx(DOC)
    rows = raws(doc)

    at = one(rows, ANCHOR, "tissue-quality")
    if not next_prose(rows, at).startswith(FOLLOWS):
        raise SystemExit(f"the paragraph after {at} is not the dimensionality one; it opens "
                         f"{next_prose(rows, at)[:70]!r}. Placement refused.")
    idx = doc.add_paragraph("BodyText", TEXT, after=at)
    print(f"  para {idx}: the terminal-state control, after the tissue-quality one")

    rows = raws(doc)
    mat = one(rows, METHODS_ANCHOR, "clinical-stratum Methods")
    h = doc.add_paragraph("Heading2", METHODS_HEAD, after=mat - 1)
    b = doc.add_paragraph("BodyText", METHODS, after=h)
    print(f"  para {h}: Methods heading; para {b}: Methods body")

    rows = raws(doc)
    if not rows[idx].startswith("A second concern is that tissue taken at death"):
        raise SystemExit("the Results paragraph did not land where it was aimed")
    if rows[b] != METHODS:
        raise SystemExit("the Methods paragraph did not land where it was aimed")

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
