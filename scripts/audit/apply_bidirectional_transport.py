"""Report the transport in BOTH directions, which is what answers the overfitting objection.

THE OBJECTION, RAISED AT A COMMITTEE MEETING AND CERTAIN TO BE RAISED BY A REVIEWER. A model fitted
on ROSMAP may be fitting ROSMAP. The paper answers it today with two forward transports, to SEA-AD
and to PsychAD, and a forward transport CANNOT answer it: a quantity peculiar to the training cohort
transports forward precisely because it was fitted there. **Only the reverse direction separates the
two**, and the project has measured it (EXP-335) without the paper saying so.

WHERE IT GOES. Its own paragraph after the two forward ones, so the Results read forward to SEA-AD,
forward to PsychAD, then both directions and what that settles. Putting it inside the SEA-AD
paragraph would separate it from the PsychAD arm it also bears on.

WHAT THE PARAGRAPH IS CAREFUL ABOUT. The forward figure quoted here is fold 0 alone, 0.4295, not the
deployed five-fold ensemble's 0.4602, because the two directions must differ only in direction. The
feature space is held at the deployed selection for the same reason. And what travels is the tabular
base rather than the whole model, since the encoder cannot be estimated from a cohort of SEA-AD's
size, which the paragraph states rather than leaves for a reader to wonder about.

NUMBERS. Declared in section 4a of docs/results/2026-08-24-results-provenance-index.md. "200 draws"
carries a context-scoped ledger binding, because a bare 200 in this manuscript already means a
training-cohort size on the learning curve.

RUN: .venv/bin/python scripts/audit/apply_bidirectional_transport.py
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

ANCHOR = "A second independent cohort, ten times larger, gave the same ordering."
FOLLOWS = "Figure 1 | Prediction of cognition from post-mortem expression"

TEXT = (
    "Both external results move the model in one direction, and a one-directional result cannot "
    "say whether it is fitting the cohort it was trained on, since a quantity peculiar to that "
    "cohort would travel forward for exactly that reason. The reverse direction is what "
    "distinguished the two. Holding the feature space at the deployed selection so that the arms "
    "differed only in which cohort supplied the context, a SEA-AD context of 77 donors ranked the "
    "516 ROSMAP donors at Spearman 0.4122, against 0.4295 in the forward direction from a context "
    "of 412. Both sat at the floor of a null of 200 draws that permuted the context labels and "
    "refitted, three to four standard deviations above nulls centred near zero, and the reverse "
    "reached equal strength from the harder setup of 77 donors ranking 516. Absolute values "
    "travelled in neither direction, at coefficients of determination of -0.5235 and -3.4116, so "
    "ordering was general across these cohorts where calibration was not. What travelled here is "
    "the tabular base, which accounted for most of the accuracy above; the encoder itself was not "
    "fitted on SEA-AD, since its 2,625,469 distinct parameters cannot be estimated from a cohort "
    "of that size (Methods, Transfer to the SEA-AD cohort)."
)


def raws(doc: Docx) -> list[str]:
    return ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]


def next_prose(rows: list[str], i: int) -> str:
    for r in rows[i + 1:]:
        if r.strip():
            return r
    return ""


def main() -> None:
    doc = Docx(DOC)
    rows = raws(doc)
    hits = [i for i, r in enumerate(rows) if r.startswith(ANCHOR)]
    if len(hits) != 1:
        raise SystemExit(f"the PsychAD paragraph matched {hits}, expected exactly one")
    at = hits[0]
    if not next_prose(rows, at).startswith(FOLLOWS):
        raise SystemExit(f"the paragraph after {at} is not the Figure 1 caption; it opens "
                         f"{next_prose(rows, at)[:70]!r}. Placement refused.")

    idx = doc.add_paragraph("BodyText", TEXT, after=at)
    print(f"  para {idx}: transport in both directions, after the two forward arms")

    rows = raws(doc)
    if not rows[idx].startswith("Both external results move the model in one direction"):
        raise SystemExit("the new paragraph did not land where it was aimed")
    print(f"    before it: {rows[idx - 1][:62]}...")
    print(f"    after  it: {next_prose(rows, idx)[:62]}...")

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
