"""Give the Discussion a paragraph on the prediction result and the controls under it.

THE HOLE. The first Results section runs nine paragraphs: the accuracy, the twenty-two baselines,
the composition-only arm, the cohort-size curve, the five cognitive domains, the external transfer,
the ninety-two technical covariates, the principal-component ceiling, the gene-level nulls and the
synaptic-enrichment result. The Discussion gave all of it one sentence and never came back.
Counting figure callouts makes the size of it plain: across the whole Discussion, Figure 1's five
panels drew none and Figure 2's three control panels drew none.

That is the wrong nine paragraphs to leave unreflected. The technical-covariate result is the
answer to the first objection anyone raises against a predictor built on autopsy tissue, and the
composition-only arm is the control that separates this design from the nearest work on the same
disease. Both sat in the Results with no reading attached.

PLACEMENT. After the two-rankings paragraph and before the paragraph on the removal instrument, so
the order runs: what was found, why the two questions differ, why the model is worth interrogating,
then how the instrument that interrogates it behaves.

NO NEW NUMBERS. Every value here already appears in the Results, so the ledger gains nothing to
reproduce and the paragraph introduces no quantity a reader has not already met.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_discussion_prediction_paragraph.py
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

# The paragraph the new one goes after, matched on its opening rather than trusted by index.
ANCHOR = "Two rankings of the same cell types answer different questions"
# The paragraph that must follow it, so a wrong placement fails here instead of silently.
FOLLOWS = "Setting a cell type's expression to zero measures how much a prediction depends"

TEXT = (
    "The accuracy that makes the rest of this worth asking survived the controls a post-mortem "
    "predictor most needs. 92 measures of how each sample was collected and processed reached a "
    "coefficient of determination of -0.0013 against the model's 0.4266, and adding mitochondrial "
    "and ribosomal fractions as a stand-in for RNA quality moved that to between -0.0096 and "
    "0.0013. The same block predicted the strongest pattern in each cell type's own profile at "
    "between 0.0436 and 0.7587, so handling dominated those profiles while the model read "
    "variation the handling left untouched. What the model uses was also spread thin. Reducing "
    "the data to its 120 strongest patterns stayed a tenth short of a ridge on all features, no "
    "single gene separated the donors whose cognition ran ahead of the prediction from those "
    "whose cognition fell behind it, and an equal division of the accuracy among the sixteen "
    "present would give 0.02844, which no cell type's removal reached. One expectation set in "
    "advance went the other way, since synaptic programmes proved no more common in the model's "
    "own feature selection than in a background matched on abundance and on cell type. "
    "Cell-type proportions alone reached between -0.0129 and 0.0367, which bounded what abundance "
    "carried of cognition in these donors and marked the distance from work built on abundance."
)


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    hits = [i for i, r in enumerate(raws) if r.startswith(ANCHOR)]
    if len(hits) != 1:
        raise SystemExit(f"the two-rankings paragraph matched {hits}, expected one")
    at = hits[0]
    if not raws[at + 1].startswith(FOLLOWS):
        raise SystemExit(f"para {at + 1} is not the removal-instrument paragraph; it opens "
                         f"{raws[at + 1][:70]!r}. Placement refused.")

    idx = doc.add_paragraph("BodyText", TEXT, after=at)
    print(f"  para {idx}: the prediction result and its controls, after para {at}")

    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    print(f"    before it: {raws[idx - 1][:66]}...")
    print(f"    after  it: {raws[idx + 1][:66]}...")
    if not raws[idx + 1].startswith(FOLLOWS):
        raise SystemExit("the new paragraph did not land between the two it was aimed at")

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
