"""Nine caption corrections from opening all six plates at full resolution.

A gate reads the caption's text and the plate's pixels and cannot tell whether one describes the
other. Every item below was found by looking, and each mark's meaning was then read out of the
builder rather than inferred from the picture.

THREE CAPTION SENTENCES WERE FALSE.

Figure 4 said "the ten SEA-AD regions share donors, so no panel pools them". Panel B's transported
point is a mean Spearman over the ten regions and panel C's side bar is a mean over the ten, which
the same caption says two sentences earlier. The Results carries the careful version, that the
regions are combined by no method assuming independence, and the caption now carries it too.

Figure 6 said "The two rows of E rest on different donor sets, which the axis states". Panel E has
five rows on two donor sets, and the counts sit in the row labels, not on the axis. Three of those
five are drawn without an interval, because `clinical_discrimination_resilient.json`'s
`baseline_marginals` block stores an AUC and no interval (fig6.py:154-156 passes None).

Figure 1 said "one mark is a method in B, a cohort size in C and a cognitive domain in D". Most of
the marks on those three panels are individual folds, drawn as open circles, and panel E is missing
from a list that names every other data panel.

TWO MARKS COULD BE READ AS SOMETHING THEY ARE NOT.

Figure 2A's grey tick is the permutation null's 95th percentile (fig2.py:30, 32, 35), sitting where
a reader expects an error bar on the estimate. The grey line through each point cloud is its range
across cell types (fig2.py:44).

Figure 3E's thick bar is the mean of the zero reference's three scoring methods, against one for
the corrected reference, so the two arms rest on different numbers of methods.

TWO SETS OF LABELS WERE UNRESOLVABLE FROM THE PAPER. Figure 1B's x-axis reads RF, ENet, PLS,
XGBoost and GPIO, none of which the Methods ties to the words it uses. Figure 5B's four columns
read independence, mediation, interaction and quantile, which the Methods names in full two
sections later and the caption never maps.

RUN: .venv/bin/python scripts/audit/apply_caption_marks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

EDITS = [
    # ---- Figure 1 -------------------------------------------------------------------------
    ("Figure 1 | Prediction of cognition",
     "whose bracketed feature sets are expression, composition and all three together, defined "
     "in Methods.",
     "whose bracketed feature sets are expression, composition and all three together, defined "
     "in Methods. That axis shortens random forest to RF, elastic net to ENet, partial least "
     "squares to PLS and gradient-boosted trees to XGBoost, and names the communication-graph "
     "Perceiver variant GPIO."),
    ("Figure 1 | Prediction of cognition",
     "A line through a point is the 95th-percentile interval on that estimate, while a box or a "
     "band is a spread: the boxes in C are the quartiles of the fold distribution and the bands "
     "in D are each permutation null's mean plus and minus one standard deviation.",
     "A line through a point is a 95th-percentile interval, taken over the five folds in B and D "
     "and over resampled donors in E, while a box or a band is a spread: the boxes in C are the "
     "quartiles of the fold distribution, which pools five subsample draws at every size below "
     "the full cohort and rests on the folds alone at 516, and the bands in D are each "
     "permutation null's mean plus and minus one standard deviation."),
    ("Figure 1 | Prediction of cognition",
     "Inference is at the donor level throughout, while one mark is a method in B, a cohort size "
     "in C and a cognitive domain in D.",
     "Inference is at the donor level throughout, while a filled mark is a method in B, a cohort "
     "size in C, a cognitive domain in D and an arm in E, and the open circles behind them in B, "
     "C and D are the individual folds."),

    # ---- Figure 2 -------------------------------------------------------------------------
    ("Figure 2 | Controls on the predictive signal",
     "In B the dashed line is a ridge on all features and the dotted line is nine tenths of it, "
     "and in C the grey bar is the enrichment this design could resolve at eighty percent power.",
     "In A the grey tick beside a row is that fit's permutation null at its 95th percentile "
     "rather than an interval on the estimate, and the grey line spanning a point cloud is its "
     "range across cell types. In B the dashed line is a ridge on all features and the dotted "
     "line is nine tenths of it, and in C the grey bar is the enrichment this design could "
     "resolve at eighty percent power and the blue bar is the mean over folds."),

    # ---- Figure 3 -------------------------------------------------------------------------
    ("Figure 3 | Single cell-type removal",
     "a trained model in D and a scoring method in E.",
     # YAS-2 bans "carries" in a Results paragraph, and a caption sits under Results.
     "a trained model in D and a scoring method in E, whose bar is the mean over the zero "
     "reference's three scoring methods, against a single method under the corrected reference."),

    # ---- Figure 4 -------------------------------------------------------------------------
    ("Figure 4 | Cross-cohort behaviour",
     "Inference is at the donor level within a region, and the ten SEA-AD regions share donors, "
     "so no panel pools them.",
     "Inference is at the donor level within a region, and the ten SEA-AD regions share donors, "
     "so no panel combines them by a method that assumes independence. B's transported point and "
     "C's side bar are both means over the ten and are read as such."),

    # ---- Figure 5 -------------------------------------------------------------------------
    ("Figure 5 | Cell-type moderation",
     "B) Genes each of the four methods places below the consensus threshold per cell type, with "
     "the consensus count beside it.",
     "B) Genes each of the four methods places below the consensus threshold per cell type, with "
     "the consensus count beside it. Its columns are the generalised covariance measure "
     "independence test, the mediation fit, the interaction term and the inter-quantile "
     "regression, in that order."),
    ("Figure 5 | Cell-type moderation",
     "C) Each cell type against its abundance-preserving comparison, with the neuron and glia "
     "split.",
     "C) Each cell type's consensus count against its sampling depth, with a rug above the axes "
     "placing every neuronal and every glial cell type on that depth."),

    # ---- Figure 6 -------------------------------------------------------------------------
    ("Figure 6 | From post-mortem tissue",
     "The two rows of E rest on different donor sets, which the axis states.",
     "E's five rows rest on two donor sets, which each row label states, and its three "
     "demographic rows carry no interval because that artifact stores none."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was_ris = RIS.read_bytes()
    doc = Docx(DOC)
    for fragment, old, new in EDITS:
        i = find(doc, fragment)
        doc.edit(i, old, new)
        print(f"  [{i:3d}] {fragment[:34]:<34} {old[:44]}")
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} caption edits)")


if __name__ == "__main__":
    main()
