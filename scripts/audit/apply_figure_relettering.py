"""Re-letter Figure 1 after its second panel was cut, and bring four captions back in step.

WHY THE PANEL WENT. It showed accuracy under the two epoch-selection rules. That distinction is
a methods point, it is stated once in Results and carried per target by Supplementary Table 7,
and a whole panel spent on it reads as a caveat rather than a result in a biology paper.

EVERY CALLOUT MOVES WITH IT. C becomes B, D becomes C, E becomes D, F becomes E, and the one
callout that pointed at the cut panel is removed rather than left pointing at its successor.

The other three captions changed because their panels did: 4C and 5A became a heatmap beside
their summary bar, 4A gained intervals, and 6B gained intervals with a stated construction.

ROLLBACK. export_ris runs inside save(), so a refusal there can leave references.ris ahead of
the document. It is restored before the exception propagates.

RUN: .venv/bin/python scripts/audit/apply_figure_relettering.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

EDITS = [
    # The callout to the cut panel, removed in three single-run steps because the parentheses
    # and the callout itself carry different run formats.
    (12, "on donors the model had never seen (", "on donors the model had never seen"),
    (12, "Fig. 1B", " "),
    (12, "). Estimated on the canonical", ". Estimated on the canonical"),
    (13, "Fig. 1C", "Fig. 1B"),
    (14, "Fig. 1D", "Fig. 1C"),
    (15, "Fig. 1E", "Fig. 1D"),
    (16, "Fig. 1F", "Fig. 1E"),

    (18, "B) Accuracy under the two epoch-selection rules, across folds. C) The encoder against "
         "twenty-two established regression methods on the same donors, folds and feature "
         "tensors. D) A ridge regression on the same features, and the effect of cohort size. "
         "E) The five cognitive domains, each modelled separately against its own permutation "
         "control. F) Rank transfer of the ROSMAP-trained model to SEA-AD prefrontal cortex, "
         "with its shuffled-label control. Whiskers in C are the standard deviation across the "
         "five folds, the band in E is the permutation null's mean plus and minus one standard "
         "deviation, and the bars in F are the intervals on those rank correlations. In B the "
         "two epoch rules are marked at their means, the ceiling in light blue and the "
         "deployable figure in dark blue, and a grey line pairs one fold under both. In C and D "
         "the encoder is a blue diamond, TabPFN-2.6 is vermillion, the remaining methods are "
         "grey, and the dashed line in D is a ridge on all features.",
     "B) The encoder against twenty-two established regression methods on the same donors, "
     "folds and feature tensors, whose bracketed feature sets are defined in Methods. C) The "
     "effect of cohort size, with a ridge on all features as the dashed reference. D) The five "
     "cognitive domains, each modelled separately against its own permutation control. E) Rank "
     "transfer of the ROSMAP-trained model to SEA-AD prefrontal cortex, with its shuffled-label "
     "control. A line through a point is the 95th-percentile interval on that estimate, while a "
     "box or a band is a spread: the boxes in C are the quartiles of the fold distribution and "
     "the bands in D are each permutation null's mean plus and minus one standard deviation. In "
     "B the encoder is a blue diamond, TabPFN-2.6 is vermillion and the remaining methods are "
     "grey."),
    (18, "Panels A to E are the 516 modelling donors and F is the 77 SEA-AD prefrontal donors.",
     "Panels A to D are the 516 modelling donors and E is the 77 SEA-AD prefrontal donors."),

    (39, "C) Cross-cohort attribution concordance by cell type, against an abundance-preserving "
         "floor.",
     "C) Cross-cohort attribution agreement per region and cell type, with each cell type's mean "
     "over the ten regions beside it."),
    (39, "In A a diamond marks leadership on SST and a square marks leadership on CSF1R in "
         "microglia, the control, and the dashed line is chance. In C marker area grows with "
         "the number of region-method cells whose contribution is positive, from none to nine "
         "of ten.",
     "In A a diamond marks leadership on SST and a square marks leadership on CSF1R in "
     "microglia, the positive control, bars are Wilson intervals on a proportion and the dashed "
     "line is chance. In C the colour scale is the agreement one cell type contributes in one "
     "region and the bar beside it is that cell type's mean over the ten."),

    (45, "A) Genes reaching the consensus threshold per cell type, across four methods.",
     "A) Genes each of the four methods places below the consensus threshold per cell type, "
     "with the consensus count beside it."),

    (54, "The bar in D is the interval on that area under the curve.",
     "Bars in B and D are 95th-percentile intervals, built in B through Fisher's transform "
     "because that artifact stores a sample size and no interval. The two rows of D rest on "
     "different donor sets, which the axis states."),
]


def main() -> None:
    doc = Docx(DOC)
    for para, old, new in EDITS:
        doc.edit(para, old, new)
        print(f"  para {para}: {old[:56]}...")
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
