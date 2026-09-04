"""Say what one mark is on each panel, and decode two things the captions left undefined.

EVERY CAPTION ASSERTED SOMETHING FALSE. All six closed with a variant of "The observational unit is
the donor", and on every plate at least one panel plots something else. Figure 1B plots a method,
1C a cohort size, 1D a cognitive domain. Figure 2A's two point clouds carry one point per cell
type, 2B a number of components, 2C a fold, 2D a planting arm. Figure 3A a cell type, 3C a gene, 3D
a trained model, 3E a scoring method. Figure 4B an ordering, 4C one cell type in one region. Figure
5B one cell type under one method, 5C a cell type, 5D a region. Figure 6B an assay, 6C an
adjustment set, 6D a brain protein, 6F an operating point, 6G an assay arm.

The sentence was defensible about the estimand and wrong about the marks, and a reader counting
points is the reader it misleads. Each caption now separates the two: inference is at the donor
level, and here is what one mark is where a mark is not a donor. The donor counts each caption
already carried are kept verbatim.

TWO DECODING GAPS CLOSED. Figure 6D draws a dashed line at -log10(0.05), the Benjamini-Hochberg
threshold (fig6.py:127), which no caption named; Figure 6E's dashed line was already defined as
chance and 6C's now carries its own on-panel label. And Figure 1E's "base model" and "full model"
appear in the panel and in the Results with no definition anywhere in the caption.

RUN: .venv/bin/python scripts/audit/apply_caption_unit_fixes.py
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

EDITS = [
    (19,
     "The observational unit is the donor. Panels A to D are",
     "In E the base model is the tabular base alone and the full model is that base with the "
     "encoder's residual added. Inference is at the donor level throughout, while one mark is a "
     "method in B, a cohort size in C and a cognitive domain in D. Panels A to D are"),
    (26,
     "The observational unit is the donor, and every panel is the 516 modelling donors.",
     "Inference is at the donor level throughout and every panel is the 516 modelling donors, "
     "while one mark is a fitted block in A, whose two point clouds carry one point per cell "
     "type, a number of components in B, a fold in C and a planting arm in D."),
    (34,
     "The observational unit is the donor. B is 327 donors",
     "Inference is at the donor level throughout, while one mark is a cell type in A, a marker in "
     "B, a gene in C, a trained model in D and a scoring method in E. B is 327 donors"),
    (40,
     "The observational unit is the donor within a region, and the ten SEA-AD regions share "
     "donors, so no panel pools them.",
     "Inference is at the donor level within a region, and the ten SEA-AD regions share donors, "
     "so no panel pools them. One mark is a region in A, an ordering in B, and one cell type in "
     "one region in C."),
    (46,
     "The observational unit is the donor. B and C are",
     "Inference is at the donor level throughout, while one mark is one cell type under one "
     "method in B, a cell type in C and a region in D. B and C are"),
    (55,
     "The observational unit is the donor, and each panel is the donors carrying its own assay",
     "The dashed line in D is the Benjamini-Hochberg threshold. Inference is at the donor level "
     "throughout, while one mark is an assay in B, an adjustment set in C, a brain protein in D, "
     "an operating point in F and an assay arm in G. Each panel is the donors carrying its own "
     "assay"),
]


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    for at, old, new in EDITS:
        if raws[at].count(old) != 1:
            raise RuntimeError(f"para {at}: {old[:56]!r} occurs {raws[at].count(old)} times")
        doc.edit(at, old, new)
        print(f"  caption at para {at:>3}: what one mark is, stated per panel")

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
