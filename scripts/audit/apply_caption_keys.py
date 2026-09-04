"""Move each figure's decoding key off the plate and into its caption.

WHY. Fifteen texts across five plates carried a statistic or a legend, which CAP-04 puts in the
caption and the project's own figure conventions keep off the plate entirely. The plates are
stripped and gated; without this pass the reader loses the key altogether.

The keys go in AFTER the interval sentence and BEFORE the observational unit, so a caption reads
panels, then intervals, then symbols, then unit and n.

ROLLBACK. `export_ris` runs inside `save()`, so a refusal there can leave references.ris ahead
of the document. It is restored before the exception propagates.

RUN: .venv/bin/python scripts/audit/apply_caption_keys.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
ANCHOR = "The observational unit is"

KEYS = {
    18: "In B the two epoch rules are marked at their means, the ceiling in light blue and the "
        "deployable figure in dark blue, and a grey line pairs one fold under both. In C and D "
        "the encoder is a blue diamond, TabPFN-2.6 is vermillion, the remaining methods are "
        "grey, and the dashed line in D is a ridge on all features. ",
    25: "In B the dashed line is a ridge on all features and the dotted line is nine tenths of "
        "it, and in C the grey bar is the enrichment this design could resolve at eighty "
        "percent power. In D a diamond marks the sparse SST- and NPY-expressing population, a "
        "square marks astrocytes, and the label beside each point is that arm's rank of "
        "sixteen. ",
    33: "A diamond marks the sparse SST- and NPY-expressing population throughout, circles mark "
        "neurons, squares glia and triangles the remaining cell types, and the dashed line in B "
        "is chance at one cell type in sixteen. A cross in C marks a mitochondrial gene. ",
    39: "In A a diamond marks leadership on SST and a square marks leadership on CSF1R in "
        "microglia, the control, and the dashed line is chance. In C marker area grows with the "
        "number of region-method cells whose contribution is positive, from none to nine of "
        "ten. ",
    45: "In A the grey tick is the largest of twenty draws of the shuffled comparison. In B a "
        "filled marker is a cell type that cleared its comparison on both graded statistics and "
        "an open marker is one that did not, with circles for neurons, squares for glia, a "
        "diamond for the sparse SST- and NPY-expressing population and triangles for the rest. ",
    54: "In A a diamond marks a circulating assay and a circle the monocyte transcriptome, and "
        "a grey tick is the smallest correlation that design could resolve. A filled marker in "
        "C is one of the proteins surviving Benjamini-Hochberg, the dashed line in D is chance, "
        "and the filled diamond in E is the operating point the text quotes. ",
}


def main() -> None:
    doc = Docx(DOC)
    for para, key in KEYS.items():
        doc.edit(para, ANCHOR, key + ANCHOR)
        print(f"  para {para}: symbol key moved into the caption")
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
