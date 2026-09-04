"""Reletter Figure 5 for the estimands panel that now leads it.

WHY THE PANEL EXISTS. Figures 3 and 4 rank cell types by how much the prediction needs them.
Figure 5 ranks them by how much they change the slope from pathology to cognition. A reader meeting
the second ranking after the first expects the two to agree, and the first never sees pathology at
all. The new panel puts the two questions side by side with the variables that enter each.

WHAT MOVES. The old A, B and C become B, C and D, in the caption and in the four callouts that name
them. No number changes and no claim changes.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_figure5_estimands_panel.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

OLD_CAPTION = (
    " | Cell-type moderation of the pathology-to-cognition relationship, and its "
    "abundance-preserving comparison. A) Genes each of the four methods places below the consensus "
    "threshold per cell type, with the consensus count beside it. B) Each cell type against its "
    "abundance-preserving comparison, with the neuron and glia split. C) The moderation result "
    "carried to the SEA-AD regions whose co-pathology measures allow it. The grey bar in C runs "
    "from the comparison's 50th to its 95th percentile and the marker is the observed value. In A "
    "the grey tick is the largest of twenty draws of the shuffled comparison. In B a filled marker "
    "is a cell type that cleared its comparison on both graded statistics and an open marker is "
    "one that did not, with circles for neurons, squares for glia, a diamond for the sparse SST- "
    "and NPY-expressing population and triangles for the rest. The observational unit is the "
    "donor. A and B are the 516 modelling donors, and C is 81, 78 and 77 donors in middle "
    "temporal, medial entorhinal and prefrontal cortex."
)

NEW_CAPTION = (
    " | Cell-type moderation of the pathology-to-cognition relationship, and its "
    "abundance-preserving comparison. A) The two questions asked of a cell type, and the variables "
    "behind each. B) Genes each of the four methods places below the consensus threshold per cell "
    "type, with the consensus count beside it. C) Each cell type against its abundance-preserving "
    "comparison, with the neuron and glia split. D) The moderation result carried to the SEA-AD "
    "regions whose co-pathology measures allow it. The grey bar in D runs from the comparison's "
    "50th to its 95th percentile and the marker is the observed value. In B the grey tick is the "
    "largest of twenty draws of the shuffled comparison. In C a filled marker is a cell type that "
    "cleared its comparison on both graded statistics and an open marker is one that did not, with "
    "circles for neurons, squares for glia, a diamond for the sparse SST- and NPY-expressing "
    "population and triangles for the rest. The observational unit is the donor. B and C are the "
    "516 modelling donors, and D is 81, 78 and 77 donors in middle temporal, medial entorhinal and "
    "prefrontal cortex."
)

# One callout per paragraph, so a single replace per paragraph cannot cascade A -> B -> C.
EDITS = [
    (45, OLD_CAPTION, NEW_CAPTION),
    (41, "Fig. 5A", "Fig. 5B"),
    (42, "Fig. 5B", "Fig. 5C"),
    (43, "Fig. 5C", "Fig. 5D"),
    (61, "Fig. 5B", "Fig. 5C"),
]


def main() -> None:
    doc = Docx(DOC)
    for para, old, new in EDITS:
        doc.edit(para, old, new)
        print(f"  para {para}: {old[:44]}...")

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
