"""Say what these populations might be doing, and mark it as the question the design leaves open.

WHAT WAS MISSING. Twelve Discussion paragraphs cover the instruments, the identity, transport,
prior art, the ante-mortem arm and the limits. "Mechanism" appears twice in the Introduction and
never in the Discussion, and neither "circuit" nor "long-range" appears anywhere in the manuscript.
A reader reaches the end knowing which cells and how well measured, and never meets a sentence about
what they might do.

THE TRAP THIS PARAGRAPH AVOIDS. The sparse SST- and NPY-expressing population is the RELIANCE
leader and is NOT among the seven that clear the moderation comparison. A mechanism paragraph
written as though one population explained both rankings would contradict the paper's own headline,
which is that the two rankings dissociate. So the paragraph takes each ranking separately: the
sparse population is read against the paper's own distributedness result, and effect modification
is read at the level of cell class, where seven of seven neuronal against zero of five glial is
what the data supports.

EVERY FIGURE IN IT IS ALREADY IN THE DOCUMENT and already declared, so this adds interpretation and
no new number.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_discussion_mechanism.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

TEXT = (
    "What these populations do is not settled by this design, and the dissociation between the "
    "two rankings frames that question without answering it. A population at two nuclei per donor "
    "carrying the largest removal cost is most easily read as an indicator of something "
    "distributed, since no cell type's removal reached the 0.02844 an equal division among the "
    "sixteen present would give. Effect modification points at a class. All seven cell types that "
    "cleared the abundance-preserving comparison are neuronal, at 98.65 percent or above under "
    "ROSMAP's own annotation, and none of the five glial types cleared. The one prior observation "
    "matching the leading population is histological sparing, and matching a transcriptomically "
    "defined population to it is a test this design does not run."
)

AFTER_OPENS = "The sparse SST- and NPY-expressing population was identified from what its own"


def main() -> None:
    doc = Docx(DOC)
    paras = doc.listing()
    hits = [i for i, p in enumerate(paras) if (p.prose or "").startswith(AFTER_OPENS)]
    if len(hits) != 1:
        raise SystemExit(f"expected one identity paragraph, found {hits}")
    at = hits[0]
    idx = doc.add_paragraph("BodyText", TEXT, after=at)
    print(f"  inserted at {idx}, after the identity paragraph at {at}")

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
