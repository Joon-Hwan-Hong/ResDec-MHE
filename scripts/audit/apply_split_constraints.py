"""Split the limitations wall, and fix the count it opens with.

WHAT WAS WRONG. One paragraph opened "Eight constraints bound what these results license" and then
listed ten, in 298 words, undifferentiated. Every one of them is real and specific, and a reader
cannot tell from the block which two actually bound the headline. A limitations paragraph that
cannot be navigated is read as a wall and skipped, which costs the honest ones their effect.

THE SEAM. Five bound the ESTIMATES: the single training cohort, the target construction, the
region dependence, the power at five folds, and the contemporaneous measurement that blocks causal
language. Five bound the INSTRUMENT and the taxonomy it runs on: what zeroing a feature block
reaches, its differential reach into sparse and dense cell types, the strata where the ordering is
not resolved, the label the atlas declines to treat as biological, and the shared partition every
result sits on.

No sentence is rewritten. They are reordered into two groups and the two counts are made true.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_split_constraints.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

ESTIMATES = (
    "Five constraints bound what these estimates license. "
    "Training used one cohort of 516 donors, and while the model's ranking of external donors "
    "transferred, its absolute scale did not, so the coefficient of determination is a quantity "
    "of this cohort and the external evidence is a rank. "
    "Building the resilience target removed 0.3581 of the variance in cognition (Supplementary "
    "Table 7), so the residual keeps most of it and a prior cognitive score is a strong competitor "
    "by construction. "
    "The ten external regions are ten tissues from one set of donors, so no result across them is "
    "combined by a method assuming independence. "
    "Five paired folds resolve little at these effect sizes, since the margin over the strongest "
    "baseline is 0.0026 at p 0.80 (Fig. 1C) and no cell type's removal reaches the 0.02844 an "
    "equal division among the sixteen present would give (Supplementary Table 2). "
    "And the mediator and the outcome are both measured at death, so no result in the ante-mortem "
    "arm licenses causal language."
)

INSTRUMENT = (
    "Five more bound the removal instrument and the taxonomy it runs on. "
    "Setting a feature block to zero reaches a cell type's pooled and per-region expression while "
    "leaving its mask entry and its communication edges in place (Methods, In silico ablation). "
    "Below fifty cells per donor it reaches a cell type completely, because no nuclei are stored, "
    "so the instrument reaches sparse and dense cell types to different degrees. "
    "The removal ordering is stable in the prefrontal-only donors and not resolved in the smaller "
    "strata, and the test of that difference does not separate them. "
    "The taxonomy this cohort was harmonised into gives the leading population a label its own "
    "atlas declines to treat as a biological category. "
    "ROSMAP's own annotation isolates the same population more sharply, and every result here "
    "sits on the shared partition rather than a native one (Methods, Cell-type taxonomy)."
)

OPENS = "Eight constraints bound what these results license."


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def main() -> None:
    doc = Docx(DOC)
    # doc.edit and add_paragraph both index doc.paras, which is NOT doc.listing(): listing is a
    # filtered view and the two drift apart. An index taken from listing put a paragraph six
    # positions and one section away from where it was meant to go, so the index comes from
    # doc.paras and the raw run text is what is matched.
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    hits = [i for i, r in enumerate(raws) if r.startswith(OPENS)]
    if len(hits) != 1:
        raise SystemExit(f"expected one constraints paragraph, found {hits}")
    at = hits[0]
    doc.edit(at, raws[at], ESTIMATES)
    print(f"  para {at}: five constraints on the estimates")
    idx = doc.add_paragraph("BodyText", INSTRUMENT, after=at)
    print(f"  para {idx}: five on the instrument and the taxonomy")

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
