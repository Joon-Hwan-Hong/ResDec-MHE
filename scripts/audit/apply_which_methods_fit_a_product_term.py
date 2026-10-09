"""Two of the four consensus methods estimate something other than moderation, and they carry it.

WHAT METHODS 157 TO 164 DEFINE. The first is a generalised covariance measure test of the conditional
independence of expression and cognition given pathology, which regresses each of y and x on p and
tests the residual product for zero mean. That is a partial association net of pathology and contains
no product term. The second reports an average causal mediation effect, which is pathology acting
THROUGH expression, a different causal ordering from expression bending the slope. Only the third,
an interaction term, and the fourth, a difference of interaction coefficients across quantiles, fit
the product term the Introduction says the design is for.

WHAT THE LEAVE-ONE-OUT ALREADY SHOWED, and it was run on commit df81d54 and never reached the
manuscript. `moderation_consensus_leave_one_out.json`: dropping the interaction term leaves 941
consensus genes and dropping quantile regression leaves 591, against 910 with all four. Dropping
either method that does NOT fit a product term returns ZERO, at a minimum q of 0.5014 and 0.2611.
The artifact's own summary says it: "two of the four are load-bearing for the COUNT while the
ORDERING survives dropping either of the other two".

SO THE COUNT IS CARRIED BY THE TWO METHODS THAT DO NOT ESTIMATE MODERATION, and the ordering is the
part that holds. Deep-layer intratelencephalic leads every configuration that returns genes at all.
The Methods now say which methods fit the term and what happens without each, and Results 47 now
scopes the ranking rather than letting a gene count stand unqualified as a moderation count.

THIS IS NOT A CONCESSION TO A REVIEWER. It is a property of the instrument, measured by the project
itself, that the reader needs in order to know what the ranking rests on.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_which_methods_fit_a_product_term.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402
from edit_gate import preview  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        164,
        "which of the four fit the product term, and what the consensus does without each",
        " Two further methods were excluded because one flags almost every pair and the other none,",
        " Of the four, the third and the fourth fit the product term, where the first estimates a "
        "partial association net of pathology and the second a mediated effect. Rebuilding the "
        "consensus without each method in turn returned 941 genes without the interaction term and "
        "591 without the quantile regression, against 910 with all four, and none at all without "
        "either of the other two, so the count rests on the two methods that estimate a partial "
        "association and a mediated effect, while the cell-type ordering survives dropping "
        "either product-term fit. Two further methods were excluded because one flags almost "
        "every pair "
        "and the other none,",
    ),
    (
        47,
        "the consensus is a ranking instrument, which is what the leave-one-out leaves standing",
        "We addressed it with four methods whose results were combined, ranking cell types by how "
        "many genes reach a significance threshold in each (Methods, Moderation consensus across "
        "four methods).",
        "We addressed it with four methods whose results were combined, ranking cell types by how "
        "many genes reach a significance threshold in each. The ranking is what that combination "
        "supports, since the gene count itself rests on the two of the four that estimate a "
        "partial association and a mediated effect (Methods, Moderation consensus across four "
        "methods).",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
