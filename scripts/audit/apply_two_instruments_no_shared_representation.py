"""Blood and brain reach cognitive resilience comparably, and share no representation.

WHAT THE MANUSCRIPT ALREADY HELD AND NEVER PUT TOGETHER. Results 54 records bulk prefrontal tissue
reaching future decline at r 0.3359 against serum at 0.3071 with serum carrying the higher z on more
donors, and Results 66 records serum at 0.2701 against the tissue model's 0.1737 on a donor's
earliest assessment, on the same donors through the same instrument. Two arms of comparable strength,
never placed side by side, and the paragraph that would say so did not exist.

TWO FINISHED EXPERIMENTS WERE ABSENT ENTIRELY. `serum_vs_model_representation.json` correlates the
serum prediction with each of the encoder's 64 attended dimensions and reads the strongest against the
distribution of that maximum under permutation. `serum_vs_cell_type_expression.json` does the same
against each of the 31 cell types' first pseudobulk principal component. Both come with controls that
fire, and neither appeared anywhere in the manuscript.

QUOTE THE ARTIFACT, NOT THE REGISTRY. EXP-324's entry gives 0.2119 against 0.2156 at p 0.4995. Those
values now sit in the artifact under `superseded_pooled_result`; the live arm reads 0.2357 against
0.2487. The entry already carried a warning that its table was stale, and the artifact has been
regenerated since that warning was written.

THE INSTRUMENT CONTROL IS THE STRONGER ONE AND IT WAS NOT IN THE REGISTRY ENTRY AT ALL. Running the
identical test on the tissue the model consumes returns 0.7456 against a null of 0.2322, so the test
finds a representation when one is there.

THE ONE CAVEAT GOES ONCE, at the paragraph's end: `one_route_or_two_spearman.json` puts the observed
cross-correlation at 0.1619 against a one-route prediction of 0.1320, a gap whose interval spans zero,
so these donors cannot separate two routes from one quantity measured twice.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_two_instruments_no_shared_representation.py [--dry-run]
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

SPLIT_AT = "Brain and blood reached that outcome through different measurements."

EDITS = (
    (
        54,
        "the two instruments reach the same quantity without sharing a representation",
        " where the other four assays are flat.",
        " where the other four assays are flat. Brain and blood reached that outcome through "
        "different measurements. Serum tracked no direction of the model's 64-dimensional "
        "representation, at a strongest absolute correlation of 0.2357 against a family-wise "
        "maximum of 0.2487, where the same test returned 0.7456 on the tissue itself. It tracked "
        "no cell type's dominant expression axis either, at 0.2222 against a family-wise 0.192, in "
        "a pipeline that recovered a donor's sex from the same serum at 0.798. Two instruments of "
        "comparable strength therefore reached cognitive resilience without sharing a "
        "representation, and 253 donors could not separate two routes from one quantity measured "
        "twice (Methods, Blood-to-brain and cross-assay analyses).",
    ),
    (
        181,
        "the method behind the representation and cell-type screens",
        " A set-level test was run beside the per-protein scan, because a scan across thousands of "
        "proteins at this sample size cannot reach a corrected threshold.",
        " A set-level test was run beside the per-protein scan, because a scan across thousands of "
        "proteins at this sample size cannot reach a corrected threshold. Whether the two "
        "instruments share a representation was asked twice. The serum prediction was correlated "
        "with each of the encoder's 64 attended dimensions, taken out of fold, and the strongest "
        "of those was read against the distribution of that maximum under 1000 donor permutations, "
        "which is the reference a screen across dimensions needs. The identical test was then run "
        "with the tissue the model consumes in place of serum, so a representation the test ought "
        "to find is one it did find. The cell-type version replaced those learned dimensions with "
        "each of the 31 cell types' first pseudobulk principal component, computed unsupervised "
        "over every donor so the direction never saw serum or the outcome, and carried donor sex "
        "as a control on the predictor side.",
    ),
    (
        80,
        "what a peripheral measurement that tracks no cell type is reading",
        " stays unsupported at the sample sizes available.",
        " stays unsupported at the sample sizes available. A peripheral measurement that reached "
        "cognitive resilience while tracking no cell type's expression arrived at it by a route "
        "these tissue measurements did not expose. Systemic metabolism is the candidate, and the "
        "serum signal's spread across the panel fits that, since tryptophan metabolism led the "
        "pathway ranking while no grouping carried more than a random set of its size.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    made = doc.split_paragraph(54, SPLIT_AT)
    print(f"  [  54] split off the new paragraph at index {made}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
