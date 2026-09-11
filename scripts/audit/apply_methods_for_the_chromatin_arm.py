"""The chromatin arm has a Results sentence and no procedure.

WHAT IS MISSING. Results 56 now reports accessibility across six regions with its positive control,
and Methods says nothing about how the block was built or which donors it covers. MET-01 asks that
Methods be optimised for reconstruction, and MET-03 that cohort construction be explicit.

WHAT IS ADDED, at the end of the cross-assay Methods subsection, which is where the other brain
assays are described. The counts go in because the region-to-region difference is the measurement:
hippocampus has the fewest donors and the strongest control, so a reader who sees only the largest
region would draw the wrong lesson about what a count buys.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_methods_for_the_chromatin_arm.py [--dry-run]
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
        183,
        "how the chromatin block was built and who it covers",
        "which separates a signal that concentrates from one spread over the panel.",
        "which separates a signal that concentrates from one spread over the panel. Chromatin "
        "accessibility comes from the multiome resource's cCRE matrix, whose donors all sit inside "
        "the modelling cohort. A donor's nuclei within one region were summed over the 1010153 "
        "cCREs, converted to counts per million and log-transformed, and the block then went "
        "through the same training-donor-only detection and variance filter and the same inner "
        "cross-validated ridge as every assay above, out of fold on the model's own folds. The six "
        "regions carry 92, 57, 54, 54, 48 and 31 donors, and each region is reported on its own "
        "donors beside the correlation that many resolve, since the region with the fewest carries "
        "the strongest reading of the control.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    ok = preview(doc, EDITS, LEDGER, ROOT)
    if not ok:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
