"""Say what the nearest prior work actually did, and what it left unmeasured.

WHAT THE LITERATURE RUN OF 2026-09-10 RETURNED, on the angle that matters most. Introduction 11
cites two preprints as predicting "a post-mortem molecular state from measurements taken while a
donor was alive". The first of them is closer to this paper's ante-mortem arm than that description
conveys, and it is the nearest prior art the search located.

Batalha 2025, bioRxiv 10.1101/2025.08.13.670106, already in `references.ris` and already cited here:
blood metabolomics predicts a brain-derived molecular pseudotime of residual cognitive DECLINE at a
cross-validated R2 of 0.176 over 338 donors, the residual having been formed by regressing eight
post-mortem pathologic indices and demographics out of longitudinal decline.

**THE TWO DIFFERENCES THAT MATTER, AND NEITHER IS A CRITICISM OF THAT WORK.** Its residual is
defined on the RATE of decline where this paper's is defined on cognition at death, so the two
estimands differ. And it holds ante-mortem and post-mortem measurements on a wider set of the same
cohort while analysing each modality on its own, verbatim, "each data modality was analyzed
separately due to the low number of samples overlapping different modalities", so the increment from
fusing them is untested there.

**WHY THE SECOND POINT BELONGS IN THE INTRODUCTION.** It is the gap this paper's paired design fills,
and stating it converts a claim about what is new into a statement about what a named study did not
measure, which is checkable. No primacy word is used and the scope is the cited work.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_nearest_prior_art_precision.py [--dry-run]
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
        11,
        "what the nearest prior work reached, and what it left unfused",
        " Plasma markers already track autopsy pathology directly,",
        " The first of those reached a brain-derived molecular ordering of residual cognitive "
        "decline from ante-mortem blood metabolomics across 338 donors, where the residual here is "
        "defined on cognition at death. It also held ante-mortem and post-mortem measurements on a "
        "wider set of the same cohort and analysed each modality on its own, so what fusing them "
        "buys is untested there. Plasma markers already track autopsy pathology directly,",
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
