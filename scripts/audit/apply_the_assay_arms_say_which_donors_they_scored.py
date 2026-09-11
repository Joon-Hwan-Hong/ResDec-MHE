"""Methods described a five-fold split for numbers produced by a held-out design, and the caption
named the wrong donors.

WHAT WAS FOUND, by tracing every one of the five assay figures in Results 54 back to its artifact.
All five are fitted on the modelling donors who carry the assay and scored on the donors who carry it
from OUTSIDE that cohort:

    assay                 fitted on   scored on   r
    serum metabolome           253         194   +0.3897
    lipidome                   214         155   +0.2393
    oxylipins                  252         192   +0.1916
    plasma proteome            173         710   +0.1242
    monocyte transcriptome     136         107   -0.1599

Methods 167 said "cross-validated ridge prediction in scikit-learn under a five-fold split, reported
as the correlation between out-of-fold prediction and target", which is a different design from the
one that produced them. The same paragraph already describes the held-out construction correctly for
the bulk-brain comparator, so the two sat side by side.

AND FIGURE 6's CAPTION said "Each panel is the donors carrying its own assay, from 141 to 253", which
is the in-cohort coverage. Panel B's five points rest on 107 to 710 donors, none of them a modelling
donor. The figure builder reads the same held-out artifacts the text quotes, so the figure was right
and its caption was not.

THIS CORRECTION MAKES THE ARM STRONGER. Training inside the cohort and scoring donors entirely
outside it is a harder test than five-fold cross-validation, and the paper was claiming the easier
one.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_assay_arms_say_which_donors_they_scored.py [--dry-run]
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
        167,
        "describe the design the assay figures actually came from",
        "Each assay was related to cognitive resilience by cross-validated ridge prediction in "
        "scikit-learn under a five-fold split, reported as the correlation between out-of-fold "
        "prediction and target,",
        "Each assay was related to cognitive resilience by a ridge in scikit-learn fitted on the "
        "modelling donors who carry that assay and scored on the donors who carry it from outside "
        "that cohort, reported as the correlation between the held-out prediction and the target, "
        "so every scored donor sits outside the fit,",
    ),
    (
        63,
        "name the donors panel B rests on",
        "Each panel is the donors carrying its own assay, from 141 to 253, except G,",
        "Panel B is each assay's held-out donors, 194 for the serum metabolome, 155 for the "
        "lipidome, 192 for oxylipins, 710 for the plasma proteome and 107 for the monocyte "
        "transcriptome, none of them a modelling donor. Each remaining panel is the donors carrying "
        "its own assay, from 141 to 253, except G,",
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
