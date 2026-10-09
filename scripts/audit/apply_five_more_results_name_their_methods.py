"""Name the Methods subsection behind five more Results procedures, and move one pointer to the
head of the block it covers.

The scan behind this: every Results paragraph, grouped by its H2, checked for a (Methods, X)
pointer. After the cross-cohort section was given one, what is left unpointed is either covered
by the paragraph beside it or genuinely orphaned. These five are orphaned.

29, the planted signal. Methods 142 to 144 is Marker identity and planted-signal recovery, and
its second half is the plant: the synthetic component, the three geometric strengths, the
achieved correlation, the retrain and the abundant-cell-type contrast. Results 34 already points
at that subsection for the marker half. The plant had nothing.

33, the resilience target. The paragraph turns on a change of prediction target, and the target
is constructed in Methods 106 to 109, fifteen design columns and a per-fold refit. The nearest
pointer to it sits twenty paragraphs later at 53.

54, the pathology-adjusted decline rate. Methods 176 states that reading exactly: a Spearman
inside each fold, combined through Fisher's transform, against a null permuting the outcome
within each fold. The paragraph quotes 0.1632 and 2.88 standard deviations with no route to it.

60 and 62. Three paragraphs report the five seams and the pointer sat on the last of them, so a
reader met the tabular seam, its derangement control and the whole-record control before
learning where any of it is defined. The pointer moves to 60, the head of the block. Nothing is
added at 62, which the same pointer now covers.

63, the clinical stratum. Methods 179 fixes the Braak IV to VI restriction, the two-ended
contrast, the bootstrap interval, the fitted demographic baseline, the likelihood-ratio test and
the four operating points fixed in advance. The paragraph opens the clinical block and carried
no route to any of it.

Not added, and why. 18's five domains: the only sentence that would take the pointer ends on the
permutation control, which is a different subsection, and a pointer inherits the antecedent of
the sentence it sits on. 35, 36, 56, 57, 58 and 61: the paragraph immediately above or below
already names the subsection they share.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce
and whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_five_more_results_name_their_methods.py [--dry-run]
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

PLANT = " (Methods, Marker identity and planted-signal recovery)"
TARGET = " (Methods, Outcome variables and the resilience target)"
ASSAYS = " (Methods, Ante-mortem assays and clinical analyses)"
INPUTS = " (Methods, Ante-mortem assays as model inputs)"

EDITS = (
    (
        29,
        "the planted signal names where the plant is described",
        "demonstrated for sparse cell types and undemonstrated for dense ones.",
        f"demonstrated for sparse cell types and undemonstrated for dense ones{PLANT}.",
    ),
    (
        33,
        "the change of prediction target names where the target is built",
        "a property of removal that the choice of target leaves unchanged.",
        f"a property of removal that the choice of target leaves unchanged{TARGET}.",
    ),
    (
        54,
        "the decline-rate reading names the correlation and null behind it",
        "above the same null across 321 donors.",
        f"above the same null across 321 donors{ASSAYS}.",
    ),
    (
        60,
        "the seam block names its Methods at its head rather than at its end",
        "with an interval from -0.0116 to 0.0065.",
        f"with an interval from -0.0116 to 0.0065{INPUTS}.",
    ),
    (
        62,
        "drop the pointer that has moved to the head of the block",
        INPUTS,
        "",
        True,
    ),
    (
        63,
        "the clinical stratum names where its restriction and its tests are fixed",
        "so that every donor carried advanced tangle pathology.",
        f"so that every donor carried advanced tangle pathology{ASSAYS}.",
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
