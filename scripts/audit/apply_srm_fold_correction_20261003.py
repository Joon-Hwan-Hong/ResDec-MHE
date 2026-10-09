"""Propagate the approved SRM re-evaluation and its fold-specific Methods to the Word master."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from checks import REFUSE, check_numbers, check_style
from docx_lib import Docx, _text
from edit_gate import preview

MASTER = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = MASTER.parent / "number_ledger.json"
BASELINE = ROOT / ".scratchpad/srm_fold_correction_20261003/baseline"
ARTIFACT = "outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json"
METHODS = (
    "Targeted brain protein measurements were already centered on a log scale. We used the "
    "frozen donor folds to obtain one out-of-fold ridge score per donor, mean-imputing missing "
    "readings and retaining finite, nonconstant proteins using each fold's training donors "
    "alone. The penalty was chosen by inner cross-validation on those training donors. The "
    "pooled protein score was related to pathology-adjusted cognition by partial Pearson "
    "correlation conditional on the cached best-epoch single-nucleus model prediction. The "
    "permutation controls for the targeted brain score used 200 shuffles of the cognitive "
    "target with the two predictions held fixed."
)
CALLOUT = "Methods, Blood-to-brain and cross-assay analyses"


def unique(doc, prefix):
    found = [i for i, p in enumerate(doc.paras) if _text(p).startswith(prefix)]
    if len(found) != 1:
        raise ValueError(f"Expected one current anchor {prefix!r}, found {len(found)}")
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    old = json.loads((BASELINE / ARTIFACT).read_text())["SRM_round1_67prot"]
    result = json.loads((ROOT / ARTIFACT).read_text())["SRM_round1_67prot"]
    if old["n"] != result["n"] or result["n"] != 487:
        raise ValueError("This apply script requires the reviewed unchanged scoring population")
    doc = Docx(MASTER)
    if any(_text(p) == METHODS for p in doc.paras):
        raise ValueError("SRM Methods already applied; read current anchors before another edit")
    paragraph = unique(doc, "Of 67 brain proteins measured")
    old_value, new_value = old["srm_given_model"], result["srm_given_model"]
    edits = [
        (paragraph, "SRM score and updated conditional estimate",
         ("A score from 67 targeted brain proteins was associated with cognitive resilience "
         "after conditioning on the single-nucleus model's prediction across 487 modelling "
         f"donors, at a partial r of {old_value['partial_r']:.4f} and z {old_value['z']:.3f}, "
         "and matching the training sample sizes"),
         ("The out-of-fold score from 67 targeted brain proteins was associated with cognitive "
         "resilience after conditioning on the single-nucleus model's out-of-fold prediction "
         f"across 487 modelling donors, at a partial r of {new_value['partial_r']:.4f} and "
         f"z {new_value['z']:.3f} ({CALLOUT}). Matching the training sample sizes")),
        (unique(doc, "Serum peak areas are raw"), "scope the raw-assay substitution",
         "A reading that was missing or not positive",
         "For the circulating assays, a reading that was missing or not positive"),
    ]
    if not preview(doc, edits, LEDGER, ROOT):
        raise SystemExit("Edit preview refused; master unchanged")
    findings = check_numbers(METHODS, LEDGER, ROOT) + check_style(METHODS)
    for finding in findings:
        print("New SRM Methods:", finding)
    if any(f.severity == REFUSE for f in findings):
        raise SystemExit("New Methods refused; master unchanged")
    print("Add SRM Methods after the serial mediation / cross-platform paragraph")
    print(METHODS)
    if args.dry_run:
        print("Dry run complete; master unchanged")
        return
    for index, _, before, after in edits:
        doc.edit(index, before, after)
    doc.bold_span(paragraph, CALLOUT)
    doc.add_paragraph("BodyText", METHODS, after=unique(doc, "The serial chain from serum"))
    doc.save()
    print("Saved", MASTER)


if __name__ == "__main__":
    main()
