"""Clarify subjects, external interaction scope, consensus thresholds and sample eligibility."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, _text
from edit_gate import preview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = ROOT / "docs/manuscript/manuscript.docx"
    doc = Docx(path)
    text = {i: _text(p) for i, p in enumerate(doc.paras)}
    abstract = next(i for i, value in text.items() if value.startswith("Alzheimer's disease pathology is common"))
    external = next(i for i, value in text.items() if value.startswith("In the external cohort the gap"))
    caption = next(i for i, value in text.items() if value.startswith("Figure 5 |"))
    blood = next(i for i, value in text.items() if value.startswith("The five blood platforms were also used"))
    changes = [
        (abstract, "direct comparison", "We compared the cell populations a model relied on with", "We compared model reliance on cell populations with"),
        (abstract, "remove intensifier", "cognition varies widely among", "cognition varies among"),
        (abstract, "draw interval", "drawn a median of 3.00 years", "drawn a median 3.00 years"),
        (abstract, "epoch selection", "with the stopping point chosen blind", "with the epoch chosen blind"),
        (abstract, "model repetitions", "in all five independently trained models", "in five independently trained models"),
        (abstract, "name temporal subject", "Among the third carrying most pathology it tracked resilience", "Among the third carrying most pathology, the tissue prediction tracked resilience"),
        (external, "separate external interaction test", "In the external cohort the gap over its comparison", "In the separate external interaction-sign concordance analysis, the gap over its comparison"),
        (caption, "per-method p versus aggregate q", "Genes each of the four methods places below the consensus threshold per cell type, with the consensus count beside it.", "Genes with uncorrected p below 0.10 for each method and cell type, with the consensus count at Storey q below 0.10 beside them."),
        (blood, "state eligibility without necessity claim", "Donors carrying at least two platforms entered the model, because the platform graph needed an edge, giving 272 donors.", "Donors carrying at least two platforms entered the model, giving 272 donors."),
    ]
    if not preview(doc, changes, path.parent / "number_ledger.json", ROOT):
        raise SystemExit("preview refused; master unchanged")
    for index, _, old, new in changes:
        doc.edit(index, old, new)
    if len(_text(doc.paras[abstract]).split()) > 290:
        raise SystemExit("abstract exceeds the recovered author limit; master unchanged")
    if args.dry_run:
        print("Dry run complete; author abstract limit respected; master unchanged.")
        return
    doc.save()
    print("Saved", path)


if __name__ == "__main__":
    main()
