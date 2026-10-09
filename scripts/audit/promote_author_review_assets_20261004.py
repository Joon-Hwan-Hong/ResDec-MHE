"""Promote the reviewed display portfolio and complete nine-sheet workbook.

All inputs and existing output pins are checked before replacement. This does not
write the Word manuscript, fit an estimator or alter scientific result sources.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/author_review_apply_20261004"
FIGURES = ROOT / "outputs/canonical/manuscript_figures"
TABLES = ROOT / "docs/manuscript/supplementary_tables"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".author-review.tmp")
    try:
        shutil.copyfile(source, temp)
        if sha(temp) != sha(source):
            raise ValueError(f"Staged copy differs: {target}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    freeze = json.loads((WORK / "baseline/manifest.json").read_text())
    candidate_figures = WORK / "figures_candidate"
    mapping = json.loads((candidate_figures / "panel_caption_source_map.json").read_text())
    if mapping["active_design_plan"] != "docs/plans/2026-10-04-author-review-implementation.md":
        raise ValueError("Unexpected design interface")
    for name, expected in freeze.items():
        if ((name.startswith("outputs/canonical/manuscript_figures/")
             or name == "docs/manuscript/supplementary_tables.xlsx")
                and sha(ROOT / name) != expected["sha256"]):
            raise ValueError(f"An existing author output changed: {name}")
    if any(sha(ROOT / path) != digest for path, digest in mapping["source_sha256"].items()):
        raise ValueError("The figure input catalogue is stale")
    jobs = []
    for rec in mapping["main"] + mapping["supplementary"]:
        source = ROOT / rec["path"]
        if not source.is_relative_to(candidate_figures) or sha(source) != rec["sha256"]:
            raise ValueError("Figure differs from the reviewed manifest")
        if len(rec["caption"].split()) > 260:
            raise ValueError("Caption exceeds author cap")
        relative = source.relative_to(candidate_figures)
        jobs.extend([(source, FIGURES / relative), (source.with_suffix(".svg"), (FIGURES / relative).with_suffix(".svg"))])
        rec["path"] = str((FIGURES / relative).relative_to(ROOT))
    for name in ("figure1.html", "figure1.word-width.png", "figure1.browser.json", "figure1.html_provenance.json",
                 "display_data/all_gene_method_evidence.csv", "display_data/empirical_display_contracts.json"):
        jobs.append((candidate_figures / name, FIGURES / name))
    table_stage = WORK / "gene_consensus_s9"
    book = table_stage / "supplementary_tables_S9_candidate.xlsx"
    if sha(book) != "9dda0dcadb5380c1239e261e341ac5333794c8981d57015b8bfdacccc0f84e2f":
        raise ValueError("Workbook differs from the independently checked full readback")
    provenance = json.loads((table_stage / "supplementary_table_S9_provenance.json").read_text())
    csv = table_stage / "supplementary_table_S9_complete_gene_consensus.csv"
    if (sha(csv) != provenance["output_sha256"]["csv"]
            or sha(book) != provenance["output_sha256"]["workbook"]):
        raise ValueError("Workbook/CSV provenance pins differ")
    if provenance["readback"]["cells_checked"] != 1780020 or not provenance["preservation"]["eight_original_worksheet_XML_parts_byte_identical"]:
        raise ValueError("Complete gene table or preservation contract did not pass")
    jobs += [(book, ROOT / "docs/manuscript/supplementary_tables.xlsx"),
             (csv, TABLES / csv.name)]
    # Capture every input before the first output change, including assets without a map hash.
    inputs = {str(source): sha(source) for source, _ in jobs}
    mapping["status"] = "reviewed author portfolio, canonical outputs"
    mapping["review_records"] = [
        "docs/results/2026-10-04-author-review-independent-figure-review.md",
        "docs/results/2026-10-04-author-review-independent-text-review.md",
        "docs/results/2026-10-04-author-review-design-reference-audit.md",
    ]
    if any(not (ROOT / name).is_file() for name in mapping["review_records"]):
        raise ValueError("A required independent review record is missing")
    for source, target in jobs:
        if sha(source) != inputs[str(source)]:
            raise ValueError(f"Reviewed input changed during promotion: {source}")
        atomic_copy(source, target)
    provenance["staged_outputs"] = provenance["outputs"]
    provenance["outputs"] = {"workbook": str(ROOT / "docs/manuscript/supplementary_tables.xlsx"),
                             "csv": str(TABLES / csv.name)}
    report = {"completed_utc": datetime.now(timezone.utc).isoformat(),
              "outputs": {str(target.relative_to(ROOT)): sha(target) for _, target in jobs},
              "original_outputs_protected_by": str(WORK / "baseline/manifest.json"),
              "scientific_fits": 0, "word_master_written": False}
    mapping["promotion"] = {"completed_utc": report["completed_utc"],
                             "report": "docs/results/2026-10-04-author-review-asset-promotion.json"}
    for path, data in ((FIGURES / "panel_caption_source_map.json", mapping),
                       (TABLES / "supplementary_table_S9_provenance.json", provenance),
                       (ROOT / "docs/results/2026-10-04-author-review-asset-promotion.json", report)):
        tmp = path.with_name(path.name + ".author-review.tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Promoted {len(jobs)} reviewed assets; original Word master unchanged.")


if __name__ == "__main__":
    main()
