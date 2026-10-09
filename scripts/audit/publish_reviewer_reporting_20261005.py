"""Promote independently reviewed figure/table reporting, preserving research inputs."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
from apply_reviewer_revision_20261005 import atomic_bytes

WORK = ROOT / ".scratchpad/reviewer_revision_20261005"
OUT = ROOT / "outputs/canonical/manuscript_figures"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    manifest = json.loads((WORK / "integration/manifest.json").read_text())["figures"]
    expected = {r["key"]: r for r in manifest}
    incoming = json.loads((ROOT / ".scratchpad/manuscript_perspectives_20261005/figures_and_captions.json").read_text())
    old_images = {"figure" + r["figure"].lower(): r["sha256"] for r in incoming}
    signed = json.loads((WORK / "validation/full_enrichment/signed_evidence_audit.json").read_text())
    if signed["workbook_sha256"] != "0d2089f6e1f09b318f696493ca146be1c962bc7bc1d27696f855ff796e71ab8a":
        raise ValueError("Reviewed signed table changed")
    writes = {}
    for key in ("figure2", "figure5", "figures3"):
        record = expected[key]
        png = ROOT / record["path"]
        if sha(png.read_bytes()) != record["sha256"]:
            raise ValueError("Reviewed figure changed")
        name = "figure_S3" if key == "figures3" else key
        destination = OUT / ("supplementary" if key == "figures3" else "")
        if sha((destination / (name + ".png")).read_bytes()) != old_images[key]:
            raise ValueError("An incoming canonical figure changed independently")
        for suffix in (".png", ".svg"):
            writes[destination / (name + suffix)] = png.with_suffix(suffix).read_bytes()
    book = ROOT / "docs/manuscript/supplementary_tables.xlsx"
    csv = ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv"
    if (sha(book.read_bytes()) != signed["source_workbook_sha256"]
            or sha(csv.read_bytes()) != signed["source_csv_sha256"]):
        raise ValueError("Author workbook/CSV changed after independent review")
    for name, target in (("workbook", book), ("csv", csv)):
        data = Path(signed["outputs"][name]).read_bytes()
        if sha(data) != signed[name + "_sha256"]:
            raise ValueError("Reviewed table output changed")
        writes[target] = data
    provenance = csv.with_name("supplementary_table_S2_provenance.json")
    base = json.loads(provenance.read_text())
    meta = copy.deepcopy(base)
    meta.update(operation="Stored original-fit field enrichment; no scientific recomputation",
                base_gene_evidence_stage=base, signed_evidence=signed,
                columns=base["columns"] + signed["added_fields"],
                csv_companion_byte_identical=False, csv_original_twelve_columns_exact=True,
                outputs={"workbook": str(book), "csv": str(csv)},
                output_sha256={"workbook": signed["workbook_sha256"], "csv": signed["csv_sha256"]},
                readback={"source_rows_checked": signed["rows"], "cells_checked": signed["rows"] * 30,
                          "original_twelve_columns_exact": True, "signed_original_fields_exact": True},
                reviewer_revision_audit="docs/results/2026-10-05-reviewer-revision-independent-source-native-table.md")
    writes[provenance] = (json.dumps(meta, indent=2) + "\n").encode()

    # Merge only the actual affected render records, retaining the other nine plates.
    contract_path = OUT / "biological_story_candidate_contract.json"
    contract = json.loads(contract_path.read_text())
    display_path = OUT / "biological_story_display_data.json"
    display = json.loads(display_path.read_text())
    for directory in (WORK / "figures/render", WORK / "figures/render_figure2"):
        delta = json.loads((directory / "biological_story_candidate_contract.json").read_text())
        for section in ("main", "supplementary"):
            for record in delta.get(section, []):
                if record["number"] not in ({2, 5} if section == "main" else {3}):
                    raise ValueError("Unreviewed figure promotion was requested")
                row = copy.deepcopy(record)
                sub = "supplementary/" if section == "supplementary" else ""
                stem = f"figure_S{row['display_number']}" if sub else f"figure{row['number']}"
                row["path"] = str((OUT / (sub + stem + ".png")).relative_to(ROOT))
                row["svg_path"] = str((OUT / (sub + stem + ".svg")).relative_to(ROOT))
                contract[section] = [row if old["number"] == row["number"] else old for old in contract[section]]
        contract["source_sha256"].update(delta["source_sha256"])
        contract.setdefault("render_provenance", {}).update(delta.get("render_provenance", {}))
        display.update(json.loads((directory / "biological_story_display_data.json").read_text()))
    captions = json.loads((WORK / "integration/caption_overrides.json").read_text())
    for section in ("main", "supplementary"):
        for row in contract[section]:
            label = ("S" if section == "supplementary" else "") + str(row.get("display_number", row["number"]))
            row["caption"] = captions[label]
    writes[contract_path] = (json.dumps(contract, indent=2, ensure_ascii=False) + "\n").encode()
    writes[display_path] = (json.dumps(display, indent=2, ensure_ascii=False) + "\n").encode()
    # Source-derived empirical sidecar changes are scoped to these rendered panels.
    sidecar = OUT / "display_data/empirical_display_contracts.json"
    old_sidecar = json.loads(sidecar.read_text())
    for directory in (WORK / "figures/render", WORK / "figures/render_figure2"):
        path = directory / "display_data/empirical_display_contracts.json"
        old_sidecar.update(json.loads(path.read_text()))
    writes[sidecar] = (json.dumps(old_sidecar, indent=2, ensure_ascii=False) + "\n").encode()

    before = {path: path.read_bytes() for path in writes}
    backup = WORK / "reporting_promotion/backups"
    backup.mkdir(parents=True, exist_ok=True)
    for path, data in before.items():
        atomic_bytes(backup / (path.stem + "." + sha(data)[:16] + path.suffix), data)
    installed = []
    try:
        for path, data in writes.items():
            if path.read_bytes() != before[path]:
                raise ValueError("An author reporting output changed at the replacement boundary")
            atomic_bytes(path, data)
            installed.append(path)
    except Exception:
        for path in reversed(installed):
            if path.read_bytes() == writes[path]:
                atomic_bytes(path, before[path])
        raise
    report = {"status": "APPLIED_REVIEWED_REPORTING", "backups": str(backup),
              "outputs": {str(path.relative_to(ROOT)): {"incoming_sha256": sha(before[path]),
                           "saved_sha256": sha(path.read_bytes())} for path in writes}}
    (WORK / "reporting_promotion/applied.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
