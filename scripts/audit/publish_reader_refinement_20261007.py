"""Publish the exact reviewed refinement reporting files after native Word apply.

Scientific data, original figure sources and author PowerPoints are preserved.
All outgoing files have pinned backups and the saved Word must match its candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/figure1_refinement_20261007"
DEST = ROOT / "outputs/canonical/manuscript_figures"
HERE = ROOT / "scripts/manuscript/figures"
MASTER = ROOT / "docs/manuscript/manuscript.docx"
TABLE = ROOT / "docs/manuscript/supplementary_tables.xlsx"
TABLE_BASE = "63a04194965047fb474a61ebc56e92047b95bb6493aa28a4b1dec3c50fa70c37"
ARCHIVE = DEST / "archive_20261007_before_reader_refinement"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".reader-publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", type=Path, required=True)
    args = parser.parse_args()
    pins = read(args.pins)
    if sha(MASTER) != pins["saved_master_sha256"] or sha(TABLE) != TABLE_BASE:
        raise RuntimeError("Saved manuscript or incoming workbook changed before publication")
    for source, expected in pins["files"].items():
        if sha(ROOT / source) != expected:
            raise RuntimeError(f"Reviewed reporting source changed: {source}")
    if ARCHIVE.exists():
        raise FileExistsError("Reporting archive exists; inspect the publication journal before recovery")
    contract = read(WORK / "production/publication_contract.final.json")
    assignments = [
        (WORK / "production/publication_contract.final.json", HERE / "publication_contract.json"),
        (WORK / "production/figure1.published.geometry.json", HERE / "figure1_geometry.json"),
        (WORK / "table_candidate/supplementary_tables.publish.xlsx", TABLE),
    ]
    jobs = read(WORK / "native/figures_manifest.json")["figures"]
    previous = read(DEST / "panel_caption_source_map.json")
    old_registry_sha = sha(DEST / "panel_caption_source_map.json")
    for job in jobs:
        row = next(x for domain in ("main", "supplementary") for x in previous[domain] if x["key"] == job["key"])
        source = ROOT / job["path"]
        assignments.extend([(source, ROOT / row["path"]),
                            (source.with_suffix(".svg"), ROOT / row["svg_path"])])
    future_contracts = DEST / "framework_display/source_contracts/reader_refinement_20261007"
    assignments.extend((p, future_contracts / p.name) for p in
                       sorted((WORK / "production/published_source_contracts").glob("*.json")))
    for source, _target in assignments:
        relative = str(source.relative_to(ROOT))
        if relative not in pins["files"] or sha(source) != pins["files"][relative]:
            raise RuntimeError(f"Unpinned publication input: {relative}")
    ARCHIVE.mkdir()
    shutil.copyfile(DEST / "panel_caption_source_map.json", ARCHIVE / "panel_caption_source_map.json")
    journal = {"status": "prepared", "saved_master_sha256": sha(MASTER), "steps": []}
    for source, target in assignments:
        backup = ARCHIVE / target.relative_to(ROOT)
        old = sha(target) if target.exists() else None
        if old:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, backup)
            if sha(backup) != old:
                raise RuntimeError("Reporting backup differs")
        journal["steps"].append({"source": str(source), "target": str(target),
                                 "before": old, "after": sha(source), "installed": False})
    atomic(WORK / "production/publication_journal.json", encoded(journal))
    for step in journal["steps"]:
        target = Path(step["target"])
        if (sha(target) if target.exists() else None) != step["before"]:
            raise RuntimeError("Publication target changed after backup")
        atomic(target, Path(step["source"]).read_bytes())
        if sha(target) != step["after"]:
            raise RuntimeError("Installed reporting file differs")
        step["installed"] = True
        atomic(WORK / "production/publication_journal.json", encoded(journal))
    # Keep historical read-time evidence; the current registry describes current files.
    for domain in ("main", "supplementary"):
        for row in previous[domain]:
            current = next(x for x in contract["figures"] if x["key"] == row["key"])
            row.update(current)
            if any(job["key"] == row["key"] for job in jobs):
                row["sha256"] = sha(ROOT / row["path"])
                row["svg_sha256"] = sha(ROOT / row["svg_path"])
                row["source_provenance_key"] = "reader_refinement_20261007"
                catalog = previous["source_contract_catalog"]
                for old_key in list(catalog):
                    if old_key.startswith(row["key"]):
                        del catalog[old_key]
                for letter, description in row["panels"].items():
                    panel = row["panel_source_contracts"][letter]
                    catalog[row["key"] + letter] = {
                        "artifacts": panel["sources"], "fields": panel["fields"],
                        "contract": description,
                        "figure_estimand_and_decoding": row["caption"],
                        "source_contract": panel["source_contract"]}
                previous["render_provenance"][row["key"]] = {
                    "scope": "Reviewed stored-data display refinement",
                    "copied_asset_sha256": {row["path"]: row["sha256"],
                                            row["svg_path"]: row["svg_sha256"]},
                    "published_caption": row["caption"],
                    "source_contract": next(iter(row["panel_source_contracts"].values()))["source_contract"],
                    "scientific_fit": False, "powerpoint_write": False}
    previous["active_design_plan"] = "docs/plans/2026-10-07-figure-refinement-and-psychad-repair.md"
    previous.setdefault("render_history", []).append({"event": "reviewed reader refinement",
                                                     "master_sha256": sha(MASTER),
                                                     "archive": str(ARCHIVE),
                                                     "previous_registry_sha256": old_registry_sha})
    # Current producer hashes are separate from the archived read-time record.
    previous["reader_refinement_source_sha256"] = {
        str(path.relative_to(ROOT)): sha(path) for path in
        [HERE / "framework_portfolio.py", HERE / "reader_refinement_20261007.py",
         HERE / "reader_supplement_20261007.py", HERE / "figure1_design.py",
         HERE / "figure1_html.py", HERE / "figure1_geometry.json", HERE / "publication_contract.json"]}
    previous["reader_refinement_display_data"] = {
        str(n): str(DEST / "framework_display/reader_refinement_20261007" / f"figure{n}.data.json")
        for n in (2, 3, 5)}
    if sha(DEST / "panel_caption_source_map.json") != old_registry_sha:
        raise RuntimeError("Current registry changed during publication")
    atomic(DEST / "panel_caption_source_map.json", encoded(previous))
    journal["status"] = "complete"
    journal["table_sha256"] = sha(TABLE)
    journal["current_registry_sha256"] = sha(DEST / "panel_caption_source_map.json")
    atomic(WORK / "production/publication_journal.json", encoded(journal))
    print(json.dumps({"status": "complete", "installed": len(assignments),
                      "master_sha256": sha(MASTER), "table_sha256": sha(TABLE)}))


if __name__ == "__main__":
    main()
