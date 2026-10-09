"""Publish the exact reviewed plates, new editable illustration and regional table.

The Word master is applied separately through its native library. This script
checks that exact reviewed master first, backs up prior reporting assets, and
preserves the original author-edited PowerPoint and all scientific result files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/six_figure_revision_20261006"
DEST = ROOT / "outputs/canonical/manuscript_figures"
sys.path.insert(0, str(ROOT / "scripts/manuscript/figures"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def atomic_copy(source, destination, expected_sha256=None):
    expected_sha256 = expected_sha256 or sha(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        prefix=".six-figure-report-", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        require(
            sha(temporary) == expected_sha256,
            f"Reviewed source changed before installation: {source}",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-master-sha256", required=True)
    args = parser.parse_args()
    incoming = read(WORK / "incoming_hashes.json")
    master = ROOT / "docs/manuscript/manuscript.docx"
    require(sha(master) == args.expected_master_sha256, "Reviewed master changed")
    original_pptx = ROOT / "docs/manuscript/figure1_editable.pptx"
    require(
        sha(original_pptx) == incoming[str(original_pptx.relative_to(ROOT))],
        "Author PowerPoint changed",
    )
    table = ROOT / "docs/manuscript/supplementary_tables.xlsx"
    table_incoming_sha = incoming[str(table.relative_to(ROOT))]
    require(sha(table) == table_incoming_sha, "Incoming workbook changed")
    table_candidate = WORK / "tables/supplementary_tables.xlsx"
    table_expected = read(table_candidate.with_suffix(".regional_readback.json"))[
        "candidate_sha256"
    ]
    require(
        sha(table_candidate) == table_expected, "Reviewed regional workbook changed"
    )
    package_source = WORK / "framework/figure1_revised_20261006.pptx"
    package_expected = read(package_source.with_suffix(".pptx.package.json"))[
        "pptx_sha256"
    ]
    require(
        sha(package_source) == package_expected, "Reviewed editable PowerPoint changed"
    )
    new_pptx = ROOT / "docs/manuscript/figure1_revised_20261006.pptx"
    if new_pptx.exists():
        raise FileExistsError(f"New editable destination already exists: {new_pptx}")
    manifest = read(WORK / "figure_manifest.json")
    require(
        sha(WORK / "figure_manifest.json")
        == read(WORK / "native/revision_audit.json")["manifest_sha256"],
        "Manifest differs from reviewed native assembly",
    )
    for row in manifest["figures"]:
        for key, hash_key in (("path", "sha256"), ("svg_path", "svg_sha256")):
            require(
                sha(ROOT / row[key]) == row[hash_key],
                f"Reviewed plate changed: {row['key']}",
            )
    archive = DEST / "archive_20261006_before_six_biology"
    if archive.exists():
        raise FileExistsError(
            "Reporting promotion already started; inspect its archive before retrying"
        )
    archive.mkdir(parents=True)
    prior = {}
    for source in [*DEST.glob("*"), *(DEST / "supplementary").glob("*")]:
        if source.is_file():
            target = archive / source.relative_to(DEST)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            require(sha(source) == sha(target), f"Reporting backup failed: {source}")
            prior[str(source.relative_to(DEST))] = sha(source)
    (archive / "manifest.json").write_text(json.dumps(prior, indent=2) + "\n")
    table_backup = (
        ROOT
        / "docs/manuscript/archive/supplementary_tables.before_six_biology_20261006.xlsx"
    )
    if table_backup.exists():
        raise FileExistsError("Incoming workbook backup already exists")
    table_backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(table, table_backup)
    require(
        sha(table_backup) == table_incoming_sha,
        "Incoming workbook backup differs from frozen original",
    )
    provenance = {}
    f235 = {
        r["number"]: r
        for r in read(WORK / "figures_f2_f3_f5/panel_contract.json")["main"]
    }
    for row in manifest["figures"]:
        display = row["display_number"]
        stem = (
            f"supplementary/figure_S{display}"
            if row["key"].startswith("supplementary")
            else row["key"]
        )
        for key, suffix in (("path", ".png"), ("svg_path", ".svg")):
            target = DEST / (stem + suffix)
            atomic_copy(
                ROOT / row[key],
                target,
                row["sha256" if key == "path" else "svg_sha256"],
            )
        if stem in {"figure2", "figure3", "figure5"}:
            record = f235[display]
            contract = ROOT / record["render_source_manifest"]
            require(
                sha(contract) == record["render_source_manifest_sha256"],
                "Original render source record changed",
            )
            target = (
                DEST
                / "six_figure_display/source_contracts/render_sources"
                / contract.name
            )
            atomic_copy(contract, target, record["render_source_manifest_sha256"])
            pins = {str(target.relative_to(ROOT)): sha(target)}
        elif stem == "figure1":
            contract = WORK / "framework/figure1.html_provenance.json"
            pins = {str(contract.relative_to(ROOT)): sha(contract)}
        elif stem in {"figure4", "figure6"}:
            name = (
                "figure4_rna_contract.json"
                if display == 4
                else "figure6_timing_contract.json"
            )
            contract = DEST / "six_figure_display/source_contracts" / name
            pins = {str(contract.relative_to(ROOT)): sha(contract)}
        elif stem in {"supplementary/figure_S1", "supplementary/figure_S5"}:
            contract = (
                DEST / "six_figure_display/source_contracts/support_contract.json"
            )
            pins = {str(contract.relative_to(ROOT)): sha(contract)}
        elif stem == "supplementary/figure_S4":
            record = read(WORK / "pipeline_smoke/panel_caption_source_map.json")[
                "render_provenance"
            ][stem]
            provenance[stem] = record
            continue
        else:
            previous = read(archive / "panel_caption_source_map.json")
            provenance[stem] = previous.get("render_provenance", {}).get(stem, {})
            continue
        provenance[stem] = {
            "scope": "Exact independently reviewed staged assets copied; original render-time records retained",
            "source_record_sha256": pins,
            "source_asset_sha256_at_read": {
                row["path"]: row["sha256"],
                row["svg_path"]: row["svg_sha256"],
            },
        }
    for name in (
        "figure1.html",
        "figure1.word-width.png",
        "figure1.browser.json",
        "figure1.geometry.json",
        "figure1.html_provenance.json",
    ):
        atomic_copy(WORK / "framework" / name, DEST / name)
    # Clear obsolete live empirical family records while preserving their archive.
    live = {
        "status": "Exact reviewed six-figure biological portfolio applied",
        "main": [],
        "supplementary": [],
        "source_sha256": {},
        "render_provenance": provenance,
        "display_data": "outputs/canonical/manuscript_figures/six_figure_display/source_contracts",
    }
    (DEST / "biological_story_candidate_contract.json").write_text(
        json.dumps(live, indent=2) + "\n"
    )
    display = {
        f"figure{number}": {
            "panel_source_data": row["panel_source_data"],
            "original_render_source_manifest": row["render_source_manifest"],
            "original_render_source_sha256": row["render_source_manifest_sha256"],
        }
        for number, row in f235.items()
    }
    for number, name in (
        (4, "figure4_rna_contract.json"),
        (6, "figure6_timing_contract.json"),
    ):
        display[f"figure{number}"] = read(
            DEST / "six_figure_display/source_contracts" / name
        )
    display["support"] = read(
        DEST / "six_figure_display/source_contracts/support_contract.json"
    )
    (DEST / "biological_story_display_data.json").write_text(
        json.dumps(display, indent=2, allow_nan=False) + "\n"
    )
    from portfolio_captions import write_map

    figure_map = write_map(rendered=provenance, out_dir=DEST)
    handle, name = tempfile.mkstemp(prefix=".six-figure-editable-", dir=new_pptx.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        shutil.copy2(package_source, temporary)
        require(
            sha(temporary) == package_expected,
            "Reviewed PowerPoint changed before link installation",
        )
        os.link(temporary, new_pptx)
    finally:
        temporary.unlink(missing_ok=True)
    require(
        sha(new_pptx) == package_expected,
        "Installed PowerPoint differs from reviewed package",
    )
    atomic_copy(
        package_source.with_suffix(".pptx.package.json"),
        new_pptx.with_suffix(".pptx.package.json"),
    )
    require(
        sha(table) == table_incoming_sha, "Author workbook changed before replacement"
    )
    atomic_copy(table_candidate, table, table_expected)
    require(
        sha(original_pptx) == incoming[str(original_pptx.relative_to(ROOT))],
        "Author PowerPoint changed during promotion",
    )
    record = {
        "status": "PASS_EXACT_REVIEWED_REPORTING_PROMOTION",
        "master_sha256": sha(master),
        "original_author_pptx_preserved": True,
        "new_editable_pptx_sha256": sha(new_pptx),
        "workbook_sha256": sha(table),
        "workbook_backup": str(table_backup.relative_to(ROOT)),
        "assets_archive": str(archive.relative_to(ROOT)),
        "main": len(figure_map["main"]),
        "supplementary": len(figure_map["supplementary"]),
        "scientific_result_files_changed": False,
    }
    (WORK / "reporting_promotion.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
