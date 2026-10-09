"""Curate the approved framework illustration's existing source bytes.

Only reporting inputs and source geometry are written. The Word master,
existing publication plates and original author PowerPoint are preserved.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/framework_reframing_20261006"
DEST = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy(source, destination, records):
    source, destination = Path(source), Path(destination)
    before = sha(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha(destination) != before:
        raise ValueError(f"Curated input already differs: {destination}")
    shutil.copy2(source, destination)
    if sha(source) != before or sha(destination) != before:
        raise ValueError(f"Curated source copy differs: {source}")
    records.append(
        {
            "original_path": str(source),
            "curated_path": str(destination),
            "sha256": before,
        }
    )


def main():
    incoming = json.loads((WORK / "root/protected_baseline.json").read_text())
    before = {path: sha(ROOT / path) for path in incoming}
    if before != incoming:
        raise ValueError("Incoming protected author/reporting baseline changed")
    spec = json.loads((WORK / "root/figure1/figure1.geometry.json").read_text())
    records, images = [], []
    for node in spec["nodes"]:
        if node["kind"] != "image":
            continue
        original = Path(node["path"])
        if sha(original) != node["sha256"]:
            raise ValueError(f"Approved Figure1 source picture changed: {original}")
        target = DEST / original.name
        copy(original, target, records)
        images.append(
            {
                "id": node["id"],
                "filename": target.name,
                "sha256": node["sha256"],
                "role": node["role"],
                "original_path": str(original),
            }
        )
        node["path"] = str(target)
        if node["id"] in {
            f"A-{cohort}-brain" for cohort in ("rosmap", "seaad", "psychad")
        }:
            cohort = node["id"].split("-")[1]
            node["viewer"] = f"viewers/{cohort}_anatomy.html"
    for name in (
        "anatomy_manifest.json",
        "umap_manifest.json",
        "atlas_catalogue.json",
        "asset_readback.json",
        "psychad_roster_filter_readback.json",
    ):
        copy(WORK / "anatomy" / name, DEST / "source_manifests" / name, records)
    for name in ("display_source_manifest.json",):
        copy(WORK / "root/assets" / name, DEST / "source_manifests" / name, records)
    for name in ("bilbao.txt", "lajolla.txt", "source_manifest.json"):
        copy(WORK / "root/assets/palettes" / name, DEST / "palettes" / name, records)
    for cohort in ("rosmap", "seaad", "psychad"):
        copy(
            WORK / "anatomy" / f"{cohort}_anatomy.html",
            DEST / "viewers" / f"{cohort}_anatomy.html",
            records,
        )
        copy(
            WORK / "anatomy" / f"{cohort}_anatomy.plotly.json",
            DEST / "source_arrays" / f"{cohort}_anatomy.plotly.json",
            records,
        )
        copy(
            WORK / "anatomy" / f"{cohort}_existing_umap.npz",
            DEST / "source_arrays" / f"{cohort}_existing_umap.npz",
            records,
        )
    copy(WORK / "anatomy/plotly.min.js", DEST / "viewers/plotly.min.js", records)
    copy(
        WORK / "anatomy/cohort_anatomy_meshes.npz",
        DEST / "source_arrays/cohort_anatomy_meshes.npz",
        records,
    )
    copy(
        WORK / "cohort_demographics/cohort_demographics.json",
        ROOT / "docs/manuscript/framework_cohort_demographics.json",
        records,
    )
    copy(
        WORK / "cohort_demographics/cohort_table_draft.csv",
        ROOT / "docs/manuscript/framework_cohort_summary.csv",
        records,
    )
    metadata = {
        "schema": "framework_inputs_v1",
        "assets": images,
        "curated_sources": records,
        "scope": "Actual approved atlas/provider/input examples; no model or embedding fit",
        "brain_expression_units": "Normalized log expression, shared linear bilbao range",
        "blood_display_units": "Encoded assay features, per-feature ddof0 z-score across16 displayed complete-platform donors",
        "example_donors": "Brain and blood examples use distinct donor sets",
        "separate_source_manifests": [
            str(DEST / "source_manifests" / name)
            for name in (
                "anatomy_manifest.json",
                "umap_manifest.json",
                "display_source_manifest.json",
            )
        ],
    }
    (DEST / "asset_sources.json").write_text(json.dumps(metadata, indent=2) + "\n")
    spec["asset_provenance"] = metadata
    geometry = ROOT / "scripts/manuscript/figures/figure1_geometry.json"
    original_geometry = WORK / "implementation/incoming_figure1_geometry.json"
    original_geometry.parent.mkdir(parents=True, exist_ok=True)
    if not original_geometry.exists():
        shutil.copy2(geometry, original_geometry)
    geometry.write_text(json.dumps(spec, indent=2) + "\n")
    protected = {path: sha(ROOT / path) == value for path, value in incoming.items()}
    if not all(protected.values()):
        raise ValueError("Source preparation changed a protected author/reporting file")
    report = {
        "curated": str(DEST),
        "source_picture_count": len(images),
        "copied_files": len(records),
        "geometry_sha256": sha(geometry),
        "protected_baseline_unchanged": protected,
        "scientific_fits": 0,
        "author_pptx_writes": 0,
    }
    (WORK / "implementation/source_bundle_readback.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
