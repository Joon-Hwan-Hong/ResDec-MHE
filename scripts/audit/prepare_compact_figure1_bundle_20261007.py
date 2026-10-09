"""Curate the reviewed compact Figure1 sources into a separate portable bundle.

This prepares sources for later publication. It does not change the canonical
geometry, manuscript, existing assets or PowerPoint deliveries.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/figure1_refinement_20261007"
OLD = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets"
STAGE = WORK / "production/figure1_assets"
FUTURE = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets_20261007"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    protected = [ROOT / "docs/manuscript/manuscript.docx",
                 ROOT / "docs/manuscript/supplementary_tables.xlsx",
                 ROOT / "docs/manuscript/figure1_editable.pptx",
                 ROOT / "docs/manuscript/figure1_framework_20261006.pptx",
                 ROOT / "docs/manuscript/figure1_refined_20261007.pptx"]
    before = {str(p): sha(p) for p in protected}
    source_geometry = WORK / "compact/figure1.geometry.json"
    spec = json.loads(source_geometry.read_text())
    old = json.loads((OLD / "asset_sources.json").read_text())
    if STAGE.exists():
        raise FileExistsError("Curated Figure1 bundle already exists; inspect it before rebuilding")
    shutil.copytree(OLD, STAGE)
    assets = []
    for node in spec["nodes"]:
        if node["kind"] != "image":
            continue
        source = Path(node["path"])
        if sha(source) != node["sha256"]:
            raise ValueError(f"Reviewed Figure1 image changed: {source}")
        destination = STAGE / source.name
        if destination.resolve() != source.resolve():
            shutil.copyfile(source, destination)
        assets.append({"id": node["id"], "filename": source.name,
                       "sha256": sha(destination), "role": node["role"],
                       "original_path": str(source)})
        node["path"] = str(destination)
    if len(assets) != 15 or len({a["filename"] for a in assets}) != 15:
        raise ValueError("Reviewed compact figure must preserve fifteen unique source images")
    for cohort in ("rosmap", "seaad", "psychad"):
        for suffix, folder in (("html", "viewers"), ("plotly.json", "source_arrays")):
            filename = f"{cohort}_anatomy_lateral.{suffix}"
            shutil.copyfile(WORK / "assets" / filename, STAGE / folder / filename)
        node = next(n for n in spec["nodes"] if n["id"] == f"A-{cohort}-brain")
        node["viewer"] = f"viewers/{cohort}_anatomy_lateral.html"
        node["viewer_path"] = str(STAGE / node["viewer"])
    for name in ("display_refinement_manifest.json", "orientation_legibility_closure.json",
                 "palette_display_readback.json"):
        shutil.copyfile(WORK / "assets" / name, STAGE / "source_arrays" / name)
    curated = []
    for path in sorted(STAGE.rglob("*")):
        if path.is_file() and path.name != "asset_sources.json":
            curated.append({"curated_path": str(path), "sha256": sha(path)})
    manifest = {**old, "schema": "compact-three-panel-20261007", "assets": assets,
                "curated_sources": curated,
                "scope": "Display refinement of preserved data/meshes/UMAPs; no new scientific fit",
                "brain_expression_units": "Original normalized log expression, full lajolla_r palette",
                "anatomy": "Seven ROSMAP sampled sites from merged DLPFC+111-donor sources; six model slots",
                "provider_embedding_scope": "ROSMAP overview is the111-donor multiregion source only",
                "palette_direction": "Nonwhite zero requested for these illustrative RNA matrices"}
    write(STAGE / "asset_sources.json", manifest)
    spec["asset_provenance"] = manifest
    write(WORK / "production/figure1.staged.geometry.json", spec)
    # Relocate complete source paths, not arbitrary substrings of scientific text.
    def relocate(value):
        if isinstance(value, str):
            path = Path(value)
            if path.is_absolute() and path.is_relative_to(STAGE):
                return str(FUTURE / path.relative_to(STAGE))
            return value
        if isinstance(value, list):
            return [relocate(x) for x in value]
        if isinstance(value, dict):
            return {k: relocate(v) for k, v in value.items()}
        return value
    write(WORK / "production/figure1.published.geometry.json", relocate(spec))
    write(WORK / "production/figure1.published.asset_sources.json", relocate(manifest))
    after = {str(p): sha(p) for p in protected}
    if before != after:
        raise RuntimeError("A protected deliverable changed during curation")
    write(WORK / "production/figure1.bundle_readback.json",
          {"protected": after, "protected_exact": True,
           "source_geometry_sha256": sha(source_geometry),
           "stage": str(STAGE), "future_destination": str(FUTURE),
           "fifteen_picture_sources_exact": True,
           "files": {str(p.relative_to(STAGE)): sha(p) for p in sorted(STAGE.rglob('*')) if p.is_file()},
           "scientific_execution": False, "canonical_mutation": False})
    print(STAGE)


if __name__ == "__main__":
    main()
