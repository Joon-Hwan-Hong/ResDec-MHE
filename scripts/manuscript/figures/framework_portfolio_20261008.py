"""Stage the 8 October revision portfolio under its versioned selection and candidate catalogue.

Three steps, each explicit:
  --write-selection           pin the current renderer/runtime code and display sources
  --write-candidate OUT       derive a candidate publication catalogue from the current one
  --render --publication P    render every external route into a staging destination

Rendering validates the selection against the candidate catalogue, runs each changed
family's pinned renderer in a subprocess, adapts its record with the 7 October record
adapter and copies the verified assets to their display stems. Unchanged families
(Figure 1, Figure 4, Supplementary Figure 5) keep their canonical assets and are not
redrawn. No path under the canonical figure folder, the manuscript folder, the Word
master, the workbook or any PowerPoint is written. No scientific fit runs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import render_selection_20261008 as selection  # noqa: E402

UV = Path("/home/bic/joonh/.local/bin/uv")
PYTHON = ROOT / ".venv/bin/python"
SELECTION = HERE / "reader_revision_selection_20261008.json"
CURRENT_PUBLICATION = HERE / "publication_contract.json"
PLAN = "docs/plans/2026-10-08-revision-plan.md"
RENDERER = "reader_revision_20261008.py"
MAPPING = {"source_quality": 1, "gene_methods": 2, "attribution_reference": 3,
           "input_controls": 4, "myeloid_sensitivity": 5, "clinical_reference": 6}
EXTERNAL = {  # family key -> asset stem (display numbering follows MAPPING)
    "figure2": "figure2", "figure3": "figure3", "figure5": "figure5", "figure6": "figure6",
    "supplementary2": "figure_S1", "supplementary4": "figure_S2", "supplementary3": "figure_S3",
    "supplementary8": "figure_S4", "supplementary7": "figure_S6",
}
BASE = {"figure1": "build_portfolio.framework", "figure4": "framework_blood_bridge_time_20261006.py",
        "supplementary10": "framework_blood_bridge_time_20261006.supplementary4"}
CODE = [
    "reader_revision_20261008.py", "reader_revision_captions_20261008.json", "render_selection_20261008.py",
    "render_selection_20261007.py", "framework_portfolio_20261008.py", "framework_portfolio.py",
    "run_frozen_20261007.py",
    "portfolio_numbering.py",
    "portfolio_captions.py", "portfolio_sources.py", "style.py", "cvd_check.py", "empirical_views.py",
    "gene_interval_view_20261007.py", "reader_refinement_20261007.py", "clinical_anatomical_views_20261007.py",
    "reader_supplement_20261007.py", "six_figure_support_20261006.py", "biological_story_views.py",
    "build_portfolio.py", "temporal_blood_support_20261007.py", "framework_blood_bridge_time_20261006.py",
    "fig4_alt_c.py", *[f"legacy_20261003/fig{n}.py" for n in range(1, 7)],
]
SOURCE_BUNDLES = {
    "original_reader": "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007",
    "clinical_f3": "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/clinical_f3",
    "temporal_s6": "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/temporal_s6",
}
SOURCE_FILES = {
    "base_sources": "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/base_sources.json",
    "figure1_curated_assets": "outputs/canonical/manuscript_figures/framework_display/figure1_assets_distinct_entorhinal_20261007/asset_sources.json",
    "reader_supplement_data": "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007/supplementary2.data.json",
    "psychad_completed_output_review": "docs/results/2026-10-07-psychad-repair-completed-output-review.json",
}
PROTECTED = [ROOT / "outputs/canonical/manuscript_figures", ROOT / "docs/manuscript"]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def refuse_protected(path: Path):
    path = Path(path).resolve()
    for protected in PROTECTED:
        if path == protected.resolve() or protected.resolve() in path.parents:
            raise ValueError(f"Staging destination is protected: {path}")


def write_selection(path: Path = SELECTION) -> dict:
    expected = selection.families(MAPPING)
    routes = {}
    for key, display in expected.items():
        if key in EXTERNAL:
            stem = EXTERNAL[key]
            routes[key] = {"family_key": key, "display_key": display, "mode": "external",
                           "renderer": RENDERER, "output_arg": "--output", "arguments": ["--route", key],
                           "contract_file": f"{stem}.contract.json", "caption_file": f"{stem}.caption.txt",
                           "asset_stem": stem}
        else:
            routes[key] = {"family_key": key, "display_key": display, "mode": "base", "renderer": BASE[key]}
    data = {
        "schema": selection.SCHEMA,
        "version": "2026-10-08-revision-figure-specifications",
        "design_plan": PLAN,
        "supplementary_family_to_display": MAPPING,
        "routes": routes,
        "code_sha256": {f"scripts/manuscript/figures/{name}": sha(HERE / name) for name in CODE},
        "source_bundles": {name: {"path": p, "manifest_sha256": sha(ROOT / p / "bundle_manifest.json")}
                           for name, p in SOURCE_BUNDLES.items()},
        "source_files": {name: {"path": p, "sha256": sha(ROOT / p)} for name, p in SOURCE_FILES.items()},
        "unchanged_canonical_families": sorted(BASE),
        "scientific_fits": False, "new_intervals": False, "immutable_original_data_preserved": True,
        "caption_policy": "Draft captions from reader_revision_captions_20261008.json; root finalizes published wording.",
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


def write_candidate(out: Path, stage_contracts: dict | None = None) -> dict:
    """Current catalogue with the revised captions, panels, mapping and selection pin."""
    refuse_protected(out)
    import reader_revision_20261008 as revision

    publication = json.loads(CURRENT_PUBLICATION.read_text())
    candidate = copy.deepcopy(publication)
    candidate.update({
        "version": "2026-10-08-revision-candidate",
        "design_plan": PLAN, "reviewer_revision_plan": PLAN,
        "source_kind": "Candidate caption/panel/estimand specification for root review; numbers refer to 8 October display labels",
        "supplementary_family_to_display": MAPPING,
        "render_selection_contract": {"path": relative(SELECTION), "sha256": sha(SELECTION),
                                      "loader": "scripts/manuscript/figures/render_selection_20261008.py"},
        "candidate_status": "STAGED; captions are drafts for root finalization",
    })
    for record in candidate["figures"]:
        key = record["key"]
        if key.startswith("supplementary"):
            record["display_number"] = MAPPING[record["scientific_family_id"]]
        if key not in EXTERNAL:
            continue
        record["caption"] = revision.CAPTIONS[key]
        record["caption_numbering"] = "display"
        record["renderer"] = RENDERER
        record["panels"] = revision.PANELS[key]
        record.pop("caption_editorial_override", None)
        contract = (stage_contracts or {}).get(key)
        sources = sorted(json.loads(Path(contract).read_text())["source_inputs"]) if contract else []
        record["sources"] = sources
        record["panel_source_contracts"] = {
            letter: {"source_contract": str(contract) if contract else None, "sources": sources,
                     "estimand": description}
            for letter, description in revision.PANELS[key].items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(candidate, indent=2, ensure_ascii=False) + "\n")
    return candidate


def render(publication_path: Path, destination: Path) -> dict:
    refuse_protected(destination)
    publication = json.loads(Path(publication_path).read_text())
    data, pins = selection.load_selection(publication, ROOT)
    destination = destination.resolve()
    stages = destination / "stage"
    results = {}
    for key, route in data["routes"].items():
        if route["mode"] != "external":
            continue
        stage = stages / key
        if stage.exists():
            shutil.rmtree(stage)
        args = [str(a) for a in selection.render_arguments(route, data, ROOT, stage)]
        subprocess.run([str(UV), "run", "--no-sync", "--quiet", str(PYTHON), str(HERE / route["renderer"]), *args],
                       check=True, cwd=ROOT)
        contract = stage / route["contract_file"]
        row = selection.normalize_record(json.loads(contract.read_text()), stage, route, pins)
        for suffix in (".png", ".svg"):
            target = destination / (route["display_key"] + suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage / (route["asset_stem"] + suffix), target)
            if sha(target) != sha(stage / (route["asset_stem"] + suffix)):
                raise ValueError(f"Asset changed while staging: {target}")
        proofs = destination / "proofs"
        proofs.mkdir(exist_ok=True)
        for proof in sorted((stage / "proofs").glob("*.png")):
            shutil.copy2(proof, proofs / proof.name)
        results[key] = {"display_key": route["display_key"], "contract": str(contract),
                        "png_sha256": row["sha256"], "svg_sha256": row["svg_sha256"],
                        "caption_words": len(row["caption"].split())}
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError("A reviewed selection source changed during rendering")
    manifest = {"publication_candidate": str(Path(publication_path).resolve()),
                "publication_candidate_sha256": sha(publication_path),
                "selection": str(SELECTION), "selection_sha256": sha(SELECTION),
                "rendered": results, "unchanged_canonical": data["unchanged_canonical_families"],
                "scientific_fits": 0, "canonical_writes": 0}
    (destination / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def render_portfolio(builder, destination, mains, supplements, publication_path) -> dict:
    """``framework_portfolio.render`` for an 8 October contract (via ``build_portfolio.py``).

    Changed families run their pinned renderer; Figure 4 and Supplementary Figure 5 run
    their unchanged base renderer; Figure 1 is drawn by ``build_portfolio.framework``.
    Assets install through ``framework_portfolio.install``, which checks every input and
    asset hash and the published caption, and records read-time provenance for the map.
    """
    from datetime import datetime, timezone

    import framework_portfolio as portfolio

    publication = json.loads(Path(publication_path).read_text())
    data, pins = selection.load_selection(publication, ROOT)
    destination = Path(destination).resolve()
    work = ROOT / ".scratchpad" / ("framework_portfolio_render_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    work.mkdir(parents=True)
    keys = [f"figure{n}" for n in mains] + [f"supplementary{n}" for n in supplements]
    base = [k for k in keys if k in ("figure4", "supplementary10")]
    for key in keys:
        route = data["routes"][key]
        if route["mode"] != "external":
            continue
        stage = work / key
        portfolio.run(route["renderer"], selection.render_arguments(route, data, ROOT, stage))
        contract = stage / route["contract_file"]
        row = selection.normalize_record(json.loads(contract.read_text()), stage, route, pins)
        portfolio.install(builder, row, contract, destination, key, route["display_key"])
        name = Path(route["display_key"]).name
        proofs = destination / "proofs_20261008"
        proofs.mkdir(parents=True, exist_ok=True)
        for kind in ("normal", "grayscale", "deuteranopia", "protanopia", "tritanopia"):
            source = stage / "proofs" / f"{route['asset_stem']}.{kind}.word-width.png"
            shutil.copy2(source, proofs / f"{name}.{kind}.word-width.png")
            if kind == "normal":
                shutil.copy2(source, destination / f"{route['display_key']}.word-width.png")
    if base:
        stage = work / "base_4"
        portfolio.run("framework_blood_bridge_time_20261006.py",
                      ["--out", stage, "--figures", *([4] if "figure4" in base else []),
                       *(["--supplementary4"] if "supplementary10" in base else [])])
        for key in base:
            contract = (stage / "figure4_contract.json" if key == "figure4"
                        else stage / "supplementary" / "figure_S4_contract.json")
            portfolio.install(builder, json.loads(contract.read_text()), contract, destination, key,
                              data["routes"][key]["display_key"])
    builder.INPUTS.update({relative(p): h for p, h in pins.items() if Path(p).is_relative_to(ROOT)})
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError("Reviewed render-selection source changed during rendering")
    record = {"mains": list(mains), "supplementary_families": list(supplements),
              "selection": publication["render_selection_contract"], "scientific_fit": False,
              "powerpoint_write": False, "figure1": "build_portfolio.framework" if "figure1" in keys else None}
    (work / "render_selection.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-selection", action="store_true")
    parser.add_argument("--write-candidate", type=Path)
    parser.add_argument("--stage-contracts", type=Path, help="render_manifest.json whose stage contracts supply sources")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--publication", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args(argv)
    if args.write_selection:
        data = write_selection()
        print(json.dumps({"selection": str(SELECTION), "sha256": sha(SELECTION), "routes": len(data["routes"])}))
    if args.write_candidate:
        contracts = None
        if args.stage_contracts:
            contracts = {k: v["contract"] for k, v in json.loads(args.stage_contracts.read_text())["rendered"].items()}
        write_candidate(args.write_candidate, contracts)
        print(json.dumps({"candidate": str(args.write_candidate), "sha256": sha(args.write_candidate)}))
    if args.render:
        if args.publication is None or args.destination is None:
            parser.error("--render needs --publication and --destination")
        manifest = render(args.publication, args.destination)
        print(json.dumps({k: v["display_key"] for k, v in manifest["rendered"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
