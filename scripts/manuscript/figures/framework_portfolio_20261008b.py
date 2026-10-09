"""Stage the 20261008b (meta-review) portfolio under its versioned selection and candidate catalogue.

Three steps, each explicit:
  --write-selection           pin the current renderer/runtime code and display sources
  --write-candidate OUT       derive a candidate publication catalogue from the current one
  --render --publication P --destination D
                              render every route into a staging destination

Rendering validates the selection against the candidate catalogue, runs each family's
pinned renderer in a subprocess (CPU only), adapts external records with the 7 October
record adapter and copies the verified assets to their display stems. Figure 1 is not
redrawn: its canonical render receives Word-width, greyscale and colour-vision proofs.
No path under the canonical figure folder, the manuscript folder, the Word master, the
workbook or any PowerPoint is written, and the 8 October selection, loader and
portfolio module are not modified, so the 8 October contract stays reproducible.
Promotion and wiring ``build_portfolio.py`` to this schema are separate root steps.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import portfolio_numbering_20261008b as numbering  # noqa: E402
import render_selection_20261008b as selection  # noqa: E402

UV = Path("/home/bic/joonh/.local/bin/uv")
PYTHON = ROOT / ".venv/bin/python"
SELECTION = HERE / "reader_revision_selection_20261008b.json"
CURRENT_PUBLICATION = HERE / "publication_contract.json"
PLAN = "docs/plans/2026-10-08-meta-review-framing.md"
RENDERER = "reader_revision_20261008b.py"
MAIN_MAPPING = numbering.MAIN_FAMILY_TO_DISPLAY
SUPPLEMENTARY_MAPPING = numbering.SUPPLEMENTARY_FAMILY_TO_DISPLAY
PROOFS_ONLY = {"figure1"}
CODE = [
    *[f"scripts/manuscript/figures/{name}" for name in (
        "reader_revision_20261008b.py", "reader_revision_captions_20261008b.json",
        "colour_dictionary_20261008b.json", "render_selection_20261008b.py",
        "portfolio_numbering_20261008b.py", "framework_portfolio_20261008b.py", "dispatch_20261008b.py",
        "framework_portfolio.py",
        "reader_revision_20261008.py", "render_selection_20261007.py", "portfolio_numbering.py",
        "portfolio_captions.py", "portfolio_sources.py", "style.py", "cvd_check.py", "empirical_views.py",
        "gene_interval_view_20261007.py", "reader_refinement_20261007.py", "clinical_anatomical_views_20261007.py",
        "reader_supplement_20261007.py", "six_figure_support_20261006.py", "biological_story_views.py",
        "build_portfolio.py", "temporal_blood_support_20261007.py", "framework_blood_bridge_time_20261006.py",
        "fig4_alt_c.py", *[f"legacy_20261003/fig{n}.py" for n in range(1, 7)])],
    "scripts/manuscript/figure_reference_order.py",
]
SOURCE_BUNDLES = {
    "original_reader": "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007",
    "clinical_f3": "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/clinical_f3",
    "temporal_s6": "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/temporal_s6",
}
SOURCE_FILES = {
    "base_sources": "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/base_sources.json",
    "reader_supplement_data": "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007/supplementary2.data.json",
    "figure1_canonical_png": "outputs/canonical/manuscript_figures/figure1.png",
    "rosmap_nested_predictions": "outputs/canonical/meta_review_20261008/rosmap_nested_predictions_display.json",
    "psychad_specificity": "outputs/canonical/meta_review_20261008/psychad_specificity.json",
    "hes4_intervals": "outputs/canonical/meta_review_20261008/hes4_partial_association_intervals.json",
    "gene_covariates_pairs21": "outputs/canonical/meta_review_20261008/gene_covariates/pairs21_original_vs_adjusted.csv",
    "assay_intervals": "outputs/canonical/meta_review_20261008/assay_correlation_intervals.json",
    "rna_identity_exclusions": "outputs/canonical/meta_review_20261008/rna_identity/rna_identity_exclusions.json",
    "loco_present_roster_power": "outputs/canonical/interpretability/loco_present_roster_power.json",
    "loco_reporting_table": "outputs/canonical/interpretability/loco_reporting_table.json",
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
    import reader_revision_20261008b as revision

    expected = selection.families(MAIN_MAPPING, SUPPLEMENTARY_MAPPING)
    routes = {}
    for key, display in expected.items():
        stem = revision.DISPLAY[key]
        assert Path(display).name == stem, (key, display, stem)
        routes[key] = {"family_key": key, "display_key": display,
                       "mode": "proofs" if key in PROOFS_ONLY else "external",
                       "renderer": RENDERER, "output_arg": "--output", "arguments": ["--route", key],
                       "contract_file": f"{stem}.contract.json", "caption_file": f"{stem}.caption.txt",
                       "asset_stem": stem}
    data = {
        "schema": selection.SCHEMA,
        "version": "2026-10-08b-meta-review-figure-specifications",
        "design_plan": PLAN,
        "main_family_to_display": MAIN_MAPPING,
        "supplementary_family_to_display": SUPPLEMENTARY_MAPPING,
        "routes": routes,
        "code_sha256": {name: sha(ROOT / name) for name in CODE},
        "source_bundles": {name: {"path": p, "manifest_sha256": sha(ROOT / p / "bundle_manifest.json")}
                           for name, p in SOURCE_BUNDLES.items()},
        "source_files": {name: {"path": p, "sha256": sha(ROOT / p)} for name, p in SOURCE_FILES.items()},
        "proofs_only_families": sorted(PROOFS_ONLY),
        "hooks_pinned_at_render_time": ["outputs/canonical/meta_review_20261008/seaad_zero_pathology.json",
                                        "outputs/canonical/meta_review_20261008/countmatched/zeroing_summary.json"],
        "scientific_fits": False, "new_intervals": False, "immutable_original_data_preserved": True,
        "caption_policy": "Draft captions from reader_revision_captions_20261008b.json; root finalizes published wording.",
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


def write_candidate(out: Path, stage_contracts: dict | None = None) -> dict:
    """Current catalogue with the revised captions, panels, both mappings and the selection pin."""
    refuse_protected(out)
    import reader_revision_20261008b as revision

    publication = json.loads(CURRENT_PUBLICATION.read_text())
    candidate = copy.deepcopy(publication)
    candidate.update({
        "version": "2026-10-08b-meta-review-candidate",
        "design_plan": PLAN, "reviewer_revision_plan": PLAN,
        "source_kind": "Candidate caption/panel/estimand specification for root review; numbers refer to 20261008b display labels",
        "main_family_to_display": MAIN_MAPPING,
        "supplementary_family_to_display": SUPPLEMENTARY_MAPPING,
        "render_selection_contract": {"path": relative(SELECTION), "sha256": sha(SELECTION),
                                      "loader": "scripts/manuscript/figures/render_selection_20261008b.py"},
        "colour_dictionary": {"path": relative(revision.DICTIONARY_PATH), "sha256": sha(revision.DICTIONARY_PATH)},
        "candidate_status": "STAGED; captions are drafts for root finalization",
    })
    # Main records are keyed by DISPLAY key (record "figure2" is the transport family), so every
    # consumer that reads a main record by its figure number (captions, the source map) gets
    # the figure that carries that number; ``family_key`` keeps the stable identity.
    # Supplementary records keep their family keys, as before, with display numbers.
    by_family = {r["key"]: r for r in publication["figures"]}
    mains = []
    for family_key, family_id in numbering.MAIN_FAMILIES.items():
        record = copy.deepcopy(by_family[family_key])
        display = MAIN_MAPPING[family_id]
        record.update({"key": f"figure{display}", "number": display, "display_number": display,
                       "family_key": family_key, "scientific_family_id": family_id})
        mains.append(record)
    supplements = [copy.deepcopy(r) for r in publication["figures"] if r["key"].startswith("supplementary")]
    candidate["figures"] = sorted(mains, key=lambda r: r["display_number"]) + supplements
    for record in candidate["figures"]:
        key = record.get("family_key", record["key"])
        if key.startswith("supplementary"):
            record["display_number"] = SUPPLEMENTARY_MAPPING[record["scientific_family_id"]]
        if key in PROOFS_ONLY:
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


def render(publication_path: Path, destination: Path, keys=None) -> dict:
    refuse_protected(destination)
    publication = json.loads(Path(publication_path).read_text())
    data, pins = selection.load_selection(publication, ROOT)
    destination = destination.resolve()
    stages = destination / "stage"
    results = {}
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", SCIPY_ARRAY_API="1", PYTHONPATH=str(ROOT))
    for key, route in data["routes"].items():
        if keys and key not in keys:
            continue
        stage = stages / key
        if stage.exists():
            shutil.rmtree(stage)
        args = [str(a) for a in selection.render_arguments(route, data, ROOT, stage)]
        subprocess.run([str(UV), "run", "--no-sync", "--quiet", str(PYTHON), str(HERE / route["renderer"]), *args],
                       check=True, cwd=ROOT, env=environment)
        contract = stage / route["contract_file"]
        name = Path(route["display_key"]).name
        proofs = destination / "proofs"
        proofs.mkdir(parents=True, exist_ok=True)
        for kind in ("normal", "grayscale", "deuteranopia", "protanopia", "tritanopia"):
            source = stage / "proofs" / f"{route['asset_stem']}.{kind}.word-width.png"
            shutil.copy2(source, proofs / f"{name}.{kind}.word-width.png")
        if route["mode"] == "proofs":
            results[key] = {"display_key": route["display_key"], "contract": str(contract), "mode": "proofs"}
            continue
        row = selection.normalize_record(json.loads(contract.read_text()), stage, route, pins)
        for suffix in (".png", ".svg"):
            target = destination / (route["display_key"] + suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage / (route["asset_stem"] + suffix), target)
            if sha(target) != sha(stage / (route["asset_stem"] + suffix)):
                raise ValueError(f"Asset changed while staging: {target}")
        shutil.copy2(proofs / f"{name}.normal.word-width.png", destination / f"{route['display_key']}.word-width.png")
        results[key] = {"display_key": route["display_key"], "contract": str(contract), "mode": "external",
                        "png_sha256": row["sha256"], "svg_sha256": row["svg_sha256"],
                        "caption_words": len(row["caption"].split())}
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError("A reviewed selection source changed during rendering")
    manifest = {"publication_candidate": str(Path(publication_path).resolve()),
                "publication_candidate_sha256": sha(publication_path),
                "selection": str(SELECTION), "selection_sha256": sha(SELECTION),
                "rendered": results, "proofs_only": sorted(PROOFS_ONLY),
                "scientific_fits": 0, "canonical_writes": 0}
    (destination / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def render_portfolio(builder, destination, mains, supplements, publication_path) -> dict:
    """``framework_portfolio.render`` for a 20261008b contract (via ``build_portfolio.py``).

    ``mains`` are display numbers (Figure 1 is drawn by ``build_portfolio.framework``);
    ``supplements`` are family numbers, as ``build_portfolio`` passes them. Each selected
    family runs its pinned renderer and installs through ``framework_portfolio.install``
    under the record that carries its display number; Word-width proofs go to
    ``proofs_20261008b``.
    """
    from datetime import datetime, timezone

    import framework_portfolio as portfolio

    publication = json.loads(Path(publication_path).read_text())
    data, pins = selection.load_selection(publication, ROOT)
    destination = Path(destination).resolve()
    work = ROOT / ".scratchpad" / ("framework_portfolio_render_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    work.mkdir(parents=True)
    by_display = {route["display_key"]: key for key, route in data["routes"].items()}
    keys = [by_display[f"figure{n}"] for n in mains if n != 1] + [f"supplementary{n}" for n in supplements]
    for key in keys:
        route = data["routes"][key]
        if route["mode"] != "external":
            continue
        stage = work / key
        portfolio.run(route["renderer"], selection.render_arguments(route, data, ROOT, stage))
        contract = stage / route["contract_file"]
        row = selection.normalize_record(json.loads(contract.read_text()), stage, route, pins)
        record_key = Path(route["display_key"]).name if key.startswith("figure") else key
        portfolio.install(builder, row, contract, destination, record_key, route["display_key"])
        name = Path(route["display_key"]).name
        proofs = destination / "proofs_20261008b"
        proofs.mkdir(parents=True, exist_ok=True)
        for kind in ("normal", "grayscale", "deuteranopia", "protanopia", "tritanopia"):
            source = stage / "proofs" / f"{route['asset_stem']}.{kind}.word-width.png"
            shutil.copy2(source, proofs / f"{name}.{kind}.word-width.png")
            if kind == "normal":
                shutil.copy2(source, destination / f"{route['display_key']}.word-width.png")
    builder.INPUTS.update({relative(p): h for p, h in pins.items() if Path(p).is_relative_to(ROOT)})
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError("Reviewed render-selection source changed during rendering")
    record = {"mains": list(mains), "supplementary_families": list(supplements), "family_keys": keys,
              "selection": publication["render_selection_contract"], "scientific_fit": False,
              "powerpoint_write": False}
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
    parser.add_argument("--keys", nargs="*", help="family keys to render (default: all)")
    args = parser.parse_args(argv)
    if args.write_selection:
        data = write_selection()
        print(json.dumps({"selection": str(SELECTION), "sha256": sha(SELECTION), "routes": len(data["routes"])}))
    if args.write_candidate:
        contracts = None
        if args.stage_contracts:
            contracts = {k: v["contract"] for k, v in json.loads(args.stage_contracts.read_text())["rendered"].items()
                         if v.get("mode") == "external"}
        write_candidate(args.write_candidate, contracts)
        print(json.dumps({"candidate": str(args.write_candidate), "sha256": sha(args.write_candidate)}))
    if args.render:
        if args.publication is None or args.destination is None:
            parser.error("--render needs --publication and --destination")
        manifest = render(args.publication, args.destination, args.keys)
        print(json.dumps({k: v["display_key"] for k, v in manifest["rendered"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
