"""Promote the staged 9 October review-cycle plates (Figures 2 to 6, Supplementary 1 to 6).

Three steps, each explicit:

    python scripts/audit/promote_figures_20261009.py --write-selection   # pin the 9 October renderer
    python scripts/audit/promote_figures_20261009.py --write-manifest    # hash every staged file and pin
    python scripts/audit/promote_figures_20261009.py --dry-run           # every check, no write
    python scripts/audit/promote_figures_20261009.py --apply

``--write-selection`` derives ``reader_revision_selection_20261009.json`` from the 8 October (b)
selection: same schema (v3), mappings, routes, bundles and pins, with every external route
renamed to ``reader_revision_20261009.py`` and that renderer, its caption file, its colour
dictionary and its three added display sources pinned. The live loader
(``render_selection_20261008b.load_selection``) and the build path
(``framework_portfolio_20261008b.render_portfolio``) then re-render exactly the promoted plates;
no dispatch code changes. Figure 1 keeps its proofs-only route.

``--apply`` order: verify every pin; archive every canonical file about to be replaced, the live
contract and the source map, with hashes, to ``archive_20261009/``; copy the staged PNG/SVG,
Word-width renders, proofs (into ``proofs_20261008b/``, where the build path writes them), stage
contracts and display data; write the new contract (version ``2026-10-09-review-cycle``) and the
refreshed ``panel_caption_source_map.json``; reload both through the ordinary loaders.

Captions: each promoted record's caption is the renderer's caption, which is the 8 October (b)
published caption (every earlier editorial override folded in) with the reviewed 9 October spans of
``caption_edits.json``. The renderer now emits the published text, so the record carries no
``caption_editorial_override``; the superseded override's hashes and reason, the previous published
hash and the applied spans are kept under ``caption_revision_20261009``. The Figure 3 spans of
``caption_edits_requires_table_T3.json`` are not applied: they cite a Table S2 column (the five-run
detectable-drop mean) that the workbook does not yet carry. Figure 1's record is unchanged.

Single-figure follow-ups (after the promotion above, against the live 9 October contract):

    python scripts/audit/promote_figures_20261009.py --followup NAME --write-manifest
    python scripts/audit/promote_figures_20261009.py --followup NAME --dry-run
    python scripts/audit/promote_figures_20261009.py --followup NAME --apply

``FOLLOWUPS[NAME]`` names one route, its caption span file and the reason. The route is staged in
``staging_NAME/`` (the first promotion's staging stays as it was promoted) and archived to
``archive_20261009_NAME/`` with the live contract and source map. The renderer's captions must be
the live contract's captions with exactly that span file applied, so every other caption is
unchanged; every other contract record must be unchanged. The contract keeps version
``2026-10-09-review-cycle`` and records the follow-up under ``promotion.followups`` and on the
record under ``followups_20261009``. Run ``--write-selection`` first when the renderer, captions or
a pinned display source changed.

The script never renders, fits or edits the Word master, workbook or PowerPoint.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(FIGURES))
sys.path.insert(1, str(ROOT))

import dispatch_20261008b as dispatch  # noqa: E402
import portfolio_numbering as numbering  # noqa: E402
import portfolio_numbering_20261008b as numbering_b  # noqa: E402
import render_selection_20261008b as selection_v3  # noqa: E402

REVIEW = ROOT / "outputs/canonical/review_cycle_20261009/figures"
STAGE = REVIEW / "staging"
EDITS = REVIEW / "caption_edits.json"
EDITS_T3 = REVIEW / "caption_edits_requires_table_T3.json"
MANIFEST = REVIEW / "promotion_manifest_20261009.json"
CANON = ROOT / "outputs/canonical/manuscript_figures"
ARCHIVE = CANON / "archive_20261009"
PROOF_DIR = CANON / "proofs_20261008b"  # framework_portfolio_20261008b.render_portfolio writes here
CONTRACT_DIR = CANON / "framework_display/source_contracts/reader_revision_20261009"
PUBLICATION = FIGURES / "publication_contract.json"
SOURCE_MAP = CANON / "panel_caption_source_map.json"
SELECTION_B = FIGURES / "reader_revision_selection_20261008b.json"
SELECTION = FIGURES / "reader_revision_selection_20261009.json"
RENDERER = "reader_revision_20261009.py"
CAPTIONS = FIGURES / "reader_revision_captions_20261009.json"
DICTIONARY = FIGURES / "colour_dictionary_20261009.json"
REVIEW_BASIS = "docs/reviews/review_20261008_round3/verified_figures_tables_refs.md"
PROOF_KINDS = ("normal", "grayscale", "deuteranopia", "protanopia", "tritanopia")
PREVIOUS_VERSION = "2026-10-08b-meta-review"
VERSION = "2026-10-09-review-cycle"
CAP = 260

FOLLOWUPS = {
    "fig4_donor_intervals": {
        "route": "figure4",
        "spans": REVIEW / "caption_edits_fig4_donor_intervals.json",
        "reason": ("Figure 4B's intervals become the donor-level 95% intervals (fold-and-donor cluster "
                   "bootstrap, 2,000 draws) of outputs/canonical/review_cycle_20261009/readouts/"
                   "r6_fig4b_donor_intervals.json, which the text quotes; diamonds, fold means and the "
                   "other panels are unchanged."),
    },
}


def followup_paths(name: str) -> dict:
    if name not in FOLLOWUPS:
        raise ValueError(f"Unknown follow-up: {name}")
    return {"stage": REVIEW / f"staging_{name}", "manifest": REVIEW / f"promotion_manifest_20261009_{name}.json",
            "archive": CANON / f"archive_20261009_{name}"}


def sha(path) -> str | None:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rel(path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def absolute(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def renderer():
    import reader_revision_20261009 as revision

    return revision


def contract_key(route: str) -> str:
    return renderer().CONTRACT_KEY[route]


# ----------------------------------------------------------------------------- selection
def write_selection() -> dict:
    """The 8 October (b) selection with the 9 October renderer on every external route."""
    old_bytes = SELECTION_B.read_bytes()
    old = json.loads(old_bytes)
    selection_v3.load_selection({"main_family_to_display": old["main_family_to_display"],
                                 "supplementary_family_to_display": old["supplementary_family_to_display"],
                                 "render_selection_contract": {"path": rel(SELECTION_B),
                                                               "sha256": text_sha_bytes(old_bytes)}}, ROOT)
    revision = renderer()
    new = copy.deepcopy(old)
    new.update({
        "version": "2026-10-09-review-cycle-figure-specifications",
        "review_basis": REVIEW_BASIS,
        "supersedes": {"path": rel(SELECTION_B), "sha256": text_sha_bytes(old_bytes)},
        "caption_policy": ("Captions from reader_revision_captions_20261009.json: the 8 October (b) published "
                           "captions with the reviewed 9 October spans, then each promoted follow-up's spans "
                           "(FOLLOWUPS in promote_figures_20261009.py); the renderer emits the published text."),
    })
    for key, route in new["routes"].items():
        if route["mode"] == "external":
            if key not in revision.ROUTES:
                raise ValueError(f"The 9 October renderer has no route for {key}")
            route["renderer"] = RENDERER
    code = dict(new["code_sha256"])
    for name in (RENDERER, CAPTIONS.name, DICTIONARY.name):
        code[f"scripts/manuscript/figures/{name}"] = None
    new["code_sha256"] = {relative: sha(ROOT / relative) for relative in sorted(code)}
    sources = dict(new["source_files"])
    for name, path, digest in (("reference_readouts", revision.REFERENCE_READOUTS, revision.REFERENCE_READOUTS_SHA256),
                               ("component_markers", revision.COMPONENT_MARKERS, revision.COMPONENT_MARKERS_SHA256),
                               ("two_stage_cognition_plus_omics", revision.TWO_STAGE, revision.TWO_STAGE_SHA256),
                               ("fig4b_donor_intervals", revision.DONOR_INTERVALS, revision.DONOR_INTERVALS_SHA256)):
        if sha(path) != digest:
            raise ValueError(f"Display source differs from the renderer's pin: {rel(path)}")
        sources[name] = {"path": rel(path), "sha256": digest}
    new["source_files"] = sources
    data = (json.dumps(new, indent=2, ensure_ascii=False) + "\n").encode()
    SELECTION.write_bytes(data)
    selection_v3.load_selection({"main_family_to_display": new["main_family_to_display"],
                                 "supplementary_family_to_display": new["supplementary_family_to_display"],
                                 "render_selection_contract": {"path": rel(SELECTION), "sha256": sha(SELECTION)}},
                                ROOT)
    return new


def text_sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------- manifest
def route_files(route_key: str, display_key: str, stage: Path = STAGE) -> list[dict]:
    stem = Path(display_key).name
    files = [("png", stage / f"{stem}.png", CANON / f"{display_key}.png"),
             ("svg", stage / f"{stem}.svg", CANON / f"{display_key}.svg"),
             ("word_width_proof", stage / "proofs" / f"{stem}.normal.word-width.png",
              CANON / f"{display_key}.word-width.png"),
             *[(f"proof_{kind}", stage / "proofs" / f"{stem}.{kind}.word-width.png",
                PROOF_DIR / f"{stem}.{kind}.word-width.png") for kind in PROOF_KINDS],
             ("stage_contract", stage / f"{stem}.contract.json", CONTRACT_DIR / f"{route_key}_source_contract.json"),
             ("display_data", stage / f"{stem}.data.json", CONTRACT_DIR / f"{route_key}.data.json")]
    return [{"role": role, "source": rel(source), "source_sha256": sha(source),
             "target": rel(target), "target_sha256_at_staging": sha(target)} for role, source, target in files]


def write_manifest() -> dict:
    selection = json.loads(SELECTION.read_text())
    keys = selection_v3.families(selection["main_family_to_display"], selection["supplementary_family_to_display"])
    routes = {}
    for key, route in selection["routes"].items():
        if route["mode"] != "external":
            continue
        files = route_files(key, keys[key])
        missing = [f["source"] for f in files if f["source_sha256"] is None]
        if missing:
            raise ValueError(f"Staged files missing for {key}: {missing}")
        routes[key] = {"display_key": keys[key], "contract_key": contract_key(key), "files": files}
    pins = {"publication_contract": PUBLICATION, "panel_caption_source_map": SOURCE_MAP,
            "selection_20261009": SELECTION, "selection_20261008b": SELECTION_B,
            "renderer": FIGURES / RENDERER, "finalized_captions": CAPTIONS, "colour_dictionary": DICTIONARY,
            "caption_edits": EDITS, "caption_edits_requires_table_T3": EDITS_T3}
    manifest = {
        "schema": "figure-promotion-manifest-v2", "version": VERSION, "previous_version": PREVIOUS_VERSION,
        "main_family_to_display": selection["main_family_to_display"],
        "supplementary_family_to_display": selection["supplementary_family_to_display"], "routes": routes,
        "pins": {name: {"path": rel(path), "sha256": sha(path)} for name, path in pins.items()},
        "archive": rel(ARCHIVE), "scientific_fits": 0,
        "not_applied": {"caption_edits_requires_table_T3": "Table S2 does not yet carry the five-run "
                        "detectable-drop mean these Figure 3 spans cite"},
    }
    if any(pin["sha256"] is None for pin in manifest["pins"].values()):
        raise ValueError(f"Pinned file missing: {[n for n, p in manifest['pins'].items() if p['sha256'] is None]}")
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ----------------------------------------------------------------------------- checks
def check_files(manifest: dict) -> list[str]:
    """Every staged source must match; every canonical target must be as it was at staging."""
    log = []
    for key, route in manifest["routes"].items():
        for item in route["files"]:
            found = sha(absolute(item["source"]))
            if found != item["source_sha256"]:
                raise ValueError(f"Staged asset changed since manifest: {item['source']}")
            target = sha(absolute(item["target"]))
            if target != item["target_sha256_at_staging"]:
                raise ValueError(f"Canonical target changed since staging: {item['target']}")
            log.append(f"CHECK {key} {item['role']}: {item['source']} {found[:12]} -> {item['target']} "
                       f"(now {(target or 'absent')[:12]})")
    for name, pin in manifest["pins"].items():
        if sha(absolute(pin["path"])) != pin["sha256"]:
            raise ValueError(f"Pinned file changed since manifest: {name} {pin['path']}")
        log.append(f"CHECK pin {name}: {pin['path']} {pin['sha256'][:12]}")
    return log


def check_selection(manifest: dict, subset: bool = False) -> list[str]:
    selection = json.loads(SELECTION.read_text())
    publication = {"main_family_to_display": manifest["main_family_to_display"],
                   "supplementary_family_to_display": manifest["supplementary_family_to_display"],
                   "render_selection_contract": {"path": rel(SELECTION), "sha256": sha(SELECTION)}}
    selection_v3.load_selection(publication, ROOT)  # every code, source and bundle pin
    external = {k for k, r in selection["routes"].items() if r["mode"] == "external"}
    routes_match = set(manifest["routes"]) <= external if subset else external == set(manifest["routes"])
    if not routes_match or any(selection["routes"][k]["renderer"] != RENDERER for k in external):
        raise ValueError("Selection routes differ from the staged routes or name another renderer")
    for name in (RENDERER, CAPTIONS.name, DICTIONARY.name):
        if selection["code_sha256"].get(f"scripts/manuscript/figures/{name}") != sha(FIGURES / name):
            raise ValueError(f"Selection does not pin the current {name}")
    return [f"CHECK selection {sha(SELECTION)[:12]}: every code, source and bundle pin holds; "
            f"{len(external)} external routes render through {RENDERER}"]


def check_contracts(manifest: dict, captions: dict, stage: Path = STAGE) -> list[str]:
    """Each staged record ran the pinned renderer and carries the renderer's caption."""
    renderer_sha = manifest["pins"]["renderer"]["sha256"]
    log = []
    for key, route in manifest["routes"].items():
        files = {f["role"]: f for f in route["files"]}
        contract = json.loads(absolute(files["stage_contract"]["source"]).read_text())
        if contract["renderer_sha256"] != renderer_sha or contract["revision"] != "20261009":
            raise ValueError(f"Staged record was not rendered by the pinned renderer: {key}")
        if contract["captions_sha256"] != manifest["pins"]["finalized_captions"]["sha256"]:
            raise ValueError(f"Staged record used another caption file: {key}")
        if contract["caption"] != captions[key]:
            raise ValueError(f"Staged caption differs from the renderer's caption file: {key}")
        stem = Path(route["display_key"]).name
        caption_txt = (stage / f"{stem}.caption.txt").read_text().rstrip("\n")
        if caption_txt != captions[key]:
            raise ValueError(f"Staged caption file differs from the renderer's caption: {key}")
        for role, field in (("png", "sha256"), ("svg", "svg_sha256"), ("display_data", "data_sha256")):
            if contract[field] != files[role]["source_sha256"]:
                raise ValueError(f"Staged record names another {role}: {key}")
        if contract["population_colour_audit"] != "PASS" or contract["scientific_fits"] != 0:
            raise ValueError(f"Staged record failed a gate: {key}")
        log.append(f"CHECK record {key}: renderer {renderer_sha[:12]}, caption and assets bound")
    return log


def check_captions(manifest: dict, captions: dict, current: dict) -> list[str]:
    """Renderer caption = current published caption + the reviewed spans; the caption contract holds."""
    revision = renderer()
    edits = json.loads(EDITS.read_text())
    derived = revision.staged_captions(current, edits)
    if derived != captions:
        raise ValueError("The renderer's caption file is not the published captions with the reviewed spans")
    records = {r["key"]: r for r in current["figures"]}
    family_ids = numbering.SUPPLEMENTARY_FAMILIES
    log = []
    for key, route in manifest["routes"].items():
        caption = captions[key]
        if key.startswith("figure"):
            prefix = f"Figure {manifest['main_family_to_display'][numbering_b.MAIN_FAMILIES[key]]} |"
        else:
            number = manifest["supplementary_family_to_display"][family_ids[int(key.removeprefix('supplementary'))]]
            prefix = f"Supplementary Figure {number} |"
        if not caption.startswith(prefix) or len(caption.split()) > CAP or "—" in caption:
            raise ValueError(f"Caption breaks the caption contract: {key}")
        svg = absolute(next(f for f in route["files"] if f["role"] == "svg")["source"]).read_text()
        if prefix in svg:
            raise ValueError(f"Caption text is drawn on the plate: {key}")
        spans = edits.get(route["contract_key"], [])
        before = records[route["contract_key"]]["caption"]
        log.append(f"CHECK caption {key} -> {route['contract_key']}: '{prefix}' {len(before.split())} -> "
                   f"{len(caption.split())} words, {len(spans)} reviewed spans")
    t3 = json.loads(EDITS_T3.read_text())
    for key, spans in t3.items():
        if any(new in captions[next(r for r, c in revision.CONTRACT_KEY.items() if c == key)] for _old, new in spans):
            raise ValueError("A Table S2-dependent Figure 3 span is in the caption before the table carries it")
    log.append(f"CHECK not applied: {len(sum(t3.values(), []))} Figure 3 spans wait for Table S2's five-run mean")
    return log


def check_previous_contracts() -> list[str]:
    """The live contract is the 8 October (b) one and loads; the 8 and 7 October copies hold."""
    import run_frozen_20261007 as frozen

    current = json.loads(PUBLICATION.read_text())
    if current.get("version") != PREVIOUS_VERSION or dispatch.selection_schema(current, ROOT) != dispatch.V3_SCHEMA:
        raise ValueError("The live publication contract is not the 8 October (b) contract")
    _data, pins = selection_v3.load_selection(current, ROOT)
    archived_8 = CANON / "archive_20261008b/publication_contract.json"
    _data, pins_8 = dispatch.load_selection_v2_live(json.loads(archived_8.read_text()), ROOT)
    frozen.frozen_manifest()
    return [f"CHECK 8 October (b): live contract loads through the v3 loader ({len(pins)} pins); archived "
            "byte-identical before the new contract is written",
            f"CHECK 8 October: archived contract loads through the live v2 loader ({len(pins_8)} pins)",
            "CHECK 7 October: frozen copy holds (run_frozen_20261007.py)"]


# ----------------------------------------------------------------------------- derived writes
def new_publication(manifest: dict, captions: dict, current: dict) -> dict:
    publication = copy.deepcopy(current)
    edits = json.loads(EDITS.read_text())
    publication.update({
        "version": VERSION,
        "render_selection_contract": {"path": rel(SELECTION), "sha256": sha(SELECTION),
                                      "loader": rel(FIGURES / "render_selection_20261008b.py")},
        "colour_dictionary": {"path": rel(DICTIONARY), "sha256": sha(DICTIONARY)},
        "review_cycle_20261009": True,
        "review_cycle_basis": REVIEW_BASIS,
        "promotion": {"script": rel(Path(__file__)), "manifest": rel(MANIFEST), "archive": rel(ARCHIVE),
                      "previous_publication_sha256": manifest["pins"]["publication_contract"]["sha256"],
                      "previous_version": PREVIOUS_VERSION},
    })
    by_contract = {route["contract_key"]: (key, route) for key, route in manifest["routes"].items()}
    for record in publication["figures"]:
        if record["key"] not in by_contract:
            continue  # Figure 1: author-owned, unchanged
        route_key, route = by_contract[record["key"]]
        files = {f["role"]: f for f in route["files"]}
        stage = json.loads(absolute(files["stage_contract"]["source"]).read_text())
        if set(stage["panels"]) != set(record["panels"]) or set(stage["panels"]) != set(record["panel_source_contracts"]):
            raise ValueError(f"Staged panel letters differ from the contract record: {record['key']}")
        record["panels"] = stage["panels"]  # S1B and S2D describe their new marks
        contract, data = files["stage_contract"]["target"], files["display_data"]["target"]
        previous = record["caption"]
        superseded = record.pop("caption_editorial_override", None)
        record["caption"] = captions[route_key]
        record["caption_numbering"] = "display"
        record["renderer"] = RENDERER
        record["caption_revision_20261009"] = {
            "previous_published_sha256": text_sha(previous),
            "published_sha256": text_sha(record["caption"]),
            "spans": edits.get(record["key"], []),
            "spans_file": {"path": rel(EDITS), "sha256": sha(EDITS)},
            "reason": ("Review cycle of 9 October 2026 (" + REVIEW_BASIS + "): figure fixes re-rendered from saved "
                       "artifacts; the caption decodes the new marks. The renderer emits this published text."),
            "superseded_editorial_override": None if superseded is None else {
                "source_text_sha256": superseded["source_text_sha256"],
                "published_text_sha256": superseded["published_text_sha256"], "reason": superseded["reason"]},
        }
        if superseded is not None and superseded["published_text"] != previous:
            raise ValueError(f"Published caption differs from its override record: {record['key']}")
        record["sources"] = sorted({contract, data})
        for panel in record["panel_source_contracts"].values():
            panel["source_contract"] = contract
            panel["display_data"] = data
            panel["sources"] = record["sources"]
        for letter, description in stage["panels"].items():
            record["panel_source_contracts"][letter]["estimand"] = description
    if any("review_cycle_20261009/figures/staging" in json.dumps(r) for r in publication["figures"]):
        raise ValueError("A publication record still points into the staging folder")
    records = {r["key"]: r for r in publication["figures"]}
    required = {f"figure{n}" for n in range(1, 7)} | {f"supplementary{n}" for n in numbering.SUPPLEMENTARY_FAMILIES}
    if set(records) != required or publication.get("caption_limit") != CAP or publication.get("max_supplementary_figures") != 6:
        raise ValueError("New publication contract breaks the portfolio requirements")
    if records["figure1"] != {r["key"]: r for r in current["figures"]}["figure1"]:
        raise ValueError("Figure 1's record changed")
    for key, record in records.items():
        if len(record["caption"].split()) > CAP:
            raise ValueError(f"Caption exceeds {CAP} words: {key}")
        if key.startswith("supplementary"):
            expected = manifest["supplementary_family_to_display"][record["scientific_family_id"]]
            prefix = f"Supplementary Figure {expected} |"
        else:
            expected = manifest["main_family_to_display"][numbering_b.MAIN_FAMILIES[record.get("family_key", key)]]
            prefix = f"Figure {expected} |"
            if key != f"figure{expected}":
                raise ValueError(f"Main record is not keyed by its display number: {key}")
        if record["display_number"] != expected or not record["caption"].startswith(prefix):
            raise ValueError(f"Display number disagrees with the mapping: {key}")
    return publication


def source_map(publication: dict, previous: dict, manifest: dict, resolve, overrides=None) -> dict:
    """``portfolio_captions.write_map`` semantics, as in the 8 October (b) promotion."""
    from PIL import Image

    mapping = publication["supplementary_family_to_display"]
    families_ = numbering.SUPPLEMENTARY_FAMILIES
    records = {r["key"]: r for r in publication["figures"]}
    hashes = set(previous.get("source_sha256", {})) | {rel(PUBLICATION)}
    provenance = dict(previous.get("render_provenance", {}))
    history = list(previous.get("render_history", []))
    for route_key, route in manifest["routes"].items():
        stem = route["display_key"]
        old = provenance.get(stem)
        if old is not None and not any(h.get("stem_at_render") == stem and h.get("read_record") == old for h in history):
            history.append({"stem_at_render": stem, "read_record": old})
        files = {f["role"]: f for f in route["files"]}
        provenance[stem] = {
            "stem_at_render": stem, "family_key": route_key, "promotion": VERSION,
            "source_contract": files["stage_contract"]["target"],
            "staged_asset_sha256": {f["source"]: f["source_sha256"] for f in route["files"]},
            "copied_asset_sha256": {f["target"]: f["source_sha256"] for f in route["files"]},
            "published_caption": records[route["contract_key"]]["caption"], "scientific_fit": False,
            "powerpoint_write": False,
        }
        history.append({"stem_at_render": stem, "read_record": provenance[stem]})

    def entry(number, supplementary=False):
        key = f"supplementary{number}" if supplementary else f"figure{number}"
        record = records[key]
        display = mapping[families_[number]] if supplementary else number
        stem = f"supplementary/figure_S{display}" if supplementary else key
        png, svg = CANON / f"{stem}.png", CANON / f"{stem}.svg"
        obj = {**record, "number": display, "label": f"S{display}" if supplementary else str(display),
               "path": rel(png), "svg_path": rel(svg), "embedding_width_inches": 6.5, "source_provenance_key": stem,
               "proofs": {kind: rel(PROOF_DIR / f"{Path(stem).name}.{kind}.word-width.png") for kind in PROOF_KINDS}}
        if supplementary:
            obj.update(family_number=number, family_id=families_[number])
        hashes.update(record["sources"])
        with Image.open(resolve(png)) as image:
            dpi = image.info.get("dpi")
            if not dpi or min(dpi) <= 0:
                raise ValueError(f"Figure PNG lacks physical-size DPI metadata: {png}")
            obj.update(pixels=list(image.size), width_inches=image.width / dpi[0], height_inches=image.height / dpi[1])
        obj["sha256"], obj["svg_sha256"] = sha(resolve(png)), sha(resolve(svg))
        return obj

    main = [entry(n) for n in range(1, 7)]
    supplementary = [entry(n, True) for n in sorted(families_, key=lambda n: mapping[families_[n]])]
    overrides = overrides or {}

    def digest(name):
        return overrides.get(rel(absolute(name))) or sha(resolve(absolute(name)))

    missing = [name for name in hashes if digest(name) is None]
    if missing:
        raise ValueError(f"Source-map inputs missing: {missing[:5]}")
    return {
        **previous,
        "status": "20261009 review-cycle portfolio; promoted from hash-verified staged assets",
        "main": main, "supplementary": supplementary,
        "main_family_to_number": publication["main_family_to_display"],
        "supplementary_family_to_number": mapping,
        "supplementary_family_number_map": {str(n): mapping[families_[n]] for n in families_},
        "source_contract_catalog": {f"{r['key']}{panel}": contract for r in publication["figures"]
                                    for panel, contract in r["panel_source_contracts"].items()},
        "active_design_plan": publication["design_plan"],
        "colour_dictionary": rel(DICTIONARY),
        "source_sha256": {name: digest(name) for name in sorted(hashes)},
        "render_provenance": provenance, "render_history": history,
    }


# ----------------------------------------------------------------------------- single-figure follow-ups
def write_followup_manifest(name: str) -> dict:
    followup, paths = FOLLOWUPS[name], followup_paths(name)
    selection = json.loads(SELECTION.read_text())
    keys = selection_v3.families(selection["main_family_to_display"], selection["supplementary_family_to_display"])
    route = followup["route"]
    if selection["routes"][route]["mode"] != "external":
        raise ValueError(f"{route} is not an external route")
    files = route_files(route, keys[route], paths["stage"])
    missing = [f["source"] for f in files if f["source_sha256"] is None]
    if missing:
        raise ValueError(f"Staged files missing for {route}: {missing}")
    pins = {"publication_contract": PUBLICATION, "panel_caption_source_map": SOURCE_MAP,
            "selection_20261009": SELECTION, "renderer": FIGURES / RENDERER, "finalized_captions": CAPTIONS,
            "colour_dictionary": DICTIONARY, "followup_spans": followup["spans"]}
    manifest = {
        "schema": "figure-promotion-followup-manifest-v1", "version": VERSION, "followup": name,
        "reason": followup["reason"],
        "main_family_to_display": selection["main_family_to_display"],
        "supplementary_family_to_display": selection["supplementary_family_to_display"],
        "routes": {route: {"display_key": keys[route], "contract_key": contract_key(route), "files": files}},
        "pins": {key: {"path": rel(path), "sha256": sha(path)} for key, path in pins.items()},
        "stage": rel(paths["stage"]), "archive": rel(paths["archive"]), "scientific_fits": 0,
    }
    if any(pin["sha256"] is None for pin in manifest["pins"].values()):
        raise ValueError(f"Pinned file missing: {[n for n, p in manifest['pins'].items() if p['sha256'] is None]}")
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_followup_captions(manifest: dict, captions: dict, current: dict) -> list[str]:
    """Renderer captions = live contract captions + this follow-up's spans; nothing else moves."""
    revision = renderer()
    spans = json.loads(absolute(manifest["pins"]["followup_spans"]["path"]).read_text())
    (route_key, route), = manifest["routes"].items()
    if set(spans) != {route["contract_key"]}:
        raise ValueError(f"Follow-up spans name records other than {route['contract_key']}: {sorted(spans)}")
    if revision.staged_captions(current, spans) != captions:
        raise ValueError("The renderer's captions are not the live captions with this follow-up's spans")
    caption = captions[route_key]
    prefix = f"Figure {manifest['main_family_to_display'][numbering_b.MAIN_FAMILIES[route_key]]} |"
    if not caption.startswith(prefix) or len(caption.split()) > CAP or "—" in caption:
        raise ValueError(f"Caption breaks the caption contract: {route_key}")
    svg = absolute(next(f for f in route["files"] if f["role"] == "svg")["source"]).read_text()
    if prefix in svg:
        raise ValueError(f"Caption text is drawn on the plate: {route_key}")
    before = {r["key"]: r for r in current["figures"]}[route["contract_key"]]["caption"]
    return [f"CHECK caption {route_key} -> {route['contract_key']}: {len(before.split())} -> "
            f"{len(caption.split())} words, {len(spans[route['contract_key']])} follow-up spans; "
            f"{len(captions) - 1} other captions equal the live contract"]


def followup_publication(manifest: dict, captions: dict, current: dict) -> dict:
    name = manifest["followup"]
    (route_key, route), = manifest["routes"].items()
    spans_pin = manifest["pins"]["followup_spans"]
    spans = json.loads(absolute(spans_pin["path"]).read_text())
    publication = copy.deepcopy(current)
    publication["render_selection_contract"] = {"path": rel(SELECTION), "sha256": sha(SELECTION),
                                                "loader": rel(FIGURES / "render_selection_20261008b.py")}
    publication["promotion"].setdefault("followups", []).append({
        "name": name, "route": route_key, "contract_key": route["contract_key"], "script": rel(Path(__file__)),
        "manifest": rel(followup_paths(name)["manifest"]), "archive": manifest["archive"],
        "previous_publication_sha256": manifest["pins"]["publication_contract"]["sha256"],
        "reason": manifest["reason"]})
    record = next(r for r in publication["figures"] if r["key"] == route["contract_key"])
    files = {f["role"]: f for f in route["files"]}
    stage = json.loads(absolute(files["stage_contract"]["source"]).read_text())
    if set(stage["panels"]) != set(record["panels"]) or set(stage["panels"]) != set(record["panel_source_contracts"]):
        raise ValueError(f"Staged panel letters differ from the contract record: {record['key']}")
    previous = record["caption"]
    record["panels"] = stage["panels"]
    record["caption"] = captions[route_key]
    record.setdefault("followups_20261009", []).append({
        "name": name, "previous_published_sha256": text_sha(previous),
        "published_sha256": text_sha(record["caption"]), "spans": spans[record["key"]],
        "spans_file": {"path": spans_pin["path"], "sha256": spans_pin["sha256"]}, "reason": manifest["reason"]})
    contract, data = files["stage_contract"]["target"], files["display_data"]["target"]
    record["sources"] = sorted({contract, data})
    for panel in record["panel_source_contracts"].values():
        panel["source_contract"], panel["display_data"], panel["sources"] = contract, data, record["sources"]
    for letter, description in stage["panels"].items():
        record["panel_source_contracts"][letter]["estimand"] = description
    if any("review_cycle_20261009/figures/staging" in json.dumps(r) for r in publication["figures"]):
        raise ValueError("A publication record points into a staging folder")
    before = {r["key"]: r for r in current["figures"]}
    for other in publication["figures"]:
        if other["key"] != record["key"] and other != before[other["key"]]:
            raise ValueError(f"A record outside the follow-up changed: {other['key']}")
    if len(record["caption"].split()) > CAP or record["display_number"] != before[record["key"]]["display_number"]:
        raise ValueError(f"Follow-up record breaks the caption or numbering contract: {record['key']}")
    return publication


def plan_followup(manifest: dict) -> dict:
    paths = followup_paths(manifest["followup"])
    if paths["archive"].exists():
        raise ValueError(f"Archive already exists; follow-up has run or must be inspected first: {rel(paths['archive'])}")
    current = json.loads(PUBLICATION.read_text())
    if current.get("version") != VERSION or not current.get("review_cycle_20261009"):
        raise ValueError(f"The live publication contract is not the {VERSION} contract")
    if any(f.get("name") == manifest["followup"] for f in current["promotion"].get("followups", [])):
        raise ValueError(f"The live contract already records follow-up {manifest['followup']}")
    captions = dict(renderer().CAPTIONS)
    log = check_files(manifest) + check_selection(manifest, subset=True)
    log += check_contracts(manifest, captions, paths["stage"]) + check_followup_captions(manifest, captions, current)
    publication = followup_publication(manifest, captions, current)
    return assemble(manifest, publication, log, paths["archive"])


def assemble(manifest: dict, publication: dict, log: list[str], archive_dir: Path) -> dict:
    """Archive, copy and write lists shared by the full promotion and the follow-ups."""
    publication_bytes = (json.dumps(publication, indent=2, ensure_ascii=False) + "\n").encode()
    staged = {absolute(f["target"]).resolve(): absolute(f["source"]) for r in manifest["routes"].values() for f in r["files"]}

    def resolve_future(path):
        path = Path(path).resolve()
        return staged.get(path, path)

    new_map = source_map(publication, json.loads(SOURCE_MAP.read_text()), manifest, resolve_future,
                         {rel(PUBLICATION): hashlib.sha256(publication_bytes).hexdigest()})
    map_bytes = (json.dumps(new_map, indent=2, ensure_ascii=False) + "\n").encode()
    archive = [(absolute(f["target"]), archive_dir / f["target"].removeprefix(rel(CANON) + "/"))
               for r in manifest["routes"].values() for f in r["files"] if f["target_sha256_at_staging"]]
    archive += [(PUBLICATION, archive_dir / "publication_contract.json"),
                (SOURCE_MAP, archive_dir / "panel_caption_source_map.json")]
    copies = [(absolute(f["source"]), absolute(f["target"]), f["source_sha256"])
              for r in manifest["routes"].values() for f in r["files"]]
    writes = [(PUBLICATION, publication_bytes), (SOURCE_MAP, map_bytes)]
    for key, record in ((r["key"], r) for r in publication["figures"]):
        log.append(f"CAPTION {key}: {len(record['caption'].split())} words")
    return {"log": log, "archive": archive, "copies": copies, "writes": writes, "publication": publication,
            "archive_dir": archive_dir}


# ----------------------------------------------------------------------------- plan/apply
def plan(manifest: dict) -> dict:
    if ARCHIVE.exists():
        raise ValueError(f"Archive already exists; promotion has run or must be inspected first: {rel(ARCHIVE)}")
    current = json.loads(PUBLICATION.read_text())
    revision = renderer()
    captions = dict(revision.CAPTIONS)
    log = check_files(manifest) + check_selection(manifest) + check_contracts(manifest, captions)
    log += check_captions(manifest, captions, current) + check_previous_contracts()
    publication = new_publication(manifest, captions, current)
    return assemble(manifest, publication, log, ARCHIVE)


def atomic_write(target: Path, data: bytes):
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".promote-", dir=target.parent)
    os.close(handle)
    Path(name).write_bytes(data)
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
        Path(name).unlink()
        raise ValueError(f"Temporary write changed bytes: {target}")
    os.replace(name, target)


def report(steps: dict, apply: bool):
    verb = "WRITE" if apply else "WOULD WRITE"
    lines = list(steps["log"])
    lines += [f"{verb} archive {rel(target)} <- {rel(source)} {sha(source)[:12]}" for source, target in steps["archive"]]
    lines += [f"{verb} {rel(target)} <- {rel(source)} {digest[:12]}" for source, target, digest in steps["copies"]]
    lines += [f"{verb} {rel(target)} {hashlib.sha256(data).hexdigest()[:12]} ({len(data)} bytes)"
              for target, data in steps["writes"]]
    lines.append(f"SUMMARY checks={len(steps['log'])} archive={len(steps['archive']) + 1} "
                 f"copies={len(steps['copies'])} writes={len(steps['writes'])} apply={apply}")
    return lines


def run(apply: bool, followup: str | None = None) -> list[str]:
    if followup is None:
        manifest = json.loads(MANIFEST.read_text())
        steps = plan(manifest)
        purpose = "Canonical files replaced by the 20261009 review-cycle promotion, archived before any write"
        previous_version = PREVIOUS_VERSION
    else:
        manifest = json.loads(followup_paths(followup)["manifest"].read_text())
        if manifest.get("followup") != followup:
            raise ValueError(f"Manifest is not the {followup} follow-up's")
        steps = plan_followup(manifest)
        purpose = f"Canonical files replaced by the 20261009 follow-up {followup}, archived before any write"
        previous_version = VERSION
    lines = report(steps, apply)
    if not apply:
        return lines
    archive_dir = steps["archive_dir"]
    archive_dir.mkdir(parents=True)
    archived = {}
    for source, target in steps["archive"]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != sha(source):
            raise ValueError(f"Archive copy differs: {target}")
        archived[rel(target)] = {"from": rel(source), "sha256": sha(target)}
    (archive_dir / "archive_manifest.json").write_text(json.dumps(
        {"purpose": purpose, "numbering": "Display numbering unchanged from 20261008b",
         "previous_contract_version": previous_version, "files": archived}, indent=2) + "\n")
    for source, target, digest in steps["copies"]:
        if sha(source) != digest:
            raise ValueError(f"Staged asset changed during promotion: {source}")
        atomic_write(target, source.read_bytes())
    for target, data in steps["writes"]:
        atomic_write(target, data)
    new = json.loads(PUBLICATION.read_text())
    selection_v3.load_selection(new, ROOT)
    import portfolio_sources

    portfolio_sources.configure_publication(PUBLICATION)
    for source, target, digest in steps["copies"]:
        if sha(target) != digest:
            raise ValueError(f"Promoted file differs from its staged hash: {target}")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-selection", action="store_true")
    mode.add_argument("--write-manifest", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--followup", choices=sorted(FOLLOWUPS),
                        help="promote one route against the live 9 October contract (with --write-manifest, "
                             "--dry-run or --apply)")
    args = parser.parse_args(argv)
    if args.followup and args.write_selection:
        parser.error("--followup takes --write-manifest, --dry-run or --apply")
    if args.followup and args.write_manifest:
        manifest = write_followup_manifest(args.followup)
        route = next(iter(manifest["routes"].values()))
        print(json.dumps({"manifest": rel(followup_paths(args.followup)["manifest"]),
                          "route": next(iter(manifest["routes"])), "files": len(route["files"])}))
        return 0
    if args.write_selection:
        data = write_selection()
        print(json.dumps({"selection": rel(SELECTION), "sha256": sha(SELECTION), "routes": len(data["routes"])}))
        return 0
    if args.write_manifest:
        manifest = write_manifest()
        print(json.dumps({"manifest": rel(MANIFEST), "routes": len(manifest["routes"]),
                          "files": sum(len(r["files"]) for r in manifest["routes"].values())}))
        return 0
    for line in run(apply=args.apply, followup=args.followup):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
