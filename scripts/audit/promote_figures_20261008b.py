"""Promote the staged 20261008b (meta-review) plates to the canonical figure folder.

Write the hash manifest once, after staging (writes only inside the staging folder):

    python scripts/audit/promote_figures_20261008b.py --write-manifest [--prose-manifest PATH]

Preview every hash check and planned write without writing anything:

    python scripts/audit/promote_figures_20261008b.py --dry-run

Apply:

    python scripts/audit/promote_figures_20261008b.py --apply

Apply order: verify every pin; archive every canonical file about to be replaced, with
hashes, to ``archive_20261008b/``; copy staged PNG/SVG, Word-width renders, proofs (Figure
1 included), stage contracts and display data under the 20261008b numbering (transport is
Figure 2, neuronal Figure 3, gene evidence S1, SST-enriched identity S2); write the new
publication contract (the current one archived first) with ``meta_review_20261008: true``
for the table stage and the v3 selection pinned; write the refreshed
``panel_caption_source_map.json``; then re-load the v3 selection and the catalogue checks
against the new contract. The script refuses before any write if a staged asset, the
finalized captions, the colour dictionary, the selection, a canonical target, the current
contract or source map, or (when given) a prose-manifest PNG differs from the manifest. It
never renders, fits or edits the Word master, workbook or PowerPoint.

The 8 October contract stays loadable after promotion through
``dispatch_20261008b.load_selection_v2_live`` (archived byte-identical in the archive
folder); the 7 October contract stays runnable through ``run_frozen_20261007.py``.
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

import dispatch_20261008b as dispatch  # noqa: E402
import framework_portfolio_20261008b as dispatcher  # noqa: E402
import portfolio_numbering as numbering  # noqa: E402
import portfolio_numbering_20261008b as numbering_b  # noqa: E402
import render_selection_20261008b as selection_v3  # noqa: E402

STAGE = ROOT / ".scratchpad/metareview_20261008/figures"
MANIFEST = STAGE / "promotion_manifest_20261008b.json"
CANDIDATE = STAGE / "publication_candidate_20261008b.json"
CANON = ROOT / "outputs/canonical/manuscript_figures"
ARCHIVE = CANON / "archive_20261008b"
PROOF_DIR = CANON / "proofs_20261008b"
CONTRACT_DIR = CANON / "framework_display/source_contracts/reader_revision_20261008b"
PUBLICATION = FIGURES / "publication_contract.json"
SOURCE_MAP = CANON / "panel_caption_source_map.json"
SELECTION = FIGURES / "reader_revision_selection_20261008b.json"
SELECTION_V2 = FIGURES / "reader_revision_selection_20261008.json"
CAPTIONS = FIGURES / "reader_revision_captions_20261008b.json"
DICTIONARY = FIGURES / "colour_dictionary_20261008b.json"
PROOF_KINDS = ("normal", "grayscale", "deuteranopia", "protanopia", "tritanopia")
VERSION = "2026-10-08b-meta-review"


def sha(path) -> str | None:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def rel(path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def absolute(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def families() -> dict:
    return selection_v3.families(dispatcher.MAIN_MAPPING, dispatcher.SUPPLEMENTARY_MAPPING)


# ----------------------------------------------------------------------------- manifest
def route_files(key: str, display_key: str) -> list[dict]:
    selection = json.loads(SELECTION.read_text())
    route = selection["routes"][key]
    stem = route["asset_stem"]
    stage = STAGE / "stage" / key
    name = Path(display_key).name
    files = [(f"proof_{kind}", stage / "proofs" / f"{stem}.{kind}.word-width.png",
              PROOF_DIR / f"{name}.{kind}.word-width.png") for kind in PROOF_KINDS]
    if route["mode"] == "external":
        files = [("png", stage / f"{stem}.png", CANON / f"{display_key}.png"),
                 ("svg", stage / f"{stem}.svg", CANON / f"{display_key}.svg"),
                 ("word_width_proof", stage / "proofs" / f"{stem}.normal.word-width.png",
                  CANON / f"{display_key}.word-width.png"), *files,
                 ("stage_contract", stage / f"{stem}.contract.json", CONTRACT_DIR / f"{key}_source_contract.json"),
                 ("display_data", stage / f"{stem}.data.json", CONTRACT_DIR / f"{key}.data.json")]
    else:  # Figure 1: proofs of the unchanged canonical render, plus its proof record
        files.append(("stage_contract", stage / f"{stem}.contract.json", CONTRACT_DIR / f"{key}_proofs_contract.json"))
    return [{"role": role, "source": rel(source), "source_sha256": sha(source),
             "target": rel(target), "target_sha256_at_staging": sha(target)} for role, source, target in files]


def write_manifest(prose_manifest: Path | None = None) -> dict:
    keys = families()
    selection = json.loads(SELECTION.read_text())
    routes = {}
    for key in selection["routes"]:
        files = route_files(key, keys[key])
        missing = [f["source"] for f in files if f["source_sha256"] is None]
        if missing:
            raise ValueError(f"Staged files missing for {key}: {missing}")
        routes[key] = {"display_key": keys[key], "mode": selection["routes"][key]["mode"], "files": files}
    pins = {"publication_contract": PUBLICATION, "panel_caption_source_map": SOURCE_MAP,
            "candidate_publication": CANDIDATE, "selection_v3": SELECTION, "selection_v2": SELECTION_V2,
            "finalized_captions": CAPTIONS, "colour_dictionary": DICTIONARY,
            "render_manifest": STAGE / "render_manifest.json"}
    if prose_manifest is not None:
        pins["prose_figure_manifest"] = Path(prose_manifest)
    manifest = {
        "schema": "figure-promotion-manifest-v2", "version": VERSION,
        "main_family_to_display": dispatcher.MAIN_MAPPING,
        "supplementary_family_to_display": dispatcher.SUPPLEMENTARY_MAPPING, "routes": routes,
        "pins": {name: {"path": rel(path), "sha256": sha(path)} for name, path in pins.items()},
        "archive": rel(ARCHIVE), "scientific_fits": 0,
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
    rendered = json.loads(absolute(manifest["pins"]["render_manifest"]["path"]).read_text())
    if rendered["selection_sha256"] != manifest["pins"]["selection_v3"]["sha256"]:
        raise ValueError("Staged renders were made under a different selection")
    return log


def check_contracts(manifest: dict, captions: dict) -> list[str]:
    """Each staged record ran the pinned renderer and carries the finalized caption."""
    selection = json.loads(absolute(manifest["pins"]["selection_v3"]["path"]).read_text())
    renderer = selection["code_sha256"]["scripts/manuscript/figures/reader_revision_20261008b.py"]
    log = []
    for key, route in manifest["routes"].items():
        if route["mode"] != "external":
            continue
        contract = json.loads(absolute(next(f for f in route["files"] if f["role"] == "stage_contract")["source"]).read_text())
        if contract["renderer_sha256"] != renderer:
            raise ValueError(f"Staged record was not rendered by the pinned renderer: {key}")
        if contract["caption"] != captions[key]:
            raise ValueError(f"Staged caption differs from the finalized caption file: {key}")
        log.append(f"CHECK record {key}: renderer {renderer[:12]}, caption finalized")
    return log


def check_prose(manifest: dict, captions: dict) -> list[str]:
    if "prose_figure_manifest" not in manifest["pins"]:
        return ["CHECK prose: no prose figure manifest supplied at --write-manifest; Word embedding not cross-checked"]
    prose = json.loads(absolute(manifest["pins"]["prose_figure_manifest"]["path"]).read_text())
    rows = {row["key"]: row for row in prose["figures"]}
    log = []
    for key, route in manifest["routes"].items():
        if route["mode"] != "external":
            continue
        row = rows.get(key) or rows.get(Path(route["display_key"]).name)
        if row is None:
            raise ValueError(f"Prose figure manifest lacks {key}")
        png = next(f for f in route["files"] if f["role"] == "png")
        if not (row["sha256"] == png["source_sha256"] == sha(absolute(row["path"]))):
            raise ValueError(f"Prose-manifest PNG hash disagrees with the staged asset: {key}")
        if row["caption"] != captions[key]:
            raise ValueError(f"Prose-manifest caption differs from the finalized caption file: {key}")
        log.append(f"CHECK prose {key}: PNG {png['source_sha256'][:12]} and caption agree")
    return log


def check_captions(manifest: dict, captions: dict) -> list[str]:
    family_ids = numbering.SUPPLEMENTARY_FAMILIES
    log = []
    for key, route in manifest["routes"].items():
        if route["mode"] != "external":
            continue
        caption = captions[key]
        if key.startswith("figure"):
            prefix = f"Figure {manifest['main_family_to_display'][numbering_b.MAIN_FAMILIES[key]]} |"
        else:
            number = manifest["supplementary_family_to_display"][family_ids[int(key.removeprefix('supplementary'))]]
            prefix = f"Supplementary Figure {number} |"
        if not caption.startswith(prefix) or len(caption.split()) > 260 or "—" in caption:
            raise ValueError(f"Finalized caption breaks the caption contract: {key}")
        svg = absolute(next(f for f in route["files"] if f["role"] == "svg")["source"]).read_text()
        if prefix in svg or caption[len(prefix):len(prefix) + 40].strip() in svg:
            raise ValueError(f"Caption text is drawn on the plate; a caption change would need a re-render: {key}")
        log.append(f"CHECK caption {key}: '{prefix}' {len(caption.split())} words; not drawn on plate")
    return log


def check_previous_contracts() -> list[str]:
    """The current contract is an 8 October one that loads live; the 7 October frozen copy holds."""
    import run_frozen_20261007 as frozen

    current = json.loads(PUBLICATION.read_text())
    if dispatch.selection_schema(current, ROOT) != dispatch.V2_SCHEMA:
        raise ValueError("The current publication contract is not an 8 October (v2) contract")
    data, pins = dispatch.load_selection_v2_live(current, ROOT)
    frozen.frozen_manifest()
    return [f"CHECK 8 October: current contract loads through the live v2 loader ({len(pins)} pins); it is "
            "archived byte-identical before the new contract is written",
            "CHECK 7 October: frozen copy holds (run_frozen_20261007.py)"]


# ----------------------------------------------------------------------------- derived writes
def verified_selection(manifest: dict) -> dict:
    new = json.loads(absolute(manifest["pins"]["selection_v3"]["path"]).read_text())
    for name, path in (("captions", CAPTIONS), ("dictionary", DICTIONARY)):
        if new["code_sha256"].get(rel(path)) != sha(path):
            raise ValueError(f"Selection does not pin the finalized {name} file")
    publication = {"main_family_to_display": new["main_family_to_display"],
                   "supplementary_family_to_display": new["supplementary_family_to_display"],
                   "render_selection_contract": {"path": rel(SELECTION), "sha256": sha(SELECTION)}}
    selection_v3.load_selection(publication, ROOT)  # every code, source and bundle pin
    if (new["main_family_to_display"], new["supplementary_family_to_display"]) != (
            manifest["main_family_to_display"], manifest["supplementary_family_to_display"]):
        raise ValueError("Selection mappings differ from the manifest")
    return new


def new_publication(manifest: dict, captions: dict, selection_bytes: bytes) -> dict:
    candidate = json.loads(absolute(manifest["pins"]["candidate_publication"]["path"]).read_text())
    publication = copy.deepcopy(candidate)
    publication.pop("candidate_status", None)
    publication.update({
        "version": VERSION,
        "source_kind": "Reviewed caption/panel/estimand specification; numbers refer to 20261008b display labels",
        "main_family_to_display": manifest["main_family_to_display"],
        "supplementary_family_to_display": manifest["supplementary_family_to_display"],
        "render_selection_contract": {"path": rel(SELECTION), "sha256": hashlib.sha256(selection_bytes).hexdigest(),
                                      "loader": rel(FIGURES / "render_selection_20261008b.py")},
        "colour_dictionary": {"path": rel(DICTIONARY), "sha256": sha(DICTIONARY)},
        "reader_relabel_20261008": True,
        "meta_review_20261008": True,
        "promotion": {"script": rel(Path(__file__)), "manifest": rel(MANIFEST), "archive": rel(ARCHIVE),
                      "previous_publication_sha256": manifest["pins"]["publication_contract"]["sha256"]},
    })
    for record in publication["figures"]:
        key = record.get("family_key", record["key"])
        route = manifest["routes"].get(key)
        if route is None or route["mode"] != "external":
            continue
        files = {f["role"]: f for f in route["files"]}
        contract, data = files["stage_contract"]["target"], files["display_data"]["target"]
        record["caption"] = captions[key]
        record["caption_numbering"] = "display"
        record.pop("caption_editorial_override", None)
        record["sources"] = sorted(set(record.get("sources", [])) | {contract, data})
        for panel in record["panel_source_contracts"].values():
            panel["source_contract"] = contract
            panel["display_data"] = data
            panel["sources"] = record["sources"]
    if any(".scratchpad/metareview_20261008" in json.dumps(r) for r in publication["figures"]):
        raise ValueError("A publication record still points into the staging folder")
    records = {r["key"]: r for r in publication["figures"]}
    required = {f"figure{n}" for n in range(1, 7)} | {f"supplementary{n}" for n in numbering.SUPPLEMENTARY_FAMILIES}
    if set(records) != required or publication.get("caption_limit") != 260 or publication.get("max_supplementary_figures") != 6:
        raise ValueError("New publication contract breaks the portfolio requirements")
    for key, record in records.items():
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
    """``portfolio_captions.write_map`` semantics: main entries by display number (records are
    display-keyed), supplementary entries by the publication's family-to-display mapping."""
    from PIL import Image

    mapping = publication["supplementary_family_to_display"]
    families_ = numbering.SUPPLEMENTARY_FAMILIES
    records = {r["key"]: r for r in publication["figures"]}
    hashes = set(previous.get("source_sha256", {})) | {rel(PUBLICATION)}
    provenance = dict(previous.get("render_provenance", {}))
    history = list(previous.get("render_history", []))
    for route_key, route in manifest["routes"].items():
        if route["mode"] != "external":
            continue
        stem = route["display_key"]
        old = provenance.get(stem)
        if old is not None and not any(h.get("stem_at_render") == stem and h.get("read_record") == old for h in history):
            history.append({"stem_at_render": stem, "read_record": old})
        files = {f["role"]: f for f in route["files"]}
        record_key = Path(stem).name if route_key.startswith("figure") else route_key
        provenance[stem] = {
            "stem_at_render": stem, "family_key": route_key, "promotion": VERSION,
            "source_contract": files["stage_contract"]["target"],
            "staged_asset_sha256": {f["source"]: f["source_sha256"] for f in route["files"]},
            "copied_asset_sha256": {f["target"]: f["source_sha256"] for f in route["files"]},
            "published_caption": records[record_key]["caption"], "scientific_fit": False, "powerpoint_write": False,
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
        "status": "20261008b meta-review portfolio; promoted from hash-verified staged assets",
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


# ----------------------------------------------------------------------------- plan/apply
def plan(manifest: dict) -> dict:
    if ARCHIVE.exists():
        raise ValueError(f"Archive already exists; promotion has run or must be inspected first: {rel(ARCHIVE)}")
    captions = json.loads(CAPTIONS.read_text())
    log = check_files(manifest) + check_contracts(manifest, captions) + check_prose(manifest, captions)
    log += check_captions(manifest, captions) + check_previous_contracts()
    verified_selection(manifest)
    selection_bytes = SELECTION.read_bytes()
    log.append(f"CHECK v3 selection {hashlib.sha256(selection_bytes).hexdigest()[:12]}: every code, source and bundle "
               f"pin holds, including captions {manifest['pins']['finalized_captions']['sha256'][:12]}")
    publication = new_publication(manifest, captions, selection_bytes)
    publication_bytes = (json.dumps(publication, indent=2, ensure_ascii=False) + "\n").encode()
    staged = {absolute(f["target"]).resolve(): absolute(f["source"]) for r in manifest["routes"].values() for f in r["files"]}

    def resolve_future(path):
        path = Path(path).resolve()
        return staged.get(path, path)

    new_map = source_map(publication, json.loads(SOURCE_MAP.read_text()), manifest, resolve_future,
                         {rel(PUBLICATION): hashlib.sha256(publication_bytes).hexdigest()})
    map_bytes = (json.dumps(new_map, indent=2, ensure_ascii=False) + "\n").encode()
    archive = [(absolute(f["target"]), ARCHIVE / f["target"].removeprefix(rel(CANON) + "/"))
               for r in manifest["routes"].values() for f in r["files"] if f["target_sha256_at_staging"]]
    archive += [(PUBLICATION, ARCHIVE / "publication_contract.json"), (SOURCE_MAP, ARCHIVE / "panel_caption_source_map.json")]
    copies = [(absolute(f["source"]), absolute(f["target"]), f["source_sha256"])
              for r in manifest["routes"].values() for f in r["files"]]
    writes = [(PUBLICATION, publication_bytes), (SOURCE_MAP, map_bytes)]
    return {"log": log, "archive": archive, "copies": copies, "writes": writes, "publication": publication}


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


def run(apply: bool) -> list[str]:
    manifest = json.loads(MANIFEST.read_text())
    steps = plan(manifest)
    lines = report(steps, apply)
    if not apply:
        return lines
    ARCHIVE.mkdir(parents=True)
    archived = {}
    for source, target in steps["archive"]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != sha(source):
            raise ValueError(f"Archive copy differs: {target}")
        archived[rel(target)] = {"from": rel(source), "sha256": sha(target)}
    (ARCHIVE / "archive_manifest.json").write_text(json.dumps(
        {"purpose": "Canonical files replaced by the 20261008b promotion, archived before any write",
         "numbering": "Archived stems use the 8 October numbering (Figure 2 neuronal, Figure 3 transport, "
                      "S1 SST-enriched identity, S2 gene evidence)",
         "files": archived}, indent=2) + "\n")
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
    mode.add_argument("--write-manifest", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--prose-manifest", type=Path, help="root prose figure manifest to cross-check (optional)")
    args = parser.parse_args(argv)
    if args.write_manifest:
        manifest = write_manifest(args.prose_manifest)
        print(json.dumps({"manifest": rel(MANIFEST), "routes": len(manifest["routes"]),
                          "files": sum(len(r["files"]) for r in manifest["routes"].values())}))
        return 0
    for line in run(apply=args.apply):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
