"""Promote the staged 8 October revision plates to the canonical figure folder.

Write the hash manifest once, after staging (writes only inside the staging folder):

    python scripts/audit/promote_figures_20261008.py --write-manifest

Preview every hash check and planned write without writing anything:

    python scripts/audit/promote_figures_20261008.py --dry-run

Apply:

    python scripts/audit/promote_figures_20261008.py --apply

Apply order: verify all pins; archive every canonical file about to be replaced, with
hashes, to ``archive_20261008/``; copy staged PNG/SVG, the Word-width proofs, stage
contracts and display data under the 8 October numbering; verify every pin of the v2
selection (re-pinned after caption finalization); write the new publication contract (with the current one
backed up) and the refreshed ``panel_caption_source_map.json``; then re-load the v2
selection against the new contract. The script refuses, before any write, if a staged
asset, a prose-manifest PNG, the finalized captions or any canonical target differs from
the manifest. It never renders, fits or edits the Word master, workbook or PowerPoint.
Captions are not drawn on any plate (each SVG is checked for caption text), so finalized
captions need no re-render. The 7 October selection and contract stay runnable
through the byte-identical frozen pipeline (``run_frozen_20261007.py``).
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

import framework_portfolio_20261008 as dispatcher  # noqa: E402
import portfolio_numbering as numbering  # noqa: E402
import render_selection_20261008 as selection_v2  # noqa: E402

STAGE = ROOT / ".scratchpad/revision_20261008/figures"
MANIFEST = STAGE / "promotion_manifest.json"
PROSE_MANIFEST = ROOT / ".scratchpad/revision_20261008/prose/figure_manifest.json"
CANDIDATE = STAGE / "publication_contract_candidate_20261008.json"
CANON = ROOT / "outputs/canonical/manuscript_figures"
ARCHIVE = CANON / "archive_20261008"
PROOF_DIR = CANON / "proofs_20261008"
CONTRACT_DIR = CANON / "framework_display/source_contracts/reader_revision_20261008"
PUBLICATION = FIGURES / "publication_contract.json"
SOURCE_MAP = CANON / "panel_caption_source_map.json"
SELECTION = FIGURES / "reader_revision_selection_20261008.json"
SELECTION_V1 = FIGURES / "reader_revision_selection_20261007.json"
CAPTIONS = FIGURES / "reader_revision_captions_20261008.json"
PROOF_KINDS = ("normal", "grayscale", "deuteranopia", "protanopia", "tritanopia")
VERSION = "2026-10-08-revision"


def sha(path) -> str | None:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def rel(path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def absolute(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


# ----------------------------------------------------------------------------- manifest
def route_files(key: str, display_key: str) -> list[dict]:
    stem = dispatcher.EXTERNAL[key]
    stage = STAGE / "stage" / key
    name = Path(display_key).name
    files = [("png", stage / f"{stem}.png", CANON / f"{display_key}.png"),
             ("svg", stage / f"{stem}.svg", CANON / f"{display_key}.svg"),
             ("word_width_proof", stage / "proofs" / f"{stem}.normal.word-width.png",
              CANON / f"{display_key}.word-width.png")]
    files += [(f"proof_{kind}", stage / "proofs" / f"{stem}.{kind}.word-width.png",
               PROOF_DIR / f"{name}.{kind}.word-width.png") for kind in PROOF_KINDS]
    files += [("stage_contract", stage / f"{stem}.contract.json", CONTRACT_DIR / f"{key}_source_contract.json"),
              ("display_data", stage / f"{stem}.data.json", CONTRACT_DIR / f"{key}.data.json")]
    return [{"role": role, "source": rel(source), "source_sha256": sha(source),
             "target": rel(target), "target_sha256_at_staging": sha(target)} for role, source, target in files]


def write_manifest() -> dict:
    families = selection_v2.families(dispatcher.MAPPING)
    routes = {}
    for key in dispatcher.EXTERNAL:
        files = route_files(key, families[key])
        missing = [f["source"] for f in files if f["source_sha256"] is None]
        if missing:
            raise ValueError(f"Staged files missing for {key}: {missing}")
        routes[key] = {"display_key": families[key], "files": files}
    manifest = {
        "schema": "figure-promotion-manifest-v1", "version": VERSION,
        "supplementary_family_to_display": dispatcher.MAPPING, "routes": routes,
        "pins": {name: {"path": rel(path), "sha256": sha(path)} for name, path in {
            "publication_contract": PUBLICATION, "panel_caption_source_map": SOURCE_MAP,
            "candidate_publication": CANDIDATE, "selection_v2": SELECTION, "selection_v1": SELECTION_V1,
            "finalized_captions": CAPTIONS, "prose_figure_manifest": PROSE_MANIFEST}.items()},
        "archive": rel(ARCHIVE), "scientific_fits": 0,
    }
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


def check_prose(manifest: dict, captions: dict) -> list[str]:
    prose = json.loads(absolute(manifest["pins"]["prose_figure_manifest"]["path"]).read_text())
    rows = {row["key"]: row for row in prose["figures"]}
    if set(rows) != set(manifest["routes"]):
        raise ValueError("Prose figure manifest names a different set of figures")
    log = []
    for key, route in manifest["routes"].items():
        png = next(f for f in route["files"] if f["role"] == "png")
        delivered = STAGE / f"{route['display_key']}.png"
        if not (rows[key]["sha256"] == png["source_sha256"] == sha(absolute(rows[key]["path"])) == sha(delivered)):
            raise ValueError(f"Prose-manifest PNG hash disagrees with the staged asset: {key}")
        if rows[key]["caption"] != captions[key]:
            raise ValueError(f"Prose-manifest caption differs from the finalized caption file: {key}")
        log.append(f"CHECK prose {key}: PNG {png['source_sha256'][:12]} and caption agree")
    return log


def check_captions(manifest: dict, captions: dict) -> list[str]:
    family_ids = numbering.SUPPLEMENTARY_FAMILIES
    mapping = manifest["supplementary_family_to_display"]
    log = []
    for key, route in manifest["routes"].items():
        caption = captions[key]
        number = (key.removeprefix("figure") if key.startswith("figure")
                  else f"{mapping[family_ids[int(key.removeprefix('supplementary'))]]}")
        prefix = f"Figure {number} |" if key.startswith("figure") else f"Supplementary Figure {number} |"
        if not caption.startswith(prefix) or len(caption.split()) > 260 or "—" in caption:
            raise ValueError(f"Finalized caption breaks the caption contract: {key}")
        svg = absolute(next(f for f in route["files"] if f["role"] == "svg")["source"]).read_text()
        if prefix in svg or caption[len(prefix):len(prefix) + 40].strip() in svg:
            raise ValueError(f"Caption text is drawn on the plate; a caption change would need a re-render: {key}")
        log.append(f"CHECK caption {key}: '{prefix}' {len(caption.split())} words; not drawn on plate")
    return log


def check_frozen_20261007() -> list[str]:
    """The current contract is the frozen 7 October one, and the frozen pipeline can run it.

    The live ``framework_portfolio.py``/``build_portfolio.py`` now dispatch by schema, so the
    7 October selection's code pins hold against the frozen copies (``run_frozen_20261007``),
    while its source files and bundles must still hold against the real tree.
    """
    import run_frozen_20261007 as frozen

    manifest = frozen.frozen_manifest()
    if sha(PUBLICATION) != manifest["publication_contract_sha256"]:
        raise ValueError("The current publication contract is not the frozen 7 October contract")
    data = json.loads(SELECTION_V1.read_text())
    if sha(SELECTION_V1) != json.loads(PUBLICATION.read_text())["render_selection_contract"]["sha256"]:
        raise ValueError("The 7 October selection no longer matches its contract pin")
    for name, record in data["source_files"].items():
        if sha(ROOT / record["path"]) != record["sha256"]:
            raise ValueError(f"7 October display-source file changed: {name}")
    count = 0
    for name, record in data["source_bundles"].items():
        bundle = ROOT / record["path"]
        if sha(bundle / "bundle_manifest.json") != record["manifest_sha256"]:
            raise ValueError(f"7 October bundle changed: {name}")
        for relative, digest in json.loads((bundle / "bundle_manifest.json").read_text())["files"].items():
            count += 1
            if sha(bundle / relative) != digest:
                raise ValueError(f"7 October bundle file changed: {name}/{relative}")
    return [f"CHECK 7 October: current contract equals the frozen one; {len(data['code_sha256'])} code pins carried "
            f"by frozen_20261007/; {len(data['source_files'])} source files and {count} bundle files hold; the "
            f"contract is archived byte-identical and runs through run_frozen_20261007.py"]


# ----------------------------------------------------------------------------- derived writes
def verified_selection(manifest: dict) -> dict:
    """The v2 selection as pinned in the manifest; every code, source and bundle pin must hold.

    The selection was re-pinned after caption finalization and the 8 October dispatch
    edits, so promotion writes it unchanged.
    """
    new = json.loads(absolute(manifest["pins"]["selection_v2"]["path"]).read_text())
    if new["code_sha256"].get(rel(CAPTIONS)) != sha(CAPTIONS):
        raise ValueError("Selection does not pin the finalized caption file")
    for relative, digest in new["code_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Selection code pin no longer holds: {relative}")
    for name, record in new["source_files"].items():
        if sha(ROOT / record["path"]) != record["sha256"]:
            raise ValueError(f"Selection source pin no longer holds: {name}")
    for name, record in new["source_bundles"].items():
        bundle = ROOT / record["path"]
        if sha(bundle / "bundle_manifest.json") != record["manifest_sha256"]:
            raise ValueError(f"Selection bundle pin no longer holds: {name}")
        for relative, digest in json.loads((bundle / "bundle_manifest.json").read_text())["files"].items():
            if sha(bundle / relative) != digest:
                raise ValueError(f"Selection bundle file changed: {name}/{relative}")
    if set(new["routes"]) != set(selection_v2.families(new["supplementary_family_to_display"])):
        raise ValueError("Selection routes no longer cover the twelve families")
    return new


def new_publication(manifest: dict, captions: dict, selection_bytes: bytes) -> dict:
    candidate = json.loads(absolute(manifest["pins"]["candidate_publication"]["path"]).read_text())
    publication = copy.deepcopy(candidate)
    publication.pop("candidate_status", None)
    publication.update({
        "version": VERSION,
        "source_kind": "Reviewed caption/panel/estimand specification; numbers refer to 8 October display labels",
        "supplementary_family_to_display": manifest["supplementary_family_to_display"],
        "render_selection_contract": {"path": rel(SELECTION), "sha256": hashlib.sha256(selection_bytes).hexdigest(),
                                      "loader": rel(FIGURES / "render_selection_20261008.py")},
        "reader_relabel_20261008": True,
        "promotion": {"script": rel(Path(__file__)), "manifest": rel(MANIFEST),
                      "archive": rel(ARCHIVE), "previous_publication_sha256": manifest["pins"]["publication_contract"]["sha256"]},
    })
    for record in publication["figures"]:
        key = record["key"]
        if key not in manifest["routes"]:
            continue
        files = {f["role"]: f for f in manifest["routes"][key]["files"]}
        contract, data = files["stage_contract"]["target"], files["display_data"]["target"]
        record["caption"] = captions[key]
        record["caption_numbering"] = "display"
        record.pop("caption_editorial_override", None)
        record["sources"] = sorted(set(record.get("sources", [])) | {contract, data})
        for panel in record["panel_source_contracts"].values():
            panel["source_contract"] = contract
            panel["display_data"] = data
            panel["sources"] = record["sources"]
    if any(".scratchpad/revision_20261008" in json.dumps(r) for r in publication["figures"]):
        raise ValueError("A publication record still points into the staging folder")
    records = {r["key"]: r for r in publication["figures"]}
    required = {f"figure{n}" for n in range(1, 7)} | {f"supplementary{n}" for n in numbering.SUPPLEMENTARY_FAMILIES}
    if set(records) != required or publication.get("caption_limit") != 260 or publication.get("max_supplementary_figures") != 6:
        raise ValueError("New publication contract breaks the portfolio requirements")
    for key, record in records.items():
        if key.startswith("supplementary"):
            expected = manifest["supplementary_family_to_display"][record["scientific_family_id"]]
            if record["display_number"] != expected or not record["caption"].startswith(f"Supplementary Figure {expected} |"):
                raise ValueError(f"Supplementary display number disagrees with the mapping: {key}")
    return publication


def source_map(publication: dict, previous: dict, manifest: dict, resolve, overrides=None) -> dict:
    """``portfolio_captions.write_map`` semantics under the publication's own mapping.

    ``resolve`` maps a canonical path to the file whose bytes it will hold, so the map can
    be computed before the copy (dry run) and checked again after it (apply). ``overrides``
    gives hashes of files whose new bytes exist only in memory (the new publication contract).
    """
    from PIL import Image

    mapping = publication["supplementary_family_to_display"]
    families = numbering.SUPPLEMENTARY_FAMILIES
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
            "published_caption": records[route_key]["caption"], "scientific_fit": False, "powerpoint_write": False,
        }
        history.append({"stem_at_render": stem, "read_record": provenance[stem]})

    def entry(number, supplementary=False):
        key = f"supplementary{number}" if supplementary else f"figure{number}"
        record = records[key]
        display = mapping[families[number]] if supplementary else number
        stem = f"supplementary/figure_S{display}" if supplementary else key
        png, svg = CANON / f"{stem}.png", CANON / f"{stem}.svg"
        obj = {**record, "number": display, "label": f"S{display}" if supplementary else str(display),
               "path": rel(png), "svg_path": rel(svg), "embedding_width_inches": 6.5, "source_provenance_key": stem}
        if supplementary:
            obj.update(family_number=number, family_id=families[number])
        hashes.update(record["sources"])
        with Image.open(resolve(png)) as image:
            dpi = image.info.get("dpi")
            if not dpi or min(dpi) <= 0:
                raise ValueError(f"Figure PNG lacks physical-size DPI metadata: {png}")
            obj.update(pixels=list(image.size), width_inches=image.width / dpi[0], height_inches=image.height / dpi[1])
        obj["sha256"], obj["svg_sha256"] = sha(resolve(png)), sha(resolve(svg))
        return obj

    main = [entry(n) for n in range(1, 7)]
    supplementary = [entry(n, True) for n in sorted(families, key=lambda n: mapping[families[n]])]
    overrides = overrides or {}

    def digest(name):
        return overrides.get(rel(absolute(name))) or sha(resolve(absolute(name)))

    missing = [name for name in hashes if digest(name) is None]
    if missing:
        raise ValueError(f"Source-map inputs missing: {missing[:5]}")
    return {
        **previous,
        "status": "8 October revision portfolio; promoted from hash-verified staged assets",
        "main": main, "supplementary": supplementary,
        "supplementary_family_to_number": mapping,
        "supplementary_family_number_map": {str(n): mapping[families[n]] for n in families},
        "source_contract_catalog": {f"{r['key']}{panel}": contract for r in publication["figures"]
                                    for panel, contract in r["panel_source_contracts"].items()},
        "active_design_plan": publication["design_plan"],
        "source_sha256": {name: digest(name) for name in sorted(hashes)},
        "render_provenance": provenance, "render_history": history,
    }


# ----------------------------------------------------------------------------- plan/apply
def plan(manifest: dict, prose: bool = True) -> dict:
    """All checks and planned writes. ``prose=False`` (tests of the derived contract only)
    skips the root-owned prose figure-manifest comparison; ``--dry-run``/``--apply`` never do."""
    if ARCHIVE.exists():
        raise ValueError(f"Archive already exists; promotion has run or must be inspected first: {rel(ARCHIVE)}")
    captions = json.loads(CAPTIONS.read_text())
    log = check_files(manifest) + (check_prose(manifest, captions) if prose else []) + check_captions(manifest, captions)
    log += check_frozen_20261007()
    verified_selection(manifest)
    selection_bytes = SELECTION.read_bytes()
    log.append(f"CHECK v2 selection {hashlib.sha256(selection_bytes).hexdigest()[:12]}: every code, source and "
               f"bundle pin holds, including the finalized captions {manifest['pins']['finalized_captions']['sha256'][:12]}")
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
        {"purpose": "Canonical files replaced by the 8 October promotion, archived before any write",
         "numbering": "Archived supplementary stems use the 7 October numbering (S1 gene evidence, S2 source annotation)",
         "files": archived}, indent=2) + "\n")
    for source, target, digest in steps["copies"]:
        if sha(source) != digest:
            raise ValueError(f"Staged asset changed during promotion: {source}")
        atomic_write(target, source.read_bytes())
    for target, data in steps["writes"]:
        atomic_write(target, data)
    selection_v2.load_selection(json.loads(PUBLICATION.read_text()), ROOT)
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
    args = parser.parse_args(argv)
    if args.write_manifest:
        manifest = write_manifest()
        print(json.dumps({"manifest": rel(MANIFEST), "routes": len(manifest["routes"]),
                          "files": sum(len(r["files"]) for r in manifest["routes"].values())}))
        return 0
    for line in run(apply=args.apply):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
