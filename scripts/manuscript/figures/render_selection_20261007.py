"""Validate a versioned display selection before any approved renderer runs."""

from pathlib import Path
import hashlib
import json

SCHEMA = "reader-revision-render-selection-v1"
FAMILIES = {f"figure{n}": f"figure{n}" for n in range(1, 7)} | {
    "supplementary4": "supplementary/figure_S1", "supplementary2": "supplementary/figure_S2",
    "supplementary3": "supplementary/figure_S3", "supplementary8": "supplementary/figure_S4",
    "supplementary10": "supplementary/figure_S5", "supplementary7": "supplementary/figure_S6",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_selection(publication, root):
    """Return the reviewed selection and exact source pins; never relax old guards."""
    reference = publication.get("render_selection_contract")
    if reference is None:
        return None, {}
    root = Path(root).resolve()
    path = (root / reference["path"]).resolve()
    if sha(path) != reference["sha256"]:
        raise ValueError("Reviewed render-selection contract changed")
    data = json.loads(path.read_text())
    if data.get("schema") != SCHEMA or set(data.get("routes", {})) != set(FAMILIES):
        raise ValueError("Render selection must name the twelve reviewed figure families")
    pins = {str(path): reference["sha256"]}
    for relative, expected in data["code_sha256"].items():
        full = (root / relative).resolve()
        if sha(full) != expected:
            raise ValueError(f"Reviewed renderer/runtime source changed: {relative}")
        pins[str(full)] = expected
    for name, record in data["source_files"].items():
        full = (root / record["path"]).resolve()
        if sha(full) != record["sha256"]:
            raise ValueError(f"Reviewed display-source manifest changed: {name}")
        pins[str(full)] = record["sha256"]
    for name, record in data["source_bundles"].items():
        bundle = (root / record["path"]).resolve()
        manifest_path = bundle / "bundle_manifest.json"
        if sha(manifest_path) != record["manifest_sha256"]:
            raise ValueError(f"Reviewed display bundle manifest changed: {name}")
        pins[str(manifest_path)] = record["manifest_sha256"]
        manifest = json.loads(manifest_path.read_text())
        for relative, expected in manifest["files"].items():
            full = (bundle / relative).resolve()
            if not full.is_relative_to(bundle) or sha(full) != expected:
                raise ValueError(f"Reviewed display bundle source changed: {name}/{relative}")
            pins[str(full)] = expected
        for relative, expected in manifest.get("runtime_shared_modules", {}).items():
            full = (root / relative).resolve()
            if sha(full) != expected:
                raise ValueError(f"Immutable display runtime changed: {relative}")
            pins[str(full)] = expected
    for key, route in data["routes"].items():
        if route["family_key"] != key or route["display_key"] != FAMILIES[key]:
            raise ValueError(f"Scientific family/display key mismatch: {key}")
        if route["mode"] not in {"base", "external"}:
            raise ValueError(f"Unreviewed renderer mode: {key}")
        if route["mode"] == "external":
            renderer = route["renderer"]
            if Path(renderer).name != renderer or not renderer.endswith(".py"):
                raise ValueError(f"Renderer must be a pinned local Python module: {key}")
            if f"scripts/manuscript/figures/{renderer}" not in data["code_sha256"]:
                raise ValueError(f"Renderer is not code-pinned: {key}")
            if route["output_arg"] not in {"--out", "--output"}:
                raise ValueError(f"Unsupported renderer output argument: {key}")
            for item in route["arguments"]:
                if isinstance(item, dict) and set(item) not in ({"bundle"}, {"source_file"}):
                    raise ValueError(f"Unreviewed renderer source reference: {key}")
            for field in ("contract_file", "caption_file", "asset_stem"):
                relative = Path(route[field])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Renderer output must stay in its stage: {key}")
    return data, pins


def render_arguments(route, selection, root, stage):
    args = [route["output_arg"], stage]
    for item in route["arguments"]:
        if isinstance(item, str):
            args.append(item)
        elif "bundle" in item:
            args.append(Path(root) / selection["source_bundles"][item["bundle"]]["path"])
        else:
            args.append(Path(root) / selection["source_files"][item["source_file"]]["path"])
    return args


def normalize_record(record, stage, route, selection_pins):
    """Bind heterogeneous builder records to exact saved asset paths and captions."""
    stage = Path(stage).resolve()
    row = dict(record)
    caption = (stage / route["caption_file"]).read_text().strip()
    if "caption" in row and row["caption"] != caption:
        raise ValueError("Renderer source-caption file differs from its source record")
    row["caption"] = caption
    for suffix, path_key, hash_key, alternate in (
        (".png", "path", "sha256", "png_sha256"),
        (".svg", "svg_path", "svg_sha256", "svg_sha256"),
    ):
        path = stage / (route["asset_stem"] + suffix)
        claimed = row.get(path_key)
        if claimed is not None and Path(claimed).resolve() != path:
            raise ValueError("Renderer asset path differs from reviewed stage geometry")
        expected = row.get(hash_key, row.get(alternate, row.get("assets", {}).get(str(path))))
        if expected is None or sha(path) != expected:
            raise ValueError("Renderer asset differs from its recorded hash")
        row[path_key], row[hash_key] = str(path), expected
    pins = dict(selection_pins)
    for path, expected in row.get("source_inputs", row.get("source_pins", {})).items():
        absolute = str(Path(path).resolve())
        digest = expected["sha256"] if isinstance(expected, dict) else expected
        if absolute in pins and pins[absolute] != digest:
            raise ValueError("Renderer source record conflicts with reviewed selection pin")
        pins[absolute] = digest
    if any(sha(path) != expected for path, expected in pins.items()):
        raise ValueError("Reviewed renderer input changed before asset installation")
    row["source_inputs"] = pins
    row["render_selection_family_key"] = route["family_key"]
    row["render_selection_display_key"] = route["display_key"]
    return row
