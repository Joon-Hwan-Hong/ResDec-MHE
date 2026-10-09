"""Validate the 8 October display selection, whose supplementary display numbers follow
first mention through the publication contract's family-to-display mapping.

The 7 October loader fixes each family's display key in code. Here the twelve family
keys are unchanged and the six supplementary display keys are derived from the stable
family identities in ``portfolio_numbering.SUPPLEMENTARY_FAMILIES`` and the selection's
declared ``supplementary_family_to_display``, which must equal the publication
contract's own mapping. Source, code and bundle pins are checked exactly as before; the
7 October record adapter and argument builder are reused unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from portfolio_numbering import SUPPLEMENTARY_FAMILIES
from render_selection_20261007 import normalize_record, render_arguments, sha  # noqa: F401

SCHEMA = "reader-revision-render-selection-v2"
MAIN = {f"figure{n}": f"figure{n}" for n in range(1, 7)}


def families(mapping: dict) -> dict:
    """Family key -> display key under an explicit family-id -> display-number mapping."""
    ids = set(SUPPLEMENTARY_FAMILIES.values())
    if set(mapping) != ids or sorted(mapping.values()) != list(range(1, 7)):
        raise ValueError("Supplementary mapping must assign displays 1-6 to the six current families")
    return MAIN | {f"supplementary{number}": f"supplementary/figure_S{mapping[family]}"
                   for number, family in SUPPLEMENTARY_FAMILIES.items()}


def load_selection(publication: dict, root):
    """Return the reviewed v2 selection and exact source pins; refuse any drift."""
    reference = publication.get("render_selection_contract")
    if reference is None:
        raise ValueError("Publication contract names no render selection")
    root = Path(root).resolve()
    path = (root / reference["path"]).resolve()
    if sha(path) != reference["sha256"]:
        raise ValueError("Reviewed render-selection contract changed")
    data = json.loads(path.read_text())
    mapping = data.get("supplementary_family_to_display")
    if data.get("schema") != SCHEMA or mapping != publication.get("supplementary_family_to_display"):
        raise ValueError("Selection schema or family-to-display mapping differs from the publication contract")
    expected = families(mapping)
    if set(data.get("routes", {})) != set(expected):
        raise ValueError("Render selection must name the twelve reviewed figure families")
    pins = {str(path): reference["sha256"]}
    for relative, digest in data["code_sha256"].items():
        full = (root / relative).resolve()
        if sha(full) != digest:
            raise ValueError(f"Reviewed renderer/runtime source changed: {relative}")
        pins[str(full)] = digest
    for name, record in data["source_files"].items():
        full = (root / record["path"]).resolve()
        if sha(full) != record["sha256"]:
            raise ValueError(f"Reviewed display-source file changed: {name}")
        pins[str(full)] = record["sha256"]
    for name, record in data["source_bundles"].items():
        bundle = (root / record["path"]).resolve()
        manifest_path = bundle / "bundle_manifest.json"
        if sha(manifest_path) != record["manifest_sha256"]:
            raise ValueError(f"Reviewed display bundle manifest changed: {name}")
        pins[str(manifest_path)] = record["manifest_sha256"]
        manifest = json.loads(manifest_path.read_text())
        for relative, digest in manifest["files"].items():
            full = (bundle / relative).resolve()
            if not full.is_relative_to(bundle) or sha(full) != digest:
                raise ValueError(f"Reviewed display bundle source changed: {name}/{relative}")
            pins[str(full)] = digest
    for key, route in data["routes"].items():
        if route["family_key"] != key or route["display_key"] != expected[key]:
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
            if Path(route["asset_stem"]).name != Path(expected[key]).name:
                raise ValueError(f"Renderer asset stem differs from its display key: {key}")
    return data, pins
