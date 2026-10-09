"""Load the approved framework geometry and validate its source images.

The editable JSON is the authoritative diagram source. Scientific input images
are byte-pinned; rendering and explicit PowerPoint export share these nodes.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import html
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASSETS = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets"
GEOMETRY = HERE / "figure1_geometry.json"
WIDTH, HEIGHT = 1120, 1380
REQUIRED_ASSETS = {
    "rosmap_anatomy.png",
    "seaad_anatomy.png",
    "psychad_anatomy.png",
    "rosmap_existing_umap.png",
    "seaad_existing_umap.png",
    "psychad_existing_umap.png",
    "brain_population_bilbao.png",
    "brain_nuclei_bilbao.png",
    "blood_metabolon_features.png",
    "blood_baker_features.png",
    "blood_leiden_features.png",
    "blood_somascan_features.png",
    "blood_monocyte_features.png",
    "seaad_logo.png",
    "psychad_logo.png",
}


def required_assets(spec):
    names = {
        Path(node["path"]).name for node in spec["nodes"] if node["kind"] == "image"
    }
    if len(names) != 15:
        raise ValueError("Framework geometry requires fifteen unique source images")
    return names


def resolve_asset_directory(asset_dir: Path | None = None, spec=None):
    """Explicit override, then geometry configuration, then the old fallback.

    Geometry-relative resource declarations use project ROOT. When the optional
    directory field is absent, complete absolute image paths identify their
    common source directory; legacy basename-only geometry keeps ASSETS.
    """
    if asset_dir is None:
        spec = json.loads(GEOMETRY.read_text()) if spec is None else spec
        asset_dir = spec.get("asset_directory")
        if asset_dir is None:
            images = [
                Path(node["path"])
                for node in spec.get("nodes", [])
                if node["kind"] == "image"
            ]
            absolute = [path for path in images if path.is_absolute()]
            if absolute:
                if (
                    len(absolute) != len(images)
                    or len({path.parent.resolve() for path in absolute}) != 1
                ):
                    raise ValueError(
                        "Geometry image paths require one exact directory or an explicit asset_directory"
                    )
                asset_dir = absolute[0].parent
            else:
                asset_dir = ASSETS
        asset_dir = Path(asset_dir)
        if not asset_dir.is_absolute():
            asset_dir = ROOT / asset_dir
    return Path(asset_dir).resolve()


def validate_assets(asset_dir: Path, required=None):
    required = (
        required_assets(json.loads(GEOMETRY.read_text()))
        if required is None
        else required
    )
    provenance = json.loads((asset_dir / "asset_sources.json").read_text())
    if (
        len(provenance["assets"]) != 15
        or {r["filename"] for r in provenance["assets"]} != required
    ):
        raise ValueError(
            "Framework requires all fifteen geometry-selected source images"
        )
    for row in provenance["assets"]:
        data = (asset_dir / row["filename"]).read_bytes()
        if (
            not data.startswith(b"\x89PNG\r\n\x1a\n")
            or hashlib.sha256(data).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"Changed framework source: {row['filename']}")
    for row in provenance.get("curated_sources", []):
        path = Path(row["curated_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed curated framework input: {path}")
    return provenance


def build_geometry(asset_dir: Path | None = None):
    spec = copy.deepcopy(json.loads(GEOMETRY.read_text()))
    panels = spec["panels"]
    if (
        not 1 <= len(panels) <= 4
        or panels != list("ABCD")[: len(panels)]
        or len(spec["local_arrows"]) != 1
    ):
        raise ValueError(
            "Framework requires sequential panels A–C/D and one local arrow"
        )
    asset_dir = resolve_asset_directory(asset_dir, spec)
    provenance = validate_assets(asset_dir, required_assets(spec))
    identities = {r["filename"]: r["sha256"] for r in provenance["assets"]}
    for node in spec["nodes"]:
        if node["kind"] == "image":
            filename = Path(node["path"]).name
            node["path"] = str(asset_dir / filename)
            node["sha256"] = identities[filename]
            if node.get("viewer"):
                node["viewer_path"] = str(asset_dir / node["viewer"])
    spec["asset_provenance"] = provenance
    return spec


def svg(spec):
    width, height = spec.get("width", WIDTH), spec.get("height", HEIGHT)
    out = [
        f'<svg id="study-svg" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(spec.get("aria_label", "Molecular inputs and integrated ResDec-MHE framework"), quote=True)}">'
    ]
    out.append(
        '<metadata id="asset-provenance">'
        + html.escape(json.dumps(spec["asset_provenance"], ensure_ascii=False))
        + "</metadata>"
    )
    for n in spec["nodes"]:
        k = n["kind"]
        name = html.escape(n["id"])
        fill = "none" if n.get("fill") is None else "#" + n["fill"]
        stroke = "none" if not n.get("stroke") else "#" + n["stroke"]
        style = f'fill="{fill}" stroke="{stroke}" stroke-width="{n.get("sw", 1)}"' + (
            ' stroke-dasharray="5 4"' if n.get("dash") else ""
        )
        if k == "rect":
            out.append(
                f'<rect id="{name}" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="{n["r"]}" {style}/>'
            )
        elif k == "ellipse":
            out.append(
                f'<ellipse id="{name}" cx="{n["x"] + n["w"] / 2}" cy="{n["y"] + n["h"] / 2}" rx="{n["w"] / 2}" ry="{n["h"] / 2}" {style}/>'
            )
        elif k in ("path", "polygon"):
            points = " ".join(f"{x},{y}" for x, y in n["points"])
            tag = "polygon" if k == "polygon" else "polyline"
            out.append(
                f'<{tag} id="{name}" points="{points}" {style} stroke-linecap="round" stroke-linejoin="round"/>'
            )
        elif k == "image":
            if n.get("viewer_path"):
                out.append(
                    '<a xlink:href="'
                    + html.escape(Path(n["viewer_path"]).as_uri(), quote=True)
                    + '" target="_blank">'
                )
            data = Path(n["path"]).read_bytes()
            uri = "data:image/png;base64," + base64.b64encode(data).decode()
            iw, ih = struct.unpack(">II", data[16:24])
            if n.get("crop_bottom"):
                vh = ih * (1 - n["crop_bottom"])
                out.append(
                    f'<svg id="{name}" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" viewBox="0 0 {iw} {vh}" preserveAspectRatio="xMidYMid meet" overflow="hidden"><image width="{iw}" height="{ih}" xlink:href="{uri}"/></svg>'
                )
            else:
                out.append(
                    f'<image id="{name}" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" xlink:href="{uri}" preserveAspectRatio="xMidYMid meet"/>'
                )
            if n.get("viewer_path"):
                out.append("</a>")
        elif k == "text":
            anchor = {"center": "middle", "right": "end"}.get(n["align"], "start")
            x = (
                n["x"] + n["w"] / 2
                if anchor == "middle"
                else n["x"] + n["w"]
                if anchor == "end"
                else n["x"]
            )
            values = n["text"].split("\n")
            y = n["y"] + n["size"] * 0.84
            rotation = (
                f' transform="rotate({n["rotation"]} {n["x"] + n["w"] / 2} {n["y"] + n["h"] / 2})"'
                if n.get("rotation")
                else ""
            )
            out.append(
                f'<text id="{name}" x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{n["size"]}" fill="#{n["color"]}" text-anchor="{anchor}" font-weight="{700 if n["bold"] else 400}" font-style="{"italic" if n["italic"] else "normal"}"{rotation}>'
            )
            for i, v in enumerate(values):
                out.append(
                    f'<tspan x="{x}" dy="{0 if i == 0 else n["size"] * 1.15}">{html.escape(v)}</tspan>'
                )
            out.append("</text>")
    out.append("</svg>")
    return "".join(out)
