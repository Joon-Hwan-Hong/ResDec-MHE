"""Render the shared Figure 1 geometry in Chrome; PowerPoint export is separate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import style as S
from figure1_design import build_geometry, resolve_asset_directory, svg, validate_assets

HERE = Path(__file__).resolve().parent
NODE = Path(
    "/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node"
)
TEMPLATE = HERE / "figure1_framework.html"
EXPORTER = HERE / "render_figure1_html.mjs"


def render_framework(out_dir: Path, asset_dir: Path | None = None) -> list[Path]:
    """Compile/render curated sources, then replace only verified figure files."""
    out_dir = Path(out_dir)
    asset_dir = resolve_asset_directory(asset_dir)
    spec = build_geometry(asset_dir)
    width, height = spec["width_inches"], spec["height_inches"]
    if width > S.WIDTH or height > S.MAX_HEIGHT:
        raise ValueError(
            f"Figure1 {width}×{height}in exceeds the approved plate envelope"
        )
    template = TEMPLATE.read_text()
    if template.count("{{svg}}") != 1 or template.count("{{width_px}}") != 1:
        raise ValueError(
            "Figure1 template must have one geometry and one width binding"
        )
    html = template.replace("{{svg}}", svg(spec)).replace(
        "{{width_px}}", str(width * 96)
    )
    inputs = [
        TEMPLATE,
        EXPORTER,
        HERE / "png_resolution.mjs",
        Path(__file__),
        HERE / "figure1_design.py",
        HERE / "figure1_geometry.json",
        HERE / "style.py",
        asset_dir / "asset_sources.json",
    ]
    inputs.extend(asset_dir / n["filename"] for n in spec["asset_provenance"]["assets"])
    inputs.extend(
        Path(row["curated_path"])
        for row in spec["asset_provenance"].get("curated_sources", [])
    )
    hashes = {
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
    }
    provenance = {
        "source_sha256": hashes,
        "size_inches": [width, height],
        "word_embedding_width_inches": 6.5,
        "embedded_asset_sources": spec["asset_provenance"],
        "geometry_source": "figure1_geometry.json through figure1_design.py",
        "new_scientific_fits": 0,
        "powerpoint_export": "Explicit export_figure1_pptx.py --out; ordinary rendering does not write PPTX.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure1-build-", dir=out_dir) as tmp:
        stage = Path(tmp)
        path = stage / "figure1.html"
        path.write_text(html)
        (stage / "figure1.geometry.json").write_text(
            json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
        )
        subprocess.run(
            [
                str(NODE),
                str(EXPORTER),
                str(path),
                str(stage),
                str(width),
                str(height),
                str(S.MAX_HEIGHT),
            ],
            check=True,
        )
        report = json.loads((stage / "figure1.browser.json").read_text())
        provenance["primary_png_sha256"] = hashlib.sha256((stage / "figure1.png").read_bytes()).hexdigest()
        provenance["png_resolution_metadata"] = report["png_resolution_metadata"]
        if report["png_sha256"] != provenance["primary_png_sha256"]:
            raise ValueError("Figure1 primary PNG differs from its post-capture metadata report")
        if report["out_of_bounds"] or report["text_overlaps"]:
            raise ValueError(
                "Figure1 needs layout correction: "
                + json.dumps(
                    {
                        "out_of_bounds": report["out_of_bounds"],
                        "text_overlaps": report["text_overlaps"],
                    }
                )
            )
        validate_assets(asset_dir)
        for p in inputs:
            if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p.resolve())]:
                raise ValueError(f"Figure1 source changed during export: {p}")
        (stage / "figure1.html_provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )
        for name in (
            "figure1.html",
            "figure1.svg",
            "figure1.png",
            "figure1.word-width.png",
            "figure1.browser.json",
            "figure1.html_provenance.json",
            "figure1.geometry.json",
        ):
            (stage / name).replace(out_dir / name)
    return [out_dir / "figure1.png", out_dir / "figure1.svg"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=None)
    args = parser.parse_args()
    for rendered in render_framework(args.out, args.assets):
        print(rendered)
