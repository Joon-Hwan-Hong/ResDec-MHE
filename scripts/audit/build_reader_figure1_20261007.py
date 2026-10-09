"""Build the approved medial Figure 1 from the protected current geometry.

Only existing source assets and display geometry are used. Stage the geometry,
HTML and a new editable PowerPoint; leave the live geometry and author files intact.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from matplotlib import colormaps
from matplotlib.colors import to_hex

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts/manuscript/figures"
WORK = ROOT / ".scratchpad/reader_revision_20261007/figure1"
OLD = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets_20261007"
NEW = OLD.with_name("figure1_assets_medial_20261007")
ANATOMY = ROOT / ".scratchpad/reader_revision_20261007/anatomy"
NODE = "/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node"
sys.path.insert(0, str(HERE))
from export_figure1_pptx import export_geometry
from figure1_design import required_assets, svg, validate_assets


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    protected = [ROOT / "docs/manuscript/manuscript.docx", HERE / "figure1_geometry.json",
                 *sorted((ROOT / "docs/manuscript").glob("figure1*.pptx"))]
    before = {str(p): sha(p) for p in protected}
    spec = copy.deepcopy(json.loads((HERE / "figure1_geometry.json").read_text()))
    source = copy.deepcopy(json.loads((OLD / "asset_sources.json").read_text()))
    if NEW.exists():
        validate_assets(NEW, {a["filename"] for a in json.loads((NEW / "asset_sources.json").read_text())["assets"]})
        for p in OLD.rglob("*"):
            if p.is_file() and p.name != "asset_sources.json" and sha(p) != sha(NEW / p.relative_to(OLD)):
                raise ValueError(f"Copied protected source changed: {p}")
    else:
        shutil.copytree(OLD, NEW)
    for key in ("rosmap", "seaad", "psychad"):
        for suffix in ("png", "svg", "plotly.json"):
            shutil.copyfile(ANATOMY / f"{key}_anatomy_medial.{suffix}", NEW / f"{key}_anatomy_medial.{suffix}")
        shutil.copyfile(ANATOMY / f"{key}_anatomy_medial.html", NEW / "viewers" / f"{key}_anatomy_medial.html")
    for name in ("medial_anatomy_manifest.json", "rosmap_primary_region_audit.json",
                 "rosmap_primary_region_audit.md", "consumed_anatomy_maps.json",
                 "right_hemisphere_source_meshes.npz", "green2024_primary_fulltext.txt",
                 "liu2025_primary_fulltext.txt"):
        shutil.copyfile(ANATOMY / name, NEW / "source_manifests" / name)
    lookup = {n["id"]: n for n in spec["nodes"]}
    for n in spec["nodes"]:
        if n["kind"] != "image":
            continue
        filename = Path(n["path"]).name
        if n["id"].endswith("-brain"):
            key = n["id"].split("-")[1]
            filename = f"{key}_anatomy_medial.png"
            n["role"] = "Exact original right-hemisphere ROI meshes in medial view; broad sampled-region proxies"
            n["viewer"] = f"viewers/{key}_anatomy_medial.html"
            n["viewer_path"] = str(NEW / n["viewer"])
            # HTML and PPTX receive the same undistorted source image geometry.
            iw, ih = struct.unpack(">II", (NEW / filename).read_bytes()[16:24])
            n["w"] = 198 if key == "rosmap" else 170
            n["h"] = n["w"] * ih / iw
            n["x"] = 69 if key == "rosmap" else (82 if key == "psychad" else 633)
            n["y"] = 111 if key == "rosmap" else 576
        n["path"] = str(NEW / filename)
        n["sha256"] = sha(NEW / filename)
        entry = next(a for a in source["assets"] if a["id"] == n["id"])
        entry.update(filename=filename, sha256=n["sha256"], role=n["role"], original_path=n["path"])
    lookup["A-rosmap-regions"].update(text="6 brain regions", x=85, w=170)
    lookup["A-seaad-regions"]["text"] = "10 brain regions"
    lookup["C-label-1"].update(text="Brain–blood correspondence", size=18.2)
    # Scope the existing class colours; sampled anatomy uses neutral fill.
    n = copy.deepcopy(lookup["A-key-name-0"])
    n.update(id="A-umap-key-scope", text="UMAP classes", x=50, y=744, w=240, size=17.8, color="53616B")
    spec["nodes"].append(n)
    # Decode blood colour direction locally without irrelevant extrema.
    blood_key = [(label, to_hex(colormaps["PuOr_r"](value)).lstrip("#").upper())
                 for label, value in [("−", 0.0), ("0", 0.5), ("+", 1.0)]]
    for k, (label, colour) in enumerate(blood_key):
        spec["nodes"].append(dict(kind="rect", id=f"A-blood-key-{k}", x=841 + k*40, y=473,
                                  w=18, h=10, fill=colour, stroke="53616B", r=0, sw=.6))
        t = copy.deepcopy(n)
        t.update(id=f"A-blood-key-label-{k}", text=label, x=861+k*40, y=469, w=17, size=17.8)
        spec["nodes"].append(t)
    source.update(schema="medial-three-panel-reader-20261007",
                  anatomy="Six broad ROSMAP regions, including PFC from both sources; original BA9/BA10 source samples distinguished in Methods. Right-hemisphere medial atlas proxies.",
                  anatomy_colour_scope="Neutral sampled-region fill and parcel boundaries; UMAP colours encode cell classes only.",
                  hemisphere_scope="Right hemisphere is illustrative anatomical context, not a statement of specimen laterality.")
    # Curate and pin every copied/new local input, keeping old source records intact.
    source["curated_sources"] = [dict(curated_path=str(p), sha256=sha(p))
                                 for p in sorted(NEW.rglob("*"))
                                 if p.is_file() and p.name != "asset_sources.json"]
    write_json(NEW / "asset_sources.json", source)
    spec["asset_directory"] = str(NEW.relative_to(ROOT))
    spec["asset_provenance"] = validate_assets(NEW, required_assets(spec))
    write_json(WORK / "figure1.geometry.json", spec)
    template = (HERE / "figure1_framework.html").read_text()
    (WORK / "figure1.html").write_text(template.replace("{{svg}}", svg(spec)).replace("{{width_px}}", str(spec["width_inches"]*96)))
    subprocess.run([NODE, str(HERE / "render_figure1_html.mjs"), str(WORK / "figure1.html"),
                    str(WORK), str(spec["width_inches"]), str(spec["height_inches"]), "9"], check=True)
    report = json.loads((WORK / "figure1.browser.json").read_text())
    if report["out_of_bounds"] or report["text_overlaps"]:
        raise ValueError({"bounds":report["out_of_bounds"], "overlaps":report["text_overlaps"]})
    pptx = WORK / "figure1_revised_20261007.pptx"
    export_geometry(spec, pptx, overwrite=True)
    assert before == {str(p):sha(p) for p in protected}
    write_json(WORK / "build_audit.json", dict(protected_exact=before, geometry_sha256=sha(WORK / "figure1.geometry.json"),
        source_assets_sha256=sha(NEW / "asset_sources.json"), source_images=source["assets"],
        png_sha256=sha(WORK / "figure1.png"), pptx_sha256=sha(pptx),
        science_runs=0, source_image_aspect_preserved=True, panels=spec["panels"], arrows=len(spec["local_arrows"])))
    print(json.dumps({"png":str(WORK / "figure1.png"), "pptx":str(pptx), "protected_exact":True}))


if __name__ == "__main__":
    main()
