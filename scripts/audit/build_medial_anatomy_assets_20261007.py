"""Stage right-medial cohort anatomy from the preserved atlas mesh arrays.

Only a hemisphere selection, camera, coverage fill, and projected boundaries
change. There are no tissue remappings, source coordinate changes, or fits.
The final PNG and WebGL-backed SVG are exported by the adjacent Chrome module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets_20261007"
MESH = ROOT / ".scratchpad/framework_reframing_20261006/anatomy/cohort_anatomy_meshes.npz"
DEFAULT_OUT = ROOT / ".scratchpad/reader_revision_20261007/anatomy"
CAMERA = {
    "eye": {"x": -2.4, "y": 0.0, "z": 0.0},
    "up": {"x": 0.0, "y": 0.0, "z": 1.0},
    "center": {"x": 0.0, "y": 0.0, "z": 0.0},
    "projection": {"type": "orthographic"},
}
INK, COVERAGE, SHELL = "#475159", "#8B969E", "#D7DDE1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def select_hemisphere(vertices, faces):
    """Select original complete triangles on x>=0; no vertices are interpolated."""
    selected_face_rows = np.flatnonzero((vertices[faces, 0] >= 0).all(axis=1))
    original_vertex_rows = np.unique(faces[selected_face_rows])
    index = np.full(len(vertices), -1, dtype=np.int32)
    index[original_vertex_rows] = np.arange(len(original_vertex_rows))
    return vertices[original_vertex_rows], index[faces[selected_face_rows]], original_vertex_rows, selected_face_rows


def projected_rings(vertices, faces):
    """Exact orthographic union of source triangles in the y/z plane.

    These are apparent projected parcel boundaries, not new dissection bounds.
    Zero-area projected triangles contribute no area. No smoothing, buffer,
    convex hull, or simplification is applied.
    """
    tri = vertices[faces][:, :, 1:3].astype(np.float64)
    twice_area = ((tri[:, 1, 0]-tri[:, 0, 0])*(tri[:, 2, 1]-tri[:, 0, 1])
                  - (tri[:, 1, 1]-tri[:, 0, 1])*(tri[:, 2, 0]-tri[:, 0, 0]))
    shape = unary_union([Polygon(points) for points in tri[twice_area != 0]])
    parts = [shape] if shape.geom_type == "Polygon" else list(shape.geoms)
    return [np.asarray(part.exterior.coords) for part in parts if part.geom_type == "Polygon"]


def mesh_trace(vertices, faces, name, opacity):
    return go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=SHELL if name == "Right-hemisphere context" else COVERAGE,
        opacity=opacity, name=name, flatshading=False,
        showlegend=False, showscale=False, hovertemplate=name+"<extra></extra>",
        lighting={"ambient": .88, "diffuse": .30, "specular": .04, "roughness": .98},
        lightposition={"x": -150, "y": -80, "z": 200},
    )


def outline_trace(rings, name, width):
    # x=-7 puts the apparent contour before every right-labelled atlas parcel.
    # For this exact orthographic -x camera, its projected y/z position is exact.
    coords = np.concatenate([np.vstack([np.column_stack([np.full(len(r), -7.), r]),
                                        [np.nan, np.nan, np.nan]]) for r in rings])
    return go.Scatter3d(x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                        mode="lines", line={"color": INK, "width": width},
                        name=name, hoverinfo="skip", showlegend=False)


def viewer_html(fig):
    # Apparent boundaries belong to the fixed medial projection. On rotation,
    # show only the genuine 3D meshes; resetting restores the exact export view.
    post = """
    const graph=document.getElementById('cohort-anatomy');
    const fixedCamera=JSON.parse(JSON.stringify(graph.layout.scene.camera));
    const fixedAnnotations=JSON.parse(JSON.stringify(graph.layout.scene.annotations));
    const lines=graph.data.map((t,i)=>t.type==='scatter3d'?i:-1).filter(i=>i>=0);
    let projected=true;
    graph.on('plotly_relayout',event=>{
      if(!projected||!Object.keys(event).some(k=>k.startsWith('scene.camera')))return;
      projected=false;
      Plotly.restyle(graph,{visible:false},lines);
      Plotly.relayout(graph,{'scene.annotations':[]});
    });
    const reset=document.getElementById('reset-medial');
    reset.onclick=async()=>{
      await Plotly.relayout(graph,{'scene.camera':fixedCamera,'scene.annotations':fixedAnnotations});
      await Plotly.restyle(graph,{visible:true},lines);
      projected=true;
    };
    """
    html = fig.to_html(include_plotlyjs=False, full_html=True,
                       div_id="cohort-anatomy", post_script=post, config={"displaylogo": False})
    html = html.replace("<head>", '<head><script src="plotly.min.js"></script>', 1)
    return html.replace("<body>", '<body><div style="font:14px Arial;color:#475159;padding:8px">'
                        'Right hemisphere from the medial side. Drag to rotate. '
                        '<button id="reset-medial">Reset medial view</button></div>', 1)


def display_groups(cohort, source_regions):
    """Coarse display groups retain the separately documented dissections."""
    if cohort != "ROSMAP":
        return source_regions
    frontal = source_regions[:2]
    return [{"site": "Prefrontal cortex", "labels": [label for r in frontal for label in r["labels"]],
             "colour": COVERAGE,
             "source_dissection_sites": [r["site"] for r in frontal],
             "scope": "One coarse anatomical/model display group combines BA9 DLPFC and BA10 frontal-pole source dissections; both original frontal proxies retained."},
            *source_regions[2:]]


def finalize_exports(out):
    """Crop exact exports identically across cohorts and save actual-size proof."""
    stems = [out / f"{slug}_anatomy_medial" for slug in ("rosmap", "seaad", "psychad")]
    images = [Image.open(str(stem)+"_full.png").convert("RGBA") for stem in stems]
    boxes = [im.getchannel("A").getbbox() for im in images]
    assert all(box is not None for box in boxes)
    assert all(im.size == (1800, 1120) for im in images)
    crop = (max(0, min(b[0] for b in boxes)-18), max(0, min(b[1] for b in boxes)-18),
            min(1800, max(b[2] for b in boxes)+18), min(1120, max(b[3] for b in boxes)+18))
    outputs = []
    proof = Image.new("RGB", (440, 150), "white")
    d = ImageDraw.Draw(proof)
    for j, (stem, im, box) in enumerate(zip(stems, images, boxes)):
        cropped = im.crop(crop)
        png = stem.with_suffix(".png")
        cropped.save(png)
        white = Image.new("RGBA", cropped.size, "white")
        white.alpha_composite(cropped)
        white.convert("RGB").save(str(stem)+"_white.png")
        # Plotly's SVG includes its source WebGL raster and vector annotations.
        svg = ET.parse(str(stem)+"_full.svg")
        root = svg.getroot()
        root.set("viewBox", " ".join(str(v/2) for v in (crop[0], crop[1], crop[2]-crop[0], crop[3]-crop[1])))
        root.set("width", str((crop[2]-crop[0])/2))
        root.set("height", str((crop[3]-crop[1])/2))
        svg.write(stem.with_suffix(".svg"), encoding="utf-8", xml_declaration=True)
        display_width = 125  #224/1120*6.5in*96ppi: current F1 brain width.
        display_height = round(display_width*cropped.height/cropped.width)
        small = white.convert("RGB").resize((display_width, display_height), Image.Resampling.LANCZOS)
        small.save(str(stem)+"_word-width.png")
        proof.paste(small, (j*145+8, 24))
        d.text((j*145+8, 6), ["ROSMAP", "SEA-AD", "PsychAD"][j], fill=INK)
        outputs.append({"cohort": stem.name.split("_")[0], "png": str(png), "png_sha256": sha(png),
                        "svg": str(stem.with_suffix(".svg")), "svg_sha256": sha(stem.with_suffix(".svg")),
                        "output_dimensions": list(cropped.size), "full_alpha_bbox": list(box),
                        "crop_box_exact": list(crop), "aspect_ratio": cropped.width/cropped.height,
                        "word_display_width_pixels": display_width,
                        "word_display_dimensions": [display_width, display_height],
                        "A_P_label_points_at_word_width": 43*2/cropped.width*display_width*72/96,
                        "svg_is_webgl_backed": True})
    d.text((8, 129), "Right hemisphere, medial view; atlas proxies", fill=INK)
    proof.save(out / "medial_anatomy_word-width.png")
    manifest_path = out / "medial_anatomy_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["exports"] = outputs
    manifest["export_crop"] = "Identical union alpha-bounding crop for all cohorts, with18px padding; no resizing/deformation in source PNG"
    manifest["producer_sha256"] = sha(Path(__file__))
    manifest["browser_render_sha256"] = sha(out / "medial_anatomy_browser.json")
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"crop": crop, "assets": outputs}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--finalize-exports", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if ROOT / ".scratchpad" not in out.parents:
        raise ValueError("This staging producer only writes within project .scratchpad")
    out.mkdir(parents=True, exist_ok=True)
    if args.finalize_exports:
        finalize_exports(out)
        return
    source_manifest = BUNDLE / "source_manifests/anatomy_manifest.json"
    catalogue_path = BUNDLE / "source_manifests/atlas_catalogue.json"
    manifest = json.loads(source_manifest.read_text())
    catalogue = {r["voxel_label"]: r for r in json.loads(catalogue_path.read_text())}
    inputs = [MESH, source_manifest, catalogue_path, BUNDLE / "viewers/plotly.min.js"]
    source_pins = {str(p): sha(p) for p in inputs}
    audit_path = out / "rosmap_primary_region_audit.json"
    if not audit_path.exists():
        raise ValueError("Primary tissue-site audit must precede this producer")
    audit = json.loads(audit_path.read_text())
    if audit["upstream_manifest_audit"]["seven_site_claim"] != "PASS against original primary source, independent of synthesized atlas_manifest":
        raise ValueError("Unresolved original tissue definitions")
    source_pins[str(audit_path)] = sha(audit_path)
    cached = np.load(MESH)
    staged = {}
    shell_v, shell_f, shell_vrows, shell_frows = select_hemisphere(cached["shell_vertices"], cached["shell_faces"])
    assert np.array_equal(shell_v, cached["shell_vertices"][shell_vrows])
    shell_rings = projected_rings(shell_v, shell_f)
    staged.update(shell_vertices=shell_v, shell_faces=shell_f,
                  shell_source_vertex_rows=shell_vrows, shell_source_face_rows=shell_frows)
    needed = sorted({label for view in manifest["views"] for r in view["regions"]
                     for label in r["labels"] if catalogue[label]["name"].startswith("R.")})
    rings = {}
    mesh_proof = []
    for label in needed:
        v, f = cached[f"roi_{label}_vertices"], cached[f"roi_{label}_faces"]
        # The preserved atlas has minor midline crossings in right-labelled
        # parcels. Laterality is defined by its explicit R. labels; do not clip
        # original ROI vertices to conceal those source geometry features.
        staged[f"roi_{label}_vertices"] = v
        staged[f"roi_{label}_faces"] = f
        rings[label] = projected_rings(v, f)
        mesh_proof.append({"label": label, "name": catalogue[label]["name"],
                           "vertices_sha256": array_sha(v), "faces_sha256": array_sha(f),
                           "cached_vertices_exact": True, "cached_faces_exact": True,
                           "source_vertices_x_below_zero": int((v[:, 0] < 0).sum()),
                           "centroid_world_mm_exact": catalogue[label]["centroid_world_mm"],
                           "world_mm_extents": [v.min(axis=0).tolist(), v.max(axis=0).tolist()]})
    mesh_out = out / "right_hemisphere_source_meshes.npz"
    np.savez_compressed(mesh_out, **staged)
    records = []
    for view in manifest["views"]:
        cohort = view["cohort"]
        slug = cohort.lower().replace("-", "")
        fig = go.Figure()
        fig.add_trace(mesh_trace(shell_v, shell_f, "Right-hemisphere context", .16))
        region_records = []
        boundaries = []
        for region in view["regions"]:
            right_labels = [label for label in region["labels"] if label in needed]
            assert len(right_labels) * 2 == len(region["labels"])
            region_records.append({**region, "source_bilateral_labels": region["labels"],
                                   "labels": right_labels, "colour": COVERAGE})
            for label in right_labels:
                # More opaque deep parcels remain visible through cortical proxies.
                opacity = .86 if label in (75, 78) else .48
                fig.add_trace(mesh_trace(staged[f"roi_{label}_vertices"], staged[f"roi_{label}_faces"],
                                         region["site"]+": "+catalogue[label]["name"], opacity))
                boundaries.append(outline_trace(rings[label], "Projected parcel boundary: "+catalogue[label]["name"], 2.8))
        for boundary in boundaries:
            fig.add_trace(boundary)
        fig.add_trace(outline_trace(shell_rings, "Right-hemisphere outer silhouette", 6.5))
        fig.update_layout(
            width=900, height=560, margin={"l": 0, "r": 0, "t": 0, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            scene={"xaxis": {"visible": False, "range": [-9, 74]},
                   "yaxis": {"visible": False, "range": [-121, 85]},
                   "zaxis": {"visible": False, "range": [-75, 87]},
                   "aspectmode": "data", "bgcolor": "rgba(0,0,0,0)",
                   "camera": CAMERA,
                   "annotations": [
                       {"text": "A", "x": -7, "y": 80, "z": -18, "showarrow": False,
                        "font": {"size": 43, "color": INK}},
                       {"text": "P", "x": -7, "y": -116, "z": -18, "showarrow": False,
                        "font": {"size": 43, "color": INK}},
                   ]},
        )
        stem = out / f"{slug}_anatomy_medial"
        fig.write_json(stem.with_suffix(".plotly.json"))
        # Reuse the exact bundled Plotly library instead of retrieving/installing one.
        stem.with_suffix(".html").write_text(viewer_html(fig))
        records.append({"cohort": cohort, "stem": str(stem), "camera": CAMERA,
                        "regions": region_records,
                        "display_groups": display_groups(cohort, region_records),
                        "display_group_count": 6 if cohort == "ROSMAP" else 10 if cohort == "SEA-AD" else 1,
                        "dissection_site_count": 7 if cohort == "ROSMAP" else 10 if cohort == "SEA-AD" else 1,
                        "true_source_site_count": 7 if cohort == "ROSMAP" else 10 if cohort == "SEA-AD" else 1,
                        "render_proxy_groups": len(region_records),
                        "html_sha256": sha(stem.with_suffix(".html")),
                        "plotly_json_sha256": sha(stem.with_suffix(".plotly.json")),
                        "mesh_roi_trace_count": sum(len(r["labels"]) for r in region_records),
                        "hemisphere": "Right atlas hemisphere, viewed from medial (-x) side",
                        "sampling_laterality_claim": False})
        print(cohort, "right-medial assets staged", flush=True)
    shutil.copyfile(BUNDLE / "viewers/plotly.min.js", out / "plotly.min.js")
    assert all(sha(p) == pin for p, pin in source_pins.items())
    report = {
        "scope": "Anatomy assets only; original atlas ROI geometry and coverage mapping preserved; no scientific estimate or canonical write",
        "producer": str(Path(__file__)), "producer_sha256": sha(Path(__file__)),
        "source_pins": source_pins, "input_source_files_unchanged": True,
        "mesh_stage": str(mesh_out), "mesh_stage_sha256": sha(mesh_out),
        "source_geometry_proof": mesh_proof,
        "hemisphere_selection": {"rule": "Right atlas names R.; context complete triangles with all source vertices x>=0",
                                  "shell_source_vertex_rows_sha256": array_sha(shell_vrows),
                                  "shell_source_face_rows_sha256": array_sha(shell_frows),
                                  "shell_original_vertices_exact": True,
                                  "shell_original_faces_reindexed_exact": True,
                                  "no_interpolation_or_new_cap": True},
        "outline_method": "Union of exact source mesh triangles projected to y/z under orthographic -x camera; exterior rings, no smoothing/buffering/hull/simplification",
        "palette": {"coverage": COVERAGE, "context": SHELL, "boundaries": INK,
                    "meaning": "Neutral fill indicates sampled anatomical proxy coverage; it does not encode cell class, effect or result",
                    "context_opacity": .16, "cortical_opacity": .48, "deep_opacity": .86,
                    "outer_outline_canvas_px": 6.5, "parcel_outline_canvas_px": 2.8},
        "camera": CAMERA,
        "scope_qualifications": [
            "Right hemisphere is a visualization choice, not a tissue-side claim.",
            "Atlas R. labels define ROI laterality; original minor midline crossings in those parcel meshes remain unchanged.",
            "All proxies are broader than actual dissection bounds.",
            "BA10 frontal pole uses the preserved rostral-middle-frontal proxy; this atlas lacks a dedicated BA10 parcel.",
            "ROSMAP displays six coarse anatomical/model groups; BA9 DLPFC and BA10 frontal pole remain distinct among seven source dissection sites.",
            "Anterior thalamus uses whole-thalamus proxy.",
            "SEA-AD MEC and LEC remain two actual regions sharing one entorhinal proxy; all10 sites retained.",
            "Projected parcel boundaries are visible silhouettes, not invented atlas subdivisions.",
        ],
        "views": records, "scientific_inference_run": False, "canonical_files_changed": False,
    }
    (out / "medial_anatomy_manifest.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
