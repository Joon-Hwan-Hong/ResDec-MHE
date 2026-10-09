"""Build a staged four-panel, native-editable framework illustration.

Uses verified existing anatomy/UMAP images and cached molecular input displays.
No scientific fit, embedding, canonical figure, author file or Word write occurs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / ".scratchpad/framework_reframing_20261006"
OUT = STAGE / "root/figure1"
ANATOMY = STAGE / "anatomy"
ASSETS = STAGE / "root/assets"
sys.path.insert(0, str(ROOT / "scripts/manuscript/figures"))
from export_figure1_pptx import export_geometry
from figure1_design import svg

WIDTH, HEIGHT = 1120, 1380
NODE = "/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node"
C = {
    "ink": "20313D",
    "muted": "53616B",
    "rule": "D1D9DE",
    "brain": "0072B2",
    "blood": "B65E00",
    "model": "287D72",
    "model_light": "F1F7F5",
    "white": "FFFFFF",
}
CAPTION = (
    "Figure 1 | Cohorts, molecular inputs and the integrated prediction framework. "
    "A) Anatomical coverage and existing provider UMAPs for ROSMAP, SEA-AD and PsychAD. "
    "Bilateral atlas parcels approximate sampled sites. Brain hues mark frontal sites (blue/orange), "
    "other cortex (green), entorhinal cortex (pink), hippocampus (yellow) and thalamus (purple). "
    "ROSMAP includes a six-region resource plus a separate DLPFC resource. Its displayed UMAP is the "
    "111-donor multiregion resource; SEA-AD shows the shared provider embedding across ten regions, "
    "and PsychAD retains its frozen 762-donor Mount Sinai input roster. Displayed nuclei retain "
    "the provider coordinates. Colours group native labels into eight broad classes; "
    "UMAP geometry belongs to each provider embedding. "
    "B) Actual example brain input matrices, labelled by their dimensions, and five ROSMAP blood "
    "assay input displays. Brain matrices contain population-average and individual-nucleus normalized "
    "log expression on a shared bilbao scale. Blood matrices show transformed model-input features "
    "from sixteen complete-assay donors, independently standardized by feature for display on a "
    "zero-centred purple–orange scale. Brain and blood examples have distinct donor sets. "
    "C) Foundation prediction and molecular encoders are integrated in ResDec-MHE. Brain models summarize "
    "population expression, expression-derived communication and individual nuclei; blood variants encode assay profiles. "
    "Models use alternative or combined inputs, with autopsy pathology and donor covariates where "
    "specified. Blood variants include neural-only and separately fitted foundation-plus-encoder models. "
    "Tissue variants also predict historical cognitive decline. "
    "D) Schematic output formats depict cellular/gene interrogation, measured brain–blood relationships "
    "and cognitive timing; they contain no study estimates. DLPFC, dorsolateral prefrontal cortex; "
    "OPC, oligodendrocyte precursor."
)
PROTECTED = [
    ROOT / "docs/manuscript/manuscript.docx",
    ROOT / "docs/manuscript/figure1_editable.pptx",
    ROOT / "docs/manuscript/figure1_revised_20261006.pptx",
    ROOT / "outputs/canonical/manuscript_figures/figure1.png",
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def geometry(allow_missing=False):
    nodes, arrows, assets = [], [], []

    def add(kind, name, **kw):
        nodes.append(dict(kind=kind, id=name, **kw))

    def rect(name, x, y, w, h, fill=None, stroke=None, r=0, sw=1.4):
        add("rect", name, x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, r=r, sw=sw)

    def ellipse(name, x, y, w, h, fill=None, stroke=None, sw=1.4):
        add("ellipse", name, x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, sw=sw)

    def txt(name, value, x, y, w, size=21, align="left", bold=False, col=None):
        add(
            "text",
            name,
            text=value,
            x=x,
            y=y,
            w=w,
            h=len(value.split("\n")) * size * 1.15 + 3,
            size=size,
            align=align,
            bold=bold,
            italic=False,
            color=col or C["ink"],
        )

    def line(name, pts, col=None, sw=1.8, arrow=False):
        col = col or C["rule"]
        add("path", name, points=pts, stroke=col, sw=sw)
        if arrow:
            x, y = pts[-1]
            px, py = pts[-2]
            a = math.atan2(y - py, x - px)
            add(
                "polygon",
                name + "-head",
                points=[
                    [x, y],
                    [
                        x - 10 * math.cos(a) + 4.5 * math.sin(a),
                        y - 10 * math.sin(a) - 4.5 * math.cos(a),
                    ],
                    [
                        x - 10 * math.cos(a) - 4.5 * math.sin(a),
                        y - 10 * math.sin(a) + 4.5 * math.cos(a),
                    ],
                ],
                fill=col,
                stroke=None,
                sw=0,
            )
            arrows.append({"id": name, "panel": "C", "points": pts})

    def img(name, path, x, y, w, h, role):
        path = Path(path)
        if not path.exists() and not allow_missing:
            raise FileNotFoundError(path)
        digest = sha(path) if path.exists() else None
        add(
            "image",
            name,
            path=str(path),
            x=x,
            y=y,
            w=w,
            h=h,
            role=role,
            sha256=digest,
            crop_bottom=0,
        )
        assets.append({"id": name, "path": str(path), "sha256": digest, "role": role})

    def panel(letter, title, y):
        if y > 0:
            line(letter + "-separator", [[28, y - 16], [1092, y - 16]], sw=1.25)
        txt(letter + "-letter", letter, 30, y, 35, 31, bold=True)
        txt(letter + "-title", title, 77, y, 980, 30, bold=True)

    rect("background", 0, 0, WIDTH, HEIGHT, C["white"])
    # A: three equal peer cohort cards; anatomy and real provider embedding.
    panel("A", "Cohorts", 16)
    cards = [
        ("rosmap", "ROSMAP", "Six-region resource + DLPFC", 35),
        ("seaad", "SEA-AD", "Ten brain regions", 399),
        ("psychad", "PsychAD", "DLPFC", 763),
    ]
    for key, name, scope, x in cards:
        txt("A-" + key + "-name", name, x, 65, 324, 25, align="center", bold=True)
        if key != "rosmap":
            img(
                "A-" + key + "-logo",
                ROOT
                / f"outputs/canonical/manuscript_figures/figure1_assets_revised/{key}_logo.png",
                x + 4,
                62,
                35,
                35,
                "Official existing cohort logo",
            )
        img(
            "A-" + key + "-brain",
            ANATOMY / (key + "_anatomy.png"),
            x + 5,
            108,
            149,
            155,
            "Atlas-based approximate cohort anatomical sampling coverage",
        )
        img(
            "A-" + key + "-umap",
            ANATOMY / (key + "_existing_umap.png"),
            x + 169,
            108,
            149,
            155,
            "Existing provider UMAP coordinates, source-resource overview",
        )
        txt("A-" + key + "-scope", scope, x, 278, 324, 20, align="center")
    txt(
        "A-umap-key-label",
        "UMAP cell classes",
        39,
        316,
        186,
        18,
        bold=True,
        col=C["muted"],
    )
    classes = json.loads((ANATOMY / "umap_manifest.json").read_text())[
        "broad_class_display_mapping"
    ]
    labels = [
        "Excitatory neurons",
        "Inhibitory neurons",
        "Astrocytes",
        "Oligodendrocytes",
        "OPCs",
        "Microglia / immune",
        "Vascular cells",
        "Other glia",
    ]
    for k, (label, col) in enumerate(zip(labels, classes["colours"])):
        x = 233 + (k % 4) * 211
        y = 316 + (k // 4) * 29
        ellipse(f"A-key-dot-{k}", x, y + 4, 12, 12, col.lstrip("#"))
        txt(f"A-key-name-{k}", label, x + 20, y, 190, 17.8)
    # B: brain inputs and equally prominent named blood modalities.
    panel("B", "Molecular inputs", 394)
    txt(
        "B-brain-header",
        "Brain RNA",
        39,
        444,
        410,
        23,
        bold=True,
        align="center",
        col=C["brain"],
    )
    txt(
        "B-blood-header",
        "Ante-mortem blood · ROSMAP",
        478,
        444,
        606,
        23,
        bold=True,
        align="center",
        col=C["blood"],
    )
    img(
        "B-population-matrix",
        ASSETS / "brain_population_bilbao.png",
        52,
        505,
        188,
        151,
        "Actual ROSMAP population-average expression matrix",
    )
    img(
        "B-nucleus-matrix",
        ASSETS / "brain_nuclei_bilbao.png",
        267,
        505,
        188,
        151,
        "Actual ROSMAP within-population nucleus expression matrix",
    )
    txt("B-population-label", "Population averages", 47, 483, 205, 18.5, align="center")
    txt("B-nucleus-label", "Individual nuclei", 260, 483, 205, 18.5, align="center")
    txt("B-population-dims", "Populations × genes", 47, 670, 205, 18.5, align="center")
    txt("B-nucleus-dims", "Nuclei × genes", 260, 670, 205, 18.5, align="center")
    assays = [
        ("metabolon", "Serum\nmetabolites"),
        ("baker", "Serum\nlipids"),
        ("leiden", "Serum\noxylipins"),
        ("somascan", "Plasma\nproteins"),
        ("monocyte", "Monocyte\nRNA"),
    ]
    for k, (key, label) in enumerate(assays):
        x = 480 + k * 122
        txt("B-" + key + "-label", label, x, 483, 111, 18.5, align="center")
        img(
            "B-" + key + "-matrix",
            ASSETS / f"blood_{key}_features.png",
            x + 5,
            537,
            103,
            119,
            "Actual cached transformed " + key + " assay features by donor",
        )
    txt("B-blood-dims", "Donors × assay features", 478, 670, 606, 18.5, align="center")
    txt(
        "B-brain-scale",
        "Normalized log expression",
        39,
        704,
        410,
        17.8,
        align="center",
        col=C["muted"],
    )
    txt(
        "B-blood-scale",
        "Encoded feature z-score",
        478,
        704,
        606,
        17.8,
        align="center",
        col=C["muted"],
    )
    import numpy as np
    from matplotlib import colormaps

    palette = np.loadtxt(ASSETS / "palettes/bilbao.txt")
    to_hex = lambda a: "".join(f"{round(float(v) * 255):02X}" for v in a[:3])
    for k in range(64):
        rect(
            "B-brain-colour-" + str(k),
            85 + k * 4.3,
            736,
            4.4,
            10,
            to_hex(palette[round(k * (len(palette) - 1) / 63)]),
        )
        rect(
            "B-blood-colour-" + str(k),
            582 + k * 5.88,
            736,
            6,
            10,
            to_hex(colormaps["PuOr_r"](k / 63)),
        )
    txt("B-brain-min", "0", 54, 731, 25, 17.8, align="center")
    txt("B-brain-max", "7.14", 369, 731, 63, 17.8, align="center")
    txt("B-blood-min", "−3.54", 496, 731, 74, 17.8, align="center")
    txt("B-blood-max", "+3.54", 971, 731, 86, 17.8, align="center")
    # C: fused model with concrete summary glyphs and one local output arrow.
    panel("C", "Integrated prediction", 775)
    rect(
        "C-integrated-shell",
        36,
        824,
        824,
        295,
        C["model_light"],
        C["model"],
        r=12,
        sw=1.6,
    )
    txt("C-framework-name", "ResDec-MHE", 59, 842, 180, 25, bold=True, col=C["model"])
    txt(
        "C-framework-function",
        "Foundation model + molecular encoders",
        267,
        846,
        565,
        22,
        bold=True,
        align="center",
    )
    # Mean profiles attached to graph nodes, showing population-level information.
    pts = [(113, 925), (183, 905), (244, 933), (229, 1006), (143, 1000)]
    for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 4)]):
        line(
            "C-population-edge-" + str(k), [list(pts[i]), list(pts[j])], C["brain"], 1.6
        )
    for k, (x, y) in enumerate(pts):
        ellipse(
            "C-population-node-" + str(k),
            x - 15,
            y - 15,
            30,
            30,
            C["white"],
            C["brain"],
        )
        for q, h in enumerate([6, 10, 8, 12]):
            rect(
                f"C-population-profile-{k}-{q}",
                x - 11 + q * 6,
                y + 6 - h,
                4,
                h,
                C["brain"],
            )
    txt(
        "C-population-label",
        "Population means\n+ communication",
        70,
        1023,
        230,
        19.5,
        align="center",
    )
    # A within-population nucleus distribution: actual function schematic, no estimates.
    line("C-nucleus-axis", [[350, 1008], [548, 1008]], C["muted"], 1.3)
    samples = [
        (362, 974),
        (375, 961),
        (388, 980),
        (399, 948),
        (410, 963),
        (423, 935),
        (432, 951),
        (445, 937),
        (457, 953),
        (469, 969),
        (483, 955),
        (498, 978),
        (513, 986),
        (531, 992),
    ]
    for k, (x, y) in enumerate(samples):
        ellipse(
            "C-nucleus-dot-" + str(k), x - 4, y - 4, 8, 8, "8EB5AA", C["model"], 0.8
        )
    curve = [
        [351, 997],
        [366, 993],
        [380, 983],
        [397, 966],
        [411, 954],
        [427, 946],
        [445, 948],
        [461, 957],
        [477, 971],
        [491, 984],
        [507, 994],
        [525, 997],
        [546, 998],
    ]
    line("C-within-population-distribution", curve, C["model"], 2.2)
    txt(
        "C-nucleus-label",
        "Within-population\nnucleus variation",
        337,
        1023,
        230,
        19.5,
        align="center",
    )
    # Assay encoder allocation graph: schematic learned summaries across input platforms.
    ring = [(673, 922), (750, 922), (772, 978), (714, 1005), (655, 978)]
    for k, (x, y) in enumerate(ring):
        line("C-assay-edge-" + str(k), [[714, 958], [x, y]], C["blood"], 1.5)
        ellipse("C-assay-node-" + str(k), x - 9, y - 9, 18, 18, C["white"], C["blood"])
    ellipse("C-assay-central", 701, 945, 26, 26, "FFF1DE", C["blood"])
    txt("C-assay-label", "Assay profiles", 603, 1023, 228, 19.5, align="center")
    line("C-output-arrow", [[876, 962], [905, 962]], C["model"], 2.6, arrow=True)
    txt(
        "C-output-label",
        "Cognition\nCognitive resilience\nCognitive decline",
        915,
        921,
        185,
        19.5,
        align="center",
        bold=True,
    )
    txt(
        "C-covariate-context",
        "Autopsy pathology + donor covariates",
        161,
        1129,
        775,
        18.5,
        align="center",
        col=C["muted"],
    )
    txt(
        "C-input-route-label",
        "Brain, blood or combined inputs",
        45,
        1079,
        806,
        17.8,
        align="center",
        col=C["muted"],
    )
    # D: neutral miniature output formats, no direct findings or numerical estimates.
    panel("D", "Molecular and cognitive questions", 1179)
    txt(
        "D-contributions-heading",
        "Cell / gene contributions",
        48,
        1225,
        303,
        21,
        align="center",
    )
    txt(
        "D-correspondence-heading",
        "Brain–blood relationships",
        409,
        1225,
        303,
        21,
        align="center",
    )
    txt("D-timing-heading", "Cognitive history", 770, 1225, 303, 21, align="center")
    line(
        "D-contribution-axis", [[126, 1267], [126, 1342], [301, 1342]], C["muted"], 1.2
    )
    for k, w in enumerate([91, 58, 126, 74]):
        rect("D-contribution-bar-" + str(k), 127, 1269 + 17 * k, w, 10, "709E93")
    txt(
        "D-contribution-dim",
        "Genes / cell populations",
        52,
        1353,
        299,
        17.8,
        align="center",
        col=C["muted"],
    )
    line(
        "D-correspondence-axis",
        [[457, 1267], [457, 1342], [636, 1342]],
        C["muted"],
        1.2,
    )
    for k, (x, y) in enumerate(
        [
            (473, 1311),
            (491, 1290),
            (509, 1320),
            (532, 1281),
            (547, 1311),
            (566, 1295),
            (583, 1325),
            (603, 1279),
            (620, 1309),
        ]
    ):
        ellipse("D-correspondence-dot-" + str(k), x - 3.5, y - 3.5, 7, 7, "CC8B4A")
    txt(
        "D-correspondence-dim",
        "Blood / brain measurements",
        409,
        1353,
        303,
        17.8,
        align="center",
        col=C["muted"],
    )
    line("D-time-axis", [[815, 1267], [815, 1342], [994, 1342]], C["muted"], 1.2)
    for k, (ys, col) in enumerate(
        [
            ([1298, 1286, 1311, 1304, 1321], "627C8D"),
            ([1321, 1306, 1298, 1304, 1288], "AF7C4C"),
            ([1284, 1305, 1290, 1281, 1291], "8EA59D"),
        ]
    ):
        line(
            "D-time-curve-" + str(k),
            [[827 + q * 38, y] for q, y in enumerate(ys)],
            col,
            1.9,
        )
        for q, y in enumerate(ys):
            ellipse(f"D-time-dot-{k}-{q}", 824 + q * 38, y - 3, 6, 6, col)
    txt(
        "D-time-dim",
        "Cognition / time",
        770,
        1353,
        303,
        17.8,
        align="center",
        col=C["muted"],
    )
    spec = {
        "width": WIDTH,
        "height": HEIGHT,
        "width_inches": 7.25,
        "height_inches": 7.25 * HEIGHT / WIDTH,
        "panels": ["A", "B", "C", "D"],
        "nodes": nodes,
        "local_arrows": arrows,
        "artwork_slots": [],
        "asset_provenance": {
            "assets": assets,
            "umap_manifest": str(ANATOMY / "umap_manifest.json"),
            "anatomy_manifest": str(ANATOMY / "anatomy_manifest.json"),
            "molecular_display_manifest": str(ASSETS / "display_source_manifest.json"),
            "scope": "Staged concept; exact source-resource examples and model/question glyphs. No study findings.",
        },
    }
    return spec


def group_panels(path, spec):
    ns = {
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    }
    with ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    slide = ET.fromstring(parts["ppt/slides/slide1.xml"])
    tree = slide.find("p:cSld/p:spTree", ns)
    shapes = list(tree)[2:]
    scale = 7.25 * 914400 / WIDTH
    for ident, (letter, y, h) in enumerate(
        [("A", 0, 378), ("B", 378, 381), ("C", 759, 404), ("D", 1163, 217)], 10000
    ):
        group = ET.SubElement(tree, "{" + ns["p"] + "}grpSp")
        nv = ET.SubElement(group, "{" + ns["p"] + "}nvGrpSpPr")
        ET.SubElement(
            nv, "{" + ns["p"] + "}cNvPr", id=str(ident), name="Panel " + letter
        )
        ET.SubElement(nv, "{" + ns["p"] + "}cNvGrpSpPr")
        ET.SubElement(nv, "{" + ns["p"] + "}nvPr")
        gp = ET.SubElement(group, "{" + ns["p"] + "}grpSpPr")
        xf = ET.SubElement(gp, "{" + ns["a"] + "}xfrm")
        for tag, a in [
            ("off", {"x": "0", "y": str(round(y * scale))}),
            ("ext", {"cx": str(round(WIDTH * scale)), "cy": str(round(h * scale))}),
            ("chOff", {"x": "0", "y": str(round(y * scale))}),
            ("chExt", {"cx": str(round(WIDTH * scale)), "cy": str(round(h * scale))}),
        ]:
            ET.SubElement(xf, "{" + ns["a"] + "}" + tag, a)
        for shape in shapes:
            name = shape.find(".//p:cNvPr", ns).get("name", "")
            if name.startswith(letter + "-"):
                tree.remove(shape)
                group.append(shape)
    parts["ppt/slides/slide1.xml"] = ET.tostring(
        slide, encoding="utf-8", xml_declaration=True
    )
    tmp = path.with_suffix(".grouped.tmp.pptx")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for n, b in parts.items():
            z.writestr(n, b)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry-only", action="store_true")
    p.add_argument("--overwrite-staged", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = geometry(a.geometry_only)
    (OUT / "figure1.geometry.json").write_text(json.dumps(spec, indent=2) + "\n")
    if a.geometry_only:
        print(
            json.dumps(
                {
                    "geometry": str(OUT / "figure1.geometry.json"),
                    "images_pending": [
                        n["path"]
                        for n in spec["nodes"]
                        if n["kind"] == "image" and not n["sha256"]
                    ],
                }
            )
        )
        return
    assert spec["panels"] == ["A", "B", "C", "D"] and len(spec["local_arrows"]) <= 4
    assert (
        spec["height_inches"] <= 9
        and min(n["size"] for n in spec["nodes"] if n["kind"] == "text")
        * 6.5
        * 72
        / WIDTH
        >= 7
    )
    assert len(CAPTION.split()) <= 260
    before = {str(p): sha(p) for p in PROTECTED}
    s = svg(spec)
    # Click a glass-brain thumbnail in the HTML proof to open its original rotatable local viewer.
    for key in ["rosmap", "seaad", "psychad"]:
        start = s.index('<image id="A-' + key + '-brain"')
        end = s.index("/>", start) + 2
        s = (
            s[:start]
            + '<a xlink:href="'
            + (ANATOMY / (key + "_anatomy.html")).as_uri()
            + '" target="_blank">'
            + s[start:end]
            + "</a>"
            + s[end:]
        )
    template = (ROOT / "scripts/manuscript/figures/figure1_framework.html").read_text()
    h = template.replace("{{svg}}", s).replace("{{width_px}}", str(7.25 * 96))
    (OUT / "figure1.html").write_text(h)
    (OUT / "caption.txt").write_text(CAPTION + "\n")
    subprocess.run(
        [
            NODE,
            str(ROOT / "scripts/manuscript/figures/render_figure1_html.mjs"),
            str(OUT / "figure1.html"),
            str(OUT),
            "7.25",
            str(spec["height_inches"]),
            "9",
        ],
        check=True,
    )
    browser = json.loads((OUT / "figure1.browser.json").read_text())
    if browser["out_of_bounds"] or browser["text_overlaps"]:
        raise ValueError(
            json.dumps(
                {
                    "out_of_bounds": browser["out_of_bounds"],
                    "text_overlaps": browser["text_overlaps"],
                }
            )
        )
    pptx = OUT / "figure1_framework_concept.pptx"
    report = export_geometry(spec, pptx, overwrite=a.overwrite_staged)
    group_panels(pptx, spec)
    after = {str(p): sha(p) for p in PROTECTED}
    if before != after:
        raise RuntimeError("Protected canonical or author asset changed")
    report.update(
        status="STAGED_CONCEPT_BROWSER_PASS",
        panels=spec["panels"],
        local_arrows=len(spec["local_arrows"]),
        interpanel_arrows=0,
        minimum_word_font_points=browser["min_text_points_at_word_width"],
        caption_words=len(CAPTION.split()),
        protected_hashes=before,
        pptx_sha256=sha(pptx),
        source_assets=spec["asset_provenance"]["assets"],
        script_sha256=sha(Path(__file__)),
    )
    (OUT / "artifact_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUT),
                "pptx_sha256": report["pptx_sha256"],
                "native_shapes": len(spec["nodes"]),
                "minimum_word_font_points": report["minimum_word_font_points"],
                "caption_words": report["caption_words"],
            }
        )
    )


if __name__ == "__main__":
    main()
