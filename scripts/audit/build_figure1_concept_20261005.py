"""Stage a new A–C Figure 1 concept; generate artifacts, never scientific fits.

Writes only .scratchpad/figure_rethink_20261005/figure1_concept/. Imports the
unchanged native geometry exporter. Real matrix images are pinned and embedded
without changing their pixels. No author PowerPoint or manuscript is opened for
writing. A separate caption/report records abstraction and review limitations.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".scratchpad/figure_rethink_20261005/figure1_concept"
MATRICES = ROOT / ".scratchpad/figure_rethink_20261005/matrices"
sys.path.insert(0, str(ROOT / "scripts/manuscript/figures"))
from export_figure1_pptx import export_geometry

WIDTH, HEIGHT = 1120, 1380
COLOURS = {
    "ink": "172A3A",
    "muted": "52616D",
    "rule": "CFD9DF",
    "brain": "0072B2",
    "brain_light": "EAF4FA",
    "blood": "B65E00",
    "blood_light": "FFF2E3",
    "model": "277D73",
    "model_light": "EEF7F4",
    "context": "586474",
    "white": "FFFFFF",
}
PINNED = {
    "variance32_present_population_matrix.png": "6910b073124a648c734541d6a058b7132d84215ea57783ca5f69c0ce058c94c5",
    "variance32_nucleus_matrix.png": "cf56bb6098ae19d2344fe2d960c84a0d3cbabfd5cbd7d3fd4c1d2cb4fe4a7a71",
}
LOGOS = {
    "seaad_logo.png": "a5536fe3b4a7251680a17e6206af12a495ca8cb2be7a0d6445d57951a7069c6c",
    "psychad_logo.png": "35ad7bab7d26610b098307f4f66e45a1e748c03251c124e9d4bd226104558573",
}
PROTECTED = [
    ROOT / "docs/manuscript/manuscript.docx",
    ROOT / "docs/manuscript/figure1_editable.pptx",
    ROOT / "scripts/manuscript/figures/figure1_design.py",
    ROOT / "scripts/manuscript/figures/export_figure1_pptx.py",
    ROOT / "outputs/canonical/manuscript_figures/figure1.png",
]
CAPTION = (
    "Figure 1 | Molecular inputs, integrated prediction and biological questions. "
    "A) ROSMAP discovery combines post-mortem brain RNA with ante-mortem blood assays; "
    "SEA-AD supplies brain RNA across ten regions, and PsychAD supplies DLPFC brain RNA "
    "and clinical dementia rating. "
    "Matrices illustrate stored ROSMAP input expression from one donor: fifteen present "
    "population means and twenty-four astrocyte nuclei, with the same thirty-two "
    "outcome-independently selected input genes and a shared linear cividis scale. "
    "Population means use all available nuclei within each population. "
    "B) The integrated ResDec-MHE framework shows alternative brain and blood models. "
    "The foundation model uses selected molecular features, while the molecular encoder "
    "uses population-average, individual-nucleus and communication information for brain "
    "models, or assay information for blood models. Learned feature glyphs depict brain "
    "population-average information and within-population summaries; blood models encode "
    "assay information. Brain predictions add a neural "
    "correction to the foundation prediction. Blood variants include neural-only encoders "
    "and separately fitted foundation-plus-encoder composites. "
    "Autopsy pathology and donor covariates enter the indicated models. Combined-input variants are "
    "described in Methods. C) The questions concern cellular/gene relationships with "
    "pathology and cognition, measured brain–blood molecular correspondence, and cognitive "
    "level and sampling time. Glyphs are schematic and show no results. Four named "
    "BioRender slots reserve author brain/blood artwork. DLPFC, dorsolateral prefrontal cortex."
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_geometry() -> dict:
    nodes, arrows, slots = [], [], []

    def add(kind, name, **kw):
        nodes.append({"kind": kind, "id": name, **kw})

    def rect(name, x, y, w, h, fill=None, stroke=None, r=0, sw=1.6, dash=False):
        add(
            "rect",
            name,
            x=x,
            y=y,
            w=w,
            h=h,
            fill=fill,
            stroke=stroke,
            r=r,
            sw=sw,
            dash=dash,
        )

    def ellipse(name, x, y, w, h, fill=None, stroke=None, sw=1.8):
        add("ellipse", name, x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, sw=sw)

    def text(name, value, x, y, w, size=22, align="left", bold=False, colour=None):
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
            color=colour or COLOURS["ink"],
        )

    def line(name, pts, colour=None, sw=2, arrow=False, dash=False):
        col = colour or COLOURS["rule"]
        add("path", name, points=pts, stroke=col, sw=sw, dash=dash)
        if arrow:
            x, y = pts[-1]
            px, py = pts[-2]
            angle = math.atan2(y - py, x - px)
            back, side = 11, 5
            add(
                "polygon",
                name + "-head",
                points=[
                    [x, y],
                    [
                        x - back * math.cos(angle) + side * math.sin(angle),
                        y - back * math.sin(angle) - side * math.cos(angle),
                    ],
                    [
                        x - back * math.cos(angle) - side * math.sin(angle),
                        y - back * math.sin(angle) + side * math.cos(angle),
                    ],
                ],
                fill=col,
                stroke=None,
                sw=0,
            )
            arrows.append({"id": name, "panel": name[0], "points": pts, "dash": dash})

    def image(name, asset, x, y, w, h, role):
        p = MATRICES / asset
        if sha(p) != PINNED[asset]:
            raise ValueError(f"Pinned matrix changed: {p}")
        add(
            "image",
            name,
            path=str(p),
            x=x,
            y=y,
            w=w,
            h=h,
            role=role,
            sha256=PINNED[asset],
            crop_bottom=0,
        )

    def logo(name, asset, x, y, w, h, crop_bottom=0):
        p = ROOT / "outputs/canonical/manuscript_figures/figure1_assets" / asset
        if sha(p) != LOGOS[asset]:
            raise ValueError(f"Pinned cohort logo changed: {p}")
        add(
            "image",
            name,
            path=str(p),
            x=x,
            y=y,
            w=w,
            h=h,
            role="Official cohort source symbol; original PNG bytes retained",
            sha256=LOGOS[asset],
            crop_bottom=crop_bottom,
        )

    def brain(name, x, y, scale=1, slot=None):
        # Neutral anatomical glyph; native circles/lines, no region/result colouring.
        if slot:
            rect(
                name + "-BioRender-slot",
                x - 10,
                y - 10,
                102 * scale,
                90 * scale,
                stroke=COLOURS["rule"],
                r=10,
                dash=True,
            )
            slots.append(
                {"id": name + "-BioRender-slot", "artwork": slot, "panel": name[0]}
            )
        for i, (dx, dy, w, h) in enumerate(
            [
                (4, 21, 44, 36),
                (21, 4, 46, 40),
                (49, 13, 39, 37),
                (40, 34, 45, 31),
                (15, 39, 36, 26),
            ]
        ):
            ellipse(
                name + f"-lobe-{i}",
                x + dx * scale,
                y + dy * scale,
                w * scale,
                h * scale,
                COLOURS["brain_light"],
                COLOURS["brain"],
                sw=1.6,
            )
        line(
            name + "-stem",
            [[x + 56 * scale, y + 57 * scale], [x + 58 * scale, y + 75 * scale]],
            COLOURS["brain"],
            2,
        )
        line(
            name + "-fold-1",
            [
                [x + 30 * scale, y + 20 * scale],
                [x + 39 * scale, y + 31 * scale],
                [x + 35 * scale, y + 42 * scale],
            ],
            COLOURS["brain"],
            1.3,
        )
        line(
            name + "-fold-2",
            [
                [x + 59 * scale, y + 27 * scale],
                [x + 65 * scale, y + 37 * scale],
                [x + 56 * scale, y + 45 * scale],
            ],
            COLOURS["brain"],
            1.3,
        )

    def vial(name, x, y, scale=1, slot=None):
        if slot:
            rect(
                name + "-BioRender-slot",
                x - 23,
                y - 10,
                90 * scale,
                90 * scale,
                stroke=COLOURS["rule"],
                r=10,
                dash=True,
            )
            slots.append(
                {"id": name + "-BioRender-slot", "artwork": slot, "panel": name[0]}
            )
        rect(
            name + "-tube",
            x,
            y + 7 * scale,
            28 * scale,
            67 * scale,
            COLOURS["white"],
            COLOURS["blood"],
            r=9,
        )
        rect(
            name + "-sample",
            x + 3 * scale,
            y + 35 * scale,
            22 * scale,
            34 * scale,
            COLOURS["blood_light"],
            r=5,
        )
        rect(
            name + "-cap",
            x - 3 * scale,
            y,
            34 * scale,
            14 * scale,
            COLOURS["blood"],
            r=5,
        )

    def neuron(name, x, y, scale=1, colour=None):
        col = colour or COLOURS["brain"]
        for i, (dx, dy) in enumerate(
            [(-36, -27), (30, -34), (43, 4), (24, 38), (-31, 31)]
        ):
            line(
                name + f"-branch-{i}",
                [
                    [x, y],
                    [x + dx * 0.6 * scale, y + dy * 0.6 * scale],
                    [x + dx * scale, y + dy * scale],
                ],
                col,
                2,
            )
            ellipse(
                name + f"-tip-{i}", x + dx * scale - 3, y + dy * scale - 3, 6, 6, col
            )
        ellipse(
            name + "-soma",
            x - 13 * scale,
            y - 13 * scale,
            26 * scale,
            26 * scale,
            COLOURS["brain_light"],
            col,
            2,
        )
        ellipse(
            name + "-nucleus", x - 4 * scale, y - 4 * scale, 8 * scale, 8 * scale, col
        )

    def dna(name, x, y, scale=1):
        left, right = [], []
        for i in range(13):
            dy = i * 5 * scale
            dx = math.sin(i * math.pi / 6) * 12 * scale
            left.append([x + dx, y + dy])
            right.append([x + 24 * scale - dx, y + dy])
        line(name + "-strand-1", left, COLOURS["brain"], 2)
        line(name + "-strand-2", right, COLOURS["brain"], 2)
        for i in (1, 3, 5, 7, 9, 11):
            line(name + f"-rung-{i}", [left[i], right[i]], COLOURS["brain"], 1.4)

    def molecule(name, x, y, colour):
        pts = [(0, 0), (32, -15), (53, 18), (27, 43), (-7, 31)]
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]:
            line(
                name + f"-bond-{i}-{j}",
                [[x + pts[i][0], y + pts[i][1]], [x + pts[j][0], y + pts[j][1]]],
                colour,
                2,
            )
        for i, (dx, dy) in enumerate(pts):
            ellipse(
                name + f"-atom-{i}",
                x + dx - 6,
                y + dy - 6,
                12,
                12,
                COLOURS["white"],
                colour,
                2,
            )

    def header(letter, title, y):
        text(letter + "-panel-letter", letter, 32, y, 35, 32, bold=True)
        text(letter + "-panel-title", title, 82, y + 2, 995, 28, bold=True)

    # A: cohort availability is readable together, not a separate D panel.
    header("A", "Molecular inputs and cohorts", 25)
    for name, title, x, w in [
        ("rosmap", "ROSMAP discovery", 57, 327),
        ("seaad", "SEA-AD", 503, 235),
        ("psychad", "PsychAD", 863, 205),
    ]:
        text("A-" + name + "-title", title, x, 88, w, 26, align="center", bold=True)
    logo("A-seaad-logo", "seaad_logo.png", 426, 78, 65, 65)
    logo("A-psychad-logo", "psychad_logo.png", 788, 78, 65, 65)
    brain("A-rosmap-brain", 132, 135, slot="ROSMAP brain artwork")
    vial("A-rosmap-blood", 274, 135, slot="ROSMAP blood artwork")
    brain("A-seaad-brain", 535, 135, slot="SEA-AD ten-region brain artwork")
    brain("A-psychad-brain", 877, 135, slot="PsychAD DLPFC brain artwork")
    text(
        "A-rosmap-availability",
        "Brain + blood",
        57,
        227,
        327,
        23,
        align="center",
        colour=COLOURS["ink"],
    )
    text(
        "A-seaad-availability", "Brain · ten regions", 414, 227, 335, 23, align="center"
    )
    text("A-psychad-availability", "Brain · DLPFC", 785, 227, 280, 23, align="center")
    line("A-source-rule", [[64, 271], [1056, 271]], COLOURS["rule"], 1.5)
    text(
        "A-input-example", "Illustrative ROSMAP RNA inputs", 66, 280, 700, 24, bold=True
    )
    text(
        "A-population-label",
        "Population-average\ngene expression",
        70,
        317,
        316,
        23,
        align="center",
    )
    text(
        "A-nucleus-label",
        "Individual-nucleus\ngene expression",
        432,
        317,
        316,
        23,
        align="center",
    )
    image(
        "A-real-population-matrix",
        "variance32_present_population_matrix.png",
        89,
        407,
        278,
        130.3125,
        "Real stored means for15 present populations×32input genes",
    )
    image(
        "A-real-nucleus-matrix",
        "variance32_nucleus_matrix.png",
        468,
        386,
        244,
        183,
        "Real24 cached astrocyte nucleus rows×same32input genes",
    )
    text(
        "A-population-rows", "15 present populations", 70, 546, 316, 22, align="center"
    )
    text("A-nucleus-rows", "24 astrocyte nuclei", 432, 579, 316, 22, align="center")
    text("A-example-note", "One input donor\nSame 32 genes", 806, 349, 257, 22)
    # Cividis swatches are a legend, not a fabricated data matrix.
    from matplotlib import colormaps

    cmap = colormaps["cividis"]
    for i in range(24):
        rgb = cmap(i / 23)[:3]
        colour = "".join(f"{round(v * 255):02X}" for v in rgb)
        rect(f"A-expression-scale-{i}", 806 + i * 9, 430, 9.05, 14, colour)
    text("A-scale-zero", "0", 806, 451, 40, 22)
    text("A-scale-max", "7.33", 957, 451, 65, 22, align="right")
    text("A-scale-label", "Stored log1p\nexpression", 806, 489, 250, 22)
    text(
        "A-assay-types",
        "Blood: serum assays, plasma proteins and monocyte RNA",
        66,
        615,
        990,
        22,
        colour=COLOURS["blood"],
    )

    # B: foundation is inside the integrated predictor and only receives molecular features.
    line("B-panel-divider", [[32, 655], [1084, 655]], COLOURS["rule"], 1.5)
    header("B", "Integrated cognitive prediction", 680)
    rect(
        "B-predictor-boundary",
        71,
        733,
        984,
        354,
        COLOURS["white"],
        COLOURS["model"],
        r=16,
        sw=2,
    )
    text(
        "B-predictor-title",
        "ResDec-MHE",
        438,
        748,
        270,
        28,
        align="center",
        bold=True,
        colour=COLOURS["model"],
    )
    text(
        "B-brain-route",
        "Brain models",
        105,
        753,
        245,
        25,
        bold=True,
        colour=COLOURS["brain"],
    )
    text(
        "B-blood-route",
        "Blood models",
        814,
        753,
        222,
        25,
        bold=True,
        colour=COLOURS["blood"],
    )
    text(
        "B-brain-foundation-input", "Population-average\nexpression", 104, 800, 236, 22
    )
    text("B-blood-foundation-input", "Blood assay\nfeatures", 815, 800, 223, 22)
    rect(
        "B-integrated-machinery",
        365,
        801,
        410,
        264,
        COLOURS["model_light"],
        COLOURS["model"],
        r=11,
    )
    text(
        "B-integrated-label",
        "Foundation model +\nmolecular encoder",
        377,
        812,
        386,
        24,
        align="center",
        bold=True,
    )
    text(
        "B-foundation-input-scope",
        "Foundation reads molecular features",
        377,
        878,
        386,
        22,
        align="center",
    )
    line(
        "B-brain-molecular-input", [[330, 844], [354, 844]], COLOURS["brain"], 2.5, True
    )
    line(
        "B-blood-molecular-input", [[804, 844], [787, 844]], COLOURS["blood"], 2.5, True
    )
    # Equal-size feature-column glyphs are explicitly schematic. Their heights and
    # fills encode no fabricated activation values, expression levels or effects.
    for row, (x, prefix) in enumerate(
        [(407, "population-average"), (604, "within-population")]
    ):
        for i in range(6):
            rect(
                f"B-{prefix}-feature-{i}",
                x + i * 21,
                918,
                15,
                28,
                "DCEDE8",
                COLOURS["model"],
                r=3,
                sw=1.2,
            )
    text(
        "B-population-average-information",
        "Population-average\ninformation",
        372,
        963,
        198,
        22,
        align="center",
    )
    text(
        "B-within-population-summary",
        "Within-population\nsummary",
        568,
        963,
        200,
        22,
        align="center",
    )
    text(
        "B-feature-columns",
        "Brain summaries · features",
        384,
        1031,
        372,
        22,
        align="center",
        colour=COLOURS["context"],
    )
    # Brain nucleus/communication input enters the encoder side of the fused
    # region; the on-face scope line and caption exclude it from foundation input.
    neuron("B-brain-neural-object", 179, 950, 0.62)
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        coords = [(252, 937), (286, 932), (273, 972)]
        line(
            f"B-communication-edge-{i}-{j}",
            [coords[i], coords[j]],
            COLOURS["brain"],
            1.8,
        )
    for i, (x, y) in enumerate([(252, 937), (286, 932), (273, 972)]):
        ellipse(
            f"B-communication-node-{i}",
            x - 5,
            y - 5,
            10,
            10,
            COLOURS["brain_light"],
            COLOURS["brain"],
            1.8,
        )
    text(
        "B-brain-neural-input", "Individual nuclei +\ncommunication", 102, 1000, 250, 22
    )
    molecule("B-blood-molecular-object", 898, 899, COLOURS["blood"])
    line(
        "B-brain-nucleus-communication-input",
        [[330, 1009], [354, 1009]],
        COLOURS["brain"],
        2.5,
        True,
    )
    line(
        "B-integrated-to-prediction",
        [[776, 997], [804, 997]],
        COLOURS["model"],
        2.3,
        True,
    )
    text(
        "B-prediction-output",
        "Cognition /\npathology-adjusted\ncognitive level",
        817,
        953,
        223,
        22,
    )
    text(
        "B-context",
        "Autopsy pathology + donor covariates",
        290,
        1101,
        550,
        22,
        align="center",
        colour=COLOURS["context"],
    )

    # C: questions, without invented result-looking plots or named findings.
    line("C-panel-divider", [[32, 1145], [1084, 1145]], COLOURS["rule"], 1.5)
    header("C", "Biological questions", 1164)
    neuron("C-cells", 167, 1255, 0.8)
    dna("C-genes", 235, 1228, 0.8)
    brain("C-brain-molecules", 491, 1223, 0.72)
    vial("C-blood-molecules", 617, 1221, 0.72)
    # Pair marks denote a measured correspondence question, not direction/causality.
    line(
        "C-correspondence-link",
        [[563, 1253], [606, 1253]],
        COLOURS["muted"],
        2,
        dash=True,
    )
    ellipse("C-clock", 864, 1227, 70, 70, COLOURS["white"], COLOURS["context"], 2)
    for i in range(12):
        a = i * math.pi / 6
        x, y = 899 + 29 * math.sin(a), 1262 - 29 * math.cos(a)
        x2, y2 = 899 + 24 * math.sin(a), 1262 - 24 * math.cos(a)
        line(f"C-clock-tick-{i}", [[x, y], [x2, y2]], COLOURS["context"], 1.4)
    line("C-clock-hand-1", [[899, 1262], [899, 1245]], COLOURS["context"], 2)
    line("C-clock-hand-2", [[899, 1262], [915, 1271]], COLOURS["context"], 2)
    text(
        "C-question-cells",
        "Cell / gene relationships\nwith pathology and cognition",
        65,
        1313,
        335,
        22,
        align="center",
    )
    text(
        "C-question-molecules",
        "Measured brain–blood\nmolecular information",
        402,
        1313,
        330,
        22,
        align="center",
    )
    text(
        "C-question-time",
        "Cognitive level\nand timing",
        760,
        1313,
        295,
        22,
        align="center",
    )

    return {
        "title": "Figure1 A–C staged concept",
        "width": WIDTH,
        "height": HEIGHT,
        "width_inches": 7.25,
        "height_inches": 7.25 * HEIGHT / WIDTH,
        "embedding_width_inches": 6.5,
        "nodes": nodes,
        "palette": COLOURS,
        "panels": ["A", "B", "C"],
        "local_arrows": arrows,
        "artwork_slots": slots,
        "status": "STAGED CONCEPT; author and independent source/visual review required",
        "asset_provenance": {
            "matrices": {
                name: {"path": str(MATRICES / name), "sha256": h}
                for name, h in PINNED.items()
            },
            "manifest_sha256": sha(MATRICES / "asset_manifest.json"),
            "selection": "One donor; variance32 outcome-independent input selection; existing assets unchanged",
            "scale": "Common linear cividis0–7.327123165130615; native legend rounded7.33",
            "matrix_role": "Inputs only; no result or learned representation",
            "logos": {
                name: {
                    "path": str(
                        ROOT
                        / "outputs/canonical/manuscript_figures/figure1_assets"
                        / name
                    ),
                    "sha256": value,
                    "crop_bottom": 0,
                }
                for name, value in LOGOS.items()
            },
        },
        "source_fidelity": {
            "foundation_inputs": "Brain selected population-expression features; blood composites use their own assay-feature foundation component. Nucleus/communication information only enters the neural route.",
            "neural_brain": "Population-average, individual-nucleus and communication inputs are integrated. Learned feature glyphs are explicitly brain summaries; blood routes encode assay information. Detailed independent cross-attention operations are intentionally abstracted here, not changed.",
            "blood": "Separate neural-only/composite variants are abstracted within the integrated region. The caption specifies optional foundation for separately fitted composites and combined-input variants in Methods.",
            "availability": "ROSMAP brain + blood; SEA-AD ten brain regions; PsychAD DLPFC. No external blood arm depicted.",
        },
    }


def svg(spec):
    out = [
        f'<svg id="concept-svg" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Molecular inputs, integrated ResDec-MHE and biological questions">'
    ]
    out.append('<rect width="1120" height="1380" fill="white"/>')
    out.append(
        "<metadata>" + html.escape(json.dumps(spec["asset_provenance"])) + "</metadata>"
    )
    for n in spec["nodes"]:
        name = html.escape(n["id"])
        k = n["kind"]
        fill = "none" if n.get("fill") is None else "#" + n["fill"]
        stroke = "none" if not n.get("stroke") else "#" + n["stroke"]
        sty = f'fill="{fill}" stroke="{stroke}" stroke-width="{n.get("sw", 1)}"' + (
            ' stroke-dasharray="5 4"' if n.get("dash") else ""
        )
        if k == "rect":
            out.append(
                f'<rect id="{name}" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="{n["r"]}" {sty}/>'
            )
        elif k == "ellipse":
            out.append(
                f'<ellipse id="{name}" cx="{n["x"] + n["w"] / 2}" cy="{n["y"] + n["h"] / 2}" rx="{n["w"] / 2}" ry="{n["h"] / 2}" {sty}/>'
            )
        elif k in {"path", "polygon"}:
            tag = "polyline" if k == "path" else "polygon"
            points = " ".join(f"{x},{y}" for x, y in n["points"])
            out.append(
                f'<{tag} id="{name}" points="{points}" {sty} stroke-linecap="round" stroke-linejoin="round"/>'
            )
        elif k == "image":
            data = Path(n["path"]).read_bytes()
            uri = "data:image/png;base64," + base64.b64encode(data).decode()
            if n.get("crop_bottom"):
                iw, ih = struct.unpack(">II", data[16:24])
                vh = ih * (1 - n["crop_bottom"])
                out.append(
                    f'<svg id="{name}" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" viewBox="0 0 {iw} {vh}" preserveAspectRatio="xMidYMid meet" overflow="hidden"><image width="{iw}" height="{ih}" xlink:href="{uri}"/></svg>'
                )
            else:
                out.append(
                    f'<image id="{name}" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" xlink:href="{uri}" preserveAspectRatio="xMidYMid meet"/>'
                )
        elif k == "text":
            anchor = {"left": "start", "center": "middle", "right": "end"}[n["align"]]
            x = n["x"] + (
                n["w"] / 2 if anchor == "middle" else n["w"] if anchor == "end" else 0
            )
            y = n["y"] + n["size"] * 0.84
            out.append(
                f'<text id="{name}" x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{n["size"]}" fill="#{n["color"]}" text-anchor="{anchor}" font-weight="{700 if n["bold"] else 400}">'
            )
            for i, v in enumerate(n["text"].split("\n")):
                out.append(
                    f'<tspan x="{x}" dy="{0 if i == 0 else n["size"] * 1.15}">{html.escape(v)}</tspan>'
                )
            out.append("</text>")
    out.append("</svg>")
    return "".join(out)


def group_native_panels(path):
    """Add native A/B/C groups to the new concept only, with identity transforms."""
    ns = {
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    }
    with ZipFile(path) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    slide = ET.fromstring(parts["ppt/slides/slide1.xml"])
    tree = slide.find("p:cSld/p:spTree", ns)
    shapes = list(tree)[2:]
    scale = 7.25 * 914400 / WIDTH
    for ident, (letter, y, h) in enumerate(
        [("A", 0, 655), ("B", 655, 490), ("C", 1145, 235)], 10000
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
        for tag, attrs in [
            ("off", {"x": "0", "y": str(round(y * scale))}),
            ("ext", {"cx": str(round(WIDTH * scale)), "cy": str(round(h * scale))}),
            ("chOff", {"x": "0", "y": str(round(y * scale))}),
            ("chExt", {"cx": str(round(WIDTH * scale)), "cy": str(round(h * scale))}),
        ]:
            ET.SubElement(xf, "{" + ns["a"] + "}" + tag, attrs)
        for shape in shapes:
            name = shape.find(".//p:cNvPr", ns).get("name", "")
            if name.startswith(letter + "-"):
                tree.remove(shape)
                group.append(shape)
    parts["ppt/slides/slide1.xml"] = ET.tostring(
        slide, encoding="utf-8", xml_declaration=True
    )
    temporary = path.with_suffix(".grouped.tmp.pptx")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        for name, data in sorted(parts.items()):
            info = ZipInfo(name, (2026, 10, 5, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, data)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite-staged", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pptx = OUT / "concept.pptx"
    if pptx.exists() and not args.overwrite_staged:
        raise FileExistsError(
            "Staged concept exists; explicit --overwrite-staged required"
        )
    before = {str(p.relative_to(ROOT)): sha(p) for p in PROTECTED if p.is_file()}
    spec = build_geometry()
    assert spec["panels"] == ["A", "B", "C"]
    assert len(spec["local_arrows"]) == 4
    assert all(a["panel"] == "B" for a in spec["local_arrows"])
    assert len(spec["artwork_slots"]) == 4
    assert 7.25 * HEIGHT / WIDTH <= 9
    assert min(n["size"] for n in spec["nodes"] if n["kind"] == "text") >= 22
    assert len(CAPTION.split()) <= 260
    for a in spec["local_arrows"]:
        assert all(70 <= x <= 1055 and 733 <= y <= 1087 for x, y in a["points"])
    s = svg(spec)
    (OUT / "concept.svg").write_text(s)
    (OUT / "concept.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Figure1 staged concept</title><style>html,body{margin:0;background:white}#concept-svg{display:block;width:6.5in;height:auto}text{font-family:Arial,Helvetica,sans-serif}</style><body>'
        + s
        + "</body></html>"
    )
    (OUT / "geometry.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
    )
    (OUT / "caption.txt").write_text(CAPTION + "\n")
    report = export_geometry(spec, pptx, overwrite=args.overwrite_staged)
    group_native_panels(pptx)
    report["pptx_sha256"] = sha(pptx)
    report["native_panel_groups"] = ["A", "B", "C"]
    report["minimum_text_at_Word_pt"] = (
        min(n["size"] for n in spec["nodes"] if n["kind"] == "text") * 6.5 * 72 / WIDTH
    )
    report["caption_words"] = len(CAPTION.split())
    report["arrow_count"] = len(spec["local_arrows"])
    report["interpanel_arrow_count"] = 0
    after = {str(p.relative_to(ROOT)): sha(p) for p in PROTECTED if p.is_file()}
    if before != after:
        raise RuntimeError("Protected file changed during artifact generation")
    report["protected_files_before_after"] = before
    report["status"] = "ARTIFACT_GENERATED; browser/native visual inspection pending"
    (OUT / "artifact_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "staged": str(OUT),
                "caption_words": len(CAPTION.split()),
                "arrows": len(spec["local_arrows"]),
                "pptx_sha256": report["pptx_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
