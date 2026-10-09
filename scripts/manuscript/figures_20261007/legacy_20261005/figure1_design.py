"""Build a single editable geometry contract for Figure 1; no scientific calculation."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASSETS = ROOT / "outputs/canonical/manuscript_figures/figure1_assets"
WIDTH, HEIGHT = 1120, 1340
C = {
    "ink": "242424",
    "muted": "646A70",
    "line": "B8C0C7",
    "field": "F6F8FA",
    "model": "0072B2",
    "model_light": "EAF4FB",
    "foundation": "D55E00",
    "foundation_light": "FBF0EB",
    "blood": "242424",
    "observed": "737A81",
}
nodes = []


REQUIRED_ASSETS = {
    "rosmap_atlas.png",
    "seaad_atlas.png",
    "psychad_atlas.png",
    "seaad_logo.png",
    "psychad_logo.png",
    "population_expression_crop.png",
    "individual_cell_expression_crop.png",
}


def validate_assets(asset_dir: Path):
    """Validate curated picture identities; the scientific provenance travels with them."""
    provenance = json.loads((asset_dir / "asset_sources.json").read_text())
    records = provenance["assets"]
    if (
        len(records) != len(REQUIRED_ASSETS)
        or {r["filename"] for r in records} != REQUIRED_ASSETS
    ):
        raise ValueError("Figure1 needs its exact seven-image source bundle")
    for record in records:
        path = asset_dir / record["filename"]
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Figure1 source illustration is not PNG: {path}")
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Figure1 source illustration changed: {path}")
    return provenance


def add(kind, name, **kw):
    nodes.append({"kind": kind, "id": name, **kw})


def rect(name, x, y, w, h, fill="FFFFFF", stroke=None, sw=1.2, r=0, dash=False):
    add(
        "rect",
        name,
        x=x,
        y=y,
        w=w,
        h=h,
        fill=fill,
        stroke=stroke,
        sw=sw,
        r=r,
        dash=dash,
    )


def ellipse(name, x, y, w, h, fill="FFFFFF", stroke=None, sw=1.2):
    add("ellipse", name, x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, sw=sw)


def text(
    name,
    value,
    x,
    y,
    w,
    h=28,
    size=20,
    color=None,
    align="left",
    bold=False,
    italic=False,
):
    add(
        "text",
        name,
        text=value,
        x=x,
        y=y,
        w=w,
        h=h,
        size=size,
        color=color or C["ink"],
        align=align,
        bold=bold,
        italic=italic,
    )


def line(name, points, color=None, sw=2, dash=False, arrow=False):
    add("path", name, points=points, stroke=color or C["line"], sw=sw, dash=dash)
    if arrow:
        import math

        x, y = points[-1]
        px, py = points[-2]
        a = math.atan2(y - py, x - px)
        back = 10
        side = 4.3
        shape = [
            [x, y],
            [
                x - back * math.cos(a) + side * math.sin(a),
                y - back * math.sin(a) - side * math.cos(a),
            ],
            [
                x - back * math.cos(a) - side * math.sin(a),
                y - back * math.sin(a) + side * math.cos(a),
            ],
        ]
        add(
            "polygon",
            name + "-head",
            points=shape,
            fill=color or C["line"],
            stroke=None,
            sw=0,
        )


def image(name, path, x, y, w, h, role, crop_bottom=0):
    p = Path(path)
    if p.is_file():
        add(
            "image",
            name,
            path=str(p.resolve()),
            x=x,
            y=y,
            w=w,
            h=h,
            role=role,
            crop_bottom=crop_bottom,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        )
    else:
        raise FileNotFoundError(f"Required source illustration is missing: {p}")


def slot(name, label, x, y, w, h):
    rect(name, x, y, w, h, fill="FFFFFF", stroke=C["line"], dash=True, r=9)
    text(name + "-label", label, x + 6, y + 13, w - 12, 42, 20, align="center")
    text(
        name + "-tag",
        "BioRender slot",
        x + 6,
        y + h - 28,
        w - 12,
        24,
        17.5,
        C["muted"],
        "center",
    )


def panel(letter, title, x, y, w):
    text("panel-" + letter, letter, x, y, 30, 35, 29, bold=True)
    text("panel-title-" + letter, title, x + 42, y + 1, w - 42, 34, 26)


def build_geometry(asset_dir: Path = ASSETS):
    global ASSETS, nodes
    ASSETS = Path(asset_dir).resolve()
    sources = validate_assets(ASSETS)
    nodes = []
    # Arrows precede foreground objects; common coordinates are used by every exporter.
    rect("page", 0, 0, WIDTH, HEIGHT)
    # Inputs to the two tissue pathways: selected expression and cell/nucleus information.
    line(
        "selected-expression-input",
        [[116, 280], [116, 298], [56, 298], [56, 507], [126, 507]],
        C["foundation"],
        2.2,
        arrow=True,
    )
    line(
        "gene-communication-input",
        [[156, 280], [156, 320], [430, 320], [430, 535], [513, 535]],
        C["model"],
        2.2,
        arrow=True,
    )
    line(
        "nucleus-input",
        [[287, 280], [287, 328], [1027, 328], [1027, 533], [935, 533]],
        C["model"],
        2.2,
        arrow=True,
    )
    # Blood bypasses nucleus and communication branches.
    line(
        "blood-input",
        [[741, 258], [741, 306], [43, 306], [43, 702], [86, 702]],
        C["blood"],
        2.2,
        arrow=True,
    )
    # Measured-data bus for associations/correspondence, separate from predictive readouts.
    line(
        "observed-input-bus",
        [[64, 260], [17, 260], [17, 1270], [65, 1270]],
        C["observed"],
        1.8,
        arrow=True,
    )
    line(
        "observed-cell-comparison",
        [[17, 1094], [66, 1094]],
        C["observed"],
        1.8,
        arrow=True,
    )
    line("blood-assay-collection", [[741, 116], [741, 258]], C["observed"], 1.6)
    for i in range(5):
        line(
            "assay-collection-stub-" + str(i),
            [[727, 116.5 + i * 31], [741, 116.5 + i * 31]],
            C["observed"],
            1.5,
        )
    line(
        "blood-measured-input",
        [[741, 258], [756, 258], [756, 286], [17, 286]],
        C["observed"],
        1.6,
    )
    # Functional pathology/readout routes; labels live in the shared donor-artwork slot.
    line(
        "pathology-to-pooling",
        [[1042, 153], [1073, 153], [1073, 754], [853, 754]],
        C["muted"],
        1.8,
        arrow=True,
    )
    line(
        "donor-data-to-readout",
        [[1042, 196], [1092, 196], [1092, 829], [787, 829]],
        C["muted"],
        1.8,
        arrow=True,
    )

    panel("A", "Molecular inputs", 45, 30, 1030)
    text("brain-heading", "Post-mortem brain", 62, 76, 300, 26, 21, bold=True)
    slot("brain-biorender", "Brain", 64, 111, 104, 87)
    image(
        "rosmap-atlas",
        ASSETS / "rosmap_atlas.png",
        197,
        104,
        144,
        92,
        "Stored multiregion ROSMAP nucleus atlas; source illustration",
    )
    text(
        "rosmap-atlas-label",
        "ROSMAP source atlas",
        186,
        195,
        168,
        26,
        17.5,
        align="center",
    )
    image(
        "population-input",
        ASSETS / "population_expression_crop.png",
        64,
        243,
        112,
        37,
        "Unlabelled cached cell-population expression input crop",
    )
    image(
        "nucleus-input-image",
        ASSETS / "individual_cell_expression_crop.png",
        210,
        243,
        130,
        37,
        "Unlabelled cached individual-nucleus expression input crop",
    )
    text(
        "population-input-label",
        "Population profiles",
        54,
        218,
        130,
        25,
        17.5,
        align="center",
    )
    text(
        "nucleus-input-label",
        "Nucleus profiles",
        204,
        218,
        142,
        25,
        17.5,
        align="center",
    )
    text("blood-heading", "Ante-mortem blood", 386, 76, 326, 26, 21, bold=True)
    slot("blood-biorender", "Blood", 386, 116, 94, 103)
    assay_labels = [
        "Serum metabolome",
        "Serum lipidome",
        "Serum oxylipins",
        "Plasma proteins",
        "Monocyte RNA",
    ]
    for i, label in enumerate(assay_labels):
        y = 103 + i * 31
        rect("assay-" + str(i), 503, y, 224, 27, fill=C["field"], r=4)
        ellipse("assay-glyph-" + str(i), 513, y + 9, 8, 8, fill=C["blood"])
        text("assay-name-" + str(i), label, 532, y + 4, 190, 23, 18)
    slot("donor-biorender", "Donor", 814, 108, 230, 135)
    text(
        "pathology-functional-key",
        "Autopsy pathology",
        832,
        149,
        192,
        23,
        18,
        align="center",
    )
    text("donor-functional-key", "Donor data", 832, 188, 192, 23, 18, align="center")

    panel("B", "Integrated modelling", 45, 340, 1030)
    rect("whole-framework", 60, 382, 1000, 542, fill="FAFBFC", stroke="D8E0E5", r=22)
    nodes.insert(1, nodes.pop())
    text(
        "framework-name", "ResDec-MHE", 79, 390, 965, 31, 27, bold=True, align="center"
    )
    text(
        "foundation-heading",
        "Foundation pathway",
        88,
        433,
        280,
        29,
        21,
        C["foundation"],
        bold=True,
        align="center",
    )
    text(
        "neural-heading",
        "Cell-resolved neural pathway",
        462,
        433,
        557,
        29,
        21,
        C["model"],
        bold=True,
        align="center",
    )
    # Selected tabular features and pretrained foundation-model operator.
    for i in range(6):
        rect(
            "selected-feature-" + str(i),
            127 + i * 29,
            489,
            20,
            39,
            fill=C["foundation_light"],
            stroke=C["foundation"],
            sw=0.7,
            r=2,
        )
    text(
        "selected-feature-label",
        "Selected expression",
        92,
        462,
        252,
        25,
        19,
        align="center",
    )
    line(
        "selected-to-foundation",
        [[215, 532], [215, 554]],
        C["foundation"],
        2.0,
        arrow=True,
    )
    rect(
        "foundation-context-back",
        165,
        558,
        106,
        41,
        fill=C["foundation_light"],
        stroke=C["foundation"],
        r=5,
    )
    rect(
        "foundation-context-front",
        145,
        569,
        106,
        41,
        fill=C["foundation_light"],
        stroke=C["foundation"],
        r=5,
    )
    for i in range(2):
        for j in range(4):
            rect(
                "foundation-context-cell-" + str(i) + "-" + str(j),
                155 + j * 22,
                578 + i * 12,
                14,
                7,
                fill=C["foundation"],
                r=1,
            )
    ellipse(
        "foundation-context-output",
        256,
        578,
        14,
        14,
        fill="FFFFFF",
        stroke=C["foundation"],
        sw=1.4,
    )
    text(
        "foundation-model-name",
        "Foundation model",
        89,
        613,
        262,
        29,
        20,
        C["foundation"],
        align="center",
        bold=True,
    )
    line(
        "foundation-convergence",
        [[272, 584], [400, 584], [400, 896], [537, 896]],
        C["foundation"],
        2.4,
        arrow=True,
    )

    text(
        "graph-input-label",
        "Expression + communication",
        472,
        474,
        274,
        27,
        18.5,
        align="center",
    )
    graph_points = [(523, 535), (585, 513), (647, 535), (559, 577), (626, 577)]
    for i, (a, b) in enumerate(
        [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (3, 4)]
    ):
        line(
            "communication-edge-" + str(i),
            [list(graph_points[a]), list(graph_points[b])],
            C["model"],
            1.7,
        )
    for i, (x, y) in enumerate(graph_points):
        ellipse(
            "communication-node-" + str(i),
            x - 10,
            y - 10,
            20,
            20,
            fill="FFFFFF",
            stroke=C["model"],
            sw=1.8,
        )
    text(
        "graph-representation-label",
        "Gene/graph representation",
        462,
        598,
        283,
        25,
        18,
        C["model"],
        align="center",
    )
    text(
        "nucleus-input-title",
        "Individual nuclei",
        795,
        474,
        216,
        27,
        18.5,
        align="center",
    )
    for i, (x, y) in enumerate(
        [(830, 530), (873, 518), (922, 533), (849, 573), (909, 577)]
    ):
        ellipse(
            "nucleus-set-" + str(i),
            x - 13,
            y - 13,
            26,
            26,
            fill=C["model_light"],
            stroke=C["model"],
            sw=1.2,
        )
        ellipse("nucleus-centre-" + str(i), x - 3, y - 3, 6, 6, fill=C["model"])
    text(
        "nucleus-representation-label",
        "Nucleus representation",
        787,
        598,
        225,
        25,
        18,
        C["model"],
        align="center",
    )
    line(
        "cross-attention-direction-one",
        [[603, 625], [914, 625]],
        C["model"],
        1.6,
        arrow=True,
    )
    line(
        "cross-attention-direction-two",
        [[914, 653], [603, 653]],
        C["model"],
        1.6,
        arrow=True,
    )
    text(
        "cross-attention-label",
        "Cross-attention",
        662,
        631,
        190,
        24,
        17.5,
        C["model"],
        align="center",
    )
    line(
        "graph-to-cell-fusion",
        [[603, 654], [603, 700], [666, 700]],
        C["model"],
        2,
        arrow=True,
    )
    line(
        "nucleus-to-cell-fusion",
        [[914, 654], [914, 700], [855, 700]],
        C["model"],
        2,
        arrow=True,
    )
    text(
        "cell-fusion-label",
        "Cell\nrepresentations",
        933,
        677,
        120,
        48,
        17.5,
        C["model"],
    )
    for i in range(3):
        for j in range(8):
            rect(
                "cell-representation-" + str(i) + "-" + str(j),
                667 + j * 24,
                682 + i * 12,
                18,
                8,
                fill=C["model_light"],
                stroke=C["model"],
                sw=0.8,
                r=1,
            )
    # Population/presence context, pathology weighting and donor readout remain distinct.
    line(
        "cells-to-donor-representation",
        [[766, 720], [766, 741]],
        C["model"],
        2,
        arrow=True,
    )
    add(
        "polygon",
        "pathology-pooling-funnel",
        points=[[651, 742], [881, 742], [800, 777], [732, 777]],
        fill=C["model_light"],
        stroke=C["model"],
        sw=1.4,
    )
    text(
        "pathology-pooling-label",
        "Pathology pooling",
        899,
        767,
        154,
        26,
        17.5,
        C["model"],
    )
    line(
        "pooling-to-donor-vector", [[766, 778], [766, 787]], C["model"], 1.6, arrow=True
    )
    for j in range(8):
        rect(
            "donor-vector-" + str(j),
            682 + j * 22,
            788,
            16,
            10,
            fill=C["model_light"],
            stroke=C["model"],
            sw=0.8,
            r=1,
        )
    text("donor-vector-label", "Donor vector", 899, 795, 154, 26, 17.5, C["model"])
    line(
        "donor-representation-to-readout",
        [[766, 799], [766, 811]],
        C["model"],
        2,
        arrow=True,
    )
    rect(
        "neural-prediction-head",
        745,
        812,
        41,
        34,
        fill=C["model_light"],
        stroke=C["model"],
        r=4,
    )
    for j in range(3):
        line(
            "neural-head-glyph-" + str(j),
            [[754 + j * 7, 820], [754 + j * 7, 838]],
            C["model"],
            1.3,
        )
    text(
        "neural-readout-label",
        "Neural readout",
        590,
        817,
        142,
        28,
        18,
        C["model"],
        align="right",
    )
    line("neural-convergence", [[766, 851], [766, 873]], C["model"], 2.4, arrow=True)
    rect(
        "integrated-prediction",
        539,
        874,
        366,
        44,
        fill="FFFFFF",
        stroke=C["ink"],
        sw=1.5,
        r=14,
    )
    text(
        "integrated-prediction-label",
        "Integrated cognitive prediction",
        547,
        885,
        350,
        30,
        21,
        align="center",
        bold=True,
    )

    # Blood-only platform representations and separate combined-input experiments.
    rect(
        "blood-platform-representation",
        88,
        662,
        267,
        81,
        fill="FFFFFF",
        stroke=C["blood"],
        r=13,
    )
    for i in range(5):
        ellipse(
            "blood-platform-token-" + str(i), 115 + i * 44, 676, 12, 12, fill=C["blood"]
        )
    text(
        "blood-platform-label",
        "Assay-platform encoder",
        96,
        695,
        251,
        25,
        19,
        align="center",
    )
    text(
        "blood-platform-function",
        "Graph / profile fusion",
        96,
        720,
        251,
        25,
        17.5,
        C["muted"],
        align="center",
    )
    line(
        "blood-alternative-readout",
        [[355, 713], [502, 713], [502, 759], [690, 759]],
        C["blood"],
        2,
        arrow=True,
    )
    text(
        "blood-alternative-label",
        "Alternative input",
        358,
        777,
        245,
        28,
        18,
        align="center",
    )
    line(
        "blood-combined-route",
        [[43, 648], [466, 648], [466, 700], [666, 700]],
        C["blood"],
        1.8,
        dash=True,
        arrow=True,
    )
    text(
        "blood-combined-label",
        "Assay-derived inputs",
        385,
        618,
        232,
        25,
        18,
        align="center",
    )

    # Predictive and measured-data readouts are separate, with distinct arrow origins.
    line(
        "model-to-questions",
        [[722, 919], [722, 940], [36, 940], [36, 1066], [66, 1066]],
        C["model"],
        2,
        arrow=True,
    )
    line(
        "model-to-gene-attribution", [[36, 1165], [66, 1165]], C["model"], 2, arrow=True
    )
    line("model-question-bus", [[36, 1066], [36, 1165]], C["model"], 2)
    panel("C", "Biological questions", 45, 963, 498)
    line("model-key-line", [[61, 1010], [82, 1010]], C["model"], 2)
    text("model-key-label", "Model readouts", 89, 998, 174, 25, 17.5, C["model"])
    line("observed-key-line", [[273, 1010], [294, 1010]], C["observed"], 1.8)
    text(
        "observed-key-label",
        "Observed relationships",
        303,
        998,
        237,
        25,
        17.5,
        C["observed"],
    )
    slot("cell-biorender", "Cell", 66, 1043, 112, 70)
    text("cell-question", "Cellular information", 208, 1062, 326, 36, 22)
    # Schematic gene-attribution glyph, not measured molecular values.
    for i, yy in enumerate([1141, 1158, 1175]):
        line("gene-glyph-" + str(i), [[80, yy], [160, yy]], C["model"], 2.2)
        for j, x in enumerate([94, 121, 146]):
            ellipse(
                "gene-node-" + str(i) + "-" + str(j),
                x - 3,
                yy - 3,
                6,
                6,
                fill=C["model"],
            )
    text("gene-question", "Gene contributions", 208, 1148, 326, 36, 22)
    ellipse(
        "brain-observed-glyph",
        76,
        1244,
        36,
        36,
        fill="FFFFFF",
        stroke=C["observed"],
        sw=1.8,
    )
    ellipse(
        "blood-observed-glyph",
        142,
        1244,
        25,
        36,
        fill="FFFFFF",
        stroke=C["observed"],
        sw=1.8,
    )
    line("observed-compartment-link", [[112, 1262], [142, 1262]], C["observed"], 1.8)
    text("brain-blood-question", "Brain–blood\nrelationships", 208, 1235, 326, 63, 22)

    panel("D", "Independent cohorts", 579, 963, 492)
    for name, x in [("seaad", 588), ("psychad", 838)]:
        rect(name + "-card", x, 1010, 227, 294, fill="FFFFFF", stroke="D8E0E5", r=12)
    image(
        "seaad-logo",
        ASSETS / "seaad_logo.png",
        601,
        1023,
        61,
        61,
        "Official SEA-AD PNG logo",
    )
    image(
        "psychad-logo",
        ASSETS / "psychad_logo.png",
        851,
        1023,
        61,
        61,
        "Official PsychAD PNG logo",
    )
    text("seaad-card-name", "SEA-AD", 668, 1039, 133, 34, 25, bold=True)
    text("psychad-card-name", "PsychAD", 918, 1039, 133, 34, 25, bold=True)
    image(
        "seaad-atlas",
        ASSETS / "seaad_atlas.png",
        607,
        1097,
        188,
        108,
        "Stored SEA-AD DFC nucleus atlas; dataset-source illustration",
    )
    image(
        "psychad-atlas",
        ASSETS / "psychad_atlas.png",
        857,
        1097,
        188,
        108,
        "Stored PsychAD evaluated MSSM subset; original nucleus atlas geometry",
    )
    text(
        "seaad-atlas-source-label",
        "DFC atlas",
        608,
        1211,
        184,
        23,
        17.5,
        C["muted"],
        align="center",
    )
    text(
        "psychad-atlas-source-label",
        "Prefrontal atlas",
        858,
        1211,
        184,
        23,
        17.5,
        C["muted"],
        align="center",
    )
    text(
        "seaad-evaluation-scope",
        "Full tissue framework\nFoundation component",
        602,
        1244,
        199,
        53,
        18,
        align="center",
    )
    text(
        "psychad-evaluation-scope",
        "Foundation component",
        852,
        1256,
        199,
        40,
        18,
        align="center",
    )
    for name, x, label, colour, w in [
        ("neurons", 588, "Neurons", "009E73", 130),
        ("glia", 736, "Glia / immune", "CC79A7", 185),
        ("other", 951, "Other", "707070", 110),
    ]:
        if name == "neurons":
            ellipse("atlas-class-key-" + name, x, 1318, 9, 9, fill=colour)
        elif name == "glia":
            rect("atlas-class-key-" + name, x, 1318, 9, 9, fill=colour)
        else:
            add(
                "polygon",
                "atlas-class-key-" + name,
                points=[[x + 4.5, 1317], [x, 1327], [x + 9, 1327]],
                fill=colour,
                stroke=None,
                sw=0,
            )
        text("atlas-class-label-" + name, label, x + 15, 1309, w, 28, 17.5)
    spec = {
        "title": "Figure 1: editable framework prototype",
        "width": WIDTH,
        "height": HEIGHT,
        "width_inches": 7.25,
        "height_inches": 7.25 * HEIGHT / WIDTH,
        "embedding_width_inches": 6.5,
        "nodes": nodes,
        "palette": C,
        "status": "STAGED PROTOTYPE; independent design/source review before promotion",
        "geometry_source": "One shared geometry contract drives HTML, SVG and native PowerPoint shapes.",
        "asset_provenance": sources,
    }
    return spec


def svg(spec):
    out = [
        f'<svg id="study-svg" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Molecular inputs and integrated ResDec-MHE framework">'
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
            out.append(
                f'<text id="{name}" x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{n["size"]}" fill="#{n["color"]}" text-anchor="{anchor}" font-weight="{700 if n["bold"] else 400}" font-style="{"italic" if n["italic"] else "normal"}">'
            )
            for i, v in enumerate(values):
                out.append(
                    f'<tspan x="{x}" dy="{0 if i == 0 else n["size"] * 1.15}">{html.escape(v)}</tspan>'
                )
            out.append("</text>")
    out.append("</svg>")
    return "".join(out)
