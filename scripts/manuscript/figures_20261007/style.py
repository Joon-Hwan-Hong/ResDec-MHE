"""The manuscript's colour dictionary, plate defaults, and data-grounding anchor.

WHY THIS FILE EXISTS. VIS-06 [1] asks for a manuscript-level colour dictionary and the project
had none: `src/visualization/theme.py` carried tab10 and Dark2 model colours from an earlier
figure set, and measured collisions under simulated colour-vision deficiency down to a CIE Lab
distance of 2.8 between the encoder and a baseline it is compared to in the same panel. Nothing
here imports that module.

TWO RULES THE DICTIONARY ENCODES.
  - An entity gets a hue; a non-entity gets a neutral. A grey never means a cell type or a
    method, only a background field, an unhighlighted row, or a control band.
  - Where two neutrals must share a panel, MARKER carries the distinction and colour is
    secondary, which is VIS-05 [4]. Separation is verified per panel by cvd_check.py.

Panel letters are drawn on the plate. The deliverable is a .docx that embeds the plate whole,
so matplotlib is the assembly step and a lettered caption needs lettered panels.

Renders: outputs/canonical/manuscript_figures/, 600 dpi PNG plus vector PDF.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/canonical/manuscript_figures"
LEDGER = json.loads((ROOT / "docs/manuscript/number_ledger.json").read_text())

# Plate ceiling, set by the operator. A plate may be smaller in either direction, never larger,
# and `write` refuses rather than letting a panel arrangement grow past it.
WIDTH = 7.25
MAX_HEIGHT = 9.0


def sequential_palette(name="bilbao"):
    """Approved scientific sequential maps from the pinned local colour data."""
    if name not in {"bilbao", "lajolla"}:
        raise ValueError(f"Unregistered manuscript sequential palette: {name}")
    path = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets/palettes" / f"{name}.txt"
    return ListedColormap(np.loadtxt(path), name=name)

# Every entity hue is an Okabe-Ito colour. The palette's eighth, #F0E442 yellow, is left out
# because a thin line or a 3 pt marker in it is unreadable on white, so the six below plus the
# greys are the whole dictionary and a panel needing a seventh entity is a panel to redesign.
C = {
    # Entities. One meaning each, every figure.
    "model":   "#0072B2",   # Okabe-Ito blue, the cross-attention encoder
    "tabpfn":  "#D55E00",   # vermillion, TabPFN-2.6, the one baseline the prose names
    "lead":    "#E69F00",   # orange, the sparse SST- and NPY-expressing population
    "neuron":  "#009E73",   # bluish green, neuronal cell class
    "glia":    "#CC79A7",   # reddish purple, glial cell class
    "alt":     "#56B4E9",   # sky blue, the same object under a second rule or reference point
    "assay":   "#000000",   # standalone assay prediction or measured assay association
    # Non-entities. Never stand for a cell type or a method.
    "field":   "#8C8C8C",   # a set of comparators drawn as one background field
    "other":   "#B4B4B4",   # a cell type this panel does not single out
    "null":    "#DCDCDC",   # a permutation or shuffled-label control band
    "ink":     "#222222",   # annotation, reference lines, text
}

# Redundant coding, so a panel survives the loss of colour. Shape carries cell class wherever
# two neutrals or two adjacent hues share an axis.
MARKER = {"neuron": "o", "glia": "s", "lead": "D", "other": "^"}

NEURON_TYPES = {
    "Upper-layer intratelencephalic", "Deep-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b", "Deep-layer near-projecting",
    "CGE interneuron", "MGE interneuron", "LAMP5-LHX6 and Chandelier",
}
GLIA_TYPES = {
    "Astrocyte", "Oligodendrocyte", "Oligodendrocyte precursor",
    "Committed oligodendrocyte precursor", "Microglia",
}
LEAD = "Splatter"                       # the stored row label
LEAD_LABEL = "SST/NPY/NOS1 population"  # what the manuscript calls it

SHORT = {
    "Upper-layer intratelencephalic": "Upper-layer IT",
    "Deep-layer intratelencephalic": "Deep-layer IT",
    "Deep-layer corticothalamic and 6b": "Deep-layer CT/6b",
    "Deep-layer near-projecting": "Deep-layer NP",
    "Committed oligodendrocyte precursor": "Committed OPC",
    "Oligodendrocyte precursor": "OPC",
    "LAMP5-LHX6 and Chandelier": "LAMP5-LHX6/Chandelier",
    "Splatter": LEAD_LABEL,
}


def short(name: str) -> str:
    return SHORT.get(name, name)


def cell_class(name: str) -> str:
    if name == LEAD:
        return "lead"
    if name in NEURON_TYPES:
        return "neuron"
    if name in GLIA_TYPES:
        return "glia"
    return "other"


def cell_color(name: str) -> str:
    return C[cell_class(name)]


def cell_marker(name: str) -> str:
    return MARKER[cell_class(name)]


def dig(obj, path):
    for p in path:
        obj = obj[int(p)] if isinstance(obj, list) else obj[p]
    return obj


def anchor(token: str, scale: float = 1.0):
    """The value the manuscript's `token` was read from, straight out of its own artifact.

    Refuses when the artifact no longer formats to the token. A panel that draws through a
    refusal would show one number where the prose prints another.

    `scale` is for the case where the prose prints a percentage and the artifact stores a
    proportion. It is a parameter rather than a tolerance so the conversion is declared at the
    call site: a silent factor of a hundred would let a genuinely changed value pass.
    """
    entry = LEDGER.get(token)
    if entry is None or "artifact" not in entry:
        raise KeyError(f"{token!r} has no artifact in the number ledger")
    value = dig(json.loads((ROOT / entry["artifact"]).read_text()), entry["key"])
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        shown = float(value) * scale
        digits = len(token.split(".")[1]) if "." in token else 0
        if f"{shown:.{digits}f}".lstrip("+") not in (token, token.lstrip("+")):
            raise AssertionError(
                f"ledger token {token!r} no longer reproduces from {entry['artifact']}: "
                f"that key now holds {value!r}" + (f" ({shown!r} after scaling)" if scale != 1 else ""))
        return shown
    return value


def load(rel: str):
    return json.loads((ROOT / rel).read_text())


def start() -> None:
    """rcParams for every plate. Set here rather than inherited, so the six figures share one
    typographic scale that no other caller can move under them."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": C["ink"],
        "axes.labelcolor": C["ink"],
        "text.color": C["ink"],
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.top": False,
        "ytick.right": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": "#ECECEC",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
        "pdf.fonttype": 42,      # embed as TrueType so a reviewer can select the text
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def class_legend(ax, x: float, y: float, classes=("neuron", "glia", "lead", "other"),
                 dy: float = 0.062, fontsize: float = 5.8) -> None:
    """A compact cell-class key, in axes fraction, for panels that encode class by shape.

    The shapes are the only thing telling a reader which points are neurons, and a caption is a
    poor place to hold that when the panel is a scatter. Placed in measured dead space, not in
    the middle of the data.
    """
    # The lead's full name is 23 characters and a key sits in a narrow column, so the key
    # uses the marker set alone. The caption carries the full name.
    label = {"neuron": "neuron", "glia": "glia", "lead": "SST/NPY/NOS1", "other": "other"}
    texts = []
    for j, cls in enumerate(classes):
        ax.plot(x, y - dy * j, MARKER[cls], ms=3.8, mfc=C[cls], mec="white", mew=0.5,
                transform=ax.transAxes, clip_on=False, zorder=6)
        texts.append(ax.text(x + 0.045, y - dy * j, label[cls], transform=ax.transAxes,
                             fontsize=fontsize, va="center", color=C[cls], fontweight="bold",
                             zorder=6))

    # The key uses the same markers, colours and sizes as the data it sits beside, so without a
    # ground of its own a reader counts its four glyphs as four more points. Measured after a
    # draw, because the label widths depend on the rendered font.
    fig = ax.get_figure()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    right = max(inv.transform(t.get_window_extent(r).corners())[:, 0].max() for t in texts)
    pad_x, pad_y = 0.030, 0.030
    ax.add_patch(Rectangle((x - pad_x, y - dy * (len(classes) - 1) - pad_y),
                           (right - x) + 2 * pad_x, dy * (len(classes) - 1) + 2 * pad_y,
                           transform=ax.transAxes, facecolor="white", edgecolor="#E4E4E4",
                           linewidth=0.4, zorder=5, clip_on=False))


def place(fig, x, y, w, h):
    """Add an axes at an absolute position in INCHES, y measured down from the top.

    Fractional gridspec margins are shared down a column, so one panel with wide tick labels
    forces the same margin on every panel above it and the plate fills with white. Inches let
    each panel take exactly the room its own labels need.
    """
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw, h / fh])


def heatmap_frame(ax) -> None:
    """Strip the frame from an image axes. The image's own edge is the boundary."""
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)


def grid(ax, axis="y") -> None:
    ax.grid(True, axis=axis, linewidth=0.5, color="#ECECEC", zorder=0)
    ax.set_axisbelow(True)


def bare(ax) -> None:
    """An axes carrying a schematic or an embedded image, with no frame of its own."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)


def _rot_rect(t, renderer, inv):
    """The text's own rectangle, rotated, as four corners in inches.

    `get_window_extent` returns the AXIS-ALIGNED box, which for a diagonal label is much larger
    than the glyphs and makes neighbouring rotated ticks look as though they collide. For a
    w by h rectangle at angle theta the axis-aligned box is
    (w|cos| + h|sin|) by (w|sin| + h|cos|), so w and h come back from solving that pair.
    """
    bb = t.get_window_extent(renderer).transformed(inv)
    th = math.radians(t.get_rotation() % 180)
    c, s_ = abs(math.cos(th)), abs(math.sin(th))
    det = c * c - s_ * s_
    if abs(det) < 1e-6:                      # 45 degrees: the system is degenerate
        w = h = (bb.width + bb.height) / (2 * (c + s_))
    else:
        w = (bb.width * c - bb.height * s_) / det
        h = (bb.height * c - bb.width * s_) / det
    w, h = max(w, 0.0), max(h, 0.0)
    cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    th = math.radians(t.get_rotation())
    co, si = math.cos(th), math.sin(th)
    return [(cx + dx * co - dy * si, cy + dx * si + dy * co)
            for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


def _overlap(a, b, tol=0.006) -> bool:
    """Separating-axis test on two convex quadrilaterals, shrunk by `tol` so a shared edge
    does not read as a collision."""
    for poly in (a, b):
        for i in range(len(poly)):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % len(poly)]
            nx, ny = -(y1 - y0), (x1 - x0)
            n = math.hypot(nx, ny)
            if n == 0:
                continue
            nx, ny = nx / n, ny / n
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if min(pa) > max(pb) - tol or min(pb) > max(pa) - tol:
                return False
    return True


def letters(fig, pairs, dx: float = 0.10, dy: float = 0.06) -> None:
    """Stamp the panel letters as one pass over the finished plate.

    Placed against each panel's own content box the letters come out ragged, because a panel
    with wide tick labels pushes its letter further left than its neighbour. Here every panel
    in the same ROW is given the same baseline, taken from the tallest content in that row, so
    the letters read as a layer over the plate rather than as parts of the panels.

    `dx` and `dy` are inches of clearance from the row's content.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches()
    inv = fig.dpi_scale_trans.inverted()

    # A panel may be built from more than one axes, a scatter with its marginal for instance.
    # The letter belongs to the GROUP, so the box is their union and the row is the top of it.
    groups = [((a,) if not isinstance(a, (list, tuple)) else tuple(a), letter)
              for a, letter in pairs]
    boxes = {}
    for axes, _ in groups:
        bb = [ax.get_tightbbox(r).transformed(inv) for ax in axes]
        boxes[axes] = type(bb[0]).from_extents(
            min(b.x0 for b in bb), min(b.y0 for b in bb),
            max(b.x1 for b in bb), max(b.y1 for b in bb))
    rows: dict[float, list] = {}
    for axes, letter in groups:
        key = round(max(ax.get_position().y1 for ax in axes), 2)
        rows.setdefault(key, []).append((axes, letter))

    # One rail down the left edge. Placing each letter against its own panel leaves the first
    # letter of every row at a different x, because a schematic with no tick labels starts
    # further right than a panel with a column of cell-type names, and the letters then read as
    # parts of the panels rather than as a layer over the plate.
    rail = max(0.0, min(b.x0 for b in boxes.values()) - dx)
    for key, members in rows.items():
        top = max(boxes[axes].y1 for axes, _ in members) + dy
        members = sorted(members, key=lambda m: boxes[m[0]].x0)
        for j, (axes, letter) in enumerate(members):
            x = rail if j == 0 else max(rail, boxes[axes].x0 - dx)
            fig.text(x / fw, min(top / fh, 0.999), letter, fontsize=9, fontweight="bold",
                     ha="left", va="bottom", color=C["ink"])


def no_titles(fig) -> None:
    """A title on a plate duplicates the caption and drifts from it. CAP-01 puts the message in
    the caption, so a stray set_title is a defect rather than a style preference."""
    stray = [ax.get_title() for ax in fig.get_axes() if ax.get_title()]
    if stray:
        raise AssertionError(f"panel titles belong in the caption, found {stray}")


def no_text_overlaps(fig, tol: float = 0.006) -> list[tuple]:
    """Every pair of text artists whose glyph rectangles intersect, in inches.

    Reading a render catches these unreliably: eight shipped in this figure set before anyone
    saw them. This sees text against text, which is where the failures were; text sitting on a
    marker still needs an eye.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    items = []
    for n, ax in enumerate(fig.get_axes()):
        for t in drawn_texts(ax):
            items.append((f"ax{n}", t, _rot_rect(t, r, inv)))
    for t in fig.texts:
        if t.get_text().strip() and t.get_visible():
            items.append(("fig", t, _rot_rect(t, r, inv)))
    hits = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if _overlap(items[i][2], items[j][2], tol):
                hits.append((f"{items[i][0]} {items[i][1].get_text()[:30]!r}",
                             f"{items[j][0]} {items[j][1].get_text()[:30]!r}"))
    return hits


_STATISTIC = re.compile(r"\d\.\d|\bp\s*[<=]|\bSpearman\b|\bPearson\b|\bfold enrichment\b", re.I)
_KEY = re.compile(r"^\s*(grey|gray|black|filled|open|dashed|solid|shaded|band)\b[^:]*:|"
                  r"^\s*(filled|open|grey|gray)\s*:", re.I)


def drawn_texts(ax) -> list:
    """Only the text this axes actually renders.

    A tick outside the view limits keeps its label artist, and that artist still reports a
    position, so counting it invents both collisions and overhangs. Both gates take their text
    from here for that reason.
    """
    out = [t for t in ax.texts if t.get_text().strip() and t.get_visible()]
    for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        lo, hi = sorted(lim)
        out += [t for loc, t in zip(axis.get_ticklocs(), axis.get_ticklabels())
                if lo - 1e-9 <= loc <= hi + 1e-9 and t.get_text().strip() and t.get_visible()]
    out += [t for t in (ax.xaxis.label, ax.yaxis.label)
            if t.get_text().strip() and t.get_visible()]
    return out


def plate_text_discipline(fig) -> list[str]:
    """On-plate text may NAME a plotted element. It may not carry a statistic or a decoding key.

    Naming a line "chance" or a series "Astrocyte" is direct labelling, and it reads better than
    a legend box. Writing "grey tick: the largest of 20 draws" or "Spearman 0.7314, p 0.0013" on
    the plate is different: the first is the decoding key, which CAP-04 puts in the caption, and
    the second is a result, which belongs in the caption or the prose. Both drifted onto these
    plates and both are caught here rather than by reading the render.
    """
    bad = []
    for ax in fig.get_axes():
        for t in ax.texts:
            s_ = " ".join(t.get_text().split())
            if _STATISTIC.search(s_):
                bad.append(f"statistic on the plate: {s_!r}")
            elif _KEY.search(s_):
                bad.append(f"decoding key on the plate: {s_!r}")
    return bad


LABEL_LIMIT = 34


def _rendered_len(text: str) -> int:
    """Characters a reader sees. Mathtext counts as what it renders, not as its source."""
    return len(" ".join(re.sub(r"\$[^$]*\$", "XX", text).split()))


def long_axis_labels(fig, limit: int = LABEL_LIMIT) -> list[str]:
    """An axis label names the quantity and its unit. It is not a sentence.

    Eleven of these grew into clauses carrying the condition, the comparison and the sample
    size, which a caption states once and an axis should not repeat under every panel.
    """
    bad = []
    for n, ax in enumerate(fig.get_axes()):
        for which, lab in (("x", ax.get_xlabel()), ("y", ax.get_ylabel())):
            flat = " ".join(lab.split())
            if _rendered_len(lab) > limit:
                bad.append(f"ax{n} {which}label is {_rendered_len(lab)} characters: {flat!r}")
    return bad


def write(fig, stem: str) -> list[Path]:
    """Save the plate as a 600 dpi PNG and an SVG, refusing anything over the ceiling.

    The saved size is the TIGHT bounding box, not `figsize`, so the check has to run against
    what actually lands on disk. A plate that grows past the ceiling is a panel arrangement to
    change, which is why this refuses instead of scaling.
    """
    no_titles(fig)
    stray = plate_text_discipline(fig) + long_axis_labels(fig)
    if stray:
        raise AssertionError(f"{stem}: " + "; ".join(stray))
    OUT.mkdir(parents=True, exist_ok=True)
    for a, b in no_text_overlaps(fig):
        print(f"  OVERLAP {a} against {b}")
    w, h = fig.get_size_inches()
    if w > WIDTH + 1e-6 or h > MAX_HEIGHT + 1e-6:
        raise AssertionError(f"{stem} is {w:.2f} x {h:.2f} in, over the "
                             f"{WIDTH} x {MAX_HEIGHT} ceiling")
    fig.canvas.draw()
    # `fig.get_tightbbox` CLIPS to the figure rectangle, so an axis label running 0.04 in past
    # the edge came back as inside and shipped truncated. The extents are unioned by hand.
    r = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    boxes = []
    for n, ax in enumerate(fig.get_axes()):
        boxes.append((f"ax{n} frame", ax.get_tightbbox(r).transformed(inv)))
        for t in drawn_texts(ax):
            boxes.append((f"ax{n} {t.get_text()[:28]!r}",
                          t.get_window_extent(r).transformed(inv)))
    for t in fig.texts:
        if t.get_text().strip() and t.get_visible():
            boxes.append((f"fig {t.get_text()[:28]!r}",
                          t.get_window_extent(r).transformed(inv)))
    outside = [(name, round(max(-b.x0, b.x1 - w, -b.y0, b.y1 - h), 3))
               for name, b in boxes
               if max(-b.x0, b.x1 - w, -b.y0, b.y1 - h) > 0.01]
    if outside:
        worst = sorted(outside, key=lambda t: -t[1])[:4]
        raise AssertionError(
            f"{stem} draws outside the plate; saving at the fixed size would clip it. "
            + "; ".join(f"{n} by {d} in" for n, d in worst))
    paths = []
    for ext in ("png", "svg"):
        p = (OUT / stem).with_suffix(f".{ext}")
        fig.savefig(p, dpi=600)
        paths.append(p)
        print(f"  wrote {p.relative_to(ROOT)}  {p.stat().st_size/1e6:.2f} MB")
    print(f"  plate {w:.2f} x {h:.2f} in, ceiling {WIDTH} x {MAX_HEIGHT}")
    plt.close(fig)
    return paths
