"""Stage the 20261008b (meta-review) revision plates from saved display data and recorded estimates.

One route per scientific family, selected by ``--route``. Route keys are the stable family
keys; the display number follows first mention in the reordered Results:

    family key       display          content
    figure1          Figure 1         framework illustration (proofs only; not redrawn)
    figure3          Figure 2         transport: ROSMAP nested predictions, PsychAD, SEA-AD
    figure2          Figure 3         neuronal: HES4, interactions, SHISA6/MGE, encoder zeroing
    figure4..6       Figures 4 to 6
    supplementary4, 2, 3, 8, 10, 7   Supplementary Figures 1 to 6 (gene evidence first; portfolio_numbering families)

Every plotted value is read from a saved artifact: the pinned 7 and 8 October display
bundles through their own loaders, and the meta-review artifacts in
``outputs/canonical/meta_review_20261008/``. Display arithmetic is limited to the
arithmetic mean of two technical-run predictions per donor (already stored), multiplying
stored covariate-adjusted interaction coefficients and interval ends by the stored
per-pair expression SD that scales the original coefficients, expression thirds by
``numpy.quantile`` for colouring, deterministic jitter and ECDF coordinates. There is no
model fit, forward pass, permutation, resampling or new estimator.

Colours come from ``colour_dictionary_20261008b.json`` beside this file (VIS-06 [4]). Every
plate is 7.25 in wide with one typographic scale (all text 8 pt, panel letters 11 pt
bold), which is 7.2 pt at the 6.5 in Word width (VIS-13 [5]). Each plate gets Word-width,
greyscale and deuteranopia/protanopia/tritanopia proofs (VIS-05 [6]).

Hooks read when their file exists:
  * ``seaad_zero_pathology.json``: Figure 2E adds SEA-AD readings with pathology inputs set
    to zero as open circles below each region's grey points. Schema
    ``{"regions": {<region>: {"spearman": [5], "composite_spearman": [5], "n": [5], ...}}}``;
    ``composite_spearman`` must reproduce E's readings and ``n`` E's donors (``read_seaad_zero``).
  * ``countmatched/zeroing_summary.json``: Figure 3D adds a count-matched row under the
    MGE interneuron and Astrocyte rows, and the SST-enriched group's cost in each arm's models
    under its own row, when that arm's ``arms[<tag>]`` holds all five seeds
    (``per_model[<seed>]["cost"][<population>]``); partial arms are not drawn.
  * Supplementary Figure 3 count-matched panel: not drawn. If the root asks for it, it
    belongs in ``supplementary_attribution`` as a third row reading the same complete arms
    as Figure 3D (``collect_neuronal()["countmatched"]``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))

import reader_revision_20261008 as REV  # noqa: E402  (shared gates: check_and_save, proofs, plain)
import style as S  # noqa: E402

META = ROOT / "outputs/canonical/meta_review_20261008"
CANONICAL = (ROOT / "outputs/canonical/manuscript_figures").resolve()
DICTIONARY_PATH = HERE / "colour_dictionary_20261008b.json"
DICTIONARY = json.loads(DICTIONARY_PATH.read_text())
_N, _C = DICTIONARY["neutral"], DICTIONARY["categorical"]
INK, REP, LINE, UNHI, BAND, ABSENT = (_N[k]["hex"] for k in ("ink", "replicate", "line", "unhighlighted",
                                                              "band", "absent"))
NEURON, GLIA, SST, DFC, MTG, MEC = (_C[k]["hex"] for k in ("neuron", "glia", "sst_enriched", "dfc", "mtg", "mec"))
LABEL = "SST-enriched group"
TEXT_PT, LETTER_PT = 8.0, 11.0
WIDTH = 7.25
CLASS_COLOUR = {"neuron": NEURON, "glia": GLIA, "lead": SST, "other": UNHI}
PINS: dict[str, str] = {}
# On-axes text that names a mark (allowed by F1): compact n labels, gene names, group headers,
# direct labels. Anything else drawn on the axes is refused by ``in_plot_text_gate``.
N_LABEL = re.compile(r"^n=[\d,–/]+$")  # a compact n label and nothing else
EXPRESSION_THIRDS = tuple(DICTIONARY["ordered"]["expression_thirds"]["greys"])
import portfolio_numbering_20261008b as NUMBERING  # noqa: E402

DISPLAY = NUMBERING.display_stems()  # family key -> display stem, from the one numbering source


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path, expected=None) -> Path:
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Pinned display source changed: {path}")
    PINS[str(path)] = digest
    return path


def read_json(path, expected=None):
    return json.loads(pin(path, expected).read_text())


def read_csv(path):
    with pin(path).open() as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- typography and keys
def start():
    S.start()
    plt.rcParams.update({"font.size": TEXT_PT, "axes.labelsize": TEXT_PT, "axes.titlesize": TEXT_PT,
                         "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT,
                         "legend.fontsize": TEXT_PT, "legend.title_fontsize": TEXT_PT,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                         # Gene symbols are drawn in the custom fontset's sf slot (see italic_gene_symbols).
                         "mathtext.rm": "DejaVu Sans", "mathtext.it": "DejaVu Sans:italic",
                         "mathtext.bf": "DejaVu Sans:bold", "mathtext.sf": "DejaVu Sans:italic"})


def italic_gene_symbols(fig):
    """Italicize whole gene symbols, digits included.

    Mathtext's it class sets only Unicode letters in italic, so SHISA6 written as \\it{SHISA6}
    shows an upright 6. The custom fontset's sf slot is DejaVu Sans Italic and has no such rule.
    """
    for t in fig.findobj(matplotlib.text.Text):
        text = t.get_text()
        if "\\it{" in text:
            t.set_text(text.replace("\\it{", "\\mathsf{"))
            t.set_math_fontfamily("custom")


def letter(fig, value, x, y):
    width, height = fig.get_size_inches()
    t = fig.text(x / width, 1 - y / height, value, va="top", fontsize=LETTER_PT, fontweight="bold", color=INK)
    t.set_gid("panel-letter")
    return t


def key(fig, x, y, w, h, handles, ncol=1, **kwargs):
    """A legend in its own reserved rectangle beside the panel it decodes."""
    ax = S.place(fig, x, y, w, h)
    S.bare(ax)
    ax.patch.set_visible(False)
    ax.set_gid("key")
    ax.legend(handles=handles, loc="upper left", frameon=False, borderaxespad=0, ncol=ncol,
              handlelength=kwargs.pop("handlelength", 1.6), columnspacing=kwargs.pop("columnspacing", 1.0),
              handletextpad=0.45, fontsize=TEXT_PT, **kwargs)
    return ax


def unify_type(fig):
    """One typographic scale: every text artist at 8 pt except panel letters at 11 pt bold."""
    letters = {"A", "B", "C", "D", "E", "F"}
    for t in fig.texts:
        if t.get_text().strip() in letters and t.get_fontweight() == "bold":
            t.set_fontsize(LETTER_PT)
            t.set_gid("panel-letter")
        else:
            t.set_fontsize(TEXT_PT)
    for ax in fig.axes:
        for t in [*ax.texts, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            t.set_fontsize(TEXT_PT)
        legend = ax.get_legend()
        if legend is not None:
            for t in legend.get_texts():
                t.set_fontsize(TEXT_PT)
            if legend.get_title() is not None:
                legend.get_title().set_fontsize(TEXT_PT)
    for legend in fig.legends:
        for t in legend.get_texts():
            t.set_fontsize(TEXT_PT)


def claim_subject(axis, name, colour=INK, which="y"):
    """VIS-06 [5]: the claim's subject is a bold tick label in its dictionary colour."""
    labels = axis.get_yticklabels() if which == "y" else axis.get_xticklabels()
    hits = [t for t in labels if t.get_text().split(" ·")[0].replace("\n", " ") == name]
    if len(hits) != 1:
        raise AssertionError(f"Claim subject {name!r} is not a unique tick label")
    hits[0].set_fontweight("bold")
    hits[0].set_color(colour)
    return hits[0]


def in_plot_text_gate(fig, allowed=()):
    """F1: on-axes text may only name a mark. Returns every on-axes string that is not a compact
    n label, an approved direct label or a short header; callers raise on a non-empty result."""
    bad = []
    for t in fig.texts:  # figure-level text may only be a panel letter
        value = " ".join(t.get_text().split())
        if value and t.get_gid() != "panel-letter" and value not in allowed:
            bad.append(value)
    for ax in fig.axes:
        for t in ax.texts:
            value = " ".join(t.get_text().split())
            if not value or N_LABEL.match(value) or value in allowed:
                continue
            bad.append(value)
    return bad


def layout_collisions(fig, tol=0.01):
    """F5: a key or a panel letter must not sit on another panel's content (inches)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    panels = [ax for ax in fig.axes if ax.get_gid() != "key" and ax.get_visible()]
    boxes = [(ax, ax.get_tightbbox(renderer).transformed(inv)) for ax in panels]
    items = []
    for ax in fig.axes:
        if ax.get_gid() == "key" and ax.get_legend() is not None:
            items.append(("key", ax, ax.get_legend().get_window_extent(renderer).transformed(inv)))
    for t in fig.texts:
        if t.get_gid() == "panel-letter":
            items.append((f"letter {t.get_text()}", None, t.get_window_extent(renderer).transformed(inv)))
    hits = []
    for name, owner, box in items:
        for ax, other in boxes:
            if ax is owner:
                continue
            if (min(box.x1, other.x1) - max(box.x0, other.x0) > tol
                    and min(box.y1, other.y1) - max(box.y0, other.y0) > tol):
                hits.append((name, ax.get_xlabel() or ax.get_ylabel() or "axes"))
    return hits


def _hex(value):
    return matplotlib.colors.to_hex(value, keep_alpha=False).lower()


def chromatic(value) -> bool:
    r, g, b = matplotlib.colors.to_rgb(value)
    return max(r, g, b) - min(r, g, b) > 0.02


def dictionary_violations(fig, hues=(), ordered=()):
    """VIS-06 [4]: every chromatic colour drawn outside a colour-mapped artist is one of the dictionary
    hues this figure declares (``hues`` names categorical entries), so a dictionary hue used in a
    figure that has no such category (the retired model blue in a transport panel) is refused."""
    allowed = {DICTIONARY["categorical"][h]["hex"].lower() for h in hues} | {_hex(c) for c in ordered}
    seen = {}

    def note(value, where):
        if value is None or (isinstance(value, str) and value.lower() in ("none", "white")):
            return
        rgba = matplotlib.colors.to_rgba(value)
        if rgba[3] == 0 or not chromatic(rgba):
            return
        if _hex(rgba) not in allowed:
            seen.setdefault(_hex(rgba), where)

    for n, ax in enumerate(fig.axes):
        for line in ax.lines:
            drawn = []
            if line.get_linestyle() not in ("None", "none", "", " ") and line.get_linewidth() > 0:
                drawn.append(line.get_color())
            if line.get_marker() not in ("None", "none", "", " ", None):
                drawn += [line.get_markerfacecolor(), line.get_markeredgecolor()]
            for value in drawn:
                note(value, f"ax{n} line")
        for collection in ax.collections:
            if collection.get_array() is not None:
                continue  # colour-mapped: decoded by its colour bar
            for value in [*collection.get_facecolors(), *collection.get_edgecolors()]:
                note(value, f"ax{n} collection")
        for patch in ax.patches:
            note(patch.get_facecolor(), f"ax{n} patch")
            note(patch.get_edgecolor(), f"ax{n} patch")
        for t in [*ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label,
                  ax.title]:
            note(t.get_color(), f"ax{n} text {t.get_text()[:20]!r}")
        legend = ax.get_legend()
        if legend is not None:
            for handle in legend.legend_handles:
                for getter in ("get_color", "get_markerfacecolor", "get_markeredgecolor", "get_facecolor"):
                    if hasattr(handle, getter):
                        value = getattr(handle, getter)()
                        if isinstance(value, np.ndarray) and value.ndim == 2:
                            for row in value:
                                note(row, f"ax{n} legend")
                        else:
                            note(value, f"ax{n} legend")
    return seen


def legends_over_data(fig):
    """F5: an in-axes legend may not cover a plotted point or line vertex of its own axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hits = []
    for n, ax in enumerate(fig.axes):
        legend = ax.get_legend()
        if legend is None or ax.get_gid() == "key":
            continue
        box = legend.get_window_extent(renderer)
        points = [c.get_offset_transform().transform(c.get_offsets()) for c in ax.collections if len(c.get_offsets())]
        points += [line.get_transform().transform(line.get_xydata()) for line in ax.lines if len(line.get_xydata())]
        if not points:
            continue
        xy = np.vstack(points)
        inside = int(((xy[:, 0] > box.x0) & (xy[:, 0] < box.x1) & (xy[:, 1] > box.y0) & (xy[:, 1] < box.y1)).sum())
        if inside:
            hits.append((f"ax{n}", inside))
    return hits


def in_plot_texts(fig):
    return sorted({" ".join(t.get_text().split()) for ax in fig.axes for t in ax.texts
                   if t.get_text().strip()})


def interval(axis, lo, hi, y, colour=INK, lw=1.0, zorder=2):
    axis.plot([lo, hi], [y, y], color=colour, lw=lw, solid_capstyle="butt", zorder=zorder)


# --------------------------------------------------------------------------- save
def deliver(route, fig, out, panels, display, *, allowed_text=(), hues=(), extra=None, dpi=600):
    stem = DISPLAY[route]
    unify_type(fig)
    italic_gene_symbols(fig)
    bad = in_plot_text_gate(fig, allowed_text)
    if bad:
        raise AssertionError(f"{stem}: explanatory text on the plot: {bad}")
    texts = in_plot_texts(fig)
    violations = dictionary_violations(fig, hues)
    if violations:
        raise AssertionError(f"{stem}: colours outside the figure's dictionary hues {hues}: {violations}")
    covered = legends_over_data(fig)
    if covered:
        raise AssertionError(f"{stem}: legend over data: {covered}")
    collisions = layout_collisions(fig)
    if collisions:
        raise AssertionError(f"{stem}: key or letter on a panel: {collisions}")
    png, svg, geometry = REV.check_and_save(fig, out, stem, dpi=dpi)
    caption = CAPTIONS[route]
    words = len(caption.split())
    if words > 260:
        raise AssertionError(f"{route} caption has {words} words")
    (out / f"{stem}.caption.txt").write_text(caption + "\n")
    data_path = out / f"{stem}.data.json"
    data_path.write_text(json.dumps(REV.plain(display), indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    if any(sha(path) != digest for path, digest in PINS.items()):
        raise ValueError("A pinned display source changed during rendering")
    record = {
        "status": "STAGED_CANDIDATE", "revision": "20261008b", "route": route, "stem": stem,
        "caption": caption, "caption_words": words, "panels": panels,
        "path": str(png), "sha256": sha(png), "svg_path": str(svg), "svg_sha256": sha(svg),
        "data_path": str(data_path), "data_sha256": sha(data_path), "in_plot_texts": texts,
        "colour_dictionary": str(DICTIONARY_PATH), "colour_dictionary_sha256": sha(DICTIONARY_PATH),
        "dictionary_hues": list(hues),
        "source_inputs": dict(PINS), "renderer": str(Path(__file__).resolve()),
        "renderer_sha256": sha(__file__), "style_sha256": sha(S.__file__), **geometry,
        "typography": {"text_pt": TEXT_PT, "letter_pt": LETTER_PT, "plate_width_in": WIDTH},
        "proofs": REV.proofs(png, out, stem),
        "scientific_fits": 0, "model_forwards": 0, "permutations": 0, "resampling": 0,
        "new_estimators": 0, **(extra or {}),
    }
    (out / f"{stem}.contract.json").write_text(json.dumps(REV.plain(record), indent=2, allow_nan=False,
                                                          ensure_ascii=False) + "\n")
    return record


# --------------------------------------------------------------------------- Figure 1 (proofs only)
def figure1(out: Path):
    """Figure 1 is HTML/SVG and unchanged; VIS-05 [6] asks for its proofs from the canonical render."""
    png = pin(CANONICAL / "figure1.png")
    out.mkdir(parents=True, exist_ok=True)
    staged = out / "figure1.png"
    shutil.copy2(png, staged)
    record = {"status": "PROOFS_ONLY", "revision": "20261008b", "route": "figure1", "stem": "figure1",
              "source_png": str(png), "source_png_sha256": PINS[str(png)], "sha256": sha(staged),
              "proofs": REV.proofs(staged, out, "figure1"), "redrawn": False,
              "scientific_fits": 0, "model_forwards": 0}
    (out / "figure1.contract.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


# --------------------------------------------------------------------------- Figure 2 (transport)
def _psychad_rows():
    """Every route-by-outcome reading and both staging references, for each rating scored."""
    rows = []
    for group, outcome, own in (("−CDR", "raw_negative_cdr", "raw"), ("Adjusted −CDR", "adjusted_negative_cdr", "copath")):
        for route, name in (("raw", "Cognition models"), ("copath", "Adjusted models")):
            for mode, suffix in (("composite", ""), ("zeros", ", no pathology")):
                rows.append((group, name + suffix, "model" if route == own else "cross",
                             f"{route}_route_{mode}__vs__{outcome}", (route, mode) if route == own else None))
        for stage, label in (("braak", "−Braak stage"), ("cerad", "−CERAD score")):
            rows.append((group, label, "reference", f"{outcome}__vs__negative_{stage}", None))
    return tuple(rows)


PSYCHAD_D_ROWS = _psychad_rows()  # (group, tick label, kind, specificity key, fold-reading key)
SEAAD_ZERO = META / "seaad_zero_pathology.json"


def collect_transport():
    import clinical_anatomical_views_20261007 as CA

    nested = read_json(META / "rosmap_nested_predictions_display.json")
    rows = nested["rows"]
    assert nested["n_donors"] == len(rows) == len({r["donor"] for r in rows}) == 516
    for r in rows:  # the stored mean is the mean of the two stored technical runs
        assert abs(r["mean"] - (r["seed21"] + r["seed42"]) / 2) < 1e-6, r["donor"]
    bundle = (CANONICAL / "framework_display/reader_revision_20261007/clinical_f3").resolve()
    data, manifest = CA.load_bundle(bundle)
    pin(bundle / "bundle_manifest.json", CA.BUNDLE_SHA256)
    for relative, digest in manifest["files"].items():
        pin(bundle / relative, digest)
    review = json.loads((bundle / "provenance/psychad_completed_output_review.json").read_text())
    folds = {}
    for r in review["frozen_forward_records"]:
        folds.setdefault((r["route"], r["pathology_mode"]), {})[r["fold"]] = r["metrics"]["spearman"]
    ensembles = {(r["route"], r["pathology_mode"]): r["metrics"] for r in review["ensembles"]}
    spec = read_json(META / "psychad_specificity.json")
    readings = {**spec["route_by_outcome"], **spec["scale_reference"]}
    # The specificity file's on-target ensembles are the review's recorded ensembles.
    for (route, mode), metrics in ensembles.items():
        own = "raw_negative_cdr" if route == "raw" else "adjusted_negative_cdr"
        stored = readings[f"{route}_route_{mode}__vs__{own}"]
        assert abs(stored["spearman"] - metrics["spearman"]) < 1e-12 and stored["n"] == metrics["n_donors"] == 762
    d_rows = []
    for group, label, kind, field, fold_key in PSYCHAD_D_ROWS:
        reading = readings[field]
        assert reading["n"] == 762
        d_rows.append({"outcome": group, "label": label, "kind": kind, "source_key": field,
                       "spearman": reading["spearman"], "boot95": reading["boot95"],
                       "frozen_model_readings": [folds[fold_key][f] for f in range(5)] if fold_key else None})
    regions = data["existing_F3"]["regional_original_summaries"]
    assert len(regions) == 10 and all(len(r["spearman"]) == 5 for r in regions)
    zero = None
    if SEAAD_ZERO.exists():
        zero = read_seaad_zero(read_json(SEAAD_ZERO), regions)
    return {"nested": nested, "primary": data["psychad_primary"], "d_rows": d_rows, "regions": regions,
            "seaad_zero_pathology": zero, "bootstrap": spec["provenance"]["bootstrap"]}


def read_seaad_zero(payload, regions, tolerance=1e-6):
    """Hook: SEA-AD readings with pathology inputs set to zero, on E's target and donors.

    Schema ``{"regions": {region: {"spearman": [5 zero-pathology readings],
    "composite_spearman": [5 readings with the composite pathology input], "n": [5 scored
    donor counts], ...}}}``. Per region present: five readings; every n equal to E's scored
    donors; and, as the same-target check, ``composite_spearman`` equal to E's stored
    readings within ``tolerance``. A file that also names ``pathology_input`` must say
    ``zeros``. Regions not yet written are listed, not drawn; any other shape is refused.
    """
    if not isinstance(payload.get("regions"), dict) or payload.get("pathology_input", "zeros") != "zeros":
        raise ValueError("seaad_zero_pathology.json must hold a regions mapping of zero-pathology readings")
    drawn, missing = {}, []
    for region in regions:
        entry = payload["regions"].get(region["region"])
        if entry is None:
            missing.append(region["region"])
            continue
        name = region["region"]
        if len(entry.get("spearman", [])) != 5:
            raise ValueError(f"seaad_zero_pathology.json {name}: need five zero-pathology readings")
        if list(entry.get("n", [])) != [region["scored_donors"]] * 5:
            raise ValueError(f"seaad_zero_pathology.json {name}: n differs from E's donors")
        composite = entry.get("composite_spearman")
        if composite is None or len(composite) != 5 or any(
                abs(a - b) > tolerance for a, b in zip(composite, region["spearman"])):
            raise ValueError(f"seaad_zero_pathology.json {name}: composite readings differ from E's target")
        drawn[name] = entry["spearman"]
    return {"readings": drawn, "missing": missing} if drawn else None


def figure_transport(out: Path):
    v = collect_transport()
    start()
    fig = plt.figure(figsize=(WIDTH, 8.86))

    # A: ROSMAP nested out-of-fold predictions, mean of two technical runs, equal axes.
    letter(fig, "A", 0.10, 0.10)
    a = S.place(fig, 0.66, 0.50, 2.06, 2.06)
    observed = np.array([r["observed"] for r in v["nested"]["rows"]])
    predicted = np.array([r["mean"] for r in v["nested"]["rows"]])
    lo = float(min(observed.min(), predicted.min())) - 0.15
    hi = float(max(observed.max(), predicted.max())) + 0.15
    a.plot([lo, hi], [lo, hi], ls="--", color=LINE, lw=0.8, zorder=1)
    a.scatter(observed, predicted, s=6, color=INK, alpha=0.45, linewidths=0, zorder=2)
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_aspect("equal", adjustable="box")
    ticks = [t for t in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)]
    a.set_xticks(ticks, [str(t).replace("-", "−") for t in ticks])
    a.set_yticks(ticks, [str(t).replace("-", "−") for t in ticks])
    a.set_xlabel("Observed cognition")
    a.set_ylabel("Predicted cognition")
    a.text(0.96, 0.05, "n=516", transform=a.transAxes, ha="right")
    S.grid(a, "both")

    # B (primary): PsychAD model score by observed rating; numbers go to the caption.
    letter(fig, "B", 3.02, 0.10)
    raw, copath = v["primary"]["raw"], v["primary"]["copath"]
    b = S.place(fig, 3.62, 0.50, 3.45, 2.62)
    obs = np.asarray(raw["observed_oriented_target"], float)
    score = np.asarray(raw["model_score"], float)
    levels = raw["ordinal_levels"]
    box_rows = []
    for i, level in enumerate(levels):
        idx = np.flatnonzero(obs == level)
        values = score[idx]
        offset = ((idx * 0.6180339887498949) % 1 - 0.5) * 0.52
        b.scatter(i + offset, values, s=5.5, color=REP, alpha=0.45, linewidths=0, zorder=2)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        b.add_patch(Rectangle((i - 0.29, q1), 0.58, q3 - q1, facecolor="none", edgecolor=INK, lw=0.9, zorder=3))
        b.plot([i - 0.29, i + 0.29], [median, median], color=INK, lw=1.4, zorder=4)
        box_rows.append({"level": level, "n": int(len(idx)), "q1": q1, "median": median, "q3": q3})
    assert [r["n"] for r in box_rows] == raw["ordinal_donor_counts"]
    b.set_xticks(range(len(levels)), [f"{(0 if lv == 0 else lv):g}\nn={n}".replace("-", "−")
                                      for lv, n in zip(levels, raw["ordinal_donor_counts"])])
    b.set_xlim(-0.6, len(levels) - 0.4)
    b.set_ylim(-3.85, 0.52)
    b.set_ylabel("Model score (higher = better)")
    b.set_xlabel("Observed −CDR (higher = better)")
    S.grid(b)

    # C: adjusted rating against the adjusted models' score.
    letter(fig, "C", 0.10, 3.72)
    c = S.place(fig, 0.66, 4.12, 2.06, 2.06)
    c.scatter(copath["observed_oriented_target"], copath["model_score"], s=6, color=INK, alpha=0.40, linewidths=0)
    c.set_xlabel("Adjusted −CDR (higher = better)")
    c.set_ylabel("Model score (higher = better)")
    c.text(0.96, 0.05, "n=762", transform=c.transAxes, ha="right")
    S.grid(c, "both")

    # D: every PsychAD reading with the staging references and the cross-target readings.
    letter(fig, "D", 3.02, 3.72)
    d = S.place(fig, 5.25, 4.12, 1.82, 3.30)
    positions, y = [], 0
    for i, row in enumerate(v["d_rows"]):
        if i and row["outcome"] != v["d_rows"][i - 1]["outcome"]:
            y += 0.6
        positions.append(y)
        y += 1
    xlim = (0.0, 0.66)
    for row, yy in zip(v["d_rows"], positions):
        lo95, hi95 = row["boot95"]
        interval(d, lo95, hi95, yy)
        if row["frozen_model_readings"]:
            d.scatter(row["frozen_model_readings"], np.full(5, yy), s=10, color=REP, zorder=3, linewidths=0)
        if row["kind"] == "reference":
            d.plot(row["spearman"], yy, "o", ms=5.0, mfc="white", mec=INK, mew=1.0, zorder=4)
        else:
            d.plot(row["spearman"], yy, "D", ms=5.2, color=INK, zorder=4)
        row["y"] = yy
    d.set_yticks(positions, [r["label"] for r in v["d_rows"]])
    d.set_ylim(positions[-1] + 0.6, -0.6)
    d.set_xlim(*xlim)
    d.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    d.axvline(0, color=LINE, lw=0.6)
    d.set_xlabel("Spearman ρ with the rating")
    S.grid(d, "x")
    tf = blended_transform_factory(fig.transFigure, d.transData)
    groups = {}
    for row in v["d_rows"]:
        groups.setdefault(row["outcome"], []).append(row["y"])
    for name, ys in groups.items():
        d.text(3.08 / WIDTH, (min(ys) + max(ys)) / 2, name, transform=tf, rotation=90, ha="left", va="center")
        d.plot([3.33 / WIDTH] * 2, [min(ys) - 0.3, max(ys) + 0.3], transform=tf, color=LINE, lw=0.8,
               clip_on=False)

    # E: ten SEA-AD regions, five frozen models each, on D's horizontal scale (same width).
    letter(fig, "E", 0.10, 6.70)
    e = S.place(fig, 1.20, 6.98, 1.82, 1.42)
    regions = v["regions"]
    zero = (v["seaad_zero_pathology"] or {}).get("readings")
    for i, region in enumerate(regions):
        dy = -0.17 if zero else 0.0
        e.scatter(region["spearman"], np.full(5, i + dy), s=9, color=REP, linewidths=0, zorder=2)
        e.plot(region["descriptive_five_model_mean"], i + dy, "|", color=INK, ms=6.5, mew=1.2, zorder=3)
        if zero and region["region"] in zero:  # hook: pathology inputs set to zero, open circles below
            e.scatter(zero[region["region"]], np.full(5, i + 0.17), s=10, facecolor="white",
                      edgecolor=REP, linewidths=0.7, zorder=2)
            e.plot(float(np.mean(zero[region["region"]])), i + 0.17, "|", color=INK, ms=6.5, mew=1.2, zorder=3)
    e.set_yticks(range(10), [f"{r['region']} · n={r['scored_donors']}" for r in regions])
    e.set_ylim(9.6, -0.6)
    e.set_xlim(*xlim)
    e.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    e.axvline(0, color=LINE, lw=0.6)
    e.set_xlabel("SEA-AD prediction–cognition ρ")
    S.grid(e, "x")

    handles = [Line2D([], [], marker="o", lw=0, color=REP, markersize=3.6, label="Frozen ROSMAP model"),
               Line2D([], [], marker="D", lw=1.0, color=INK, markersize=4.6, label="Ensemble and 95% CI"),
               Line2D([], [], marker="o", lw=1.0, mfc="white", mec=INK, color=INK, markersize=4.6,
                      label="Staging reference and 95% CI"),
               Line2D([], [], marker="|", lw=0, color=INK, markersize=6.5, mew=1.2, label="Mean of five models")]
    if zero:
        handles.append(Line2D([], [], marker="o", lw=0, color=REP, mfc="white", mec=REP, markersize=4,
                              label="Zero pathology input"))
    key(fig, 3.40, 7.98, 3.8, 0.62, handles, ncol=2, columnspacing=1.0)
    display = {
        "A_rosmap_nested": {"n_donors": 516, "x": "observed", "y": "mean of seed21 and seed42 (stored)",
                            "pooled_r2_two_runs": v["nested"]["pooled_r2_two_runs"],
                            "pearson_mean_vs_observed": v["nested"]["pearson_mean_vs_observed"],
                            "axis_limits": [lo, hi], "equal_axes": True, "identity_line": True},
        "B_raw_boxes": box_rows, "B_metrics": raw["metrics"], "C_metrics": copath["metrics"],
        "D_rows": v["d_rows"], "D_bootstrap": v["bootstrap"],
        "E_regions": [{k: r[k] for k in ("region", "scored_donors", "spearman", "descriptive_five_model_mean")}
                      for r in regions],
        "E_zero_pathology_hook": v["seaad_zero_pathology"] or "pending: outputs/canonical/meta_review_20261008/seaad_zero_pathology.json absent",
    }
    return deliver("figure3", fig, out, PANELS["figure3"], display,
                   allowed_text=("−CDR", "Adjusted −CDR"), hues=(), extra={"display_number": 2, "family_key": "figure3"})


# --------------------------------------------------------------------------- Figure 3 (neuronal)
POPULATIONS = ("MGE interneuron", "CGE interneuron", "Deep-layer corticothalamic and 6b",
               "Deep-layer intratelencephalic", "Upper-layer intratelencephalic", "LAMP5-LHX6 and Chandelier",
               "Deep-layer near-projecting")
COUNTMATCHED = META / "countmatched/zeroing_summary.json"
COUNTMATCHED_ARMS = {"MGE_interneuron": "MGE interneuron", "Astrocyte": "Astrocyte"}
COUNTMATCHED_SHORT = {"MGE interneuron": "MGE-matched", "Astrocyte": "astrocyte-matched"}
SEEDS = (42, 21, 67, 426, 2000)


def collect_neuronal():
    import gene_interval_view_20261007 as G
    import reader_refinement_20261007 as R

    data_root = R.DEFAULT_DATA.resolve()
    manifest_path = pin(data_root / "bundle_manifest.json", R.BUNDLE_SHA256)
    base = pin(G.BASE_SOURCE_MANIFEST, G.BASE_SOURCE_MANIFEST_SHA256)
    for relative, expected in json.loads(base.read_text())["source_sha256"].items():
        pin(ROOT / relative, expected)
    manifest = json.loads(manifest_path.read_text())
    R.DATA_ROOT, R.MANIFEST, R.PINS = data_root, manifest, {}
    payload = R.read_display(2)
    PINS.update(R.PINS)
    d = payload["original_display"]
    restoration = payload["restored_mean_fits"]
    assert restoration["status"] == "PASS" and restoration["restored_original_fit_count"] == 2

    # A: HES4 partial association, original with donor-bootstrap intervals, and adjusted.
    intervals = read_json(META / "hes4_partial_association_intervals.json")
    pairs = {(r["gene"], r["cell_type"]): r for r in read_csv(META / "gene_covariates/pairs21_original_vs_adjusted.csv")}
    stored = {r["cell_type"]: r for r in d["hes4_partial_association"]["rows"]}
    hes4 = []
    for population in POPULATIONS:
        row, pair, old = intervals["rows"][population], pairs[("HES4", population)], stored[population]
        original = float(old["effect_size"]) * float(old["effect_sign"])
        assert abs(row["score"] - original) < 1e-12 and abs(float(pair["gcm_independence__score__orig"]) - original) < 1e-9
        assert abs(float(pair["gcm_independence__q__orig"]) - float(old["q_storey"])) < 1e-9
        hes4.append({"cell_type": population, "original": original, "boot95": row["boot95"], "n": row["n"],
                     "q_original": float(old["q_storey"]),
                     "adjusted": float(pair["gcm_independence__score__adj"]),
                     "q_adjusted": float(pair["gcm_independence__q__adj"]),
                     "n_adjusted": int(float(pair["gcm_independence__n__adj"]))})

    # B: original scaled coefficients; adjusted coefficients scaled by the same stored SD.
    interaction = []
    for row in d["gene_interaction_scaled"]:
        pair = pairs[(row["gene"], row["cell_type"])]
        sd = float(row["expression_sd_ddof1"])
        assert abs(float(pair["interaction_term_de__est__orig"]) - row["beta"]) < 1e-9
        assert abs(row["beta"] * sd - row["scaled_beta"]) < 1e-12
        interaction.append({
            "cell_type": row["cell_type"], "gene": row["gene"], "expression_sd_ddof1": sd,
            "original_scaled": row["scaled_beta"], "original_scaled_ci95": row["scaled_ci95"],
            "q_original": row["q_storey"],
            "adjusted_raw": float(pair["interaction_term_de__est__adj"]),
            "adjusted_raw_ci95": [float(pair["interaction_term_de__lo__adj"]), float(pair["interaction_term_de__hi__adj"])],
            "adjusted_scaled": float(pair["interaction_term_de__est__adj"]) * sd,
            "adjusted_scaled_ci95": [float(pair["interaction_term_de__lo__adj"]) * sd,
                                     float(pair["interaction_term_de__hi__adj"]) * sd],
            "q_adjusted": float(pair["interaction_term_de__q__adj"]),
            "n_adjusted": int(float(pair["interaction_term_de__n__adj"]))})

    # C: SHISA6/MGE observations, coloured by expression third, under the restored fits.
    obs = [r for r in payload["SHISA6_MGE_observations"] if (r["cell_type"], r["gene"]) == ("MGE interneuron", "SHISA6")]
    assert len(obs) == 516
    fit = next(r for r in restoration["fits"] if r["gene"] == "SHISA6")

    # D: expression-zeroing cost per population and its detectable drop. The plotted points are
    # five technical runs, so the reference is the mean over runs of each run's own detectable drop
    # (1.682 x the across-fold SD of that run's cost). Table S2's column holds the seed-42 run's
    # drop alone; it is recorded beside the plotted reference and must reproduce from the summary.
    dep = d["population_expression_loss"]
    power = read_json(ROOT / "outputs/canonical/interpretability/loco_present_roster_power.json")
    table_s2 = {r["cell_type"]: r["detectable_drop"] for r in power["per_cell_type"]}
    canonical = read_json(COUNTMATCHED)["canonical"]["per_population"]
    detectable = {}
    for cell in dep["cell_order"]:
        row = canonical[cell]
        assert abs(row["detectable_drop_seed42"] - table_s2[cell]) < 1e-6, cell
        detectable[cell] = {"plotted": row["detectable_drop_mean"], "per_run": row["detectable_drop_per_seed"],
                            "table_s2_seed42": table_s2[cell]}
    report = {r["cell_type"]: r for r in read_json(ROOT / "outputs/canonical/interpretability/loco_reporting_table.json")["per_cell_type"]}
    for cell, values, mean in zip(dep["cell_order"], dep["values"], dep["means"]):
        assert abs(np.mean(values) - mean) < 1e-12 and abs(report[cell]["loco_mean_5seeds"] - mean) < 1e-9
    countmatched = read_countmatched(read_json(COUNTMATCHED))
    return {"hes4": hes4, "interaction": interaction, "observations": obs, "fit": fit, "dep": dep,
            "detectable": detectable, "countmatched": countmatched,
            "hes4_bootstrap": intervals["provenance"]["bootstrap"], "R": R}


def read_countmatched(summary):
    """Hook: complete five-seed count-matched arms from ``zeroing_summary.json`` (else empty)."""
    arms = {}
    for tag, population in COUNTMATCHED_ARMS.items():
        arm = summary.get("arms", {}).get(tag)
        if not arm or sorted(int(s) for s in arm["per_model"]) != sorted(SEEDS):
            continue  # only a complete five-seed arm is drawn
        arms[population] = {"tag": tag}
        for scored, field in ((population, "thinned"), ("Splatter", "sparse_group")):
            costs = [arm["per_model"][str(s)]["cost"][scored] for s in SEEDS]
            table = arm["table"]["per_population"][scored]
            assert abs(float(np.mean(costs)) - table["cost_mean"]) < 1e-12
            arms[population][field] = {"costs": costs, "mean": float(np.mean(costs)),
                                       "detectable": {"plotted": table["detectable_drop_mean"],
                                                      "per_run": table["detectable_drop_per_seed"]}}
    return arms


def figure_neuronal(out: Path):
    import gene_interval_view_20261007 as G

    v = collect_neuronal()
    R = v["R"]
    start()
    fig = plt.figure(figsize=(WIDTH, 8.75))
    short = dict(zip(POPULATIONS, G.POPULATION_LABELS))

    # A (primary): HES4 partial association with donor-bootstrap intervals.
    letter(fig, "A", 0.10, 0.10)
    a = S.place(fig, 1.06, 0.48, 2.62, 3.05)
    for i, row in enumerate(v["hes4"]):
        interval(a, *row["boot95"], i - 0.13)
        a.plot(row["original"], i - 0.13, "o", ms=5.2, color=INK, mfc=INK if row["q_original"] < 0.10 else "white",
               mew=0.9, zorder=3)
        a.plot(row["adjusted"], i + 0.17, "s", ms=4.6, color=INK, mfc=INK if row["q_adjusted"] < 0.10 else "white",
               mew=0.9, zorder=3)
    a.axvline(0, color=LINE, lw=0.7)
    a.set_xlim(-0.02, 0.42)
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "0.1", "0.2", "0.3", "0.4"])
    a.set_ylim(6.55, -0.55)
    a.set_yticks(range(7), [short[p] for p in POPULATIONS])
    a.tick_params(axis="y", length=0)
    a.set_xlabel("$\\it{HES4}$ association (+ = better)")
    S.grid(a, "x")

    # B: interaction coefficients per expression SD, original and covariate-adjusted.
    letter(fig, "B", 3.98, 0.10)
    lookup = {(r["cell_type"], r["gene"]): r for r in v["interaction"]}
    xlim = (-0.25, 0.42)
    columns = []
    for j, gene in enumerate(G.GENES):
        ax = S.place(fig, 4.80 + 0.79 * j, 0.48, 0.70, 3.05)
        ax.axvline(0, color=LINE, lw=0.7)
        for i, population in enumerate(POPULATIONS):
            row = lookup[(population, gene)]
            for dy, est, ci, q, marker, ms in ((-0.13, row["original_scaled"], row["original_scaled_ci95"],
                                                row["q_original"], "o", 4.6),
                                               (0.17, row["adjusted_scaled"], row["adjusted_scaled_ci95"],
                                                row["q_adjusted"], "s", 4.2)):
                assert xlim[0] < ci[0] <= est <= ci[1] < xlim[1], (population, gene)
                interval(ax, *ci, i + dy, lw=0.9)
                ax.plot(est, i + dy, marker, ms=ms, color=INK, mfc=INK if q < 0.10 else "white", mew=0.85, zorder=3)
        ax.set_xlim(xlim)
        ax.set_ylim(6.55, -0.55)
        ax.set_xticks([-0.2, 0, 0.2], ["−0.2", "0", "0.2"])
        ax.set_yticks(range(7), [short[p] for p in POPULATIONS] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.text(0.5, 1.02, gene, transform=ax.transAxes, ha="center", va="bottom", fontstyle="italic")
        S.grid(ax, "x")
        columns.append(ax)
    columns[1].set_xlabel("Slope change per SD (+ = milder)")
    key(fig, 1.06, 4.00, 6.0, 0.40, [
        Line2D([], [], marker="o", lw=0, color=INK, markersize=4.6, label="Original, q<0.10"),
        Line2D([], [], marker="o", lw=0, color=INK, mfc="white", markersize=4.6, label="Original, q≥0.10"),
        Line2D([], [], marker="s", lw=0, color=INK, markersize=4.2, label="With covariates, q<0.10"),
        Line2D([], [], marker="s", lw=0, color=INK, mfc="white", markersize=4.2, label="With covariates, q≥0.10"),
    ], ncol=4, columnspacing=1.2)

    # C: SHISA6/MGE fitted cognition over points coloured by expression third (VIS-16).
    letter(fig, "C", 0.10, 4.62)
    c = S.place(fig, 0.66, 5.00, 2.75, 2.45)
    obs = v["observations"]
    expression = np.array([r["expression"] for r in obs])
    pathology = np.array([r["pathology"] for r in obs])
    cognition = np.array([r["cognition"] for r in obs])
    cuts = np.quantile(expression, [1 / 3, 2 / 3], method="linear")
    third = np.digitize(expression, cuts, right=True)  # 0 low, 1 middle, 2 high
    tones = EXPRESSION_THIRDS  # ordered greys: no hue that could be read as a named category
    curves = []
    for k, (tone, ls, name) in enumerate(zip(tones, (":", "--", "-"), ("Low", "Middle", "High"))):
        members = third == k
        c.scatter(pathology[members], cognition[members], s=8, color=tone, alpha=0.75, linewidths=0, zorder=2)
    for k, (curve, tone, ls) in enumerate(zip(v["fit"]["curves"], tones, (":", "--", "-"))):
        grid = np.asarray(curve["observed_pathology_grid"], float)
        fitted = np.asarray(curve["model_estimated_cognition"], float)
        members = third == k
        keep = (grid >= pathology[members].min()) & (grid <= pathology[members].max())
        c.plot(grid[keep], fitted[keep], color="white", ls="-", lw=2.8, zorder=3)
        c.plot(grid[keep], fitted[keep], color=tone if k else "#9A9A9A", ls=ls, lw=1.7, zorder=4)
        curves.append({"quantile": curve["quantile"], "third": ["low", "middle", "high"][k],
                       "third_pathology_range": [float(pathology[members].min()), float(pathology[members].max())],
                       "n_third": int(members.sum()), "grid_points_drawn": int(keep.sum()),
                       "grid_points_stored": int(len(grid))})
    c.set_xlabel("Global AD pathology")
    c.set_ylabel("Cognition")
    c.text(0.97, 0.04, "n=516", transform=c.transAxes, ha="right")
    S.grid(c)
    key(fig, 0.30, 8.05, 3.3, 0.30, [
        Line2D([], [], color=t if k else "#9A9A9A", ls=ls, lw=1.6, marker="o", markerfacecolor=t,
               markeredgecolor=t, markersize=3.6, label=f"{name} $\\it{{SHISA6}}$")
        for k, (t, ls, name) in enumerate(zip(tones, (":", "--", "-"), ("Low", "Middle", "High")))],
        ncol=3, handlelength=2.2, columnspacing=0.7)

    # D: expression-zeroing cost with each population's detectable drop (VIS-15).
    letter(fig, "D", 3.98, 4.62)
    dep = v["dep"]
    rows = []
    for cell, values, mean in zip(dep["cell_order"], dep["values"], dep["means"]):
        rows.append({"cell_type": cell, "values": values, "mean": mean, "detectable_drop": v["detectable"][cell]["plotted"],
                     "detectable": v["detectable"][cell]})
        if cell in v["countmatched"]:
            cm = v["countmatched"][cell]["thinned"]
            rows.append({"cell_type": cell + " (count-matched)", "values": cm["costs"], "mean": cm["mean"],
                         "detectable_drop": cm["detectable"]["plotted"], "detectable": cm["detectable"]})
        if cell == "Splatter":  # the sparse group's own cost inside each count-matched arm's models
            for population, arm in v["countmatched"].items():
                cm = arm["sparse_group"]
                rows.append({"cell_type": f"Splatter (in {COUNTMATCHED_SHORT[population]} models)",
                             "values": cm["costs"], "mean": cm["mean"],
                             "detectable_drop": cm["detectable"]["plotted"], "detectable": cm["detectable"]})
    dd = S.place(fig, 5.38, 5.00, 1.70, 2.85)
    for i, row in enumerate(rows):
        if row["detectable_drop"] is not None:
            dd.add_patch(Rectangle((0, i - 0.32), row["detectable_drop"], 0.64, facecolor=BAND, edgecolor="none", zorder=1))
        dd.scatter(row["values"], np.full(len(row["values"]), i), s=9, color=REP, linewidths=0, zorder=2)
        dd.plot(row["mean"], i, "|", color=INK, ms=7, mew=1.2, zorder=3)
    same = {p: label.replace("\n", "") for p, label in short.items()}  # A/B's names for the seven neurons
    def name(cell):
        base, _, note = cell.partition(" (")
        if note.startswith("in "):  # the sparse group's cost inside an arm's models, listed under its row
            return note.rstrip(")")
        label = same.get(base) or relabel(S.short(base))
        return label + (" (" + note if note else "")
    names = [name(r["cell_type"]) for r in rows]
    dd.set_yticks(range(len(rows)), names)
    dd.set_ylim(len(rows) - 0.45, -0.55)
    dd.axvline(0, color=LINE, lw=0.6)
    dd.set_xlim(-0.009, 0.046)
    dd.set_xticks([0, 0.02, 0.04], ["0", "0.02", "0.04"])
    dd.set_xlabel("R² loss when zeroed (+ = reliance)")
    dd.tick_params(axis="y", length=0)
    S.grid(dd, "x")
    claim_subject(dd, LABEL, SST)
    key(fig, 3.55, 8.40, 3.6, 0.30, [
        Line2D([], [], marker="o", lw=0, color=REP, markersize=3.6, label="Technical run"),
        Line2D([], [], marker="|", lw=0, color=INK, markersize=7, mew=1.2, label="Mean of five runs"),
        Patch(facecolor=BAND, edgecolor="none", label="Detectable drop"),
    ], ncol=3, columnspacing=1.0)
    display = {"A_hes4": v["hes4"], "A_bootstrap": v["hes4_bootstrap"],
               "B_interactions": v["interaction"],
               "B_adjusted_scaling": "adjusted coefficient and robust 95% interval ends from pairs21_original_vs_adjusted.csv multiplied by the stored expression_sd_ddof1 (516 donors) that scales the original coefficients",
               "C_curves": curves, "C_expression_thirds_cuts": cuts,
               "C_third_rule": "numpy.quantile linear at 1/3 and 2/3 over all 516 inputs including the recorded zero; each fitted line drawn over its third's observed pathology range",
               "D_rows": rows, "D_detectable_source": "countmatched/zeroing_summary.json canonical per_population detectable_drop_mean (mean over the five runs of 1.682 x across-fold SD); Table S2 'Detectable R2 drop' is the seed-42 run alone (detectable_drop_seed42, recorded per row)",
               "D_countmatched_hook": v["countmatched"] or "pending: no complete five-seed count-matched arm in zeroing_summary.json"}
    return deliver("figure2", fig, out, PANELS["figure2"], display, allowed_text=tuple(G.GENES), hues=("sst_enriched",),
                   extra={"display_number": 3, "family_key": "figure2"})


def relabel(value: str) -> str:
    return REV.relabel(value)


# --------------------------------------------------------------------------- Figure 4
ASSAY_NAMES = ("Serum metabolites", "Serum lipids", "Serum oxylipins", "Plasma proteins", "Monocyte RNA")
ASSAY_INTERVAL_KEYS = ("serum metabolome", "serum lipidome", "serum oxylipins", "plasma proteome", "monocyte RNA")


def collect_antemortem():
    from collections import Counter

    z = np.load(pin(ROOT / "outputs/canonical/antemortem_panels_per_fold.npz"), allow_pickle=True)
    has = z["has_platform"][0]
    assert has.shape == (516, 5) and (z["has_platform"] == has).all()
    platforms = [str(s) for s in z["platforms"]]
    assert platforms == ["metabolon", "baker", "leiden", "somascan", "monocyte"]
    codes = (has * np.array([1, 2, 4, 8, 16])).sum(1)
    counts = Counter(codes.tolist())
    order = sorted(counts, key=lambda p: (p == 0, -counts[p], p))
    available = has.sum(0).tolist()
    assert available == [253, 214, 252, 173, 136] and int((has.sum(1) >= 2).sum()) == 272
    raw = read_json(ROOT / "outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json")
    adjusted = read_json(ROOT / "outputs/canonical/blood_encoder_residual/arm_vs_null.json")
    pin(ROOT / "configs/resdec_mhe/blood_encoder.yaml")
    assays = read_json(ROOT / "outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")
    mono = read_json(ROOT / "outputs/monocyte_quant/resilience_arm.json")
    intervals = {r["assay"]: r for r in read_json(META / "assay_correlation_intervals.json")["rows"]}
    rows = []
    for platform, name, key_ in zip(platforms, ASSAY_NAMES, ASSAY_INTERVAL_KEYS):
        source = (assays[platform + "|corrected"] if platform != "monocyte" else
                  {"r": mono["expression_vs_residual"]["r"], "n_heldout": mono["n_test"], "n_train": mono["n_train"]})
        ci = intervals[key_]
        assert abs(ci["r"] - source["r"]) < 1e-12 and ci["n_scoring"] == source["n_heldout"]
        assert ci["n_fitting"] == source["n_train"] and ci["fisher_95"][0] < ci["r"] < ci["fisher_95"][1]
        rows.append({"platform": platform, "label": name, "r": ci["r"], "fisher_95": ci["fisher_95"],
                     "n_scoring": ci["n_scoring"], "n_fitting": ci["n_fitting"]})
    return {"order": order, "counts": counts, "available": available, "raw": raw, "adjusted": adjusted,
            "rows": rows}


def figure_antemortem(out: Path):
    v = collect_antemortem()
    start()
    fig = plt.figure(figsize=(WIDTH, 6.15))
    order, counts = v["order"], v["counts"]
    eligible = [p.bit_count() >= 2 for p in order]
    tones = [INK if e else UNHI for e in eligible]

    # A: exact availability combinations, compact so the applications get the area.
    letter(fig, "A", 0.10, 0.10)
    bar = S.place(fig, 1.80, 0.42, 3.60, 0.62)
    bar.bar(range(len(order)), [counts[p] for p in order], color=tones, width=0.64)
    for i, p in enumerate(order):
        bar.text(i, counts[p] + 5, str(counts[p]), ha="center", va="bottom")
    bar.set_ylim(0, 200)
    bar.set_yticks([0, 100])
    bar.set_ylabel("Donors")
    bar.set_xticks([])
    bar.set_xlim(-0.65, len(order) - 0.35)
    S.grid(bar)
    mat = S.place(fig, 1.80, 1.12, 3.60, 0.86)
    for j, p in enumerate(order):
        ys = [i for i in range(5) if p & (1 << i)]
        mat.scatter([j] * 5, range(5), color=ABSENT, s=16, linewidths=0)
        if ys:
            mat.plot([j, j], [min(ys), max(ys)], color=tones[j], lw=0.9)
            mat.scatter([j] * len(ys), ys, color=tones[j], s=18, linewidths=0, zorder=3)
    mat.set_yticks(range(5), [f"{n} · n={k}" for n, k in zip(ASSAY_NAMES, v["available"])])
    mat.set_ylim(4.55, -0.55)
    mat.set_xlim(-0.65, len(order) - 0.35)
    mat.set_xticks([len(order) - 1], ["None"])
    S.heatmap_frame(mat)
    claim_subject(mat, "Serum metabolites", INK)
    key(fig, 5.62, 0.62, 1.6, 0.6, [
        Line2D([], [], marker="s", color=INK, lw=0, label="Two or more · n=272"),
        Line2D([], [], marker="s", color=UNHI, lw=0, label="Other patterns"),
    ])

    # B: joint-input neural model against outcome-shuffled controls.
    letter(fig, "B", 0.10, 2.50)
    b = S.place(fig, 1.50, 2.85, 1.95, 2.45)
    b_rows = []
    for yy, rec, label in [(1, v["raw"], "Raw cognition"), (0, v["adjusted"], "Pathology-adjusted")]:
        folds = list(rec["per_fold_difference"].values())
        interval(b, *rec["interval"], yy, lw=1.2)
        b.scatter(folds, [yy] * len(folds), s=11, color=REP, linewidths=0, zorder=3)
        b.plot(rec["paired_difference"], yy, "D", ms=5.4, color=INK, zorder=4)
        b_rows.append({"target": label, "paired_difference": rec["paired_difference"], "interval": rec["interval"],
                       "fold_means": folds})
    b.set_yticks([1, 0], ["Raw cognition", "Pathology-adjusted\ncognition"])  # the caption's raw-cognition arm
    b.set_ylim(-0.6, 1.6)
    b.set_xlim(-0.06, 0.62)
    b.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    b.axvline(0, color=LINE, lw=0.7)
    b.set_xlabel("Model − control ρ (+ = better)")
    S.grid(b, "x")
    key(fig, 0.30, 5.72, 3.3, 0.30, [
        Line2D([], [], marker="D", color=INK, lw=1.2, markersize=4.6, label="Mean and 95% CI"),
        Line2D([], [], marker="o", color=REP, lw=0, markersize=3.6, label="Matched fold mean"),
    ], ncol=2)

    # C: standalone assay models, Fisher 95% intervals; serum metabolome is the claim subject.
    letter(fig, "C", 3.70, 2.50)
    c = S.place(fig, 4.90, 2.85, 1.85, 2.45)
    for i, row in enumerate(v["rows"]):
        interval(c, *row["fisher_95"], i, lw=1.1)
        c.plot(row["r"], i, "o", ms=5.0, color=INK, zorder=3)
        c.text(1.04, i, f"n={row['n_scoring']}", transform=blended_transform_factory(c.transAxes, c.transData),
               va="center", ha="left")
    c.set_yticks(range(5), [r["label"] for r in v["rows"]])
    c.set_ylim(4.6, -0.6)
    c.set_xlim(-0.38, 0.55)
    c.set_xticks([-0.2, 0, 0.2, 0.4], ["−0.2", "0", "0.2", "0.4"])
    c.axvline(0, color=LINE, lw=0.7)
    c.tick_params(axis="y", length=0)
    c.set_xlabel("Held-out correlation (r)")
    S.grid(c, "x")
    claim_subject(c, "Serum metabolites", INK)
    display = {
        "A_availability": {"names": ASSAY_NAMES, "n_by_platform": v["available"], "n_two_or_more": 272,
                           "patterns": [{"code": p, "count": counts[p], "bits": [bool(p & (1 << i)) for i in range(5)],
                                         "two_or_more": e} for p, e in zip(order, eligible)]},
        "B_neural": b_rows, "C_assays": v["rows"],
        "removed_in_plot_text": "Monocyte model: RNA, age at death, sex (moved to the caption)",
    }
    return deliver("figure4", fig, out, PANELS["figure4"], display,
                   allowed_text=tuple(str(counts[p]) for p in order), hues=(), extra={"display_number": 4})


# --------------------------------------------------------------------------- Figure 5
def figure_correspondence(out: Path):
    import reader_refinement_20261007 as R

    data_root = R.DEFAULT_DATA.resolve()
    manifest_path = pin(data_root / "bundle_manifest.json", R.BUNDLE_SHA256)
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["runtime_shared_modules"].items():
        pin(ROOT / relative, expected)
    R.DATA_ROOT, R.MANIFEST, R.PINS = data_root, manifest, {}
    payload = R.read_display(5)
    names = payload["population_names"]
    order = [names.index(n) for n in payload["display_column_order"]]
    gaps = np.asarray(payload["donor_gap_1633"])
    means = np.asarray(payload["means_1633_1714"])
    assert gaps.shape == (136, 31) and means.shape == (2, 31)
    limit = payload["donor_colour_range"][1]
    mlimit = payload["mean_colour_range"][1]
    start()
    fig = plt.figure(figsize=(WIDTH, 9.00))

    # A: same-donor minus other-donor profile correlation, 31 populations x 136 donors.
    letter(fig, "A", 0.10, 0.10)
    a = S.place(fig, 2.02, 0.67, 3.60, 4.25)
    im = a.imshow(gaps.T, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto",
                  interpolation="none")
    labels = [relabel(S.short(names[i]).replace("SST/NPY/NOS1 population", LABEL)) for i in order]
    a.set_xticks([0, 49, 99, 135], [1, 50, 100, 136])
    a.set_yticks(range(31), labels)
    a.set_xlabel("Donor order · n=136")
    a.xaxis.tick_top()
    a.xaxis.set_label_position("top")
    claim_subject(a, "Microglia", GLIA)
    cb = donor_cb = fig.colorbar(im, cax=S.place(fig, 2.02, 5.12, 3.60, 0.10), orientation="horizontal")
    cb.set_ticks([-limit, 0, limit])
    cb.set_ticklabels([f"−{limit:.2f}", "0", f"+{limit:.2f}"])
    cb.set_label("Same − other r (+ = same closer)", labelpad=2)
    mm = S.place(fig, 5.85, 0.67, 0.82, 4.25)
    im2 = mm.imshow(means.T, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-mlimit, vcenter=0, vmax=mlimit), aspect="auto",
                    interpolation="none")
    mm.set_yticks([])
    mm.set_xticks([0, 1], ["1,633", "1,714"])
    mm.xaxis.tick_top()
    mm.xaxis.set_label_position("top")
    mm.set_xlabel("Shared genes")
    for i in range(2):
        for j in range(31):
            mm.text(i, j, "+" if means[i, j] > 0 else "−" if means[i, j] < 0 else "0",
                    color="white" if abs(means[i, j]) > 0.62 * mlimit else INK, ha="center", va="center")
    # 1.20 in wide so three signed labels (−, 0, +) stay legible; left edge on the mean matrix.
    cb = fig.colorbar(im2, cax=S.place(fig, 5.85, 5.12, 1.20, 0.10), orientation="horizontal")
    cb.set_ticks([-mlimit, 0, mlimit])  # both ends labelled, as on the donor key
    cb.set_ticklabels([f"−{mlimit:.3f}", "0", f"+{mlimit:.3f}"])
    cb.set_label("Mean", labelpad=2)
    # The two keys abut, so every key's end labels sit inward from their ticks.
    for bar in (donor_cb, cb):
        ends = bar.ax.get_xticklabels()
        ends[0].set_horizontalalignment("left")
        ends[-1].set_horizontalalignment("right")

    # B: donor distributions; the brain-input reference is a neutral reference line.
    letter(fig, "B", 0.10, 5.96)
    b = S.place(fig, 0.72, 6.18, 1.22, 1.88)
    R.ecdf(b, np.asarray(payload["ECDF_monocyte_gap"]), color=INK, lw=1.2)
    R.ecdf(b, np.asarray(payload["ECDF_brain_gap"]), color=LINE, ls="--", lw=1.2)
    b.axvline(0, c=LINE, lw=0.6)
    b.set_ylim(0, 1.03)
    b.set_xlabel("Same − other r\n(+ = same closer)")
    b.set_ylabel("Donor fraction")
    b.set_xticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    S.grid(b)
    key(fig, 0.30, 8.62, 2.5, 0.38, [
        Line2D([], [], c=INK, lw=1.2, label="Monocyte–microglia"),
        Line2D([], [], c=LINE, ls="--", lw=1.2, label="Oligodendrocyte–microglia"),
    ])

    # C: 67 proteins; serum-prediction q<0.05 filled ink, others open.
    letter(fig, "C", 2.62, 5.96)
    proteins = payload["proteins"]
    c = S.place(fig, 2.92, 6.18, 1.95, 1.88)
    for hit in (False, True):
        vv = [p for p in proteins if p["is_exp171_hit"] == hit]
        c.scatter([p["readability_r"] for p in vv], [p["relevance_r"] for p in vv], s=20,
                  facecolor=INK if hit else "white", edgecolor=INK if hit else REP, lw=0.7, zorder=3)
    c.axvline(0, c=LINE, lw=0.6)
    c.axhline(0, c=LINE, lw=0.6)
    c.set_xlim(-0.14, 0.35)
    c.set_ylim(-0.28, 0.37)
    c.set_xticks([0, 0.2], ["0", "0.2"])
    c.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3], ["−0.2", "−0.1", "0", "0.1", "0.2", "0.3"])
    c.set_xlabel("Serum→brain prediction (r)")
    c.set_ylabel("Adjusted cognition (r)")
    S.grid(c)
    named = ("VGF", "SYT12", "SYN1", "SYT1", "SV2B")
    for name, dx, dy in [("VGF", -0.01, 0.045), ("SYT12", 0.055, 0.05), ("SYN1", -0.14, -0.12),
                         ("SYT1", 0.045, 0.012), ("SV2B", 0.055, -0.075)]:
        q = next(p for p in proteins if p["protein"] == name)
        # shrinkB=0: the leader runs to the named point's centre, so it cannot read as ending on a
        # touching neighbour (SYN1 abuts PADI2).
        c.annotate(name, (q["readability_r"], q["relevance_r"]), xytext=(q["readability_r"] + dx, q["relevance_r"] + dy),
                   ha="center", zorder=4, arrowprops={"arrowstyle": "-", "lw": 0.45, "color": LINE, "shrinkB": 0})
    key(fig, 2.80, 8.62, 2.2, 0.38, [
        Line2D([], [], marker="o", lw=0, color=INK, label="Serum q<0.05"),
        Line2D([], [], marker="o", lw=0, mfc="white", color=REP, label="Other proteins"),
    ])

    # D: brain VGF observations coloured by pathology.
    letter(fig, "D", 5.22, 5.96)
    vv = payload["VGF_observations"]
    dd = S.place(fig, 5.58, 6.18, 1.18, 1.88)
    pts = dd.scatter([p["vgf"] for p in vv], [p["pathology_adjusted_cognition"] for p in vv],
                     c=[p["pathology"] for p in vv], cmap=R.seq(), s=8, edgecolors="#777", linewidth=0.1, alpha=0.8)
    dd.set_xlabel("Brain VGF (log₂)")
    dd.set_ylabel("Adjusted cognition")
    dd.set_xticks([-2, 0, 1], ["−2", "0", "1"])
    dd.text(0.05, 0.95, "n=487", transform=dd.transAxes, va="top")
    S.grid(dd)
    cb = fig.colorbar(pts, cax=S.place(fig, 6.84, 6.18, 0.08, 1.88))
    cb.set_ticks([0, 3])
    cb.set_label("Pathology", labelpad=1)
    PINS.update(R.PINS)
    display = {"A_population_order": payload["display_column_order"], "A_donor_gap_1633": gaps,
               "A_means_1633_1714": means, "A_colour_ranges": [limit, mlimit],
               "A_claim_subject": "Microglia (bold, glia colour)",
               "B_ECDF_monocyte_gap": payload["ECDF_monocyte_gap"], "B_ECDF_brain_gap": payload["ECDF_brain_gap"],
               "C_proteins": proteins, "D_VGF_observations": vv,
               "colour_changes": "C hits ink (was model blue); B brain reference line grey dashed (was glia colour)"}
    return deliver("figure5", fig, out, PANELS["figure5"], display, allowed_text=("+", "−", "0", *named), hues=("glia",),
                   extra={"display_number": 5})


# --------------------------------------------------------------------------- Figure 6
def figure_time(out: Path):
    from scripts.manuscript.figures import framework_blood_bridge_time_20261006 as F

    F.PINS.clear()
    decline = F.read("outputs/canonical/decline_arm_two_seed_score.json")
    F.track("scripts/resdec_mhe/resilience_ops/score_decline_arm_two_seeds.py")
    F.track("configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml")
    F.track("outputs/canonical/cogn_residual/panel_slope_cogn_global/cache/summary.json")
    split = F.read("outputs/splits_slope468.json")
    obs = []
    for f in range(5):
        z = F.npz(f"outputs/canonical/cogn_residual/panel_slope_cogn_global/p5_seed42/fold{f}/val_predictions_best.npz")
        ids = [str(s) for s in z["subject_ids"]]
        assert set(ids) == set(split["folds"][f]["val"]) and len(ids) == len(set(ids))
        obs.extend({"donor": s, "fold": f, "prediction": float(p), "target": float(t)}
                   for s, p, t in zip(ids, z["predictions"], z["targets"]))
    assert len(obs) == len({r["donor"] for r in obs}) == 468
    brain = F.read("outputs/canonical/brain_signal_in_time.json")
    draw = F.read("outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json")
    F.track("scripts/connection/modalities/serum_signal_vs_draw_interval.py")
    start()
    fig = plt.figure(figsize=(WIDTH, 6.30))

    # A (primary): earlier cognition and endpoint-adjusted correlations by lag.
    letter(fig, "A", 0.10, 0.10)
    pa = S.place(fig, 0.86, 0.45, 3.45, 1.85)
    bins = brain["bins"]
    xx = [r["median_lag"] for r in bins]
    pa.plot(xx, [r["r_prediction_vs_composite_at_this_lag"] for r in bins], marker="o", color=INK, lw=1.1, ms=4)
    yy = np.array([r["partial_r_holding_the_death_composite_fixed"] for r in bins])
    ci = np.array([r["partial_r_interval"]["ci95"] for r in bins])
    pa.errorbar(xx, yy, yerr=np.array([yy - ci[:, 0], ci[:, 1] - yy]), marker="s", mfc="white", color=INK, ls="--",
                lw=1.0, ms=4, capsize=2)
    pa.axhline(0, color=LINE, lw=0.7)
    pa.set_xlim(0, 18)
    pa.invert_xaxis()
    pa.set_ylim(-0.2, 0.82)
    pa.set_xticks([0, 5, 10, 15])
    pa.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8], ["−0.2", "0", "0.2", "0.4", "0.6", "0.8"])
    pa.set_xlabel("Years before death")
    pa.set_ylabel("Correlation")
    S.grid(pa)
    key(fig, 0.80, 2.78, 3.5, 0.25, [
        Line2D([], [], marker="o", color=INK, lw=1.1, markersize=4, label="Earlier cognition"),
        Line2D([], [], marker="s", mfc="white", color=INK, ls="--", lw=1.1, markersize=4, label="Endpoint-adjusted"),
    ], ncol=2)

    # B: serum-cognition correlation by draw interval.
    letter(fig, "B", 4.62, 0.10)
    pb = S.place(fig, 5.22, 0.45, 1.80, 1.85)
    for block, marker, ls in [
        (list(draw["by_tercile_for_reading_only"].values()), "o", "-"),
        (list(draw["terciles_within_a_capped_window"]["under_10y"]["terciles"].values()), "s", "--"),
    ]:
        pb.plot([r["median_interval_y"] for r in block], [r["r"] for r in block], color=INK, marker=marker,
                mfc=INK if marker == "o" else "white", ls=ls, lw=1.1, ms=4)
    pb.set_xlim(1, 7)
    pb.set_ylim(0.15, 0.5)
    pb.set_xlabel("Draw-to-death interval (years)")
    pb.set_ylabel("Serum–cognition correlation")
    S.grid(pb)
    key(fig, 4.60, 2.78, 2.6, 0.45, [
        Line2D([], [], marker="o", color=INK, lw=1.1, markersize=4, label="All intervals · n=441"),
        Line2D([], [], marker="s", mfc="white", color=INK, ls="--", lw=1.1, markersize=4,
               label="Below 10 years · n=426"),
    ])

    # C: former D, rate predictions with the ordinate fitted to the predictions.
    letter(fig, "C", 0.10, 3.50)
    target = np.array([r["target"] for r in obs])
    prediction = np.array([r["prediction"] for r in obs])
    xlo, xhi = float(target.min()) - 0.06, float(target.max()) + 0.06
    ylo, yhi = float(prediction.min()) - 0.025, float(prediction.max()) + 0.025
    pc = S.place(fig, 0.90, 4.12, 3.06, 1.70)
    pc.scatter(target, prediction, s=12, color=INK, alpha=0.45, lw=0)
    pc.plot([xlo, xhi], [xlo, xhi], ls="--", color=LINE, lw=0.8)
    pc.set_xlim(xlo, xhi)
    pc.set_ylim(ylo, yhi)
    pc.set_xlabel("Observed change/year (+ = better)")
    pc.set_ylabel("Predicted change/year (+ = better)")
    S.grid(pc)
    x_edges = np.linspace(xlo, xhi, 26)
    y_edges = np.linspace(ylo, yhi, 26)
    hm = S.place(fig, 0.90, 3.84, 3.06, 0.22)
    observed_counts, _, _ = hm.hist(target, bins=x_edges, color=REP)
    hm.set_xlim(xlo, xhi)
    S.bare(hm)
    hp = S.place(fig, 4.02, 4.12, 0.20, 1.70)
    predicted_counts, _, _ = hp.hist(prediction, bins=y_edges, orientation="horizontal", color=REP)
    hp.set_ylim(ylo, yhi)
    S.bare(hp)
    pc.text(0.04, 0.95, "n=468", transform=pc.transAxes, va="top")
    assert int(observed_counts.sum()) == int(predicted_counts.sum()) == 468

    # D: former E, fold/run accuracy readings and their recorded two-run summaries.
    letter(fig, "D", 4.62, 3.50)
    ps = []
    for k, (field, label, summary) in enumerate([
        ("per_fold_r2", "Explained variation (R²)", decline["two_seed"]["mean_r2"]),
        ("per_fold_spearman", "Rank agreement (ρ)", decline["two_seed"]["fisher_z_spearman"]),
    ]):
        ax = S.place(fig, 4.95, 3.95 + k * 1.05, 2.05, 0.42)
        vals = [x for seed in decline["per_seed"].values() for x in seed[field]]
        ax.scatter(vals, np.linspace(-0.055, 0.055, len(vals)), s=12, color=REP, linewidths=0, zorder=3)
        ax.scatter(summary, 0, marker="D", s=30, color=INK, zorder=4)
        ax.set_yticks([])
        ax.set_ylim(-0.13, 0.13)
        ax.set_xlim(0, 0.42)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "0.1", "0.2", "0.3", "0.4"])
        ax.set_xlabel(label)
        S.grid(ax, "x")
        ps.append(vals)
    key(fig, 4.60, 5.92, 2.6, 0.30, [
        Line2D([], [], marker="D", color=INK, lw=0, markersize=4.6, label="Two-run summary"),
        Line2D([], [], marker="o", color=REP, lw=0, markersize=3.6, label="Fold/run reading"),
    ], ncol=2)
    PINS.update(F.PINS)
    display = {
        "A_tissue_bins": [{k: r[k] for k in ("median_lag", "n_donors", "r_prediction_vs_composite_at_this_lag",
                                              "partial_r_holding_the_death_composite_fixed", "partial_r_interval")}
                          for r in bins],
        "B_serum_draw_interval": draw, "C_seed42_observations": obs,
        "C_axes": {"x_limits": [xlo, xhi], "y_limits": [ylo, yhi], "equal_axes": False},
        "C_marginal_histograms": {"x_edges": x_edges, "y_edges": y_edges, "observed_counts": observed_counts.astype(int),
                                  "predicted_counts": predicted_counts.astype(int)},
        "D_historical_decline": decline, "D_fold_run_values": ps,
        "removed_former_C": "Two post-draw correlations from different analyses (VIS-17); stated in text",
    }
    return deliver("figure6", fig, out, PANELS["figure6"], display, hues=(), extra={"display_number": 6})


# --------------------------------------------------------------------------- Supplementary Figure 5
EXCLUSIONS = (("hla", "Without HLA"), ("xy", "Without chrX/Y"), ("hla_xy", "Without HLA, chrX/Y"),
              ("mhc_xy", "Without MHC, chrX/Y"))


def collect_myeloid():
    from scripts.manuscript.figures import framework_blood_bridge_time_20261006 as F

    F.PINS.clear()
    a, original, _roster = F.get_rna()
    terms = F.read(F.RNA_CACHE / "rna_all_transcript_contributions.json")
    assert abs(sum(r["contribution"] for r in terms["rows"]) - float(a["monocyte_gap"].mean())) < 2e-14
    selected = sorted(terms["rows"], key=lambda r: -abs(r["contribution"]))[:16]
    identity = original["arm_a_donor_identity"]
    stages = [dict(identity["stages"][k], label=label, n=136) for k, label in
              (("raw", "Raw"), ("demographics_removed", "Sex/age"), ("demographics_and_technical_removed", "Plus counts"))]
    batch = identity["all_141_donors_with_batch_conditioned_on"]
    stages.append(dict(batch, label="Plus batch", n=batch["n"]))
    rows = [{"label": s["label"], "n": s["n"], "gap": s["observed"]["gap"], "null_mean": s["null"]["gap_null_mean"],
             "null_sd": s["null"]["gap_null_sd"], "kind": "adjustment"} for s in stages]
    exclusions = read_json(META / "rna_identity/rna_identity_exclusions.json")
    default = exclusions["default_identity"]["microglia_expressed_genes"]
    assert default["n_genes"] == 1633 and abs(default["microglia_gap"] - rows[2]["gap"]) < 5e-5
    for name, label in EXCLUSIONS:
        part = exclusions["exclusions"][name]["microglia_expressed_genes"]
        null = part["microglia_own_null"]
        rows.append({"label": label, "n": 136, "gap": part["microglia_gap"], "null_mean": null["null_mean"],
                     "null_sd": null["null_sd"], "kind": "identity_exclusion", "n_genes": part["n_genes"],
                     "n_removed": part["n_removed"], "rank": part["microglia_rank"], "p_gap": null["p_gap"]})
    PINS.update(F.PINS)
    return {"matrix": a["monocyte_microglia"], "selected": selected, "terms": terms, "rows": rows}


def supplementary_myeloid(out: Path):
    v = collect_myeloid()
    start()
    fig = plt.figure(figsize=(WIDTH, 7.20))
    letter(fig, "A", 0.10, 0.10)
    pa = S.place(fig, 0.78, 0.50, 2.55, 2.55)
    matrix = v["matrix"]
    bound = float(np.max(np.abs(matrix)))
    im = pa.imshow(matrix, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), interpolation="none")
    pa.set_xticks([0, 67, 135], [1, 68, 136])
    pa.set_yticks([0, 67, 135], [1, 68, 136])
    pa.set_xlabel("Brain donor order")
    pa.set_ylabel("Monocyte donor order")
    fig.colorbar(im, cax=S.place(fig, 0.80, 3.48, 2.5, 0.09), orientation="horizontal").set_label(
        "Adjusted profile correlation")
    letter(fig, "B", 3.80, 0.10)
    pb = S.place(fig, 4.80, 0.50, 2.20, 3.00)
    shares = [r["contribution"] / v["terms"]["sum"] * 100 for r in v["selected"]]
    pb.barh(range(16), shares, color=INK, height=0.6)
    pb.set_yticks(range(16), [r["gene"] for r in v["selected"]], fontstyle="italic")
    pb.set_ylim(15.6, -0.6)
    pb.axvline(0, color=LINE, lw=0.7)
    pb.set_xticks([-1, 0, 1, 2], ["−1", "0", "1", "2"])
    pb.set_xlabel("Share of total gap (%)")
    S.grid(pb, "x")

    letter(fig, "C", 0.10, 4.28)
    pc = S.place(fig, 2.30, 4.62, 3.40, 2.00)
    rows = v["rows"]
    positions = []
    y = 0
    for i, row in enumerate(rows):
        if i and row["kind"] != rows[i - 1]["kind"]:
            y += 0.6
        positions.append(y)
        y += 1
    for row, yy in zip(rows, positions):
        pc.add_patch(Rectangle((row["null_mean"] - row["null_sd"], yy - 0.22), 2 * row["null_sd"], 0.44,
                               facecolor=BAND, edgecolor="none", zorder=1))
        pc.plot([row["null_mean"]] * 2, [yy - 0.22, yy + 0.22], color=REP, lw=1.0, zorder=2)
        pc.plot(row["gap"], yy, "D", color=INK, ms=4.6, zorder=3)
    pc.set_yticks(positions, [f"{r['label']} · n={r['n']}" for r in rows])
    pc.set_ylim(positions[-1] + 0.6, -0.6)
    pc.axvline(0, color=LINE, lw=0.7)
    pc.set_xlim(-0.008, 0.03)
    pc.set_xticks([0, 0.01, 0.02, 0.03], ["0", "0.01", "0.02", "0.03"])
    pc.tick_params(axis="y", length=0)
    pc.set_xlabel("Same − other r (+ = same closer)")
    S.grid(pc, "x")
    key(fig, 5.85, 4.70, 1.4, 0.6, [
        Line2D([], [], marker="D", color=INK, lw=0, markersize=4.6, label="Observed gap"),
        Patch(facecolor=BAND, edgecolor="none", label="Null mean ± SD"),
    ])
    display = {"n_donors": 136, "A_matrix": matrix, "B_selected_terms": v["selected"], "B_percentages": shares,
               "C_rows": rows, "removed_former_D": "Four near-identical brain-reference gaps (VIS-17); stated in text",
               "C_null_source": "adjustment rows: peripheral_vs_central_myeloid.json stage null (1,000 donor permutations); exclusion rows: rna_identity_exclusions.json microglia_own_null (1,000 permutations, seed 42)"}
    return deliver("supplementary10", fig, out, PANELS["supplementary10"], display, hues=(),
                   extra={"scientific_family": "myeloid_sensitivity", "display_number": 5})


# --------------------------------------------------------------------------- carried supplementary plates
def capture(function, *args):
    """Run an 8 October route up to its save and return its figure, display and panels."""
    captured = {}
    original = REV.deliver

    def hold(route, fig, out, stem, panels, display, **kwargs):
        captured.update(route=route, fig=fig, stem=stem, panels=panels, display=display, kwargs=kwargs)
        return captured

    REV.deliver = hold
    try:
        function(*args)
    finally:
        REV.deliver = original
    PINS.update(REV.PINS)
    return captured


def relocate(fig, axis, x, y, w=None, h=None):
    width, height = fig.get_size_inches()
    x0, y0, w0, h0 = axis.get_position().bounds
    w = w0 * width if w is None else w
    h = h0 * height if h is None else h
    axis.set_position([x / width, 1 - (y + h) / height, w / width, h / height])


def figure_letters(fig):
    return {t.get_text(): t for t in fig.texts if t.get_text() in {"A", "B", "C", "D", "E"}
            and t.get_fontweight() == "bold"}


def supplementary_identity(out: Path):
    held = capture(REV.supplementary_identity, out / "_carried")
    fig = held["fig"]
    profile = next(ax for ax in fig.axes if ax.get_xlabel() == "Native neuronal fraction")
    claim_subject(profile, LABEL, SST)
    for ax in fig.axes:  # one separator for compact n labels
        legend = ax.get_legend()
        for t in (legend.get_texts() if legend is not None else []):
            t.set_text(t.get_text().replace("; n=", " · n="))
    # B's unit: the deployed pseudobulk row, the mean over the group's nuclei of log1p counts per
    # 10,000 panel-gene counts (src/data/preprocessing.py, datasets._compute_pseudobulk).
    unit = " (log1p CP10k)"
    relabelled = 0
    for ax in fig.axes:
        if ax.get_xlabel() == "SST expression":
            ax.set_xlabel(r"$\it{SST}$" + unit, fontstyle="normal")
            relabelled += 1
        if ax.get_ylabel() == "NOS1 expression":
            ax.set_ylabel(r"$\it{NOS1}$" + unit, fontstyle="normal")
            relabelled += 1
        if ax.get_ylabel() == "NPY expression":
            ax.set_ylabel(r"$\it{NPY}$" + unit, fontstyle="normal")
            relabelled += 1
    assert relabelled == 3 + 2 + 1, relabelled
    # D: a thin frame keeps the near-zero PLP1 column off the page in greyscale.
    marker_heat = [ax for ax in fig.axes if ax.images and "PLP1" in [t.get_text() for t in ax.get_xticklabels()]]
    assert len(marker_heat) == 1
    for spine in marker_heat[0].spines.values():
        spine.set_visible(True)
        spine.set_color(LINE)
        spine.set_linewidth(0.6)
    headers = ("DLPFC only · n=327", "Multiregion only · n=70", "Both sources · n=40")
    return deliver("supplementary2", fig, out, PANELS["supplementary2"], held["display"], allowed_text=headers,
                   hues=("neuron", "glia", "sst_enriched"),
                   extra={"scientific_family": "source_quality",
                          "display_number": NUMBERING.SUPPLEMENTARY_FAMILY_TO_DISPLAY["source_quality"]})


def supplementary_gene_evidence(out: Path):
    held = capture(REV.supplementary_gene_evidence, out / "_carried")
    fig = held["fig"]
    # The floating key text becomes a legend (F1), and cohorts take their dictionary colours (VIS-06 [4]).
    note = [t for t in fig.texts if t.get_text().startswith("Outline:")]
    assert len(note) == 1
    note[0].remove()
    b = next(ax for ax in fig.axes if ax.get_xlabel() == "Standardized interaction β")
    b.set_xlabel("Standardized β (+ = milder)")
    # One population label (CT/6b) and one method name (inter-quantile interaction) across the portfolio.
    pair_labels = [t.get_text() for t in b.get_yticklabels()]
    assert pair_labels[1] == r"$\it{HES4}$ / CT–6b", pair_labels
    b.set_yticks(b.get_yticks(), [*pair_labels[:1], r"$\it{HES4}$ / CT/6b", *pair_labels[2:]])
    heat = next(ax for ax in fig.axes if ax.images)
    methods = [t.get_text() for t in heat.get_xticklabels()]
    assert methods[3] == "Quantile\ncontrast", methods
    heat.set_xticks(heat.get_xticks(), [*methods[:3], "Inter-\nquantile\ninteraction", *methods[4:]])
    # Wider columns (0.59 -> 0.65 in) so adjacent "interaction" headers clear; same right edge.
    relocate(fig, heat, 3.00, 0.80, 3.25, 4.41)
    old = {"#222222": INK, S.C["model"]: DFC, "#E69F00": MTG, "#7B3294": MEC}
    changed = 0
    for line in b.lines:
        colour = matplotlib.colors.to_hex(line.get_color()).lower()
        for source, target in old.items():
            if colour == source.lower():
                line.set_color(target)
                line.set_markerfacecolor(target)
                line.set_markeredgecolor(target)
                changed += 1
    assert changed == 12 * 2, changed
    stale = [ax for ax in fig.axes if ax.get_legend() is not None and not ax.get_xticks().size
             and ax is not b and ax.get_position().x0 * WIDTH > 3.9]
    assert len(stale) == 1
    fig.delaxes(stale[0])
    key(fig, 4.02, 6.50, 2.2, 0.9, [Line2D([], [], color=c, marker=m, lw=1, label=name) for name, c, m in
                                    (("ROSMAP", INK, "o"), ("DFC", DFC, "s"), ("MTG", MTG, "^"), ("MEC", MEC, "D"))])
    key(fig, 0.62, 5.36, 5.0, 0.25, [
        Patch(facecolor="none", edgecolor=INK, label="q<0.10"),
        Line2D([], [], marker="x", lw=0, color=INK, markersize=5, label="Method q unavailable"),
    ], ncol=2)
    return deliver("supplementary4", fig, out, PANELS["supplementary4"], held["display"], allowed_text=("×", "0"),
                   hues=("dfc", "mtg", "mec"),
                   extra={"scientific_family": "gene_methods",
                          "display_number": NUMBERING.SUPPLEMENTARY_FAMILY_TO_DISPLAY["gene_methods"],
                          "colour_changes": "B cohorts to dictionary DFC/MTG/MEC; 'Outline/x' text replaced by a legend"})


def supplementary_attribution(out: Path):
    held = capture(REV.supplementary_attribution, out / "_carried")
    fig = held["fig"]
    width, height = fig.get_size_inches()
    coupling = fig.axes[0]
    assert coupling.get_ylabel().startswith("IG")
    planted = next(ax for ax in fig.axes if ax.get_xlabel().startswith("Mean gene–latent"))
    keys = [ax for ax in fig.axes if ax is not coupling and not ax.get_xticks().size
            and 2.5 < (1 - ax.get_position().y1) * height < 3.6]
    assert len(keys) == 1, keys
    for ax in (coupling, keys[0]):
        fig.delaxes(ax)
    letters = figure_letters(fig)
    letters["A"].remove()
    # Inch boxes (x, top, w, h) at the original plate height, then a shorter plate in which the
    # planted panel takes the top row and everything below moves up by ``shift``.
    shift = 1.40
    boxes = {}
    for ax in fig.axes:
        x0, y0, w0, h0 = ax.get_position().bounds
        boxes[ax] = (x0 * width, (1 - y0 - h0) * height, w0 * width, h0 * height)
    text_tops = {t: (1 - t.get_position()[1]) * height for t in fig.texts}
    new_height = height - shift
    fig.set_size_inches(width, new_height)
    for ax, (x, top, w, h) in boxes.items():
        if ax is planted:
            x, top, w, h = 1.10, 0.50, 3.60, 1.50
        else:
            top -= shift
        ax.set_position([x / width, 1 - (top + h) / new_height, w / width, h / new_height])
    for t, top in text_tops.items():
        if t is letters["B"]:
            t.set_text("A")
            t.set_va("top")
            t.set_position((0.10 / width, 1 - 0.10 / new_height))
        else:
            lift = shift
            if t is letters["C"]:
                t.set_text("B")
                lift = shift - 0.25  # keep the letter clear of A's axis label
            t.set_position((t.get_position()[0], 1 - (top - lift) / new_height))
    heat = next(ax for ax in fig.axes if ax.images)
    claim_subject(heat, LABEL, SST)
    # B's colour bar shows the same quantity as its mean column, per region.
    heat.images[0].colorbar.set_label("Order contribution", labelpad=3)
    headers = ("+", "−", "0", "1", "3", "5", "10", "12", "SST-enriched group", "Astrocyte",  # direct labels and ranks
               "Other neurons", "Glia", "Other populations")  # class-key labels drawn as axes text
    display = dict(held["display"], removed_former_A="IG-expression coupling: two values (VIS-17); stated in text",
                   relettered={"former B (planted signal)": "A", "former C (regional heatmap)": "B"})
    return deliver("supplementary3", fig, out, PANELS["supplementary3"], display, allowed_text=headers,
                   hues=("neuron", "glia", "sst_enriched"),
                   extra={"scientific_family": "attribution_reference", "display_number": 3})


def supplementary_inputs(out: Path):
    held = capture(REV.supplementary_inputs, out / "_carried")
    fig = held["fig"]
    a = next(ax for ax in fig.axes if ax.get_xlabel() == "Raw-cognition ∆R²")
    a.set_xlabel("Raw-cognition ∆R² (+ = gain)")
    relabelled = 0
    for ax in fig.axes:
        if ax.get_xlabel() == "Real − shuffled attention":
            ax.set_xlabel("Real−shuffled attention (+ = real)")
            relabelled += 1
    assert relabelled == 3, relabelled
    return deliver("supplementary8", fig, out, PANELS["supplementary8"], held["display"],
                   allowed_text=("Gene / communication", "Nucleus"), hues=(),
                   extra={"scientific_family": "input_controls", "display_number": 4})


def supplementary_clinical(out: Path):
    held = capture(REV.supplementary_clinical, out / "_carried")
    fig = held["fig"]
    width, height = fig.get_size_inches()
    # B's two named predictors are ink (squares and diamonds); the model has no hue (VIS-06 [4]).
    b = next(ax for ax in fig.axes if ax.get_ylabel() == "Per-fold $R^2$")
    b_key = next(ax for ax in fig.axes if "Tissue level predictor" in [t.get_text() for t in ax.texts])
    recoloured = 0
    for ax in (b, b_key):
        for line in ax.lines:
            if line.get_marker() in ("s", "D"):
                line.set_color(INK)
                line.set_markerfacecolor(INK)
                line.set_markeredgecolor(INK)
                recoloured += 1
    assert recoloured == 4, recoloured
    # Assay black (#000000) becomes the dictionary ink everywhere else.
    for ax in fig.axes:
        for line in ax.lines:
            for getter, setter in ((line.get_markerfacecolor, line.set_markerfacecolor),
                                   (line.get_markeredgecolor, line.set_markeredgecolor)):
                value = getter()
                if not isinstance(value, str) or value not in ("none", "white"):
                    if matplotlib.colors.to_hex(value).lower() == "#000000":
                        setter(INK)
            if matplotlib.colors.to_hex(line.get_color()).lower() == "#000000":
                line.set_color(INK)
    c = next(ax for ax in fig.axes if ax.get_ylabel() == "Held-out resilience r")
    c.set_ylabel("Held-out r, adjusted cognition")
    for ax in fig.axes:
        for t in ax.texts:
            t.set_text(t.get_text().replace("; n=", " · n="))
    headers = ("Brain SRM · n=333", "Serum · n=186", "Earlier cognitive composite", "Tissue level predictor",
               "Matched fold", "Weighted Fisher mean", "Within-fold correlation")  # key labels drawn as axes text
    return deliver("supplementary7", fig, out, PANELS["supplementary7"], held["display"], allowed_text=headers, hues=(),
                   extra={"scientific_family": "clinical_reference", "display_number": 6,
                          "colour_changes": "B tissue predictor diamonds and earlier-composite squares in ink (were model blue and grey)"})


ROUTES = {"figure1": figure1, "figure3": figure_transport, "figure2": figure_neuronal,
          "figure4": figure_antemortem, "figure5": figure_correspondence, "figure6": figure_time,
          "supplementary2": supplementary_identity, "supplementary4": supplementary_gene_evidence,
          "supplementary3": supplementary_attribution, "supplementary8": supplementary_inputs,
          "supplementary10": supplementary_myeloid, "supplementary7": supplementary_clinical}
PANELS = {
    "figure3": {"A": "ROSMAP nested out-of-fold predictions (mean of two technical runs) against observed cognition, 516 donors",
                "B": "PsychAD ensemble model score by observed -CDR rating, 762 donors (primary)",
                "C": "PsychAD adjusted -CDR against the adjusted models' score",
                "D": "All PsychAD readings with Braak/CERAD staging references and cross-target readings, bootstrap 95% CI",
                "E": "Ten SEA-AD regions, five frozen models and their mean"},
    "figure2": {"A": "HES4 partial-association score, original with donor-bootstrap 95% CI and covariate-adjusted (primary)",
                "B": "Expression x pathology coefficients per expression SD, original and covariate-adjusted, robust 95% CI",
                "C": "SHISA6/MGE fitted cognition at expression quartiles over points coloured by expression third",
                "D": "Expression-zeroing cost in sixteen populations with detectable-drop bands"},
    "figure4": {"A": "Exact five-assay availability combinations (compact)",
                "B": "Joint-input neural model against outcome-shuffled controls, raw and adjusted targets",
                "C": "Standalone assay held-out correlations with Fisher 95% CI"},
    "figure5": {"A": "31 populations x 136 donors same-minus-other profile correlation, microglia marked",
                "B": "Monocyte-microglia and oligodendrocyte-microglia ECDFs",
                "C": "67 proteins serum prediction vs adjusted-cognition association",
                "D": "487 brain VGF observations coloured by pathology"},
    "figure6": {"A": "Earlier cognition and endpoint-adjusted correlations by lag (primary)",
                "B": "Serum-cognition correlation by draw-interval third",
                "C": "Former D: 468 historical-rate predictions with marginal histograms",
                "D": "Former E: fold/run R2 and Spearman readings with two-run summaries"},
    "supplementary2": {"A": "Assigned-nucleus ECDFs by input source", "B": "SST/NOS1/NPY population-average profiles",
                       "C": "Native neuronal fraction, SST-enriched group marked", "D": "SEA-AD marker-rank fractions"},
    "supplementary4": {"A": "Method-specific and consensus Storey q for 21 pairs",
                       "B": "Unpooled interaction estimates +/-1 robust SE, dictionary cohort colours"},
    "supplementary3": {"A": "Former B: planted-signal recovery", "B": "Former C: regional population-order contributions"},
    "supplementary8": {"A": "Functional input contrasts", "B": "16 population query positions x 2 operations",
                       "C": "5 assay keys"},
    "supplementary10": {"A": "136 x 136 adjusted pairing matrix", "B": "16 largest transcript contributions",
                        "C": "Adjustment stages and identity-gene exclusions with permutation null bands"},
    "supplementary7": {"A": "Blood-score/historical-decline correspondence", "B": "Paired earlier-assessment folds",
                       "C": "Four prediction arms per assay"},
}
CAPTIONS_PATH = HERE / "reader_revision_captions_20261008b.json"
CAPTIONS = json.loads(CAPTIONS_PATH.read_text()) if CAPTIONS_PATH.exists() else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=sorted(ROUTES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out == CANONICAL or CANONICAL in out.parents or (ROOT / "docs/manuscript").resolve() in (out, *out.parents):
        raise ValueError("Stage revision plates outside canonical figures and the manuscript folder")
    if set(CAPTIONS) != set(ROUTES) - {"figure1"}:
        raise ValueError("Every staged route needs a draft caption")
    pin(CAPTIONS_PATH)
    pin(DICTIONARY_PATH)
    pin(__file__)
    record = ROUTES[args.route](out)
    print(json.dumps({k: record.get(k) for k in ("route", "stem", "caption_words", "minimum_word_font_pt")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
