"""Stage the 8 October revision plates from saved display data and recorded estimates.

One route per scientific family, selected by ``--route``. Every plotted value is read
from an existing saved artifact through the data joins of the 7 October renderers; the
pinned bundles and their own loaders refuse changed inputs. Display arithmetic is
limited to arithmetic means of four technical-run summaries (S4), histogram counts of
plotted observations (Figure 6D), deterministic jitter and ECDF coordinates. There is
no model fit, forward pass, permutation, resampling or new estimator. The renderer
writes only to a staging directory; promotion is a separate root step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))

import cvd_check as CVD  # noqa: E402
import style as S  # noqa: E402

LABEL = "SST-enriched group"
SOURCE_LABELS = ("SST/NPY/NOS1 population", "SST/NPY/NOS1", "Focal mapped group", "SST/NPY")
CANONICAL = (ROOT / "outputs/canonical/manuscript_figures").resolve()
READER_SUPPLEMENT_DATA = (ROOT / "outputs/canonical/manuscript_figures/framework_display/"
                          "reader_refinement_20261007/supplementary2.data.json")
# The hash recorded for this file by the 7 October publication source map.
READER_SUPPLEMENT_DATA_SHA256 = "2d60d8f446d2acb3b748d3db7f912ddd9d0371f28821face7a83025c13ace455"
PSYCHAD_ROWS = (
    ("raw", "composite", "−CDR\nBraak/CERAD input"),
    ("raw", "zeros", "−CDR\nzero pathology"),
    ("copath", "composite", "Adjusted −CDR\nBraak/CERAD input"),
    ("copath", "zeros", "Adjusted −CDR\nzero pathology"),
)
GREY = "#999999"
PINS: dict[str, str] = {}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path, expected=None) -> Path:
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Pinned display source changed: {path}")
    PINS[str(path)] = digest
    return path


def relabel(value: str) -> str:
    for old in SOURCE_LABELS:
        if value == old or value.startswith(old + " ") and old != "SST/NPY":
            return value.replace(old, LABEL, 1)
    return value


def figtext(fig, x, y, value, **kwargs):
    width, height = fig.get_size_inches()
    return fig.text(x / width, 1 - y / height, value, va="top", **kwargs)


def letter(fig, value, x, y):
    figtext(fig, x, y, value, fontsize=11, fontweight="bold")


def stage_key(fig, x, y, w, h, handles, ncol=1, fontsize=8.0, **kwargs):
    """A legend in its own reserved rectangle beside the panel it decodes."""
    ax = S.place(fig, x, y, w, h)
    S.bare(ax)
    ax.legend(handles=handles, loc="upper left", frameon=False, borderaxespad=0, ncol=ncol,
              handlelength=kwargs.pop("handlelength", 1.6), columnspacing=0.9,
              handletextpad=0.45, fontsize=fontsize, **kwargs)
    return ax


# --------------------------------------------------------------------------- checks/save
def check_and_save(fig, out: Path, stem: str, *, dpi=600, statistic_text_allowed=()):
    """Shared plate gates: no subfigure titles, no overlaps, nothing outside, 7 pt at Word width.

    ``statistic_text_allowed`` names on-axes text strings retained verbatim from an
    approved preceding plate (Figure 3A/B recorded metrics) that the style discipline
    would otherwise flag; every other axes text must pass ``S.plate_text_discipline``.
    """
    S.no_titles(fig)
    discipline = [item for item in S.plate_text_discipline(fig)
                  if not any(allowed in item for allowed in statistic_text_allowed)]
    long_labels = S.long_axis_labels(fig)
    if discipline or long_labels:
        raise AssertionError(f"{stem}: {discipline + long_labels}")
    fig.canvas.draw()
    overlaps = S.no_text_overlaps(fig)
    if overlaps:
        raise AssertionError(f"{stem} text overlap: {overlaps}")
    width, height = fig.get_size_inches()
    if width > S.WIDTH + 1e-6 or height > S.MAX_HEIGHT + 1e-6:
        raise AssertionError(f"{stem} exceeds the 7.25 x 9 inch plate ceiling")
    renderer = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    texts = [t for ax in fig.axes for t in S.drawn_texts(ax)]
    texts += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            texts += [t for t in legend.get_texts() if t.get_text().strip()]
    boxes = [(f"ax{n} frame", ax.get_tightbbox(renderer).transformed(inv))
             for n, ax in enumerate(fig.axes)]
    boxes += [(t.get_text()[:30], t.get_window_extent(renderer).transformed(inv)) for t in texts]
    outside = [(name, round(max(-b.x0, b.x1 - width, -b.y0, b.y1 - height), 3))
               for name, b in boxes if max(-b.x0, b.x1 - width, -b.y0, b.y1 - height) > 0.01]
    if outside:
        raise AssertionError(f"{stem} draws outside the plate: {outside[:4]}")
    minimum = min(t.get_fontsize() for t in texts) * 6.5 / width
    if minimum < 7 - 1e-9:
        raise AssertionError(f"{stem} has text below 7 pt at 6.5 inch Word width ({minimum:.2f})")
    out.mkdir(parents=True, exist_ok=True)
    png, svg = out / f"{stem}.png", out / f"{stem}.svg"
    fig.savefig(png, dpi=dpi)
    fig.savefig(svg, metadata={"Date": None})
    plt.close(fig)
    return png, svg, {"plate_inches": [float(width), float(height)], "dpi": dpi,
                      "word_width_inches": 6.5, "minimum_word_font_pt": minimum,
                      "text_overlaps": overlaps, "outside_plate": outside,
                      "subfigure_titles": [], "retained_statistic_text": list(statistic_text_allowed)}


def proofs(png: Path, out: Path, stem: str) -> dict:
    directory = out / "proofs"
    directory.mkdir(parents=True, exist_ok=True)
    proof = Image.open(png).convert("RGB")
    proof = proof.resize((975, round(proof.height * 975 / proof.width)), Image.Resampling.LANCZOS)
    written = [directory / f"{stem}.normal.word-width.png", directory / f"{stem}.grayscale.word-width.png"]
    proof.save(written[0])
    proof.convert("L").save(written[1])
    linear = CVD.linear(np.asarray(proof, float) / 255)
    for kind, matrix in CVD.SIM.items():
        simulated = CVD.gamma(linear @ (CVD.LMS2RGB @ matrix @ CVD.RGB2LMS).T)
        path = directory / f"{stem}.{kind}.word-width.png"
        Image.fromarray(np.rint(simulated * 255).astype("uint8")).save(path)
        written.append(path)
    return {str(p): sha(p) for p in written}


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def deliver(route, fig, out, stem, panels, display, *, dpi=600, statistic_text_allowed=(), extra=None):
    png, svg, geometry = check_and_save(fig, out, stem, dpi=dpi,
                                        statistic_text_allowed=statistic_text_allowed)
    caption = CAPTIONS[route]
    if len(caption.split()) > 260:
        raise AssertionError(f"{route} caption exceeds 260 words")
    (out / f"{stem}.caption.txt").write_text(caption + "\n")
    data_path = out / f"{stem}.data.json"
    data_path.write_text(json.dumps(plain(display), indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    if any(sha(path) != digest for path, digest in PINS.items()):
        raise ValueError("A pinned display source changed during rendering")
    record = {
        "status": "STAGED_CANDIDATE", "route": route, "stem": stem, "caption": caption,
        "caption_words": len(caption.split()), "panels": panels,
        "path": str(png), "sha256": sha(png), "svg_path": str(svg), "svg_sha256": sha(svg),
        "data_path": str(data_path), "data_sha256": sha(data_path),
        "source_inputs": dict(PINS), "renderer": str(Path(__file__).resolve()),
        "renderer_sha256": sha(__file__), "style_sha256": sha(S.__file__), **geometry,
        "proofs": proofs(png, out, stem),
        "scientific_fits": 0, "model_forwards": 0, "permutations": 0, "resampling": 0,
        "new_estimators": 0, **(extra or {}),
    }
    (out / f"{stem}.contract.json").write_text(json.dumps(plain(record), indent=2, allow_nan=False,
                                                          ensure_ascii=False) + "\n")
    return record


# --------------------------------------------------------------------------- Figure 2
def figure2(out: Path):
    import gene_interval_view_20261007 as G
    import reader_refinement_20261007 as R

    data_root = R.DEFAULT_DATA.resolve()
    manifest_path = pin(data_root / "bundle_manifest.json", R.BUNDLE_SHA256)
    base = pin(G.BASE_SOURCE_MANIFEST, G.BASE_SOURCE_MANIFEST_SHA256)
    for relative, expected in json.loads(base.read_text())["source_sha256"].items():
        pin(ROOT / relative, expected)
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["runtime_shared_modules"].items():
        pin(ROOT / relative, expected)
    R.OUT, R.DATA_ROOT, R.MANIFEST, R.PINS, R.RECORDS = out, data_root, manifest, {}, []
    R.start()
    payload = R.read_display(2)
    d = payload["original_display"]
    restoration = payload["restored_mean_fits"]
    assert restoration["status"] == "PASS" and restoration["restored_original_fit_count"] == 2
    fig = plt.figure(figsize=(7.25, 7.42))

    # A: unchanged geometry and values; the mapped-population label is the new name.
    R.head(fig, "A", 0.12, 0.14, "")
    dep = d["population_expression_loss"]
    a = R.ax(fig, 1.91, 0.64, 1.40, 2.10)
    names = [relabel(S.short(n)) for n in dep["cell_order"]]
    for i, values in enumerate(dep["values"]):
        a.scatter(values, np.full(len(values), i), s=10, c="#999", edgecolors="white", linewidth=0.2)
        a.plot(dep["means"][i], i, "|", ms=7, c=S.C["ink"], mew=1.1)
    a.set_yticks(range(16), names)
    a.set_ylim(15.55, -0.55)
    a.axvline(0, c="#aaa", lw=0.6)
    a.set_xlabel("Accuracy loss (R²)")
    S.grid(a, "x")

    # B: the reviewed interval columns, drawn by their own function.
    R.head(fig, "B", 3.61, 0.14, "")
    rows = d["gene_interaction_scaled"]
    _columns, drawn = G.draw_interval_columns(fig, rows)

    # C: unchanged association view.
    R.head(fig, "C", 0.12, 3.83, "")
    obs = [r for r in payload["SHISA6_MGE_observations"]
           if (r["cell_type"], r["gene"]) == ("MGE interneuron", "SHISA6")]
    assert len(obs) == 516
    c = R.ax(fig, 0.74, 4.37, 2.60, 2.30)
    c.scatter([r["pathology"] for r in obs], [r["cognition"] for r in obs],
              c="#aaaaaa", s=10, alpha=0.44, linewidth=0)
    fit = next(r for r in restoration["fits"] if r["gene"] == "SHISA6")
    for curve, tone, ls in zip(fit["curves"], [0.35, 0.65, 0.95], [":", "--", "-"]):
        c.plot(curve["observed_pathology_grid"], curve["model_estimated_cognition"], color=R.seq()(tone),
               ls=ls, lw=1.5, label=f"{round(curve['quantile'] * 100):d}th percentile")
    c.set_xlabel("Global AD pathology")
    c.set_ylabel("Cognition")
    S.grid(c)
    c.legend(title="Gene expression", loc="upper right", fontsize=8.2, title_fontsize=8.2)
    R.text(fig, 0.75, 7.17, "Points: observed cognition · n=516", fontsize=8.2)

    # D: former E, the HES4 residual-product scores, on B's population axis and height.
    R.head(fig, "D", 3.61, 3.83, "")
    hes4 = d["hes4_partial_association"]["rows"]
    order = list(dict.fromkeys(r["cell_type"] for r in rows))
    assert [r["cell_type"] for r in hes4] == order and all(r["gene"] == "HES4" for r in hes4)
    dd = R.ax(fig, 4.74, 4.37, 1.96, 2.10)
    scores = []
    for i, r in enumerate(hes4):
        value = float(r["effect_size"]) * float(r["effect_sign"])
        filled = float(r["q_storey"]) < 0.10
        dd.plot([0, value], [i, i], color=S.C["ink"], lw=0.8)
        dd.plot(value, i, "o", ms=4.0, color=S.C["ink"], mfc=S.C["ink"] if filled else "white", mew=0.85)
        scores.append({"cell_type": r["cell_type"], "score": value, "q_storey": float(r["q_storey"]),
                       "filled": filled, "n_used": int(r["n_used"])})
    dd.axvline(0, color="#b3b3b3", lw=0.65)
    dd.set_xlim(0, 0.36)
    dd.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    dd.set_ylim(6.55, -0.55)
    dd.set_yticks(range(7), G.POPULATION_LABELS)
    dd.tick_params(axis="y", length=0)
    dd.set_xlabel("HES4 partial-association score")
    S.grid(dd, "x")
    R.text(fig, 4.18, 7.17, "● q<0.10   ○ other q · Stems from zero", fontsize=8.2)
    PINS.update(R.PINS)
    display = {"A_population_expression_loss": dep, "B_interval_rows": drawn,
               "C_SHISA6_MGE_observations_n": len(obs), "C_curves": fit["curves"],
               "D_HES4_residual_product_scores": scores,
               "D_definition": d["hes4_partial_association"]["display"],
               "removed_former_D": "Slope change relative to median: a linear transform of B's coefficients"}
    return deliver("figure2", fig, out, "figure2", PANELS["figure2"], display)


# --------------------------------------------------------------------------- Figure 3
def figure3(out: Path):
    import clinical_anatomical_views_20261007 as CA

    bundle = (ROOT / "outputs/canonical/manuscript_figures/framework_display/"
              "reader_revision_20261007/clinical_f3").resolve()
    data, manifest = CA.load_bundle(bundle)
    pin(bundle / "bundle_manifest.json", CA.BUNDLE_SHA256)
    for relative, digest in manifest["files"].items():
        pin(bundle / relative, digest)
    review = json.loads((bundle / "provenance/psychad_completed_output_review.json").read_text())
    readings = {(r["route"], r["pathology_mode"]): {} for r in review["frozen_forward_records"]}
    for r in review["frozen_forward_records"]:
        readings[(r["route"], r["pathology_mode"])][r["fold"]] = r["metrics"]["spearman"]
    ensembles = {(r["route"], r["pathology_mode"]): r["metrics"]["spearman"] for r in review["ensembles"]}
    assert all(sorted(v) == list(range(5)) for v in readings.values()) and len(readings) == 4
    for (route, mode), value in ensembles.items():
        assert next(e for e in review["ensembles"] if (e["route"], e["pathology_mode"]) == (route, mode))[
            "metrics"]["n_donors"] == 762
    primary = data["psychad_primary"]
    assert ensembles[("raw", "composite")] == primary["raw"]["metrics"]["spearman"]
    assert ensembles[("copath", "composite")] == primary["copath"]["metrics"]["spearman"]

    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.6,
                         "ytick.labelsize": 7.8, "legend.fontsize": 7.7})
    fig = plt.figure(figsize=(6.5, 5.92))
    raw, copath = primary["raw"], primary["copath"]
    existing = data["existing_F3"]

    # A and B: the reviewed PsychAD displays at their original geometry.
    letter(fig, "A", 0.08, 0.12)
    a = S.place(fig, 0.60, 0.56, 2.60, 1.96)
    observed = np.asarray(raw["observed_oriented_target"], float)
    scores = np.asarray(raw["model_score"], float)
    levels = raw["ordinal_levels"]
    for i, level in enumerate(levels):
        indices = np.flatnonzero(observed == level)
        values = scores[indices]
        offset = ((indices * 0.6180339887498949) % 1 - 0.5) * 0.52
        a.scatter(i + offset, values, s=5.5, color=S.C["field"], alpha=0.39, linewidths=0, zorder=2)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        a.add_patch(Rectangle((i - 0.29, q1), 0.58, q3 - q1, facecolor="none",
                              edgecolor=S.C["model"], linewidth=0.9, zorder=3))
        a.plot([i - 0.29, i + 0.29], [median, median], color=S.C["model"], lw=1.25, zorder=4)
    a.set_xticks(range(len(levels)), [f"{(0 if v == 0 else v):g}\nn={n}".replace("-", "−")
                                      for v, n in zip(levels, raw["ordinal_donor_counts"])])
    a.set_xlim(-0.6, len(levels) - 0.4)
    a.set_ylim(-3.85, 0.52)
    a.set_ylabel("Model score")
    a.set_xlabel("Observed −CDR (PsychAD)")
    S.grid(a)
    CA.metric_text(a, raw)
    letter(fig, "B", 3.41, 0.12)
    b = S.place(fig, 3.97, 0.56, 2.23, 1.96)
    b.scatter(copath["observed_oriented_target"], copath["model_score"], s=6,
              color=S.C["model"], alpha=0.40, linewidths=0)
    b.set_ylabel("Model score")
    b.set_xlabel("Observed adjusted −CDR\n(PsychAD)")
    S.grid(b)
    CA.metric_text(b, copath)
    b.text(0.97, 0.055, "n=762", ha="right", transform=b.transAxes, fontsize=8)
    metric_strings = [t.get_text() for t in (*a.texts, *b.texts) if "ρ" in t.get_text()]

    # C: all twenty PsychAD frozen-model readings and the four recorded ensembles.
    xlim = (0.15, 0.65)
    letter(fig, "C", 0.08, 3.01)
    c = S.place(fig, 1.24, 3.24, 1.80, 1.32)
    shown = []
    for i, (route, mode, label) in enumerate(PSYCHAD_ROWS):
        folds = [readings[(route, mode)][f] for f in range(5)]
        # Black diamond beneath the grey points, so a reading that coincides with the
        # ensemble value stays visible on top of it.
        c.plot(ensembles[(route, mode)], i, "D", color=S.C["ink"], ms=6.2, zorder=2)
        c.scatter(folds, np.full(5, i), s=10, color=GREY, zorder=3)
        shown.append({"route": route, "pathology_input": mode, "row_label": label.replace("\n", " "),
                      "frozen_model_spearman_by_fold": folds,
                      "recorded_five_model_ensemble_spearman": ensembles[(route, mode)],
                      "n_donors": 762})
    c.set_yticks(range(4), [label for *_, label in PSYCHAD_ROWS])
    c.set_ylim(3.5, -0.5)
    c.set_xlim(*xlim)
    c.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    c.set_xlabel("PsychAD prediction–outcome ρ")
    S.grid(c, "x")
    c.text(0.97, 0.06, "n=762", ha="right", transform=c.transAxes, fontsize=8)
    stage_key(fig, 0.25, 5.04, 2.9, 0.62, [
        Line2D([], [], marker="o", lw=0, color=GREY, markersize=4, label="Frozen ROSMAP model"),
        Line2D([], [], marker="D", lw=0, color=S.C["ink"], markersize=5.4, label="Five-model ensemble (C)"),
        Line2D([], [], marker="|", lw=0, color=S.C["ink"], markersize=7, mew=1.15,
               label="Mean of five models (D)"),
    ], fontsize=7.7)

    # D: former C, fifty SEA-AD readings, unchanged values on the same x scale.
    letter(fig, "D", 3.42, 3.01)
    d = S.place(fig, 4.30, 3.24, 1.90, 2.10)
    regions = existing["regional_original_summaries"]
    assert len(regions) == 10 and all(len(r["spearman"]) == 5 for r in regions)
    for i, region in enumerate(regions):
        d.scatter(region["spearman"], np.full(5, i), s=10, color=GREY)
        d.plot(region["descriptive_five_model_mean"], i, "|", color=S.C["ink"], ms=7, mew=1.15)
    d.set_yticks(range(10), [f"{r['region']} · n={r['scored_donors']}" for r in regions])
    d.set_ylim(9.6, -0.6)
    d.set_xlim(*xlim)
    d.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    d.set_xlabel("SEA-AD prediction–cognition ρ")
    S.grid(d, "x")
    display = {"A_B_source": "clinical_f3 bundle psychad_primary (unchanged)",
               "C_psychad_readings": shown, "C_source": "provenance/psychad_completed_output_review.json",
               "D_regional_original_summaries": regions,
               "moved_to_S1": ["former D assigned-nucleus ECDF", "former E SST/NOS1/NPY profiles"]}
    return deliver("figure3", fig, out, "figure3", PANELS["figure3"], display, statistic_text_allowed=tuple(" ".join(s.split()) for s in metric_strings),
        extra={"psychad_verification": "scripts/audit/verify_psychad_readings_20261008.py"})


# --------------------------------------------------------------------------- Figure 5
def figure5(out: Path):
    """Label change only: the reviewed reader renderer, intercepted before its own save."""
    import reader_refinement_20261007 as R

    data_root = R.DEFAULT_DATA.resolve()
    manifest_path = pin(data_root / "bundle_manifest.json", R.BUNDLE_SHA256)
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["runtime_shared_modules"].items():
        pin(ROOT / relative, expected)
    stage = out / "reader_stage"
    stage.mkdir(parents=True, exist_ok=True)
    R.OUT, R.DATA_ROOT, R.MANIFEST, R.PINS, R.RECORDS = stage, data_root, manifest, {}, []
    original_finish = R.finish
    changed = []

    def finish(fig, stem, caption, data, purpose):
        assert stem == "figure5"
        for axis in fig.axes:
            labels = [t.get_text() for t in axis.get_yticklabels()]
            if "Focal mapped group" in labels:
                axis.set_yticks(axis.get_yticks(), [relabel(t) for t in labels])
                changed.append(axis.get_position().bounds)
            # One label for one quantity: B's ECDF axis is the same-minus-other r of A's key.
            if axis.get_xlabel() == "Same−other similarity":
                axis.set_xlabel("Same − other r")
                changed.append("B xlabel")
        assert len(changed) == 2 and any(a.get_xlabel() == "Same − other r" for a in fig.axes)
        original_finish(fig, stem, caption, data, purpose + "; mapped-population label renamed")

    R.finish = finish
    try:
        R.start()
        R.render5()
    finally:
        R.finish = original_finish
    PINS.update(R.PINS)
    record = json.loads((stage / "figure5_contract.json").read_text())
    png, svg = stage / "figure5.png", stage / "figure5.svg"
    for name in ("figure5.png", "figure5.svg"):
        (out / name).write_bytes((stage / name).read_bytes())
    png, svg = out / "figure5.png", out / "figure5.svg"
    caption = CAPTIONS["figure5"]
    (out / "figure5.caption.txt").write_text(caption + "\n")
    (out / "figure5.data.json").write_bytes((stage / "figure5.data.json").read_bytes())
    result = {
        "status": "STAGED_CANDIDATE", "route": "figure5", "stem": "figure5", "caption": caption,
        "caption_words": len(caption.split()), "panels": PANELS["figure5"],
        "path": str(png), "sha256": sha(png), "svg_path": str(svg), "svg_sha256": sha(svg),
        "data_path": str(out / "figure5.data.json"), "data_sha256": sha(out / "figure5.data.json"),
        "source_inputs": dict(PINS), "renderer": str(Path(__file__).resolve()),
        "renderer_sha256": sha(__file__), "reader_record": record,
        "display_change": "Population row label renamed to SST-enriched group and B x label set to A's key label 'Same − other r'; every other artist from reader_refinement_20261007.render5",
        "plate_inches": record["plate_inches"], "dpi": 450,
        "minimum_word_font_pt": record["minimum_word_font_pt"], "proofs": proofs(png, out, "figure5"),
        "scientific_fits": 0, "model_forwards": 0, "permutations": 0, "resampling": 0, "new_estimators": 0,
    }
    (out / "figure5.contract.json").write_text(json.dumps(plain(result), indent=2, ensure_ascii=False) + "\n")
    return result


# --------------------------------------------------------------------------- Figure 6
def figure6(out: Path):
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
    prospective = F.read("outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json")
    adjusted = F.read("outputs/canonical/cogn_residual/prognostic_cognitive_slope.json")
    for path in ("scripts/connection/modalities/resilience_pred_vs_decline.py",
                 "scripts/connection/benchmark/prognostic_cognitive_slope.py",
                 "scripts/connection/modalities/serum_signal_vs_draw_interval.py"):
        F.track(path)
    F.start()
    fig = plt.figure(figsize=(7.25, 8.32))

    # A: former C, earlier cognition and endpoint-adjusted correlations by lag.
    F.title(fig, "A", 0.16, 0.16, "")
    pa = S.place(fig, 0.92, 0.62, 2.88, 1.48)
    bins = brain["bins"]
    xx = [r["median_lag"] for r in bins]
    pa.plot(xx, [r["r_prediction_vs_composite_at_this_lag"] for r in bins], marker="o",
            color=S.C["model"], lw=1.1, ms=4)
    yy = np.array([r["partial_r_holding_the_death_composite_fixed"] for r in bins])
    ci = np.array([r["partial_r_interval"]["ci95"] for r in bins])
    pa.errorbar(xx, yy, yerr=np.array([yy - ci[:, 0], ci[:, 1] - yy]), marker="s", mfc="white",
                color=S.C["model"], ls="--", lw=1.0, ms=4, capsize=2)
    pa.axhline(0, color=S.C["field"], lw=0.7)
    pa.set_xlim(0, 18)
    pa.invert_xaxis()
    pa.set_ylim(-0.2, 0.82)
    pa.set_xticks([0, 5, 10, 15])
    pa.set_xlabel("Years before death")
    pa.set_ylabel("Correlation")
    S.grid(pa)
    F.legend(fig, 0.88, 2.55, 3.0, [
        Line2D([], [], marker="o", color=S.C["model"], lw=1.1, label="Earlier cognition"),
        Line2D([], [], marker="s", mfc="white", color=S.C["model"], ls="--", lw=1.1, label="Endpoint-adjusted"),
    ])

    # B: former D, serum-cognition correlation by draw interval.
    F.title(fig, "B", 4.04, 0.16, "")
    pb = S.place(fig, 4.70, 0.62, 2.18, 1.48)
    for block, marker, ls in [
        (list(draw["by_tercile_for_reading_only"].values()), "o", "-"),
        (list(draw["terciles_within_a_capped_window"]["under_10y"]["terciles"].values()), "s", "--"),
    ]:
        pb.plot([r["median_interval_y"] for r in block], [r["r"] for r in block], color=S.C["assay"],
                marker=marker, mfc=S.C["assay"] if marker == "o" else "white", ls=ls, lw=1.1, ms=4)
    pb.set_xlim(1, 7)
    pb.set_ylim(0.15, 0.5)
    pb.set_xlabel("Draw-to-death interval (years)")
    pb.set_ylabel("Serum–cognition correlation")
    S.grid(pb)
    F.legend(fig, 4.38, 2.55, 2.65, [
        Line2D([], [], marker="o", color=S.C["assay"], lw=1.1, label="All intervals; n=441"),
        Line2D([], [], marker="s", mfc="white", color=S.C["assay"], ls="--", lw=1.1,
               label="Below 10 years; n=426"),
    ])

    # C: former E, the two post-draw evaluations.
    F.title(fig, "C", 0.16, 3.30, "")
    pc = S.place(fig, 2.47, 3.70, 4.40, 0.70)
    values = [prospective["pred_vs_slope_r"], adjusted["sig"]["partial_r"]]
    counts = [prospective["n"], adjusted["n"]]
    for i, (v, n) in enumerate(zip(values, counts)):
        pc.plot([0, v], [1 - i, 1 - i], color=S.C["field"], lw=0.8)
        pc.scatter(v, 1 - i, marker="o" if i == 0 else "s", s=30, color=S.C["assay"])
        pc.text(0.32, 1 - i, f"n={n}", va="center", ha="right", fontsize=8.2)
    pc.set_yticks([1, 0], ["Draw onward; final visit excluded", "Later visits; baseline adjusted"])
    pc.set_ylim(-0.55, 1.55)
    pc.set_xlim(-0.025, 0.34)
    pc.axvline(0, color=S.C["field"], lw=0.7)
    pc.set_xlabel("Correlation with subsequent change")
    S.grid(pc, "x")

    # D: former A, rate predictions with the ordinate fitted to the predictions.
    F.title(fig, "D", 0.16, 5.08, "")
    target = np.array([r["target"] for r in obs])
    prediction = np.array([r["prediction"] for r in obs])
    xlo, xhi = float(target.min()) - 0.06, float(target.max()) + 0.06
    ylo, yhi = float(prediction.min()) - 0.025, float(prediction.max()) + 0.025
    pd = S.place(fig, 0.90, 5.78, 3.06, 1.96)
    pd.scatter(target, prediction, s=14, color=S.C["model"], alpha=0.56, lw=0)
    pd.plot([xlo, xhi], [xlo, xhi], ls="--", color=S.C["field"], lw=0.8)
    pd.set_xlim(xlo, xhi)
    pd.set_ylim(ylo, yhi)
    pd.set_xlabel("Observed adjusted change (/year)")
    pd.set_ylabel("Predicted adjusted change (/year)")
    S.grid(pd)
    x_edges = np.linspace(xlo, xhi, 26)
    y_edges = np.linspace(ylo, yhi, 26)
    hm = S.place(fig, 0.90, 5.48, 3.06, 0.23)
    observed_counts, _, _ = hm.hist(target, bins=x_edges, color=S.C["model"], alpha=0.65)
    hm.set_xlim(xlo, xhi)
    S.bare(hm)
    hp = S.place(fig, 4.03, 5.78, 0.18, 1.96)
    predicted_counts, _, _ = hp.hist(prediction, bins=y_edges, orientation="horizontal",
                                     color=S.C["model"], alpha=0.65)
    hp.set_ylim(ylo, yhi)
    S.bare(hp)
    figtext(fig, 1.02, 5.86, "n=468", fontsize=8.3)
    assert int(observed_counts.sum()) == int(predicted_counts.sum()) == 468

    # E: former B, fold/run accuracy readings and their recorded two-run summaries.
    F.title(fig, "E", 4.38, 5.08, "")
    ps = []
    for k, (field, label, summary) in enumerate([
        ("per_fold_r2", "Explained variation (R²)", decline["two_seed"]["mean_r2"]),
        ("per_fold_spearman", "Rank agreement (ρ)", decline["two_seed"]["fisher_z_spearman"]),
    ]):
        ax = S.place(fig, 4.80, 5.58 + k * 1.16, 2.08, 0.46)
        vals = [v for seed in decline["per_seed"].values() for v in seed[field]]
        ax.scatter(vals, np.linspace(-0.055, 0.055, len(vals)), s=22, facecolor="white",
                   edgecolor=S.C["model"], zorder=3)
        ax.scatter(summary, 0, marker="D", s=36, color=S.C["model"], zorder=4)
        ax.set_yticks([])
        ax.set_ylim(-0.13, 0.13)
        ax.set_xlim(0, 0.42)
        ax.set_xlabel(label)
        S.grid(ax, "x")
        ps.append(vals)
    F.legend(fig, 4.55, 7.80, 2.7, [
        Line2D([], [], marker="D", color=S.C["model"], lw=0, label="Two-run summary"),
        Line2D([], [], marker="o", mfc="white", color=S.C["model"], lw=0, label="Fold/run readings"),
    ])
    PINS.update(F.PINS)
    display = {
        "A_tissue_bins": [{k: r[k] for k in ("median_lag", "n_donors", "r_prediction_vs_composite_at_this_lag",
                                              "partial_r_holding_the_death_composite_fixed", "partial_r_interval")}
                          for r in bins],
        "B_serum_draw_interval": draw, "C_prospective_evaluations": [prospective, adjusted],
        "D_seed42_observations": obs,
        "D_axes": {"x_limits": [xlo, xhi], "y_limits": [ylo, yhi], "equal_axes": False,
                   "identity_line": "y = x drawn across the abscissa and clipped to the displayed ordinate"},
        "D_marginal_histograms": {"x_edges": x_edges, "y_edges": y_edges,
                                  "observed_counts": observed_counts.astype(int),
                                  "predicted_counts": predicted_counts.astype(int), "outliers_dropped": False},
        "E_historical_decline": decline, "E_fold_run_values": ps,
    }
    return deliver("figure6", fig, out, "figure6", PANELS["figure6"], display)


# --------------------------------------------------------------------------- S1 identity
def supplementary_identity(out: Path):
    import clinical_anatomical_views_20261007 as CA
    import reader_supplement_20261007 as RS

    bundle = (ROOT / "outputs/canonical/manuscript_figures/framework_display/"
              "reader_revision_20261007/clinical_f3").resolve()
    data, manifest = CA.load_bundle(bundle)
    pin(bundle / "bundle_manifest.json", CA.BUNDLE_SHA256)
    for relative, digest in manifest["files"].items():
        pin(bundle / relative, digest)
    supplement = json.loads(pin(READER_SUPPLEMENT_DATA, READER_SUPPLEMENT_DATA_SHA256).read_text())
    selected = {k: supplement[k] for k in ("native_all_population_mixtures", "three_region_gene_estimates",
                                           "all_ten_regional_markers")}
    verification = RS.verify_primary_sources(selected)
    for relative in ("outputs/canonical/interpretability/native_class_crosswalk.json",
                     "outputs/canonical/interpretability/marker_identity_across_cohorts.json",
                     "outputs/replication/seaad_copath/forest_data.json",
                     *[f"outputs/replication/seaad_copath/pooling_{r}.json" for r in ("DFC", "MTG", "MEC")]):
        pin(ROOT / relative)
    existing = data["existing_F3"]
    cmap = ListedColormap(np.loadtxt(bundle / "lajolla.txt"), name="lajolla")
    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    fig = plt.figure(figsize=(7.25, 8.50))

    # A: former Figure 3D, assigned-nucleus ECDFs with the key inside the empty mid-panel.
    letter(fig, "A", 0.12, 0.14)
    a = S.place(fig, 0.72, 0.58, 2.62, 2.05)
    for group, name, ls in zip(CA.SOURCE_GROUPS, CA.SOURCE_LABELS, CA.SOURCE_STYLES):
        values = existing["count_distributions"][group]
        CA.ecdf(a, np.log1p(values), color=S.C["ink"], ls=ls, lw=1.15, label=f"{name}; n={len(values)}")
    a.set_xticks(np.log1p([0, 1, 10, 100, 1000]), ["0", "1", "10", "100", "1000"])
    a.set_ylim(0, 1.03)
    a.set_ylabel("Donor fraction")
    a.set_xlabel("Assigned nuclei per donor")
    # The key sits directly under its own axis label; no empty plot region is wide enough
    # for line samples without covering a curve.
    stage_key(fig, 0.30, 3.06, 3.2, 0.40, [
        Line2D([], [], color=S.C["ink"], ls=ls, lw=1.15, label=f"{name}; n={len(existing['count_distributions'][g])}")
        for g, name, ls in zip(CA.SOURCE_GROUPS, CA.SOURCE_LABELS, CA.SOURCE_STYLES)], ncol=2,
        fontsize=7.9, handlelength=2.3)
    S.grid(a)

    # B: former Figure 3E, SST/NOS1 by input source coloured by NPY, in a 2 x 2 grid.
    letter(fig, "B", 3.62, 0.14)
    profiles = existing["source_marker_observations"]
    maxxy = max(max(profiles[s][key]) for s in CA.SOURCE_GROUPS for key in ("SST", "NOS1"))
    maxc = max(max(profiles[s]["NPY"]) for s in CA.SOURCE_GROUPS)
    cells = [(4.25, 0.62), (5.72, 0.62), (4.25, 2.38)]
    for i, ((group, name), (x, y)) in enumerate(zip(zip(CA.SOURCE_GROUPS, CA.SOURCE_LABELS), cells)):
        part = profiles[group]
        e = S.place(fig, x, y, 1.02, 1.02)
        points = e.scatter(part["SST"], part["NOS1"], c=part["NPY"], cmap=cmap, vmin=0, vmax=maxc, s=8,
                           alpha=0.85, edgecolors="#777", linewidth=0.15)
        e.set_xlim(-0.08, maxxy + 0.08)
        e.set_ylim(-0.08, maxxy + 0.08)
        e.set_xticks([0, 2, 4])
        e.set_yticks([0, 2, 4])
        e.text(0, 1.06, f"{name} · n={part['n']}", transform=e.transAxes, fontsize=7.9, va="bottom")
        if i != 1:
            e.set_ylabel("NOS1 expression", fontstyle="italic")
        e.set_xlabel("SST expression", fontstyle="italic")
        S.grid(e)
    cb = fig.colorbar(points, cax=S.place(fig, 5.92, 2.38, 0.10, 1.02))
    cb.set_ticks([0, maxc], labels=["0", f"{maxc:.2f}"])
    cb.set_label("NPY expression", fontsize=8, fontstyle="italic", labelpad=3)

    # C: former S2B, native neuronal fraction of every mapped population in both resources.
    letter(fig, "C", 0.12, 3.98)
    records = selected["native_all_population_mixtures"]["records"]
    by_cell = {}
    for r in records:
        if not r.get("missing"):
            by_cell.setdefault(r["cell_type"], []).append(r)
    profile = S.place(fig, 1.92, 4.42, 1.42, 3.05)
    names = list(by_cell)
    neuronal = []
    for i, cell in enumerate(names):
        pair = by_cell[cell]
        positions = [i - 0.10 if r["component"] == "DLPFC" else i + 0.10 for r in pair]
        profile.plot([r["grouped_fractions"][0] for r in pair], positions, color=S.C["field"], lw=0.5)
        for r, pos in zip(pair, positions):
            profile.plot(r["grouped_fractions"][0], pos, "o" if r["component"] == "DLPFC" else "s", ms=3.5,
                         mfc="white" if r["component"] == "DLPFC" else S.cell_color(cell),
                         mec=S.cell_color(cell), mew=0.7)
            neuronal.append({"cell_type": cell, "component": r["component"],
                             "neuronal_fraction": r["grouped_fractions"][0], "n_cells": r["n_cells"]})
    profile.set_yticks(range(len(names)), [relabel(S.short(c)) for c in names])
    for t, cell in zip(profile.get_yticklabels(), names):
        t.set_color(S.C["ink"])  # class is carried by marker colour and the key; light label text is illegible
    profile.set_ylim(len(names) - 0.5, -0.5)
    profile.set_xlim(-0.04, 1.04)
    profile.set_xticks([0, 0.5, 1])
    profile.set_xlabel("Native neuronal fraction")
    S.grid(profile, "x")
    stage_key(fig, 0.30, 7.90, 3.3, 0.55, [
        Line2D([], [], marker="o", lw=0, mfc="white", color=S.C["ink"], markersize=4, label="DLPFC resource"),
        Line2D([], [], marker="s", lw=0, color=S.C["ink"], markersize=4, label="Multiregion resource"),
        Patch(facecolor=S.C["lead"], edgecolor=S.C["field"], label=LABEL),
        Patch(facecolor=S.C["neuron"], edgecolor=S.C["field"], label="Other neurons"),
        Patch(facecolor=S.C["glia"], edgecolor=S.C["field"], label="Glia"),
        Patch(facecolor=S.C["other"], edgecolor=S.C["field"], label="Other groups"),
    ], ncol=3, fontsize=7.9, handlelength=1.2)

    # D: former S2D, SEA-AD marker-rank fractions of the mapped group by region.
    letter(fig, "D", 3.78, 3.98)
    markers = selected["all_ten_regional_markers"]
    matrix = np.asarray(markers["values"])
    assert matrix.shape == (10, 5)
    h = S.place(fig, 4.85, 4.42, 1.62, 2.30)
    im = h.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="none")
    h.set_yticks(range(10), [f"{region} · n={n}" for region, n in zip(markers["regions"],
                                                                    markers["n_focal_population_input"])])
    h.set_xticks(range(5), markers["markers"], rotation=35, ha="right", fontstyle="italic")
    S.heatmap_frame(h)
    cb = fig.colorbar(im, cax=S.place(fig, 6.62, 4.42, 0.10, 2.30))
    cb.set_ticks([0, 0.5, 1])
    cb.set_label("Donor fraction", fontsize=8, labelpad=3)
    PINS.update({str(Path(k).resolve()): v for k, v in RS.PINS.items()})
    display = {"A_count_distributions": existing["count_distributions"],
               "B_source_marker_observations": profiles,
               "C_native_neuronal_fractions": neuronal,
               "D_marker_fractions": markers,
               "primary_source_verification": verification,
               "dropped_former_S2A": "Ternary coordinates repeat C's neuronal axis"}
    return deliver("supplementary2", fig, out, "figure_S1", PANELS["supplementary2"], display, extra={"scientific_family": "source_quality", "display_number": 1})


# --------------------------------------------------------------------------- S2 gene evidence
def supplementary_gene_evidence(out: Path):
    import reader_supplement_20261007 as RS
    import six_figure_support_20261006 as SF

    supplement = json.loads(pin(READER_SUPPLEMENT_DATA, READER_SUPPLEMENT_DATA_SHA256).read_text())
    selected = {k: supplement[k] for k in ("native_all_population_mixtures", "three_region_gene_estimates",
                                           "all_ten_regional_markers")}
    verification = RS.verify_primary_sources(selected)
    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    # A: the reviewed gene-method heatmap, drawn by its own function and re-placed.
    captured = {}
    original_finish = SF.finish
    SF.finish = lambda fig, *args, **kwargs: captured.update(fig=fig, args=args)
    try:
        SF.gene_methods()
    finally:
        SF.finish = original_finish
    plt.close(captured["fig"])
    values = np.asarray(SF.DISPLAY["six_support_S1"]["q_values"], dtype=float)
    pairs = [tuple(p) for p in SF.DISPLAY["six_support_S1"]["pairs"]]
    for relative, digest in SF.SOURCES.items():
        if relative.endswith(".csv"):
            pin(ROOT / relative, digest)
    fig = plt.figure(figsize=(7.25, 8.36))
    # Same values, transform, palette, outline and cross rules as six_figure_support.gene_methods,
    # drawn at a shorter row pitch so the second panel fits on the plate.
    image_values = np.full_like(values, np.nan)
    positive = np.isfinite(values) & (values > 0)
    image_values[positive] = -np.log10(values[positive])
    heat = S.place(fig, 3.30, 0.80, 2.95, 4.41)
    # Bilbao without its white end: the floor is pale grey, so the matrix edge stays visible.
    # Values, transform and the 0 to max scale are unchanged; only the colour lookup is.
    bilbao = S.sequential_palette()
    cmap = ListedColormap(bilbao.colors[int(0.08 * (len(bilbao.colors) - 1)):], name="bilbao_grey_floor")
    cmap.set_bad("white")  # unavailable q: white with a cross, distinct from the grey floor
    im = heat.imshow(image_values, cmap=cmap, vmin=0, vmax=float(np.nanmax(image_values)), aspect="auto")
    heat.set_yticks(range(len(pairs)), [rf"$\it{{{gene}}}$ · {S.short(population)}" for population, gene in pairs])
    heat.set_xticks(range(5), ["Partial\nassoc.", "Mediation", "Mean\ninteraction", "Quantile\ncontrast", "Consensus"])
    heat.xaxis.tick_top()
    for i in range(len(pairs)):
        for j in range(5):
            if values[i, j] == 0:
                heat.text(j, i, "0", ha="center", va="center", fontsize=8)
            elif not np.isfinite(values[i, j]):
                heat.text(j, i, "×", ha="center", va="center", fontsize=10, color=SF.contrasting_ink(cmap.get_bad()))
            elif values[i, j] < 0.1:
                edge = SF.contrasting_ink(cmap(im.norm(image_values[i, j])))
                heat.add_patch(Rectangle((j - 0.43, i - 0.43), 0.86, 0.86, fill=False, ec=edge, lw=0.8))
    for row in (6.5, 13.5):
        heat.axhline(row, color="white", lw=2)
    heat.axvline(3.5, color="white", lw=2)
    S.heatmap_frame(heat)
    fig.colorbar(im, cax=S.place(fig, 6.53, 0.80, 0.12, 4.41)).set_label("−log10 Storey q")
    letter(fig, "A", 0.12, 0.14)
    zeros = int(np.sum(values == 0))
    key = "Outline: q<0.10 · ×: method q unavailable"
    if zeros:
        key += " · 0: recorded q of zero"
    figtext(fig, 0.62, 5.40, key, fontsize=8)

    # B: former S2C, unpooled ROSMAP and SEA-AD interaction estimates.
    letter(fig, "B", 0.12, 6.04)
    b = S.place(fig, 1.24, 6.42, 2.40, 1.40)
    keys = [("MGE interneuron", "SHISA6"), ("Deep-layer corticothalamic and 6b", "HES4"), ("CGE interneuron", "GRM8")]
    styles = [("ROSMAP", "#222222", "o"), ("DFC", S.C["model"], "s"), ("MTG", "#E69F00", "^"), ("MEC", "#7B3294", "D")]
    rows = selected["three_region_gene_estimates"]["records"]
    assert len(rows) == 12
    drawn = []
    for i, k in enumerate(keys):
        for j, (cohort, colour, marker) in enumerate(styles):
            row = next(r for r in rows if (r["cell_type"], r["gene"], r["cohort"]) == (*k, cohort))
            beta, se = row["beta"], row["standard_error"]
            y = i + (j - 1.5) * 0.17
            b.plot([beta - se, beta + se], [y, y], c=colour, lw=1)
            b.plot(beta, y, marker, c=colour, ms=4.4)
            drawn.append(row)
    b.axvline(0, c="#aaa", lw=0.7)
    b.set_yticks(range(3), [r"$\it{SHISA6}$ / MGE", r"$\it{HES4}$ / CT–6b", r"$\it{GRM8}$ / CGE"])
    b.set_ylim(2.55, -0.55)
    b.set_xticks([-0.2, 0, 0.2, 0.4])
    b.set_xlabel("Standardized interaction β")
    S.grid(b, "x")
    stage_key(fig, 4.02, 6.50, 2.2, 0.9, [Line2D([], [], color=c, marker=m, lw=1, label=name)
                                         for name, c, m in styles], ncol=1, fontsize=8)
    PINS.update({str(Path(k).resolve()): v for k, v in RS.PINS.items()})
    display = {"A_q_values": SF.DISPLAY["six_support_S1"], "A_zero_q_cells": zeros,
               "B_unpooled_estimates": drawn, "primary_source_verification": verification}
    return deliver("supplementary4", fig, out, "figure_S2", PANELS["supplementary4"], display, extra={"scientific_family": "gene_methods", "display_number": 2})


# --------------------------------------------------------------------------- S3
def supplementary_attribution(out: Path):
    import biological_story_views as V
    import build_portfolio as B
    import empirical_views as E

    B.INPUTS.clear()
    V.B = B
    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    captured = {}
    original_finish = V.finish
    V.finish = lambda fig, number, caption, panels, sources, family=None: captured.update(
        fig=fig, sources=sources, family=family)
    try:
        V.attribution_support()
    finally:
        V.finish = original_finish
    fig = captured["fig"]
    for axis in fig.axes:
        B.model_names(axis)
        B.compact_counts(axis)
    a, b = fig.axes[0], fig.axes[1]
    a.set_xticks(a.get_xticks(), ["Zero-expression\nreference", "Training-mean\nreference with\n√ rescaling"],
                 fontsize=8.2)
    b.set_xlabel("Mean gene–latent ρ, nonzero donors", fontsize=8.5)
    removed = [t for t in b.texts if t.get_text() == "Nonzero donor support"]
    assert len(removed) == 1
    removed[0].remove()
    renamed = 0
    for axis in fig.axes:
        for t in axis.texts:
            new = relabel(t.get_text())
            if new != t.get_text():
                t.set_text(new)
                renamed += 1
        labels = [t.get_text() for t in axis.get_yticklabels()]
        if any(relabel(x) != x for x in labels):
            weights = [t.get_fontweight() for t in axis.get_yticklabels()]
            axis.set_yticks(axis.get_yticks(), [relabel(x) for x in labels])
            for t, w in zip(axis.get_yticklabels(), weights):
                t.set_fontweight(w)
                t.set_color(S.C["ink"])
            renamed += 1
        legend = axis.get_legend()
        if legend is not None:
            for t in legend.get_texts():
                if relabel(t.get_text()) != t.get_text():
                    t.set_text(relabel(t.get_text()))
                    renamed += 1
        texts = [t for t in axis.texts]
        for t in texts:
            if t.get_text() in {"Zero reference", "Donor mean + √rescale"}:
                t.set_text({"Zero reference": "Zero-expression reference",
                            "Donor mean + √rescale": "Training mean, √ rescaling"}[t.get_text()])
                renamed += 1
    assert renamed >= 3, renamed
    targets = [t for t in a.texts if t.get_text() == "3 targets"]
    assert len(targets) == 1
    targets[0].remove()
    a.set_xlabel("Attribution reference", fontsize=9)
    # C: colour bar at the outer right, so the heatmap rows run straight into the summary column.
    width, height = fig.get_size_inches()
    heat = next(axis for axis in fig.axes if axis.images)
    mean = next(axis for axis in fig.axes if axis.get_xlabel().startswith("Mean order"))
    bar = next(axis for axis in fig.axes if abs(axis.get_position().x0 * width - 5.31) < 0.02)
    for axis, (x, y, w, h) in ((heat, (2.03, 4.08, 3.10, 3.40)), (mean, (5.17, 4.08, 0.88, 3.40)),
                               (bar, (6.45, 4.08, 0.09, 3.40))):
        axis.set_position([x / width, 1 - (y + h) / height, w / width, h / height])
    mean.set_xticks([-0.01, 0.02], ["−0.01", "0.02"])  # the drawn zero line marks 0; three labels crowd 0.88 in
    for relative, digest in B.INPUTS.items():
        pin(ROOT / relative, digest)
    for relative in captured["sources"]:
        pin(ROOT / relative)
    visible = [t.get_text() for axis in fig.axes for t in S.drawn_texts(axis)]
    assert not any(old in " ".join(visible) for old in ("Focal mapped group", "Nonzero donor support"))
    display = {"sources": captured["sources"], "label_changes": {
        "A_ticks": ["Zero-expression reference", "Training-mean reference with √ rescaling"],
        "A_key": ["Zero-expression reference", "Training mean, √ rescaling"],
        "B_xlabel": "Mean gene–latent ρ, nonzero donors (floating 'Nonzero donor support' removed)",
        "A_xlabel": "Attribution reference ('3 targets' text removed; the key's three-target mean line remains)",
        "C_layout": "Colour bar moved to the outer right; summary column abuts the heatmap; ticks −0.01/0.02 with the zero line drawn",
        "mapped_population": LABEL}, "values": "Unchanged artists from biological_story_views.attribution_support"}
    return deliver("supplementary3", fig, out, "figure_S3", PANELS["supplementary3"], display, extra={"scientific_family": "attribution_reference", "display_number": 3})


# --------------------------------------------------------------------------- S4
def supplementary_inputs(out: Path):
    import biological_story_views as V
    import build_portfolio as B

    B.INPUTS.clear()
    V.B = B
    cells, queries, platforms, pvals, _real, _gains, attention_paths = V.attention_arrays()
    function_rows = B.integration_rows(True)
    roster_path = "outputs/canonical/interpretability/loco_reporting_table.json"
    roster = B.load(roster_path)["per_cell_type"]
    selected = [r["cell_type"] for r in roster if r["median_cells"] > 0]
    assert len(selected) == 16 and queries.shape == (31, 2, 4, 5, 2) and pvals.shape == (5, 4, 5, 2)
    indices = [cells.index(cell) for cell in selected]
    # The saved summaries: mean over five matched folds within each technical run, then real minus shuffled.
    query = queries.mean(axis=3)[..., 0] - queries.mean(axis=3)[..., 1]
    population = query[indices]                     # 16 populations x 2 operations x 4 runs
    assay = pvals.mean(axis=2)[..., 0] - pvals.mean(axis=2)[..., 1]   # 5 assays x 4 runs
    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    fig = plt.figure(figsize=(7.25, 8.70))

    # A: unchanged functional contrasts.
    a = S.place(fig, 2.50, 0.62, 4.32, 2.00)
    concise = ["Added blood features", "Added brain-protein features", "Blood adjusts encoder",
               "Brain-protein adjusts encoder", "Compressed assay inputs", "Paired-donor alignment",
               "Full-panel assay inputs", "Positive control"]
    # Shape names the added measurement: circle blood, square brain protein, diamond the
    # positive control. The source rows drew brain-protein encoder adjustment as a circle,
    # so shapes follow the row's input here; values and intervals are the source rows'.
    shapes = ["o", "s", "o", "s", "o", "o", "o", "D"]
    sources = ["Blood columns", "SRM columns", "Blood conditioning", "SRM conditioning", "Platform tokens",
               "Alignment", "Full-panel tokens", "Outcome-bearing token control"]
    assert len(function_rows) == len(concise)
    for i, (row, name, shape, source) in enumerate(zip(function_rows, concise, shapes, sources)):
        _old, estimate, ci, color, marker = row
        assert _old.startswith(source), (_old, source)
        y = len(function_rows) - i - 1
        a.plot(ci, [y, y], color=color, lw=1)
        a.plot(estimate, y, shape, color=color, ms=3.8)
    a.set_yticks(range(len(concise)), concise[::-1])
    a.axvline(0, color=S.C["field"], lw=0.7)
    a.set_xlabel("Raw-cognition ∆R²")
    S.grid(a, "x")
    a.legend(handles=[Line2D([], [], marker="o", lw=0, color=S.C["ink"], markersize=4, label="Blood"),
                      Line2D([], [], marker="s", lw=0, color=S.C["ink"], markersize=4, label="Brain protein"),
                      Line2D([], [], marker="D", lw=0, color=S.C["field"], markersize=4, label="Positive control")],
             loc="upper right", frameon=False, fontsize=8, handletextpad=0.3, borderaxespad=0.3)
    letter(fig, "A", 0.16, 0.14)

    # B: per population and operation, four technical-run points and their mean.
    letter(fig, "B", 0.16, 3.22)
    bound = float(np.max(np.abs(population))) * 1.08
    names = [relabel(S.short(cell)) for cell in selected]
    b_axes = []
    for k, operation in enumerate(("Gene / communication", "Nucleus")):
        ax = S.place(fig, 1.95 + k * 2.42, 3.66, 2.12, 2.84)
        for i in range(16):
            ax.scatter(population[i, k], np.full(4, i), s=10, color=GREY, zorder=2)
            ax.plot(population[i, k].mean(), i, "|", color=S.C["ink"], ms=7, mew=1.15, zorder=3)
        ax.axvline(0, color=S.C["field"], lw=0.7)
        ax.set_xlim(-bound, bound)
        ax.set_ylim(15.55, -0.55)
        ax.set_yticks(range(16), names if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Real − shuffled attention")
        ax.text(0.5, 1.03, operation, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        S.grid(ax, "x")
        b_axes.append(ax)

    # C: per assay key, four technical-run points and their mean.
    letter(fig, "C", 0.16, 7.02)
    c = S.place(fig, 1.95, 7.36, 2.12, 0.90)
    platform_names = {"metabolon": "Serum metabolites", "baker": "Serum lipids", "leiden": "Serum oxylipins",
                      "somascan": "Plasma proteins", "monocyte": "Monocyte RNA"}
    limit = float(np.max(np.abs(assay))) * 1.1
    for i in range(5):
        c.scatter(assay[i], np.full(4, i), s=10, color=GREY, zorder=2)
        c.plot(assay[i].mean(), i, "|", color=S.C["ink"], ms=7, mew=1.15, zorder=3)
    c.axvline(0, color=S.C["field"], lw=0.7)
    c.set_xlim(-limit, limit)
    c.set_ylim(4.5, -0.5)
    c.set_yticks(range(5), [platform_names[p] for p in platforms])
    c.tick_params(axis="y", length=0)
    c.set_xlabel("Real − shuffled attention")
    S.grid(c, "x")
    stage_key(fig, 4.55, 7.40, 2.5, 0.42, [
        Line2D([], [], marker="o", lw=0, color=GREY, markersize=4, label="Technical run (5-fold mean)"),
        Line2D([], [], marker="|", lw=0, color=S.C["ink"], markersize=7, mew=1.15, label="Mean of four runs"),
    ], fontsize=8)
    for relative, digest in B.INPUTS.items():
        pin(ROOT / relative, digest)
    for relative in attention_paths + [roster_path]:
        pin(ROOT / relative)
    display = {"A_functional_rows": function_rows, "A_row_labels": concise, "A_shapes": shapes, "B_populations": selected,
               "B_operations": ["gene/communication", "nucleus"],
               "B_real_minus_shuffled_by_run": population, "B_mean_of_four_runs": population.mean(axis=2),
               "C_platforms": platforms, "C_real_minus_shuffled_by_run": assay,
               "C_mean_of_four_runs": assay.mean(axis=1),
               "run_seeds": [42, 21, 67, 2000],
               "aggregation": "Original mean over five matched folds within each run, real minus shuffled; black mark is the arithmetic mean of the four run values"}
    return deliver("supplementary8", fig, out, "figure_S4", PANELS["supplementary8"], display, extra={"scientific_family": "input_controls", "display_number": 4})


# --------------------------------------------------------------------------- S6
def supplementary_clinical(out: Path):
    import biological_story_views as V
    import build_portfolio as B
    import temporal_blood_support_20261007 as T

    bundle = (ROOT / "outputs/canonical/manuscript_figures/framework_display/"
              "reader_revision_20261007/temporal_s6").resolve()
    base = (ROOT / "outputs/canonical/manuscript_figures/framework_display/"
            "reader_revision_20261007/base_sources.json").resolve()
    data, manifest = T.load_bundle(bundle, base)
    pin(bundle / "bundle_manifest.json", T.BUNDLE_SHA256)
    for relative, digest in manifest["files"].items():
        pin(bundle / relative, digest)
    pin(base, T.BASE_MANIFEST_SHA256)
    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    captured = {}
    reads = {}

    def portable_loader(relative):
        entry = manifest["source_map"].get(relative)
        if entry is None:
            raise ValueError(f"Unapproved scientific source requested by S6: {relative}")
        path = bundle / entry["portable_file"]
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Portable S6 source changed: {relative}")
        reads[str(path.resolve())] = entry["sha256"]
        return json.loads(path.read_text())

    def draw_blood(axis):  # identical to the reviewed S6A drawing
        for y, row in zip((1, 0), data["A"]):
            axis.plot(row["five_original_fold_correlations"], np.full(5, y), "o", color=S.C["field"], ms=4.2,
                      alpha=0.8, linestyle="none", zorder=2)
            axis.plot(row["weighted_Fisher_rho"], y, "D", color=S.C["assay"], ms=6, markeredgecolor="white",
                      markeredgewidth=0.5, zorder=3)
        display_labels = {"stacked_346": "Combined blood score"}
        # Permutation p values are reported in the caption, not on the tick labels.
        axis.set_yticks([1, 0], [f"{display_labels.get(row['arm'], row['label'])}\nn={row['n']}" for row in data["A"]])
        axis.set_xlim(-0.12, 0.42)
        axis.set_ylim(-0.55, 1.55)
        axis.set_xlabel("Blood score–historical decline ρ")
        axis.axvline(0, color=S.C["field"], lw=0.7)
        S.grid(axis, "x")

    originals = B.load, B.matched_auc, V.finish, V.B
    try:
        B.load, B.matched_auc, V.B = portable_loader, draw_blood, B
        V.finish = lambda fig, number, caption, panels, sources, family=None: captured.update(fig=fig)
        V.clinical_support()
    finally:
        B.load, B.matched_auc, V.finish, V.B = originals
    fig = captured["fig"]
    for axis in fig.axes:
        B.model_names(axis)
        B.compact_counts(axis)
    fig.delaxes(fig.axes[1])  # the archival A key, as in the reviewed S6 renderer
    V.key(fig, 0.83, 2.82, 6.03, [
        Line2D([], [], color=S.C["field"], marker="o", linestyle="none", markersize=4.2, label="Within-fold correlation"),
        Line2D([], [], color=S.C["assay"], marker="D", linestyle="none", markersize=6, label="Weighted Fisher mean")],
        ncol=2)
    # C: markers only. The four analysis conditions are categories, so no line joins them;
    # the two assays sit at small fixed horizontal offsets so neither hides the other.
    c = next(axis for axis in fig.axes if axis.get_ylabel() == "Held-out resilience r")
    series = []
    for line in list(c.lines):
        x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
        series.append({"marker": line.get_marker(), "x": x.tolist(), "r": y.tolist()})
        line.remove()
    assert [s["marker"] for s in series] == ["o", "s"]
    for s, dx in zip(series, (-0.07, 0.07)):
        c.plot(np.asarray(s["x"]) + dx, s["r"], s["marker"], color=S.C["assay"], ms=4.6, linestyle="none",
               mfc=S.C["assay"] if s["marker"] == "o" else "white", mew=0.9)
    c.set_xlim(-0.4, 3.4)
    c.set_xticks(range(4), ["Cognitive assessment", "Panel only", "Combined inputs", "Panel added to cognition"])
    low = min(min(x["r"]) for x in series)
    high = max(max(x["r"]) for x in series)
    c.set_ylim(low - 0.04, high + 0.04)  # room for markers at the extremes; no data excluded
    key_axis = next(axis for axis in fig.axes if axis.get_position().y1 < c.get_position().y0
                    and not axis.lines == [] and any(l.get_marker() == "s" for l in axis.lines)
                    and not axis.get_xticks().size)
    fig.delaxes(key_axis)
    V.key(fig, 0.84, 8.13, 6, [
        Line2D([], [], color=S.C["assay"], marker="o", linestyle="none", markersize=4.6, label="Serum; n=186"),
        Line2D([], [], color=S.C["assay"], marker="s", mfc="white", linestyle="none", markersize=4.6,
               label="Brain SRM; n=333")], ncol=2)
    PINS.update(reads)
    display = {"A": data["A"], "B": data["B"], "C": data["C"], "C_drawn_series": series,
               "C_display_change": "Connecting lines removed; serum and SRM offset by -0.07/+0.07 on the categorical axis"}
    return deliver("supplementary7", fig, out, "figure_S6", PANELS["supplementary7"], display, extra={"scientific_family": "clinical_reference", "display_number": 6})


ROUTES = {
    "figure2": figure2, "figure3": figure3, "figure5": figure5, "figure6": figure6,
    "supplementary2": supplementary_identity, "supplementary4": supplementary_gene_evidence,
    "supplementary3": supplementary_attribution, "supplementary8": supplementary_inputs,
    "supplementary7": supplementary_clinical,
}
PANELS = {
    'figure2': {'A': 'Population-expression removal accuracy loss; five technical runs and mean (unchanged)', 'B': '21 scaled expression x pathology coefficients with original robust 95% intervals (unchanged)', 'C': 'SHISA6/MGE observations and restored mean-model curves (unchanged)', 'D': "Former E: HES4 standardized residual-product scores across B's seven populations"},
    'figure3': {'A': 'PsychAD raw -CDR ensemble scores by observed rating (unchanged)', 'B': 'PsychAD adjusted -CDR ensemble scores (unchanged)', 'C': 'Twenty frozen-model PsychAD Spearman readings and four recorded five-model ensembles', 'D': 'Former C: fifty SEA-AD regional readings and five-model means'},
    'figure5': {'A': '31 populations x 136 donors same-minus-other profile correlation (label renamed)', 'B': 'Monocyte-microglia and oligodendrocyte-microglia ECDFs (unchanged)', 'C': '67 proteins serum prediction vs adjusted-cognition association (unchanged)', 'D': '487 brain VGF observations (unchanged)'},
    'figure6': {'A': 'Former C: earlier cognition and endpoint-adjusted correlations by lag', 'B': 'Former D: serum-cognition correlation by draw-interval third', 'C': 'Former E: two post-draw evaluations', 'D': 'Former A: 468 rate predictions with ordinate fitted to the predictions', 'E': 'Former B: fold/run R2 and Spearman readings with two-run summaries'},
    'supplementary2': {'A': 'Former Figure 3D: assigned-nucleus ECDFs in 516 ROSMAP donors by input source', 'B': "Former Figure 3E: 437 carrying donors' SST/NOS1/NPY population-average profiles by source", 'C': 'Former S2B: native neuronal fraction for 16 populations in two ROSMAP resources', 'D': 'Former S2D: SEA-AD marker-rank fractions across ten regions'},
    'supplementary4': {'A': 'Former S1: method-specific and consensus Storey q for 21 focal gene/population pairs', 'B': 'Former S2C: unpooled interaction estimates +/-1 robust SE in ROSMAP and three SEA-AD regions'},
    'supplementary3': {'A': 'IG-expression coupling by attribution reference (labels plain)', 'B': 'Planted-signal recovery (axis-integrated support label)', 'C': 'Regional population-order contributions (renamed mapped group)'},
    'supplementary8': {'A': 'Functional input contrasts (unchanged)', 'B': '16 population query positions x 2 operations: four run points and mean', 'C': '5 assay keys: four run points and mean'},
    'supplementary7': {'A': 'Blood-score/historical-decline correspondence (unchanged)', 'B': 'Paired earlier-assessment folds (unchanged)', 'C': 'Four prediction arms per assay, markers only'},
}
CAPTIONS_PATH = HERE / "reader_revision_captions_20261008.json"
CAPTIONS = json.loads(CAPTIONS_PATH.read_text()) if CAPTIONS_PATH.exists() else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=sorted(ROUTES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out == CANONICAL or CANONICAL in out.parents or (ROOT / "docs/manuscript").resolve() in (out, *out.parents):
        raise ValueError("Stage revision plates outside canonical figures and the manuscript folder")
    if set(CAPTIONS) != set(ROUTES):
        raise ValueError("Every staged route needs a draft caption")
    pin(CAPTIONS_PATH)
    pin(__file__)
    record = ROUTES[args.route](out)
    print(json.dumps({k: record[k] for k in ("route", "stem", "caption_words", "minimum_word_font_pt")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
