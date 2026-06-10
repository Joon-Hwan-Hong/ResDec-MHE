"""Manuscript Figure 1: predictive performance (both predictors).

Two-panel figure read entirely from existing canonical outputs (no model or
analysis recompute):

  1A (benchmark forest)
      Horizontal bars with std whiskers of R-squared across the 22 external
      baselines plus the canonical ResDec-MHE model on the GLOBAL cognition
      target, sorted descending. ResDec-MHE is drawn in the accent color (it
      is the paper's own method, not a cell type or gene). ResDec-MHE (0.444)
      and TabPFN-2.6 (0.399) are annotated.

  1B (predict cognition vs predict resilience)
      Two predictor groups: ResDec-MHE on the GLOBAL cognition target
      (R-squared 0.444) and on the RESIDUAL (cognitive-resilience) target
      (stacked R-squared 0.280), each paired with its TabPFN base, with each
      predictor's N=50 full-pipeline permutation null shown as a shaded band
      (null mean plus or minus std) plus its z and empirical p = 1/51. This
      makes the 0.444 to 0.280 drop and both nulls visible together.

Inputs (read-only):
  outputs/canonical/interpretability/paper_baseline_table.csv
  outputs/canonical/permutation_test_n50_full/permutation_summary.json
  outputs/canonical/cogn_residual/gpath_only/p5_rf_stacked_vs_canonical_summary.json
  outputs/canonical/cogn_residual/gpath_only/permutation_test_n50_stacked/permutation_summary.json

Output:
  outputs/canonical/manuscript_figures/fig1_performance.{png,pdf}

Style: src/visualization/theme.py (apply_theme + save_fig at 600 DPI,
BASELINE_COLORS). No em dashes or en dashes in any rendered text; hyphens
only in compound words. No cell-type or gene highlight (entities here are
methods). pathlib for all paths.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.visualization.theme import (  # noqa: E402
    apply_theme,
    baseline_color,
    fmt_axes,
    save_fig,
)

# ---------------------------------------------------------------------------
# Paths (all read-only inputs; one output stem)
# ---------------------------------------------------------------------------

_BASELINE_CSV = _ROOT / "outputs/canonical/interpretability/paper_baseline_table.csv"
_GLOBAL_NULL = (
    _ROOT / "outputs/canonical/permutation_test_n50_full/permutation_summary.json"
)
_RESIDUAL_BASE = (
    _ROOT / "outputs/canonical/cogn_residual/gpath_only"
    / "p5_rf_stacked_vs_canonical_summary.json"
)
_RESIDUAL_NULL = (
    _ROOT / "outputs/canonical/cogn_residual/gpath_only"
    / "permutation_test_n50_stacked/permutation_summary.json"
)
_OUT_STEM = _ROOT / "outputs/canonical/manuscript_figures/fig1_performance"

# Canonical ResDec-MHE row identifier in the baseline table.
_CANONICAL_MODEL_ID = "p5_canonical_seed42"

# Our-method variant / ablation rows to EXCLUDE from the benchmark forest.
# The forest shows external baselines plus the single canonical ResDec-MHE row;
# every other "ResDec-MHE ..." or "Ablation: ..." row is an architecture
# variant, not a baseline, and the legacy "Current encoder alone" reference
# carries no per-fold std.
_EXCLUDE_MODEL_IDS = frozenset(
    {
        "p5_filmwired_5fold_seed42",     # FiLM with real metadata
        "p5_phase3_1stage_with_tabm",    # DiffAttn
        "p5_phase3_2stage",              # n_stages=2
        "p5_phase3_3stage",              # n_stages=3
        "p5_ablation_no_tabpfn",         # no TabPFN residual
        "p5_ablation_k1",                # k_tabm=1
        "p5_ablation_no_hyper_conn",     # no HyperConn
        "p5_ablation_no_film",           # no FiLM
        "p5_ablation_no_aug_u_n2",       # no aug-U n=2
        "p5_ablation_topk_1000",         # top-k=1000
        "p5_ablation_topk_4000",         # top-k=4000
        "p5_ablation_zscore",            # per-feature z-score
        "current_encoder_alone",         # legacy reference, no per-fold std
    }
)

# Accent color for the paper's own model (theme tab10 blue) and the primary
# baseline color for TabPFN (theme tab10 red). Both come from theme.py so
# identity is consistent across the manuscript figure set.
_ACCENT = baseline_color("ResDec-MHE")          # "#1f77b4"
_TABPFN_COLOR = baseline_color("TabPFN-2.6")     # "#d62728"
_NEUTRAL = "#9e9e9e"                             # external baselines (forest)
_NULL_BAND = "#bdbdbd"                           # permutation-null band fill


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _clean_display_name(model_id: str, display_name: str) -> str:
    """Compact label for the canonical row; otherwise use the table name.

    The CSV labels the canonical model
    ``ResDec-MHE (canonical, p5_canonical_seed42)``; the run-id suffix is
    internal bookkeeping, so the forest shows the bare model name.
    """
    if model_id == _CANONICAL_MODEL_ID:
        return "ResDec-MHE"
    return display_name


def load_benchmark_rows() -> pd.DataFrame:
    """Return external baselines + canonical ResDec-MHE, sorted descending.

    Columns: ``label`` (display), ``r2_mean``, ``r2_std``, ``is_ours`` (True
    only for the canonical ResDec-MHE row). Excludes every architecture
    variant / ablation and the per-fold-less legacy reference.
    """
    df = pd.read_csv(_BASELINE_CSV)
    keep = df[~df["model"].isin(_EXCLUDE_MODEL_IDS)].copy()
    keep["label"] = [
        _clean_display_name(m, d)
        for m, d in zip(keep["model"], keep["display_name"])
    ]
    keep["is_ours"] = keep["model"] == _CANONICAL_MODEL_ID
    keep = keep.sort_values("r2_mean", ascending=False).reset_index(drop=True)
    return keep[["label", "r2_mean", "r2_std", "is_ours", "model"]]


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1))


# Manuscript anchor values for the predictor summary. The guard below reads each
# quantity back from the assembled summary dict (sourced from the named JSON /
# CSV) and asserts it is within tolerance of these hardcoded anchors, so an
# upstream regeneration that shifts a headline number is caught here rather than
# silently shipped into the figure. Each tolerance matches the precision of the
# anchor as quoted in the manuscript text.
_ANCHOR_GLOBAL_OURS_R2 = (0.4436, 2e-3)
_ANCHOR_GLOBAL_TABPFN_R2 = (0.3994, 2e-3)
_ANCHOR_RESID_OURS_R2 = (0.280, 3e-3)
_ANCHOR_RESID_TABPFN_R2 = (0.2493, 3e-3)
_ANCHOR_GLOBAL_Z = (9.30, 0.1)
_ANCHOR_RESID_Z = (8.24, 0.1)
_ANCHOR_EMPIRICAL_P = (0.019608, 1e-4)  # 1/51 for both N=50 nulls


def _guard_predictor_summary(summ: dict) -> None:
    """Assert each headline predictor number matches its manuscript anchor.

    Reads the value straight from the assembled summary dict and compares it to
    the hardcoded anchor within tolerance. Raises ValueError naming the
    offending quantity on any mismatch, so a regenerated source file that moved
    a headline number cannot silently ship a different figure.
    """
    glob = summ["global"]
    resid = summ["residual"]
    checks = [
        ("global ResDec-MHE R2 mean", glob["ours"][0], _ANCHOR_GLOBAL_OURS_R2),
        ("global TabPFN R2 mean", glob["tabpfn"][0], _ANCHOR_GLOBAL_TABPFN_R2),
        ("residual stacked ResDec-MHE R2 mean",
         resid["ours"][0], _ANCHOR_RESID_OURS_R2),
        ("residual TabPFN base R2 mean",
         resid["tabpfn"][0], _ANCHOR_RESID_TABPFN_R2),
        ("global null z", glob["z"], _ANCHOR_GLOBAL_Z),
        ("global null empirical p", glob["p"], _ANCHOR_EMPIRICAL_P),
        ("residual null z", resid["z"], _ANCHOR_RESID_Z),
        ("residual null empirical p", resid["p"], _ANCHOR_EMPIRICAL_P),
    ]
    for name, got, (anchor, atol) in checks:
        if not np.isclose(got, anchor, rtol=0.0, atol=atol):
            raise ValueError(
                f"{name} = {got!r} disagrees with manuscript anchor "
                f"{anchor} (atol {atol}); refusing to plot a different number"
            )


def load_predictor_summary() -> dict:
    """Assemble the global-vs-residual predictor comparison from source files.

    Returns a nested dict with, per predictor, the ResDec-MHE point estimate
    (mean R-squared, std), its TabPFN base (mean, std), and the permutation
    null (mean, std, z, empirical p). Every value is read or derived from the
    named JSON / CSV; nothing is hard-coded.
    """
    # --- Global predictor: canonical ResDec-MHE on raw cognition. -----------
    bench = pd.read_csv(_BASELINE_CSV)
    canon = bench.loc[bench["model"] == _CANONICAL_MODEL_ID].iloc[0]
    tabpfn = bench.loc[bench["model"] == "tabpfn_2_6_standalone"].iloc[0]
    global_null = json.loads(_GLOBAL_NULL.read_text())

    # --- Residual predictor: stacked ResDec-MHE residual model. -------------
    # ``stacked_avg_base`` is the ResDec-MHE residual model (its per-fold R2
    # equals best_vs_tabpfn_summary.json "ours"); ``tabpfn_only_base`` is the
    # TabPFN-on-residual base. Manuscript headline uses the stacked R2 = 0.280.
    resid_base = json.loads(_RESIDUAL_BASE.read_text())
    resid_ours_mean, resid_ours_std = _mean_std(resid_base["stacked_avg_base"])
    resid_tab_mean, resid_tab_std = _mean_std(resid_base["tabpfn_only_base"])
    resid_null = json.loads(_RESIDUAL_NULL.read_text())

    summ = {
        "global": {
            "title": "Global cognition",
            "ours": (float(canon["r2_mean"]), float(canon["r2_std"])),
            "tabpfn": (float(tabpfn["r2_mean"]), float(tabpfn["r2_std"])),
            "null_mean": float(global_null["null_mean"]),
            "null_std": float(global_null["null_std"]),
            "z": float(global_null["z_under_null"]),
            "p": float(global_null["p_value_one_sided"]),
        },
        "residual": {
            "title": "Cognitive resilience\n(residual cognition)",
            "ours": (resid_ours_mean, resid_ours_std),
            "tabpfn": (resid_tab_mean, resid_tab_std),
            "null_mean": float(resid_null["null_mean"]),
            "null_std": float(resid_null["null_std"]),
            "z": float(resid_null["z_under_null"]),
            "p": float(resid_null["p_value_one_sided"]),
        },
    }
    _guard_predictor_summary(summ)
    return summ


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def _fmt_p_as_fraction(p: float) -> str:
    """Render an empirical p-value as the exact 1/(N+1) fraction it encodes.

    The N=50 permutation nulls report p = 1/51 = 0.0196 (no null exceeds the
    real statistic). Showing the fraction is clearer than the rounded decimal.
    """
    inv = 1.0 / p
    n = int(round(inv))
    if abs(inv - n) < 1e-6:
        return f"1/{n}"
    return f"{p:.3g}"


def render_forest(ax, rows: pd.DataFrame) -> None:
    """Horizontal R-squared bars (descending) with std whiskers (panel 1A)."""
    n = len(rows)
    # Row 0 at the TOP: descending order reads top-to-bottom.
    y = np.arange(n)[::-1]

    colors = [_ACCENT if ours else _NEUTRAL for ours in rows["is_ours"]]
    ax.barh(
        y,
        rows["r2_mean"].to_numpy(),
        xerr=rows["r2_std"].to_numpy(),
        color=colors,
        edgecolor="white",
        linewidth=0.4,
        height=0.74,
        error_kw=dict(ecolor="#444444", elinewidth=0.7, capsize=2.0,
                      capthick=0.7),
        zorder=3,
    )
    # Zero reference (several [C]-feature baselines sit at or below 0).
    ax.axvline(0.0, color="#777777", linewidth=0.7, linestyle="--", zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(rows["label"], fontsize=6)
    # Emphasize only the paper's own model label (legitimate: it is a method).
    for tick, ours in zip(ax.get_yticklabels(), rows["is_ours"]):
        if ours:
            tick.set_fontweight("bold")
            tick.set_color(_ACCENT)

    ax.set_xlabel("R-squared (5-fold mean)")
    ax.set_xlim(left=min(-0.12, float(rows["r2_mean"].min()) - 0.06),
                right=0.62)
    fmt_axes(ax, grid_major=True)
    ax.grid(axis="y", visible=False)

    # Annotate the two headline numbers next to their bars.
    lookup = {m: (r2, yi) for m, r2, yi in
              zip(rows["model"], rows["r2_mean"], y)}
    for model_id, color in (
        (_CANONICAL_MODEL_ID, _ACCENT),
        ("tabpfn_2_6_standalone", _TABPFN_COLOR),
    ):
        if model_id not in lookup:
            continue
        r2, yi = lookup[model_id]
        std = float(rows.loc[rows["model"] == model_id, "r2_std"].iloc[0])
        ax.annotate(
            f"{r2:.3f}",
            xy=(r2 + std, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="bold",
            color=color,
        )

    ax.set_title("Benchmark on global cognition", fontsize=9, pad=6)


def render_predictor_compare(ax, summ: dict) -> None:
    """Global vs residual predictor with both N=50 nulls (panel 1B).

    Per predictor group: two bars (ResDec-MHE, TabPFN base) with std whiskers,
    over a shaded permutation-null band (null mean plus or minus std) annotated
    with z and empirical p. The 0.444 to 0.280 drop is the cross-group story.
    """
    order = ["global", "residual"]
    group_centers = np.array([0.0, 1.0])
    bar_w = 0.30
    # Within a group: ResDec-MHE on the left, TabPFN base on the right.
    offsets = {"ours": -bar_w / 2 - 0.02, "tabpfn": bar_w / 2 + 0.02}

    band_half_width = 0.46  # how far each null band spans around its group

    ours_handle = None
    tab_handle = None
    for gi, key in enumerate(order):
        d = summ[key]
        cx = group_centers[gi]

        # Permutation-null band: null mean plus or minus std, behind the bars.
        lo = d["null_mean"] - d["null_std"]
        hi = d["null_mean"] + d["null_std"]
        ax.add_patch(
            plt.Rectangle(
                (cx - band_half_width, lo),
                2 * band_half_width,
                hi - lo,
                facecolor=_NULL_BAND,
                edgecolor="none",
                alpha=0.55,
                zorder=1,
            )
        )
        ax.hlines(
            d["null_mean"], cx - band_half_width, cx + band_half_width,
            color="#616161", linewidth=0.9, linestyle="--", zorder=2,
        )

        # ResDec-MHE bar.
        om, osd = d["ours"]
        b1 = ax.bar(
            cx + offsets["ours"], om, width=bar_w,
            yerr=osd, color=_ACCENT, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#333333", elinewidth=0.8, capsize=2.5,
                          capthick=0.8),
            zorder=3,
        )
        # TabPFN base bar.
        tm, tsd = d["tabpfn"]
        b2 = ax.bar(
            cx + offsets["tabpfn"], tm, width=bar_w,
            yerr=tsd, color=_TABPFN_COLOR, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#333333", elinewidth=0.8, capsize=2.5,
                          capthick=0.8),
            zorder=3,
        )
        if ours_handle is None:
            ours_handle, tab_handle = b1, b2

        # Value labels above each bar (above the whisker top).
        ax.annotate(
            f"{om:.3f}", xy=(cx + offsets["ours"], om + osd),
            xytext=(0, 2), textcoords="offset points",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold",
            color=_ACCENT,
        )
        ax.annotate(
            f"{tm:.3f}", xy=(cx + offsets["tabpfn"], tm + tsd),
            xytext=(0, 2), textcoords="offset points",
            ha="center", va="bottom", fontsize=6.5, color=_TABPFN_COLOR,
        )

        # Null annotation under the band.
        ax.annotate(
            f"null z = {d['z']:.2f}, p = {_fmt_p_as_fraction(d['p'])}",
            xy=(cx, lo), xytext=(0, -4), textcoords="offset points",
            ha="center", va="top", fontsize=6.0, color="#424242",
        )

    ax.axhline(0.0, color="#777777", linewidth=0.7, zorder=2)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([summ[k]["title"] for k in order], fontsize=7.5)
    ax.set_ylabel("R-squared (5-fold mean)")
    ax.set_xlim(-0.7, 1.7)
    # Headroom for value labels above (to ~0.55) and the null bands plus their
    # annotations below (deepest band bottom near -0.40, annotation under it).
    ax.set_ylim(-0.52, 0.66)
    fmt_axes(ax, grid_major=True)
    ax.grid(axis="x", visible=False)

    # Legend distinguishing the three rendered elements. Anchored at the top
    # center so it clears both groups' value labels (which sit on the bars
    # near R-squared 0.28 to 0.44) and the null bands below.
    null_proxy = plt.Line2D(
        [0], [0], color="#616161", linewidth=1.2, linestyle="--",
    )
    ax.legend(
        [ours_handle, tab_handle, null_proxy],
        ["ResDec-MHE", "TabPFN base", "permutation null (N=50)"],
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=1, fontsize=6.0, frameon=True, handlelength=1.6,
    )
    ax.set_title("Predict cognition vs predict resilience", fontsize=9, pad=6)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_figure() -> "plt.Figure":
    """Assemble the two-panel Figure 1 and return it (no file write)."""
    apply_theme("paper")
    rows = load_benchmark_rows()
    summ = load_predictor_summary()

    # 1A wide on the left, 1B compact on the right.
    fig = plt.figure(figsize=(11.0, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.32)
    ax_forest = fig.add_subplot(gs[0, 0])
    ax_compare = fig.add_subplot(gs[0, 1])

    render_forest(ax_forest, rows)
    render_predictor_compare(ax_compare, summ)

    # Panel tags.
    ax_forest.text(
        -0.10, 1.02, "A", transform=ax_forest.transAxes,
        fontsize=13, fontweight="bold", va="bottom", ha="right",
    )
    ax_compare.text(
        -0.16, 1.02, "B", transform=ax_compare.transAxes,
        fontsize=13, fontweight="bold", va="bottom", ha="right",
    )
    return fig


def main() -> int:
    fig = build_figure()
    out_dir = _OUT_STEM.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # save_fig (theme) writes PNG at 600 DPI and applies paper-axes cleanup.
    written = save_fig(fig, _OUT_STEM, dpi=600, formats=("png",))
    # The theme helper strips "pdf" from formats, so write the PDF explicitly
    # (Task 1 requires both png and pdf) at the same DPI.
    pdf_path = _OUT_STEM.with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight")
    written.append(pdf_path)
    plt.close(fig)

    for p in written:
        print(f"wrote {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
