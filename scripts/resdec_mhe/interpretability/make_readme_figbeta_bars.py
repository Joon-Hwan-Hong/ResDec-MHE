#!/usr/bin/env python
"""README Fig appendix beta: 12-panel unified bar-chart grid for the ResDec-MHE README.

Each panel = one interpretability method, showing the top-5 cell types as
horizontal bars. Bar length = the method's actual value (mean abs attribution /
W1 / MI / -Delta R^2 / count). Bar color = the deterministic per-CT color
shared with Fig 3 main; bars belonging to sparse CTs (zero_frac >= 0.20 in
``ct_coverage_full_cohort.json``) are hatched + faded so the reader can tell
"low-coverage signals" apart from "well-covered signals" at a glance.

This is the "backup style" for readers who want a clean ranking view rather
than the method-faithful Fig 3 main.

Panels (2 rows x 6 cols = 12 panels):

  Row 1: IG, GradientSHAP, SmoothGrad, AttnLRP, GMAR, GAF AF
  Row 2: GAF AGF, GAF GF, Wasserstein, CMI, LOCO, Consensus

For each panel:

  Method                | source / value formula
  --------------------- | ------------------------------------------------------
  IG                    | captum_ig/composite_attribution_summary.json::
                        |   top_genes_per_cell_type
                        |   value = mean of mean_abs_attribution over the top-K
  GradientSHAP          | captum_robustness/gradientshap_attribution_summary.json
                        |   value = mean of mean_abs_attribution over the top-K
  SmoothGrad            | captum_robustness/smoothgrad_attribution_summary.json
                        |   value = mean of mean_abs_attribution over the top-K
  AttnLRP               | attention_attribution/attention_attribution_summary.json::
                        |   attnlrp.rank_by_mean_importance, value = mean_importance
  GMAR                  | (same file).gmar.rank_by_mean_importance
  GAF AF                | (same file).gaf_af.rank_by_mean_importance
  GAF AGF               | (same file).gaf_agf.rank_by_mean_importance
  GAF GF                | (same file).gaf_gf.rank_by_mean_importance
  Wasserstein           | distributional_resilience/
                        |   wasserstein_per_celltype_pseudobulk.json::per_cell_type
                        |   value = wasserstein_per_gene_mean (sort descending)
  CMI                   | conditional_mi_per_celltype_raw_max.json::per_cell_type
                        |   value = conditional_mi_given_pathology (sort descending)
  LOCO                  | loco_zero_out/loco_per_celltype.json::per_cell_type
                        |   value = -delta_r2_vs_canonical (sort descending)
  Consensus             | count top-5 appearances across the rank-consensus
                        |   methods, which are fewer than the panels drawn

Coverage encoding (uses ``ct_coverage_full_cohort.json``):

  - well_covered (zero_frac < 0.20)  -> solid bar at full alpha
  - sparse       (zero_frac >= 0.20) -> hatched ('//') + reduced alpha (0.55)

Bar colors come from ``src.visualization.config.CELL_TYPE_COLORS`` (the same
deterministic per-CT dict used by Fig 3 main and other ResDec-MHE figures),
so a reader looking across all 12 panels can recognize CTs by hue.

Outputs
-------
  - figures/figbeta_bars.png  (~14 x 10 in at 600 dpi, target < 1.5 MB)
  - Verification: 12 method names + their top-5 CTs + values printed to stdout.

Usage
-----
  PYTHONPATH=<worktree-root> \\
    uv run python scripts/resdec_mhe/interpretability/make_readme_figbeta_bars.py
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path

# Pin PYTHONHASHSEED defensively so any matplotlib paths that touch dict
# iteration order remain bit-stable across reruns (mirrors fig3 main).
os.environ.setdefault("PYTHONHASHSEED", "42")

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.resilience_distributional import (  # noqa: E402
    load_wasserstein_summary,
)
from src.analysis.whole_model.method_registry import (
    METHOD_ORDER,
    RANK_CONSENSUS_METHODS,
    resolve_method_paths,
    score_attention,
    score_captum,
    score_cmi,
    score_loco,
    score_wasserstein,
)

# The per-method summary locations come from the shared registry, so this module
# cannot disagree with the consensus it is read beside about where a method lives.
_METHOD_PATHS = resolve_method_paths("rosmap")
from src.visualization.config import CELL_TYPE_COLORS, get_cell_type_color  # noqa: E402
from src.visualization.theme import (  # noqa: E402
    apply_theme,
    fmt_axes,
    save_fig,
)

logger = logging.getLogger(__name__)


# Panel order: 2 rows x 6 cols. Every method the registry displays gets a panel,
# and the derived consensus takes the last one.
PANEL_ORDER: tuple[str, ...] = (*METHOD_ORDER, "Consensus")

# The consensus panel counts appearances across the methods whose per-cell-type
# RANK is identifiable, which is a strict subset of the panels drawn. A method
# can therefore have its own panel here and cast no vote, and that is deliberate:
# a reader sees its ordering without an unidentifiable ordering entering a count.
CONSENSUS_METHODS: tuple[str, ...] = RANK_CONSENSUS_METHODS

# x-axis label per panel (varies by method).
X_AXIS_LABELS: dict[str, str] = {
    "IG":           "mean |attribution| (top-K)",
    "GradientSHAP": "mean |attribution| (top-K)",
    "SmoothGrad":   "mean |attribution| (top-K)",
    "AttnLRP":      "mean importance",
    "GMAR":         "mean importance",
    "GAF AF":       "mean importance",
    "GAF AGF":      "mean importance",
    "GAF GF":       "mean importance",
    "Wasserstein":  "W$_1$ per gene (mean)",
    "CMI":          "MI(g; y | pathology)",
    "LOCO":         r"$-\Delta R^2$",
    # Computed from the voting set rather than written as a literal, so the
    # denominator on the axis cannot disagree with the one used to count.
    "Consensus":    f"appearances (of {len(CONSENSUS_METHODS)})",
}


# -----------------------------------------------------------------------------
# Per-method (CT, value) extraction.
# -----------------------------------------------------------------------------
def _captum_ct_values(summary: dict) -> list[tuple[str, float]]:
    """Return [(ct, score), ...] in descending value order, under the registry's estimand.

    The score is the mean of ``mean_abs_attribution`` over each cell type's own
    retained top-K gene list. The same summary carries ``total_abs_attribution``,
    a SUM over the whole gene panel; the two rank cell types differently because
    each mean is taken over a different gene subset, so no common divisor cancels.
    """
    pairs = list(score_captum(summary).items())
    pairs.sort(key=lambda kv: -kv[1])
    return pairs


def _descending(scores: dict[str, float]) -> list[tuple[str, float]]:
    """A registry score map as [(ct, value), ...], largest first."""
    pairs = list(scores.items())
    pairs.sort(key=lambda kv: -kv[1])
    return pairs


def _attention_ct_values(method_block: dict, readout: str) -> list[tuple[str, float]]:
    """Return [(ct, mean_importance), ...] in descending value order."""
    return _descending(score_attention(method_block, readout))


def _wasserstein_ct_values(summary: dict) -> list[tuple[str, float]]:
    """Return [(ct, wasserstein_per_gene_mean), ...] in descending order."""
    return _descending(score_wasserstein(summary))


def _cmi_ct_values(summary: dict) -> list[tuple[str, float]]:
    """Return [(ct, conditional_mi_given_pathology), ...] in descending order."""
    return _descending(score_cmi(summary))


def _loco_ct_values(summary: dict) -> list[tuple[str, float]]:
    """Return [(ct, -delta_r2_vs_canonical), ...], largest first.

    LOCO's most load-bearing cell type has the most NEGATIVE delta, so the
    registry's sign flip makes a longer bar mean a larger drop in R-squared. A
    cell type whose removal RAISES R-squared therefore draws a bar to the left of
    zero, which is the honest rendering: taking the magnitude instead would draw
    it to the right and make an adversarial cell type look load-bearing.
    """
    return _descending(score_loco(summary))


# -----------------------------------------------------------------------------
# Loaders.
# -----------------------------------------------------------------------------
def load_method_top5(args: argparse.Namespace) -> dict[str, list[tuple[str, float]]]:
    """Load each method's top-5 (CT, value) pairs.

    Returns
    -------
    dict[str, list[tuple[str, float]]]
        ``{method_label: [(ct1, v1), ..., (ct5, v5)]}`` for every displayed
        method plus the derived ``"Consensus"`` panel, whose value is a count
        over the rank-consensus methods rather than over all panels.
    """
    top5: dict[str, list[tuple[str, float]]] = {}

    ig = json.loads(Path(args.captum_ig).read_text())
    top5["IG"] = _captum_ct_values(ig)[:5]

    gs = json.loads(Path(args.gradientshap).read_text())
    top5["GradientSHAP"] = _captum_ct_values(gs)[:5]

    sg = json.loads(Path(args.smoothgrad).read_text())
    top5["SmoothGrad"] = _captum_ct_values(sg)[:5]

    attn = json.loads(Path(args.attention).read_text())
    top5["AttnLRP"] = _attention_ct_values(attn, "attnlrp")[:5]
    top5["GMAR"]    = _attention_ct_values(attn, "gmar")[:5]
    top5["GAF AF"]  = _attention_ct_values(attn, "gaf_af")[:5]
    top5["GAF AGF"] = _attention_ct_values(attn, "gaf_agf")[:5]
    top5["GAF GF"]  = _attention_ct_values(attn, "gaf_gf")[:5]

    # A summary of this shape can be computed on raw pseudobulk expression or on an
    # attribution tensor; the two differ by orders of magnitude and rank cell types
    # differently, and only the provenance block distinguishes them, so the read goes
    # through the checking loader rather than bare json.
    wass = load_wasserstein_summary(args.wasserstein)
    top5["Wasserstein"] = _wasserstein_ct_values(wass)[:5]

    cmi = json.loads(Path(args.cmi).read_text())
    top5["CMI"] = _cmi_ct_values(cmi)[:5]

    loco = json.loads(Path(args.loco).read_text())
    top5["LOCO"] = _loco_ct_values(loco)[:5]

    top5["Consensus"] = consensus_from_method_top5(top5)

    return top5


def consensus_from_method_top5(
    top5: dict[str, list[tuple[str, float]]], *, n: int = 5,
) -> list[tuple[str, float]]:
    """Top-``n`` cell types by top-5 appearances across the VOTING methods.

    A method outside ``CONSENSUS_METHODS`` may be present in ``top5`` and still
    cast no vote: the figure displays more methods than it counts, so that a
    reader can see an ordering whose per-cell-type ranking is not identifiable
    without that ordering entering a published count.

    Ties are broken ALPHABETICALLY. ``Counter.most_common`` would resolve them by
    which method happened to be counted first, which lets the voting set's
    iteration order decide a drawn bar. Counts here are small integers over few
    methods, so a tie for the last slot is routine rather than exceptional.

    Counts are returned as floats for type uniformity with the other panels.
    """
    counter: Counter[str] = Counter()
    for method in CONSENSUS_METHODS:
        for cell_type, _ in top5[method]:
            counter[cell_type] += 1
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(ct, float(count)) for ct, count in ranked[:n]]


def load_coverage(coverage_path: Path) -> dict[str, dict]:
    """Load per-CT coverage info: ``{ct_name: {zero_frac, well_covered, ...}}``.

    Source: ``ct_coverage_full_cohort.json::per_ct``. The producer file
    pre-computes the boolean ``well_covered`` flag (= ``zero_frac <
    zero_frac_threshold``); we double-check against the threshold reported
    in the same JSON to keep this script self-contained.
    """
    payload = json.loads(coverage_path.read_text())
    threshold = float(payload.get("zero_frac_threshold", 0.20))
    per_ct = payload["per_ct"]
    out: dict[str, dict] = {}
    for ct, info in per_ct.items():
        zf = float(info["zero_frac"])
        out[ct] = {
            "zero_frac": zf,
            "well_covered": zf < threshold,
            "median_cells": int(info.get("median_cells", 0)),
        }
    return out


# -----------------------------------------------------------------------------
# Drawing.
# -----------------------------------------------------------------------------
def _format_value(value: float, method: str) -> str:
    """Produce a compact textual annotation for the bar tip."""
    if method == "Consensus":
        return f"{int(round(value))}/{len(CONSENSUS_METHODS)}"
    # Use 3 sig-figs scientific or fixed-point depending on magnitude.
    if value == 0.0:
        return "0"
    abs_v = abs(value)
    if abs_v >= 1e-2:
        return f"{value:.3f}"
    return f"{value:.2e}"


def _draw_method_panel(
    ax: plt.Axes,
    method: str,
    top5: list[tuple[str, float]],
    coverage: dict[str, dict],
) -> None:
    """Render a single method's top-5 horizontal bar chart.

    Bars are colored per-CT (via ``CELL_TYPE_COLORS``); bars whose CT is
    ``sparse`` (zero_frac >= 0.20) get a hatched fill at reduced alpha, so
    the reader can immediately tell which top-5 entries are driven by
    well-covered vs sparse cell types.
    """
    if not top5:
        # Defensive: if a method had < 5 entries, leave panel blank with title.
        ax.set_title(method, fontsize=9)
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", fontsize=8, color="#888888")
        ax.set_axis_off()
        return

    # Order so the highest-value bar is at the *top* of the panel (idiomatic
    # for ranked horizontal bar charts).
    cts = [t[0] for t in top5]
    values = [t[1] for t in top5]
    y_positions = np.arange(len(cts))[::-1]  # rank 1 at top

    for y, ct, v in zip(y_positions, cts, values):
        info = coverage.get(ct)
        well_covered = bool(info["well_covered"]) if info is not None else True
        color = get_cell_type_color(ct)
        if well_covered:
            ax.barh(
                y, v,
                color=color, edgecolor="#222222", linewidth=0.5,
                alpha=0.95, zorder=3,
            )
        else:
            # Sparse CT: hatched + faded so it visually reads as "low-coverage
            # signal". Hatch lines are ~7 pt thick, lighter color edge.
            ax.barh(
                y, v,
                color=color, edgecolor="#222222", linewidth=0.5,
                alpha=0.55, hatch="//", zorder=3,
            )
        # Tip annotation (bar value), placed just past the bar end. Use a
        # small fixed offset proportional to the panel xlim so the text never
        # collides with the bar end.
        # Note: xlim is unset here; we'll compute placement after seeing all
        # values via the post-loop x-axis sizing block below.

    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        [_short_ct(ct) for ct in cts],
        fontsize=6,
    )

    # x-axis: spans zero to slightly past the max so tip annotations fit. The
    # lower bound follows the data rather than being pinned at zero, because a
    # signed score (LOCO's -delta) can be negative, and a limit of zero would
    # clip such a bar and its annotation out of view entirely instead of showing
    # that removing the cell type IMPROVED the model.
    vmax = max(values) if values else 1.0
    vmin = min(values) if values else 0.0
    if vmax <= 0:
        vmax = 1.0
    span = vmax - min(0.0, vmin)
    pad = 0.18 * span  # leaves room for the tip annotation text
    ax.set_xlim(min(0.0, vmin) - (0.02 * span if vmin < 0 else 0.0), vmax + pad)

    # Now place tip annotations using the finalized xlim.
    for y, ct, v in zip(y_positions, cts, values):
        # Place text just past bar tip; a 1.5 % shift relative to xlim.
        x_text = v + 0.015 * (span + pad)
        ax.text(
            x_text, y,
            _format_value(v, method),
            ha="left", va="center", fontsize=6, color="#333333",
            zorder=4,
        )

    if method == "Consensus":
        # The bar value is a count of methods, so fractional ticks would name
        # quantities the axis cannot take.
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(X_AXIS_LABELS.get(method, ""), fontsize=7)
    ax.set_title(method, fontsize=9, fontweight="bold")

    # Tighten panel spines and grid (paper style).
    fmt_axes(ax, hide_spines=("top", "right"), grid_major=True, grid_minor=False)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)


def _short_ct(ct: str, max_len: int = 28) -> str:
    """Truncate long CT names so y-tick labels stay legible in 12 small panels."""
    if len(ct) <= max_len:
        return ct
    return ct[: max_len - 1] + "..."


def _draw_coverage_legend(fig: plt.Figure) -> None:
    """Add a small legend at the bottom explaining the coverage encoding."""
    # Two proxy patches: one solid (well-covered), one hatched (sparse).
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="#888888", edgecolor="#222222", linewidth=0.5,
              label="well-covered (zero_frac < 0.20)"),
        Patch(facecolor="#888888", edgecolor="#222222", linewidth=0.5,
              alpha=0.55, hatch="//",
              label="sparse (zero_frac $\\geq$ 0.20)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.005),
        frameon=True,
        edgecolor="#cccccc",
    )


# -----------------------------------------------------------------------------
# Orchestrator.
# -----------------------------------------------------------------------------
def make_figure(
    method_top5: dict[str, list[tuple[str, float]]],
    coverage: dict[str, dict],
) -> plt.Figure:
    """Build the 12-panel figure (2 rows x 6 cols, ~14 x 10 in)."""
    apply_theme("paper")

    n_rows, n_cols = 2, 6
    # The panel list now derives from a registry constant, so the grid can no
    # longer be assumed to fit it: a shorter list would leave a blank framed axis
    # and a longer one would raise mid-draw, after some panels had been rendered.
    if len(PANEL_ORDER) != n_rows * n_cols:
        raise ValueError(
            f"the {n_rows}x{n_cols} grid holds {n_rows * n_cols} panels but "
            f"PANEL_ORDER carries {len(PANEL_ORDER)} ({list(PANEL_ORDER)}); "
            "resize the grid to match the registry rather than dropping panels"
        )
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(14, 10),
        gridspec_kw={"hspace": 0.55, "wspace": 0.85},
    )

    # Flatten in row-major order so panel index == PANEL_ORDER index.
    flat_axes = axes.ravel()

    for i, method in enumerate(PANEL_ORDER):
        ax = flat_axes[i]
        top5 = method_top5.get(method, [])
        _draw_method_panel(ax, method, top5, coverage)

    # Single shared legend at the bottom (proxy patches for solid vs hatched).
    _draw_coverage_legend(fig)

    # Margin tuning so y-tick CT labels + tip annotations both fit. The
    # bottom margin reserves room for the coverage legend.
    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.10)
    return fig


# -----------------------------------------------------------------------------
# Verification print.
# -----------------------------------------------------------------------------
def _print_report(
    method_top5: dict[str, list[tuple[str, float]]],
    coverage: dict[str, dict],
) -> None:
    """Print 12 method names + their top-5 (CT, value, coverage_status)."""
    print("=" * 80)
    print("README Fig appendix beta -- 12-panel unified bar grid")
    print("=" * 80)
    for method in PANEL_ORDER:
        top5 = method_top5.get(method, [])
        x_label = X_AXIS_LABELS.get(method, "")
        print(f"\n{method}  [x = {x_label}]")
        for rank, (ct, v) in enumerate(top5, start=1):
            info = coverage.get(ct)
            covered = (
                "well-covered" if (info is not None and info["well_covered"])
                else "sparse"
            )
            zf = info["zero_frac"] if info is not None else float("nan")
            v_text = _format_value(v, method)
            print(
                f"  {rank}. {ct:42s} value={v_text:>16s}  "
                f"zero_frac={zf:.3f} ({covered})"
            )
    print("=" * 80)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])

    parser.add_argument(
        "--captum-ig", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["captum_ig"],
    )
    parser.add_argument(
        "--gradientshap", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["gradientshap"],
    )
    parser.add_argument(
        "--smoothgrad", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["smoothgrad"],
    )
    parser.add_argument(
        "--attention", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["attention"],
    )
    parser.add_argument(
        "--wasserstein", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["wasserstein"],
    )
    parser.add_argument(
        "--cmi", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["cmi"],
    )
    parser.add_argument(
        "--loco", type=Path,
        default=_WORKTREE_ROOT / _METHOD_PATHS["loco"],
    )
    parser.add_argument(
        "--coverage", type=Path,
        default=_WORKTREE_ROOT / "outputs/canonical/interpretability/ct_coverage_full_cohort.json",
    )
    parser.add_argument(
        "--out-stem", type=Path,
        default=_WORKTREE_ROOT / "figures/figbeta_bars",
        help="Output path stem (no extension); save_fig appends .png.",
    )
    args = parser.parse_args()

    logger.info(
        "[figbeta] loading %d method top-5 + consensus", len(METHOD_ORDER),
    )
    method_top5 = load_method_top5(args)
    logger.info(
        "[figbeta] loaded %d panels (%s)",
        len(method_top5), ", ".join(method_top5.keys()),
    )

    logger.info("[figbeta] loading coverage from %s", args.coverage)
    coverage = load_coverage(args.coverage)
    logger.info(
        "[figbeta] loaded coverage for %d CTs (sparse: %d)",
        len(coverage),
        sum(1 for c in coverage.values() if not c["well_covered"]),
    )

    fig = make_figure(method_top5, coverage)

    out_png = args.out_stem.with_suffix(".png")
    if out_png.exists():
        logger.info("[figbeta] removing preexisting %s", out_png)
        out_png.unlink()

    written = save_fig(fig, args.out_stem, formats=("png",))
    plt.close(fig)
    for w in written:
        logger.info("[figbeta] wrote %s", w)
        try:
            size_kb = w.stat().st_size / 1024
            logger.info("[figbeta]   size = %.1f KB", size_kb)
        except OSError:
            pass

    _print_report(method_top5, coverage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
