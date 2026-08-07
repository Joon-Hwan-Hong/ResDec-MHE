"""Figure 1: 11-method consensus heatmap (top-5 ranking by cell type).

Re-derives the §31.9 cross-method consensus matrix from primary JSONs and
renders it as a heatmap.

Method derivation per data source:
  - IG / GradientSHAP / SmoothGrad (Captum): CT importance =
    mean(mean_abs_attribution over top genes in `top_genes_per_cell_type`).
  - Attention attribution (AttnLRP, GMAR, GAF AF, GAF AGF, GAF GF): CT
    importance = `mean_importance` directly from `rank_by_mean_importance`.
  - Pseudobulk Wasserstein-1: `wasserstein_per_gene_mean` per CT, from the
    summary computed on raw per-subject expression (the one carrying a
    `provenance` block that says so).
  - Conditional MI (raw-pseudobulk, max aggregation):
    `conditional_mi_given_pathology` per CT.
  - LOCO zero-out: -`delta_r2_vs_canonical` per CT (more negative
    delta = larger drop = more important).

Cell color:
  - Rank 1-5: viridis-shaded cell with rank number annotation.
  - Rank 6+: white cell, no annotation.

All cell-type rows are labelled uniformly (no single-entity emphasis).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.resilience_distributional import load_wasserstein_summary
from src.analysis.whole_model.method_registry import (
    METHOD_ORDER,
    METHOD_PATHS,
    SEAAD_INTERP_BASE,
    RANK_CONSENSUS_METHODS,
    check_loco_identity,
    resolve_method_paths,
    score_attention,
    score_captum,
    score_cmi,
    score_loco,
    score_wasserstein,
)
from src.analysis.whole_model.inputs import CorruptInputError
from src.visualization.theme import apply_theme, fmt_axes, save_fig

logger = logging.getLogger(__name__)


# Default figure/data output dir (ROSMAP canonical). A module constant so main()
# can detect the untouched default and redirect SEA-AD output away from the
# canonical dir (never clobber the cached ROSMAP consensus_heatmap_data.json).
_DEFAULT_OUT_DIR = "outputs/canonical/interpretability/figures/consensus_heatmap"

# Stamped into every emitted summary. ``row_cts`` is a DISPLAY subset, so any
# membership count taken over it conditions on selection: a cell type can receive
# votes and still not be a row. ``ranks`` and ``top5_counts`` therefore span the
# full roster, and the counts that describe the subset are named as such.
from src.analysis.whole_model.method_registry import (  # noqa: E402
    _SELECTION_NOTE,
    _build_rank_grid,
    _load_all_rankings,
    _rank_all_cts,
    _rank_dict,
    _select_rows,
    compute_consensus,
    resolve_method_json_paths,
)


def _grid_from_matrix_summary(matrix_summary: dict) -> np.ndarray:
    """Reconstruct the (n_rows, n_methods) float rank grid (NaN where absent) from
    a ``matrix_summary`` so the figure + the summary share ONE compute path. Ranks
    are stored as ints; None marks a CT absent from a method's ranking -> NaN. The
    reconstruction is lossless (int<->float of an integer rank)."""
    rows = matrix_summary["row_cts"]
    methods = matrix_summary["methods"]
    grid = np.full((len(rows), len(methods)), np.nan, dtype=float)
    for i, ct in enumerate(rows):
        for j, m in enumerate(methods):
            r = matrix_summary["ranks"][ct][m]
            if r is not None:
                grid[i, j] = r
    return grid


def _plot_heatmap(
    rank_grid: np.ndarray,
    rows: list[str],
    methods: Sequence[str],
    out_path: Path,
) -> None:
    """Render the consensus heatmap. Cells with rank>5 are plotted white."""
    n_rows, n_cols = rank_grid.shape
    fig_w = max(7.0, n_cols * 0.65)
    fig_h = max(4.0, n_rows * 0.45 + 1.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Build a masked color array: cells with rank<=5 take a viridis shade; rank>5
    # or NaN are pure white. Color picks based on rank: rank 1 (darkest) → 5
    # (lightest within shade range). We invert so rank 1 = strongest viridis.
    cmap = plt.get_cmap("viridis")
    rgba = np.ones((n_rows, n_cols, 4), dtype=float)  # white default
    for i in range(n_rows):
        for j in range(n_cols):
            r = rank_grid[i, j]
            if not np.isnan(r) and r <= 5:
                # Map rank 1→0.15 (dark), rank 5→0.85 (light)
                color_val = 0.15 + 0.7 * (r - 1) / 4.0
                rgba[i, j, :] = cmap(color_val)
    ax.imshow(rgba, aspect="auto", interpolation="nearest")

    # Annotate top-5 cells with rank number, contrasting text color
    for i in range(n_rows):
        for j in range(n_cols):
            r = rank_grid[i, j]
            if np.isnan(r):
                continue
            if r <= 5:
                # Text color: dark for light cells, light for dark cells
                color_val = 0.15 + 0.7 * (r - 1) / 4.0
                txt_color = "white" if color_val < 0.55 else "black"
                ax.text(
                    j, i, f"{int(r)}",
                    ha="center", va="center",
                    fontsize=8, color=txt_color, fontweight="bold",
                )

    # Labels: rotate x ticks 45 degrees. Cell-type rows are labelled uniformly
    # (no single-entity bold label or outline) per feedback_no_default_protagonist.
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(list(rows), fontsize=8)

    # Grid / spines
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fmt_axes(ax, hide_spines=(), grid_major=False, grid_minor=False)

    # Title (caption-only per project style — keep brief informative title)
    ax.set_title(
        "Cross-method top-5 ranking of cell types",
        fontsize=9, pad=10,
    )

    # Adjust margins to make room for the rank-colorbar inset to the right
    fig.subplots_adjust(left=0.27, right=0.88, top=0.92, bottom=0.20)

    # Colorbar-style legend (rank 1-5 swatches), placed inside the figure to
    # the right of the heatmap.
    cb_ax = fig.add_axes([0.90, 0.55, 0.025, 0.30])
    grad = np.linspace(0.15, 0.85, 5).reshape(-1, 1)
    cb_ax.imshow(grad, aspect="auto", cmap=cmap, vmin=0, vmax=1, origin="lower")
    cb_ax.set_yticks(np.arange(5))
    cb_ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=7)
    cb_ax.set_xticks([])
    cb_ax.set_ylabel("rank", fontsize=7, labelpad=4)
    cb_ax.tick_params(axis="y", length=0, pad=2)
    cb_ax.invert_yaxis()  # rank 1 at top to match darkest/best color

    save_fig(fig, out_path.with_suffix(""))
    plt.close(fig)


# The ROSMAP argparse defaults come from the registry, not from literals. They are
# what the rosmap branch actually reads, so a literal here would be a SECOND
# definition able to disagree with the one every other consumer uses.
_ROSMAP_DEFAULTS = resolve_method_paths("rosmap")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--captum-ig",
        default=_ROSMAP_DEFAULTS["captum_ig"],
    )
    p.add_argument(
        "--gradientshap",
        default=_ROSMAP_DEFAULTS["gradientshap"],
    )
    p.add_argument(
        "--smoothgrad",
        default=_ROSMAP_DEFAULTS["smoothgrad"],
    )
    p.add_argument(
        "--attention",
        default=_ROSMAP_DEFAULTS["attention"],
    )
    p.add_argument(
        "--wasserstein",
        default=_ROSMAP_DEFAULTS["wasserstein"],
    )
    p.add_argument(
        "--cmi",
        default=_ROSMAP_DEFAULTS["cmi"],
    )
    p.add_argument(
        "--loco",
        default=_ROSMAP_DEFAULTS["loco"],
    )
    p.add_argument(
        "--out-dir",
        default=_DEFAULT_OUT_DIR,
    )
    p.add_argument("--top-n-rows", type=int, default=10,
                   help="Number of rows (CTs) by total top-5 frequency.")
    p.add_argument(
        "--rank-methods", default=None,
        help="Comma-separated display names whose top-5 placements COUNT toward the "
             "consensus. Defaults to the registry's RANK_CONSENSUS_METHODS. The voting "
             "set is a property of the TARGET, not a global: CMI is not identifiable on "
             "the composite target but IS on the multi_axis residual one (D357), so the "
             "residual consensus needs it included. Names must match METHOD_ORDER.",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort whose per-method JSONs feed the consensus. 'rosmap' (default) "
             "uses the explicit --captum-ig/... paths (deployed defaults, "
             "byte-unchanged). 'seaad' resolves the per-region layout under "
             "outputs/replication/seaad/ via resolve_method_json_paths (requires "
             "--region), overriding the per-method path args. Six methods sit in "
             "interpretability/<region>/; LOCO sits in whole_model/loco/<region>/.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/MEC) when --cohort=seaad; ignored for "
             "rosmap.",
    )
    return p


def main() -> int:
    p = build_parser()
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    apply_theme()

    # Resolve the 7 per-method JSON paths for the requested cohort/region. rosmap
    # (default) uses the explicit per-method args (byte-unchanged deployed
    # defaults); seaad resolves the region-suffixed layout via the shared helper.
    if args.cohort == "seaad":
        method_json_paths = resolve_method_json_paths("seaad", args.region)
        # Never write SEA-AD output into the ROSMAP canonical figure dir: when the
        # user left --out-dir at its default, redirect to the region output dir.
        out_dir = (
            Path(args.out_dir)
            if args.out_dir != _DEFAULT_OUT_DIR
            else Path(SEAAD_INTERP_BASE) / args.region / "figures" / "consensus_heatmap"
        )
    else:
        method_json_paths = {
            name: getattr(args, name) for name in METHOD_PATHS
        }
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # Single compute path shared with any cohort/region consumer of the consensus.
    if args.rank_methods:
        rank_methods = tuple(m.strip() for m in args.rank_methods.split(",") if m.strip())
        unknown = [m for m in rank_methods if m not in METHOD_ORDER]
        if unknown:
            raise SystemExit(
                f"--rank-methods names {unknown} which are not in METHOD_ORDER "
                f"{list(METHOD_ORDER)}. A misspelt name would silently drop that "
                "method's votes and change every count that sums over methods."
            )
    else:
        rank_methods = RANK_CONSENSUS_METHODS
    matrix_summary = compute_consensus(
        method_json_paths,
        args.top_n_rows,
        cohort=args.cohort,
        region=args.region if args.cohort == "seaad" else None,
        rank_methods=rank_methods,
    )
    rows = matrix_summary["row_cts"]
    grid = _grid_from_matrix_summary(matrix_summary)
    _plot_heatmap(grid, rows, METHOD_ORDER, out_dir / "consensus_heatmap")
    elapsed = time.perf_counter() - t0

    # Also write a small summary so downstream / QA can verify the matrix
    (out_dir / "consensus_heatmap_data.json").write_text(
        json.dumps(matrix_summary, indent=2)
    )
    logger.info(
        "Rendered consensus_heatmap.png (%d×%d) in %.2fs",
        len(rows), len(METHOD_ORDER), elapsed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
