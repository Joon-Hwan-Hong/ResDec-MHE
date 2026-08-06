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
_SELECTION_NOTE = (
    "row_cts is a DISPLAY subset chosen for the figure; ranks and top5_counts "
    "span the FULL roster. Count membership over full_roster_cts, never over "
    "row_cts, because counting on the retained rows conditions on selection. "
    "n_cts_with_any_vote is the number of cell types receiving at least one "
    "top-5 vote and is the correct denominator for 'how many cell types are "
    "ranked at all'; hidden_voting_cts names the ones the figure omits."
)


def resolve_method_json_paths(
    cohort: str,
    region: str | None = None,
    base_dir: str | None = None,
) -> dict[str, str]:
    """Resolve the per-method summary paths for a cohort/region.

    Delegates to :mod:`src.analysis.whole_model.method_registry`, which owns the
    layout. Kept under this name because the argparse defaults below and several
    callers reference it.

    ``base_dir`` overrides the ROOT the cohort's relative paths are joined onto, and
    that root is a DIFFERENT LEVEL per cohort: the interpretability dir for ROSMAP,
    the cohort root one level above it for SEA-AD, because LOCO's SEA-AD artifacts
    are a sibling of the interpretability tree rather than inside it.
    """
    if cohort == "rosmap":
        return resolve_method_paths("rosmap", rosmap_root=base_dir)
    if cohort == "seaad":
        return resolve_method_paths("seaad", region=region, seaad_root=base_dir)
    return resolve_method_paths(cohort, region=region)

def _rank_dict(scores: dict[str, float]) -> dict[str, int]:
    """Convert score dict into rank dict (1 = highest)."""
    sorted_cts = sorted(scores.items(), key=lambda kv: -kv[1])
    return {ct: rank for rank, (ct, _) in enumerate(sorted_cts, start=1)}


def _load_all_rankings(
    paths: dict[str, str],
    cohort: str = "rosmap",
    region: str | None = None,
) -> dict[str, dict[str, int]]:
    """Compute per-method rank dicts. Returns {method_label: {ct: rank}}.

    ``paths`` maps the CLI/argparse method names (captum_ig, gradientshap,
    smoothgrad, attention, wasserstein, cmi, loco) to that method's per-method
    summary JSON path. The score-extraction + ranking math is identical for any
    cohort/region: only the file locations differ (see ``resolve_method_json_paths``).

    ``cohort``/``region`` are the identity the LOADED files are checked against, not
    a second way to locate them: they say which cohort and region the caller believes
    ``paths`` points at, and ``check_loco_identity`` refuses a LOCO summary whose own
    stamps disagree.
    """
    out: dict[str, dict[str, int]] = {}

    ig = json.loads(Path(paths["captum_ig"]).read_text())
    out["IG"] = _rank_dict(score_captum(ig))

    gs = json.loads(Path(paths["gradientshap"]).read_text())
    out["GradientSHAP"] = _rank_dict(score_captum(gs))

    sg = json.loads(Path(paths["smoothgrad"]).read_text())
    out["SmoothGrad"] = _rank_dict(score_captum(sg))

    attn = json.loads(Path(paths["attention"]).read_text())
    out["AttnLRP"] = _rank_dict(score_attention(attn, "attnlrp"))
    out["GMAR"] = _rank_dict(score_attention(attn, "gmar"))
    out["GAF AF"] = _rank_dict(score_attention(attn, "gaf_af"))
    out["GAF AGF"] = _rank_dict(score_attention(attn, "gaf_agf"))
    out["GAF GF"] = _rank_dict(score_attention(attn, "gaf_gf"))

    wass = load_wasserstein_summary(paths["wasserstein"])
    out["Wasserstein"] = _rank_dict(score_wasserstein(wass))

    cmi = json.loads(Path(paths["cmi"]).read_text())
    out["CMI"] = _rank_dict(score_cmi(cmi))

    loco = json.loads(Path(paths["loco"]).read_text())
    check_loco_identity(loco, paths["loco"], cohort, region)
    out["LOCO"] = _rank_dict(score_loco(loco))

    return out


def _rank_all_cts(
    rankings: dict[str, dict[str, int]],
    rank_methods: tuple[str, ...] = RANK_CONSENSUS_METHODS,
) -> tuple[list[str], dict[str, int]]:
    """Order the FULL cell-type roster by top-5 frequency across the RANK methods.

    Returns ``(ordered_roster, freq)``. ``freq`` counts, per cell type, how many
    rank-consensus methods placed it in their own top 5; a cell type absent from
    ``freq`` received no vote at all.

    ``rank_methods`` is the set whose top-5 placements COUNT, defaulting to the
    registry's ``RANK_CONSENSUS_METHODS``. It is a parameter because the voting set is
    a property of the TARGET, not a global: CMI's per-cell-type ordering is not
    identifiable on the composite target (implied true between-CT variance NEGATIVE,
    0 of 465 pairs separating) but IS on the multi_axis residual target (+2.92e-04,
    71 of 465), so the same exclusion is right for one and wrong for the other
    (D357). Passing the wrong set silently deletes or admits a method's votes.

    Methods outside ``rank_methods`` are still displayed in the grid but
    do not vote for which rows appear, so a method whose ordering is not
    identifiable cannot pull a cell type into the figure.

    The ordering key is ``(-freq, rank_sum)`` applied to EVERY cell type rather
    than to the voters alone. Non-voters carry ``freq = 0`` and therefore sort
    strictly after every voter, so the head of this list is the voter list in
    voter order, and its first ``top_n`` entries are exactly the rows the figure
    displays. That is what lets the artifact carry the full roster without moving
    a single plotted row.
    """
    freq: dict[str, int] = {}
    for method, ranks in rankings.items():
        if method not in rank_methods:
            continue
        for ct, rank in ranks.items():
            if rank <= 5:
                freq[ct] = freq.get(ct, 0) + 1
    roster = {ct for ranks in rankings.values() for ct in ranks}
    # Tie-break on best (lowest) overall rank sum so Splatter beats CTs with
    # similar frequency. The "absent CT" rank fallback is one past the worst
    # possible rank (= max_rank + 1), where max_rank is the largest rank that
    # could appear given each method's CT universe. We compute this from the
    # rankings dict instead of hardcoding 32 (was: 31 CTs + 1) so the heatmap
    # tolerates expanded CT taxonomies.
    max_rank_per_method = max(
        (max(ranks.values(), default=0) for ranks in rankings.values()),
        default=0,
    )
    absent_rank_fallback = max_rank_per_method + 1
    rank_sum: dict[str, int] = {}
    for ct in roster:
        rank_sum[ct] = sum(
            ranks.get(ct, absent_rank_fallback) for ranks in rankings.values()
        )
    ordered = sorted(roster, key=lambda c: (-freq.get(c, 0), rank_sum[c]))
    return ordered, freq


def _select_rows(rankings: dict[str, dict[str, int]], top_n: int) -> list[str]:
    """Select rows = top-N CTs by total top-5 frequency across the RANK methods.

    A truncation of :func:`_rank_all_cts`, which owns the ordering.
    """
    ordered, _ = _rank_all_cts(rankings)
    return ordered[:top_n]


def _build_rank_grid(
    rankings: dict[str, dict[str, int]],
    rows: Iterable[str],
    methods: Iterable[str],
) -> np.ndarray:
    """Return integer grid (n_rows, n_methods) of ranks (NaN if not in top-5+plotted)."""
    rows = list(rows)
    methods = list(methods)
    grid = np.full((len(rows), len(methods)), np.nan, dtype=float)
    for i, ct in enumerate(rows):
        for j, m in enumerate(methods):
            r = rankings[m].get(ct)
            if r is None:
                continue
            grid[i, j] = r
    return grid


def compute_consensus(
    method_json_paths: dict[str, str],
    top_n_rows: int = 10,
    cohort: str = "rosmap",
    region: str | None = None,
    rank_methods: tuple[str, ...] = RANK_CONSENSUS_METHODS,
) -> dict:
    """Compute the P6 cross-method consensus ``matrix_summary`` for one cohort/region.

    ``method_json_paths`` maps the CLI/argparse method names (captum_ig,
    gradientshap, smoothgrad, attention, wasserstein, cmi, loco) to that method's
    per-method summary JSON path (same field names on any cohort/region; see
    ``resolve_method_json_paths``). The P6 score extraction (the registry scorers)
    and the rank grid (``_rank_dict``/``_build_rank_grid``) are reused verbatim.
    Row selection is NOT: it goes through ``_rank_all_cts``, which orders the full
    roster and truncates, where the original selected over the voters alone. That
    is a widening rather than a re-ordering, and the equality is MEASURED rather
    than inferred from code reuse: recomputing every deployed artifact reproduces
    its ``row_cts`` and every ``ranks``/``top5_counts`` value exactly, in ROSMAP
    and in all ten SEA-AD regions.

    ``cohort``/``region`` are the identity the loaded LOCO summary is checked against
    (see ``_load_all_rankings``), and they change no score and no ranking.

    They DEFAULT to the ROSMAP contract, so a caller that omits them has its LOCO
    input checked for the ABSENCE of the cohort/region stamps. That default is
    deliberate: ROSMAP is the PERMISSIVE branch (absence only, no positive identity),
    so an omitted argument cannot smuggle a SEA-AD summary past the SEA-AD checks,
    only decline to establish a ROSMAP one. The reverse default would refuse every
    legitimate ROSMAP call.

    Returns the ``matrix_summary`` dict written to ``consensus_heatmap_data.json``.
    ``row_cts`` is the DISPLAY subset the figure draws, in select order;
    ``full_roster_cts`` is every cell type any method ranked, in the same order
    extended past the truncation, so ``full_roster_cts[:top_n_rows] == row_cts``.
    ``ranks`` and ``top5_counts`` are keyed on the FULL roster: a cell type's
    top-5 count is a function of its own rank vector alone, so widening the
    roster adds keys and changes no value that a narrower emission carried.
    Inner rank keys follow ``METHOD_ORDER``.
    """
    rankings = _load_all_rankings(method_json_paths, cohort, region)
    roster, freq = _rank_all_cts(rankings, rank_methods)
    rows = roster[:top_n_rows]
    # The grid spans the FULL roster. The figure is drawn from ``row_cts`` alone
    # (see ``_grid_from_matrix_summary``), so widening the emitted grid adds
    # counts and rank entries without moving a plotted row.
    grid = _build_rank_grid(rankings, roster, METHOD_ORDER)
    # Columns whose rank votes: the grid still DISPLAYS every method, so a reader
    # sees the non-ranking method's ordering, but it does not enter any count.
    rank_cols = [j for j, m in enumerate(METHOD_ORDER) if m in rank_methods]
    voting = [ct for ct in roster if freq.get(ct, 0) > 0]
    placements_total = sum(freq.values())
    placements_shown = sum(freq.get(ct, 0) for ct in rows)
    return {
        "row_cts": rows,
        # --- roster accounting -------------------------------------------------
        # ``row_cts`` is a DISPLAY subset. Counting membership over it conditions
        # on selection. Everything below describes what the subset leaves out so
        # the hazard travels with the artifact that has it.
        "n_display_rows": len(rows),
        "full_roster_cts": roster,
        "n_full_roster": len(roster),
        "voting_cts": voting,
        "n_cts_with_any_vote": len(voting),
        "hidden_voting_cts": {ct: freq[ct] for ct in voting[len(rows):]},
        # Two different quantities, both needed, because they differ whenever a
        # hidden cell type holds more than one vote: ITG hides 5 CELL TYPES
        # carrying 6 VOTES. Reporting one as the other is why a truncation count
        # is easy to misstate.
        "n_hidden_voting_cts": max(0, len(voting) - len(rows)),
        "n_placements_total": placements_total,
        "n_placements_shown": placements_shown,
        "n_hidden_placements": placements_total - placements_shown,
        "selection_note": _SELECTION_NOTE,
        # A list, matching the sibling key below and what a reader gets back after
        # a round trip: the registry owns the order as an immutable tuple, and the
        # emitted payload must have the shape it deserializes to.
        "methods": list(METHOD_ORDER),
        "rank_consensus_methods": list(rank_methods),
        "n_rank_methods": len(rank_methods),
        "ranks": {
            ct: {m: int(grid[i, j]) if not np.isnan(grid[i, j]) else None
                 for j, m in enumerate(METHOD_ORDER)}
            for i, ct in enumerate(roster)
        },
        # Full roster. A cell type's own count depends only on its own rank
        # vector, so widening the roster ADDS keys and changes no existing value.
        "top5_counts": {
            ct: int(np.sum((grid[i, rank_cols] >= 1) & (grid[i, rank_cols] <= 5)))
            for i, ct in enumerate(roster)
        },
    }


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
