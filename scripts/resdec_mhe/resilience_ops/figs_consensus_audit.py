"""Manuscript-quality figures for the cross-method consensus audit.

Produces four PNG figures (always at DPI=600) under
``cross_method_consensus_audit/visualization/``:

  ``family_consensus_heatmap.png``
      CT rows x method-family cols at 3 thresholds (lenient / moderate /
      strict), one panel per threshold; consumed CSV =
      ``family_consensus_heatmap.csv`` from
      :mod:`scripts.resdec_mhe.resilience_ops.cross_method_consensus_audit`.
  ``volcano_grid.png``
      ``n_methods x n_methods`` scatter grid of -log10(p_i) vs -log10(p_j)
      across all (CT, gene) cells; concordant agreement = points along y=x.
  ``top_n_consensus_table.png``
      Top-N (CT, gene) rows x 6 aggregator cols heatmap, color = -log10
      (q_storey); annotated with (CT, gene) labels.
  ``rework_dag.png``
      Pipeline flow diagram: Tier-B -> Tier-C -> Tier-A -> Tier-D ->
      consensus -> figures.

The companion audit script writes minimal placeholder versions of the first
two PNGs so :func:`scripts.resdec_mhe.resilience_ops.verify_acceptance.gate_d_audit`
passes; this script overwrites them with manuscript-quality renders and adds
``volcano_grid.png`` + ``rework_dag.png``.

Color stability: all per-CT coloring goes through
:data:`src.visualization.config.CELL_TYPE_COLORS` (project-stable palette);
no single CT receives a highlight, distinct marker, or red-star annotation
per ``feedback_no_default_protagonist.md``. Method-family colors come from a
``tab10`` slice indexed by family id (deterministic).

CLI
---

::

    python figs_consensus_audit.py
        [--input-dir PATH]    # audit dir; default = canonical
        [--out-dir PATH]      # default = <input-dir>/visualization
        [--dpi 600]           # never lower
        [--top-n 50]          # rows in top-N consensus heatmap

The ``--input-dir`` must contain ``visualization/family_consensus_heatmap.csv``
+ ``visualization/top_n_consensus_table.csv`` + ``aggregator/*_consensus.csv``
(produced by ``cross_method_consensus_audit.py``).
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.cohort_inference.consensus_dispatch import (  # noqa: E402
    AGGREGATOR_NAMES,
)
from src.analysis.manifest import (  # noqa: E402
    ManifestRecord,
    config_hash_of,
    extend_records,
)
from src.visualization.config import CELL_TYPE_COLORS  # noqa: E402
from scripts.resdec_mhe.resilience_ops.dedup_manifest import (  # noqa: E402
    dedup_records,
)

_DEFAULT_INPUT_DIR = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cross_method_consensus_audit"
)

# Re-exported for in-script readability; canonical source is
# :data:`src.analysis.cohort_inference.consensus_dispatch.AGGREGATOR_NAMES`.
_AGGREGATORS = AGGREGATOR_NAMES
_THRESHOLDS = ("lenient", "moderate", "strict")
_THRESHOLD_LABELS = {
    "lenient": "lenient (p < 0.05)",
    "moderate": "moderate (q < 0.10)",
    "strict": "strict (q < 0.05)",
}


def _git_sha() -> str:
    """Repo-root ``git rev-parse HEAD``, or ``"unknown"`` when git is unavailable.

    Delegates to the shared helper instead of shelling out here, so this script
    inherits the per-run memo: the sha is pinned to the LAUNCH commit rather than
    re-sampled when each artifact is written. A commit landing mid-run otherwise
    restamps work it did not produce (D327/D343). Imported inside the function because
    these scripts extend ``sys.path`` at module level, so a top-level import would
    depend on that having run first. Kept as a module-level NAME because tests
    monkeypatch it.
    """
    from src.utils.provenance import git_sha

    return git_sha(_ROOT)


def _register_figures_in_manifest(
    *,
    out_dir: Path,
    manifest_path: Path,
    config: dict,
) -> int:
    """Append a manifest record for every PNG produced by the figs script.

    Returns the number of records appended. The four figs are
    ``family_consensus_heatmap.png``, ``volcano_grid.png``,
    ``top_n_consensus_table.png``, and ``rework_dag.png``.
    """
    config_hash = config_hash_of(config)
    git_sha = _git_sha()
    produced_at = datetime.now(tz=timezone.utc).isoformat()
    records: list[ManifestRecord] = []
    for fname in (
        "family_consensus_heatmap.png",
        "volcano_grid.png",
        "top_n_consensus_table.png",
        "rework_dag.png",
    ):
        path = out_dir / fname
        if not path.is_file():
            continue
        records.append(
            ManifestRecord(
                tier="cross_method_figures",
                method="figs_consensus_audit",
                file_type=fname.removesuffix(".png"),
                path=str(path),
                config_hash=config_hash,
                produced_at=produced_at,
                git_sha=git_sha,
                size_bytes=path.stat().st_size,
                deps={
                    "consensus_dispatch": "src/analysis/cohort_inference/consensus_dispatch.py",
                },
                lit_citations=[],
            )
        )
    if records:
        extend_records(manifest_path, records)
        # Dedup keeps newest produced_at per path (per the dedup_manifest
        # contract). Re-runs of the figs script overwrite the same PNG
        # paths, so the previous append-only behaviour accumulated
        # duplicate manifest entries that confused downstream
        # ``query(path=...)`` callers.
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text()).get(
                "records", []
            )
            deduped = dedup_records(existing)
            manifest_path.write_text(
                json.dumps({"records": deduped}, indent=2, default=str),
            )
    return len(records)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ct_color(ct: str) -> str:
    return CELL_TYPE_COLORS.get(ct, "#808080")


def _safe_neg_log10(arr: np.ndarray, floor: float = 1e-300) -> np.ndarray:
    """Clip-then-log to avoid -inf when p=0 (storey q can hit 0 at large N)."""
    return -np.log10(np.clip(arr.astype(np.float64), floor, 1.0))


# ---------------------------------------------------------------------------
# Figure 1: family consensus heatmap (3 panels, lenient / moderate / strict)
# ---------------------------------------------------------------------------


def render_family_heatmap(family_csv: Path, out_path: Path, dpi: int) -> None:
    """Render CT x family fraction-significant heatmap at 3 thresholds.

    Reads the CSV produced by
    :func:`cross_method_consensus_audit.run_family_consensus_heatmap` (long
    form: ``family``, ``cell_type``, ``frac_sig_lenient/moderate/strict``).
    Pivots per-threshold to (family x cell_type) and renders one heatmap
    panel per threshold (3 panels stacked vertically). Uses log-scale color
    on the fraction-significant value (LogNorm with vmin floored at 1e-3 to
    keep zeros visible without breaking the log mapping).
    """
    df = pd.read_csv(family_csv)
    fig, axes = plt.subplots(
        nrows=3, ncols=1,
        figsize=(max(8, 0.38 * df["cell_type"].nunique() + 2.5), 9.5),
        dpi=dpi, constrained_layout=True,
    )

    for ax, thr in zip(axes, _THRESHOLDS):
        col = f"frac_sig_{thr}"
        pivot = df.pivot_table(
            index="family", columns="cell_type", values=col, fill_value=0.0,
        )
        # LogNorm with a 1e-3 floor: any zero-fraction cell is mapped to
        # the floor color (still visible) without breaking log scale.
        vmin_floor = 1e-3
        data = pivot.to_numpy()
        data_for_log = np.clip(data, vmin_floor, 1.0)
        im = ax.imshow(
            data_for_log, aspect="auto", cmap="viridis",
            norm=LogNorm(vmin=vmin_floor, vmax=1.0),
        )
        ax.set_xticks(np.arange(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns, rotation=55, ha="right",
                           fontsize=7)
        # Color the CT tick labels by CT-stable palette so visual identity
        # is preserved across all 3 panels.
        for tick, ct in zip(ax.get_xticklabels(), pivot.columns):
            tick.set_color(_ct_color(ct))
        ax.set_yticks(np.arange(pivot.shape[0]))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_title(
            f"Method-family CT consensus - {_THRESHOLD_LABELS[thr]}",
            fontsize=10,
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
        cbar.set_label("frac (CT, gene) sig", fontsize=7)
        cbar.ax.tick_params(labelsize=6)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: volcano grid (n_methods x n_methods scatter)
# ---------------------------------------------------------------------------


def _load_aggregator_p_matrix(
    audit_dir: Path,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Load the per-aggregator p columns into one (n_cells, n_aggs) matrix.

    Volcano grid uses the 6 aggregator p-columns as the "methods" axis (the
    audit's user-facing per-method outputs). Returns ``(p_matrix, agg_names,
    key_df)``.

    Each aggregator CSV has rows for every (splitter, model_target,
    cell_type, gene) combination - 18 (splitter x model_target) x 148335
    (CT, gene) = 2.67M rows under the canonical run. Merging on
    ``(cell_type, gene)`` only would produce a Cartesian-product blowup
    (18^N rows after N merges); the merge MUST use the 4-tuple
    ``(splitter, model_target, cell_type, gene)`` key so each cell aligns
    one-to-one across aggregators.
    """
    agg_dir = audit_dir / "aggregator"
    frames: list[pd.DataFrame] = []
    names: list[str] = []
    key_cols = ["splitter", "model_target", "cell_type", "gene"]
    for agg in _AGGREGATORS:
        csv = agg_dir / f"{agg}_consensus.csv"
        if not csv.is_file():
            continue
        df = pd.read_csv(csv)[[*key_cols, f"{agg}_p"]]
        df = df.rename(columns={f"{agg}_p": agg})
        frames.append(df)
        names.append(agg)
    if not frames:
        raise FileNotFoundError(
            f"no aggregator CSVs under {agg_dir}; "
            "run cross_method_consensus_audit.py first"
        )
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on=key_cols, how="inner")
    key_df = merged[key_cols].reset_index(drop=True)
    p_matrix = merged[names].to_numpy(dtype=np.float64)
    return p_matrix, names, key_df


def render_volcano_grid(audit_dir: Path, out_path: Path, dpi: int) -> None:
    """Render n_aggs x n_aggs grid of -log10(p_i) vs -log10(p_j) density.

    Diagonal cells show the marginal -log10(p) histogram; off-diagonal cells
    use a 2D hexbin density (mincnt=1) instead of a per-point scatter.
    Concordant agreement = density along y=x; disagreement = density spread
    off-diagonal.

    Off-diagonal cells use 2D hexbin density (mincnt=1) instead of scatter;
    with 2.67M (CT, gene) cells per (splitter, model_target) x 18 combos a
    per-point scatter exceeds matplotlib memory at DPI=600 and silently
    fails or hangs without raising.

    Trade-off: per-CT coloring is intentionally dropped in favour of density
    (a single shared colorbar reports cell counts) because a per-point CT
    color overlay at this scale OOMs DPI=600 PNG export. Visual CT identity
    remains traceable via the family heatmap and the top-N consensus table,
    which retain the per-CT stable palette and per-CT identity.
    """
    p_matrix, names, key_df = _load_aggregator_p_matrix(audit_dir)
    del key_df  # Hexbin doesn't preserve per-point CT identity.
    n_methods = len(names)
    nl = _safe_neg_log10(p_matrix)

    # Use log10(p) scale; clip lo=0 so we don't accidentally draw negative
    # neg_log10 values (impossible after clip) or run off-axis.
    lo = 0.0
    hi = float(np.nanmax(nl))
    hi = max(hi, 1.0)

    fig, axes = plt.subplots(
        nrows=n_methods, ncols=n_methods,
        figsize=(2.0 * n_methods, 2.0 * n_methods), dpi=dpi,
        constrained_layout=True, squeeze=False,
    )
    hb = None  # last hexbin handle, used for the shared colorbar.
    for i in range(n_methods):
        for j in range(n_methods):
            ax = axes[i][j]
            if i == j:
                # Marginal histogram (constant binning across panels).
                ax.hist(nl[:, i], bins=30, range=(lo, hi),
                        color="#444444", alpha=0.7)
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
            else:
                hb = ax.hexbin(
                    nl[:, j], nl[:, i],
                    gridsize=30, mincnt=1, cmap="viridis",
                    extent=(lo, hi, lo, hi),
                )
                ax.plot([lo, hi], [lo, hi],
                        color="black", linewidth=0.6, alpha=0.6)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
                ax.tick_params(labelsize=6)
            if i == n_methods - 1:
                ax.set_xlabel(names[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(names[i], fontsize=8)
            else:
                ax.set_yticklabels([])

    # Single shared colorbar for the whole grid (cleaner than per-cell).
    if hb is not None:
        cbar = fig.colorbar(
            hb, ax=axes.ravel().tolist(),
            fraction=0.025, pad=0.02, shrink=0.6,
        )
        cbar.set_label("(CT, gene) count per hex", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    fig.suptitle(
        "Volcano grid - per-aggregator -log10(p) consensus (n_methods x n_methods)",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: top-N consensus table heatmap (top-N rows x 6 aggregator cols)
# ---------------------------------------------------------------------------


def render_top_n_consensus(
    top_n_csv: Path,
    audit_dir: Path,
    out_path: Path,
    dpi: int,
    top_n: int,
) -> None:
    """Render top-N (CT, gene) rows x aggregator cols heatmap.

    For each (CT, gene) row in the top-N table, look up the per-aggregator
    q_storey (joining the aggregator CSVs on (cell_type, gene)). Color =
    ``-log10(q_storey)`` (higher = more significant). Annotate every cell
    with its numeric value and tick-color the row labels by the CT-stable
    palette so the (CT, gene) origin is visually traceable.

    The number of rows actually rendered is ``min(top_n, len(top_n_csv))`` --
    bounded by the audit's saved CSV length. The audit produces top-N up to
    a configured size (default 50); requesting a larger ``top_n`` here
    silently caps to the CSV length instead of erroring.
    """
    top = pd.read_csv(top_n_csv).head(top_n).copy()

    # Pull each aggregator's q_storey into a wide table. Each aggregator CSV
    # has rows for every (splitter, model_target, cell_type, gene) combo -
    # the merge key MUST be the 4-tuple to avoid a Cartesian blowup (18^N
    # rows after N (CT, gene)-only merges across 18 splitter x model_target
    # combos). The top-N CSV also carries (splitter, model_target), so the
    # join into ``top`` is one-row-per-top-N cell when the same 4-tuple key
    # is used.
    agg_dir = audit_dir / "aggregator"
    frames: list[pd.DataFrame] = []
    key_cols = ["splitter", "model_target", "cell_type", "gene"]
    for agg in _AGGREGATORS:
        csv = agg_dir / f"{agg}_consensus.csv"
        if not csv.is_file():
            continue
        df = pd.read_csv(csv)[[*key_cols, f"{agg}_q_storey"]]
        df = df.rename(columns={f"{agg}_q_storey": agg})
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"no aggregator CSVs under {agg_dir}; "
            "run cross_method_consensus_audit.py first"
        )
    wide = frames[0]
    for df in frames[1:]:
        wide = wide.merge(df, on=key_cols, how="outer")

    # Some legacy top-N CSVs may not carry (splitter, model_target); fall
    # back to a (CT, gene) join in that case (one-row-per-top-N still holds
    # because ``top`` has unique (CT, gene) per row, but the resulting
    # q-values will be the first-matched aggregator row, which is only
    # correct when the audit was run on a single (splitter, model_target)).
    join_cols = [c for c in key_cols if c in top.columns]
    if not {"cell_type", "gene"}.issubset(join_cols):
        raise ValueError(
            f"top_n CSV must contain at least cell_type+gene columns; "
            f"got {list(top.columns)}"
        )
    merged = top.merge(wide, on=join_cols, how="left")
    agg_cols = [c for c in _AGGREGATORS if c in merged.columns]
    q_matrix = merged[agg_cols].to_numpy(dtype=np.float64)
    nl = _safe_neg_log10(q_matrix)
    n_rows = len(merged)
    n_cols = len(agg_cols)

    # Wider for readable annotations + tall enough to give every (CT, gene)
    # row vertical breathing room.
    fig, ax = plt.subplots(
        figsize=(2.2 + 1.0 * n_cols, max(6.0, 0.22 * n_rows + 1.5)),
        dpi=dpi, constrained_layout=True,
    )
    im = ax.imshow(nl, aspect="auto", cmap="viridis",
                   vmin=0.0, vmax=max(float(np.nanmax(nl)), 1.0))
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([c.upper() for c in agg_cols], fontsize=8)
    ax.set_yticks(np.arange(n_rows))
    row_labels = []
    has_splitter = "splitter" in merged.columns
    has_model_target = "model_target" in merged.columns
    for _, r in merged.iterrows():
        if has_splitter and has_model_target:
            row_labels.append(
                f"{r['splitter']}/{r['model_target']} | "
                f"{r['cell_type']} | {r['gene']}"
            )
        else:
            row_labels.append(f"{r['cell_type']} | {r['gene']}")
    ax.set_yticklabels(row_labels, fontsize=6)
    # Color CT label by stable palette.
    for tick, (_, row) in zip(ax.get_yticklabels(), merged.iterrows()):
        tick.set_color(_ct_color(row["cell_type"]))

    # Annotate each cell with its -log10(q_storey) value.
    for i in range(n_rows):
        for j in range(n_cols):
            val = nl[i, j]
            if not np.isfinite(val):
                continue
            color = "white" if val > nl.max() * 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=color, fontsize=5)
    ax.set_title(
        f"Top-{n_rows} (CT, gene) consensus - per-aggregator -log10(q_storey)",
        fontsize=10,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("-log10(q_storey)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: rework DAG (matplotlib-only fallback)
# ---------------------------------------------------------------------------


def render_rework_dag(out_path: Path, dpi: int) -> None:
    """Render the rework pipeline DAG using matplotlib boxes + arrows.

    The plan-spec prefers graphviz when available; this implementation uses
    matplotlib so the figure renders deterministically in CI without the
    graphviz binary on PATH (matches the plan's "fall back to matplotlib-
    only" branch). Boxes are sized to fit text; arrows are FancyArrowPatch
    with arrowhead size tuned for DPI=600.
    """
    nodes = [
        # (label, (x, y), color)
        ("Tier-B\nrecontrast\n(6 splitters x 3 model_targets)",
         (0.07, 0.78), "#FFE0B2"),
        ("Tier-C\nattention readouts\n(gene_attn, ISAB, granular_x_attn)",
         (0.07, 0.46), "#FFCDD2"),
        ("Tier-A\ncohort_inference methods\n(8 methods + stability)",
         (0.07, 0.14), "#C8E6C9"),
        ("Tier-D consensus aggregators\n(CCT, RRA, EBM, MinP, MCM, HMP)",
         (0.45, 0.46), "#BBDEFB"),
        ("Cross-method consensus audit\n(family heatmap, RRHO, top-N)",
         (0.78, 0.46), "#D1C4E9"),
        ("Manuscript figures\n(family heatmap | volcano grid |\n"
         "top-N table | DAG)",
         (0.78, 0.14), "#F8BBD0"),
    ]
    edges: list[tuple[int, int]] = [
        (0, 3),  # Tier-B  -> Tier-D
        (1, 3),  # Tier-C  -> Tier-D
        (2, 3),  # Tier-A  -> Tier-D
        (3, 4),  # Tier-D  -> Audit
        (4, 5),  # Audit   -> Figures
    ]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=dpi)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    box_w, box_h = 0.21, 0.18
    for label, (x, y), color in nodes:
        rect = patches.FancyBboxPatch(
            (x, y), box_w, box_h, boxstyle="round,pad=0.012",
            facecolor=color, edgecolor="black", linewidth=0.9,
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, y + box_h / 2, label,
                ha="center", va="center", fontsize=8.5)

    # Draw edges; arrow originates at right-mid of source, lands at left-mid
    # of target (or top-mid of target if target is below).
    for src_idx, dst_idx in edges:
        sx, sy = nodes[src_idx][1]
        dx, dy = nodes[dst_idx][1]
        sx += box_w
        sy += box_h / 2
        dx_anchor = dx
        dy_anchor = dy + box_h / 2
        ax.annotate(
            "",
            xy=(dx_anchor, dy_anchor),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="-|>",
                color="black",
                linewidth=1.0,
                shrinkA=2.0,
                shrinkB=2.0,
                mutation_scale=14,
            ),
        )

    ax.set_title(
        "Resilience operationalization pipeline (rework)",
        fontsize=12, pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main_with_args(argv: list[str] | None = None) -> int:
    """Argparse-style entry point usable from tests + CLI."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--input-dir", type=Path, default=_DEFAULT_INPUT_DIR,
        help="Audit dir (must contain visualization/ + aggregator/).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir (default: <input-dir>/visualization).",
    )
    parser.add_argument(
        "--dpi", type=int, default=600,
        help="DPI for all PNG outputs (>=600 required for manuscript).",
    )
    parser.add_argument(
        "--top-n", type=int, default=50,
        help="Number of (CT, gene) rows in top-N consensus heatmap.",
    )
    parser.add_argument(
        "--manifest-path", type=Path, default=None,
        help=(
            "Manifest path; defaults to <input-dir>.parent/manifest.json. "
            "All emitted PNGs are appended as ManifestRecord rows."
        ),
    )
    args = parser.parse_args(argv)

    # DPI guard runs BEFORE any directory creation so an invalid DPI does
    # not leave behind an empty out_dir.
    if args.dpi < 600:
        raise ValueError(f"--dpi must be >= 600, got {args.dpi}")

    out_dir = args.out_dir if args.out_dir is not None else (
        args.input_dir / "visualization"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    family_csv = args.input_dir / "visualization" / "family_consensus_heatmap.csv"
    top_n_csv = args.input_dir / "visualization" / "top_n_consensus_table.csv"

    # Per-figure try/except so one figure failure doesn't kill the pipeline;
    # per-stage logging so a hang/crash is visible to the user.
    if family_csv.is_file():
        family_path = out_dir / "family_consensus_heatmap.png"
        print(f"rendering family_consensus_heatmap -> {family_path}",
              flush=True)
        try:
            render_family_heatmap(
                family_csv=family_csv,
                out_path=family_path,
                dpi=args.dpi,
            )
            print(f"wrote {family_path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
    else:
        print(f"skip family_consensus_heatmap: {family_csv} missing",
              file=sys.stderr, flush=True)

    # Volcano grid + top-N both need aggregator CSVs.
    agg_dir = args.input_dir / "aggregator"
    if agg_dir.is_dir() and any(agg_dir.glob("*_consensus.csv")):
        volcano_path = out_dir / "volcano_grid.png"
        print(f"rendering volcano_grid -> {volcano_path}", flush=True)
        try:
            render_volcano_grid(
                audit_dir=args.input_dir,
                out_path=volcano_path,
                dpi=args.dpi,
            )
            print(f"wrote {volcano_path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
        if top_n_csv.is_file():
            top_n_path = out_dir / "top_n_consensus_table.png"
            print(f"rendering top_n_consensus_table -> {top_n_path}",
                  flush=True)
            try:
                render_top_n_consensus(
                    top_n_csv=top_n_csv,
                    audit_dir=args.input_dir,
                    out_path=top_n_path,
                    dpi=args.dpi,
                    top_n=args.top_n,
                )
                print(f"wrote {top_n_path}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
        else:
            print(f"skip top_n_consensus_table: {top_n_csv} missing",
                  file=sys.stderr, flush=True)
    else:
        print(f"skip volcano_grid/top_n_consensus_table: aggregator/ missing in "
              f"{args.input_dir}", file=sys.stderr, flush=True)

    # DAG is data-independent; always render.
    dag_path = out_dir / "rework_dag.png"
    print(f"rendering rework_dag -> {dag_path}", flush=True)
    try:
        render_rework_dag(
            out_path=dag_path,
            dpi=args.dpi,
        )
        print(f"wrote {dag_path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)

    # Register every PNG in the manifest so the process gate sees them.
    manifest_path = (
        args.manifest_path
        if args.manifest_path is not None
        else args.input_dir.parent / "manifest.json"
    )
    if manifest_path.is_file() or manifest_path.parent.is_dir():
        try:
            n_added = _register_figures_in_manifest(
                out_dir=out_dir,
                manifest_path=manifest_path,
                config={
                    "dpi": int(args.dpi),
                    "top_n": int(args.top_n),
                    "input_dir": str(args.input_dir),
                },
            )
            print(f"registered {n_added} figures in {manifest_path}",
                  flush=True)
        except Exception as reg_exc:  # noqa: BLE001
            print(
                f"WARNING: manifest registration failed: "
                f"{type(reg_exc).__name__}: {reg_exc}",
                file=sys.stderr, flush=True,
            )
    return 0


def main() -> int:
    """``__main__`` wrapper around :func:`main_with_args`."""
    return main_with_args(None)


if __name__ == "__main__":
    raise SystemExit(main())
