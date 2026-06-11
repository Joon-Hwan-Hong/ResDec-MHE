"""Supplementary Figure S4: per-method moderation support and the coverage control.

Two-panel figure read entirely from existing moderation-only consensus outputs
(no analysis recompute). It shows the per-method structure behind the consensus
localization, and demonstrates that the localization reflects signal rather than
coverage.

  S4A (per-method support)
      For the three focal cortical cell types (Deep-layer intratelencephalic,
      Deep-layer corticothalamic and 6b, Upper-layer intratelencephalic),
      grouped bars of the per-method significant-gene count across the four
      moderation methods (GCM independence, formal mediation, interaction-term
      DE, quantile regression), of the 4785 genes tested. GCM independence is
      the largest contributor at every focal cell type, the load-bearing
      method, with the other three corroborating. The count of genes
      significant under all four methods (115 to 154) is annotated above each
      group.

  S4B (coverage control)
      Rank-aggregation (RRA) consensus-gene count per cell type, with the top
      cortical types contrasted against the Splatter quality-control cluster.
      Splatter carries comparable per-method coverage yet yields zero
      rank-aggregation consensus genes, so the localization tracks convergent
      moderation signal, not raw coverage. The Splatter control point is
      annotated.

Inputs (read-only):
  outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus/summary.json
  outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus/per_ct_localization.csv

Output:
  outputs/canonical/manuscript_figures/figS4_moderation_support.{png,pdf}

Style: src/visualization/theme.py (apply_theme + save_fig at 600 DPI). save_fig
strips "pdf" from formats by design, so the PDF is written explicitly at the
same DPI. No em dashes or en dashes in any rendered text or comment; hyphens
only in compound words. No unicode minus in rendered text. Color encodes the
moderation method (S4A) or a neutral sequential scale by data rank (S4B); no
single cell-type or single-gene highlight (cell types are ordered by their data
rank). pathlib for all paths.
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
    fmt_axes,
    save_fig,
)

# ---------------------------------------------------------------------------
# Paths (two read-only inputs; one output stem)
# ---------------------------------------------------------------------------

_CONSENSUS_DIR = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus"
)
_SUMMARY_JSON = _CONSENSUS_DIR / "summary.json"
_PER_CT_CSV = _CONSENSUS_DIR / "per_ct_localization.csv"
_OUT_STEM = (
    _ROOT / "outputs/canonical/manuscript_figures" / "figS4_moderation_support"
)

# Focal cortical cell types, in their RRA-rank order (rank 1, 3, 4). Short
# labels keep the grouped-bar axis readable; the full names live in the data.
_FOCAL_CELL_TYPES = (
    "Deep-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b",
    "Upper-layer intratelencephalic",
)
_FOCAL_SHORT_LABELS = {
    "Deep-layer intratelencephalic": "Deep-layer IT",
    "Deep-layer corticothalamic and 6b": "Deep-layer CT and 6b",
    "Upper-layer intratelencephalic": "Upper-layer IT",
}

# The four moderation methods, in the summary's documented order, with display
# labels. Color encodes the METHOD (a tab10 slice), not any entity identity.
_METHODS = (
    "gcm_independence",
    "formal_mediation",
    "interaction_term_de",
    "quantile_regression",
)
_METHOD_LABELS = {
    "gcm_independence": "GCM independence",
    "formal_mediation": "formal mediation",
    "interaction_term_de": "interaction-term DE",
    "quantile_regression": "quantile regression",
}
_METHOD_COLORS = {
    "gcm_independence": "#1f77b4",      # tab10 blue
    "formal_mediation": "#ff7f0e",      # tab10 orange
    "interaction_term_de": "#2ca02c",   # tab10 green
    "quantile_regression": "#9467bd",   # tab10 purple
}

# Splatter is the coverage control: comparable per-method coverage, zero
# rank-aggregation consensus genes. Rendered as one neutral grey bar at its own
# rank position. No protagonist highlight; it is the lowest-ranked named CT.
_SPLATTER_LABEL = "Splatter"
_SPLATTER_COLOR = "#bdbdbd"          # neutral grey for the control bar
_S4B_BAR_CMAP = "viridis"            # neutral sequential scale by data rank

_N_GENES = 4785


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required input not found: {path}")
    return json.loads(path.read_text())


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"required input not found: {path}")
    return pd.read_csv(path)


def _build_per_method_support(summary: dict) -> dict:
    """Assemble per-method significant-gene counts for the focal cell types.

    Returns a dict keyed by focal cell-type name, each value a dict with
    ``per_method`` (method -> count), ``n_all_four`` (genes significant under
    all four methods, the histogram key "4"), and ``n_genes`` (4785). All
    values are read from ``per_method_breakdown.focal_cell_types``.
    """
    focal = summary["per_method_breakdown"]["focal_cell_types"]
    out: dict[str, dict] = {}
    for ct in _FOCAL_CELL_TYPES:
        if ct not in focal:
            raise KeyError(f"focal cell type missing from summary: {ct}")
        rec = focal[ct]
        counts = rec["per_method_sig_gene_count"]
        hist = rec["n_methods_sig_histogram"]
        out[ct] = {
            "per_method": {m: int(counts[m]) for m in _METHODS},
            "n_all_four": int(hist["4"]),
            "n_genes": int(rec["n_genes"]),
        }
    return out


def _build_rra_localization(per_ct: pd.DataFrame) -> dict:
    """Assemble the RRA consensus-gene counts for panel S4B.

    Returns a dict with the per-cell-type RRA consensus-gene count
    (``n_sig_rra_q``) ordered by the saved RRA rank, plus the Splatter control
    count, plus the focal-cortical and Splatter ranks. Read from
    per_ct_localization.csv.
    """
    needed = {"cell_type", "n_sig_rra_q", "rra_rank"}
    missing = needed - set(per_ct.columns)
    if missing:
        raise ValueError(
            f"per_ct_localization.csv missing columns {sorted(missing)}; "
            f"got {list(per_ct.columns)}"
        )
    df = per_ct.sort_values("rra_rank").reset_index(drop=True)
    rra_by_ct = {
        str(r["cell_type"]): int(r["n_sig_rra_q"]) for _, r in df.iterrows()
    }
    rank_by_ct = {
        str(r["cell_type"]): int(r["rra_rank"]) for _, r in df.iterrows()
    }
    if _SPLATTER_LABEL not in rra_by_ct:
        raise KeyError(
            f"{_SPLATTER_LABEL} absent from per_ct_localization.csv"
        )
    return {
        "rra_by_ct": rra_by_ct,
        "rank_by_ct": rank_by_ct,
        "order": [str(c) for c in df["cell_type"]],
    }


# ---------------------------------------------------------------------------
# Manuscript anchors (guard reads each value back and asserts the match)
# ---------------------------------------------------------------------------

# Deep-layer IT per-method counts (exact integers).
_ANCHOR_DLIT_PER_METHOD = {
    "gcm_independence": 1859,
    "formal_mediation": 1024,
    "interaction_term_de": 789,
    "quantile_regression": 910,
}
# Genes significant under all four methods, per focal cell type (exact).
_ANCHOR_ALL_FOUR = {
    "Deep-layer intratelencephalic": 154,
    "Deep-layer corticothalamic and 6b": 133,
    "Upper-layer intratelencephalic": 115,
}
# RRA consensus-gene anchors (exact).
_ANCHOR_DLIT_RRA = 225
_ANCHOR_SPLATTER_RRA = 0


def _guard(support: dict, localization: dict) -> None:
    """Assert each headline number matches its source value.

    Raises ValueError naming the offending quantity on any mismatch, so a
    regenerated source file that moved a number cannot silently ship a
    different figure. All anchors are exact integer counts.
    """
    dlit = "Deep-layer intratelencephalic"

    # S4A: every gene count must be of the 4785 tested.
    for ct, rec in support.items():
        if rec["n_genes"] != _N_GENES:
            raise ValueError(
                f"{ct} n_genes = {rec['n_genes']} disagrees with the "
                f"expected gene panel size {_N_GENES}"
            )

    # S4A: Deep-layer IT per-method counts (load-bearing GCM contrast).
    for method, expected in _ANCHOR_DLIT_PER_METHOD.items():
        got = support[dlit]["per_method"][method]
        if got != expected:
            raise ValueError(
                f"Deep-layer IT {method} = {got} disagrees with source "
                f"anchor {expected}; refusing to plot a different number"
            )

    # S4A: GCM independence must be the largest method at each focal cell type
    # (the load-bearing claim the panel makes visually).
    for ct, rec in support.items():
        gcm = rec["per_method"]["gcm_independence"]
        others = {
            m: rec["per_method"][m] for m in _METHODS if m != "gcm_independence"
        }
        if not all(gcm > v for v in others.values()):
            raise ValueError(
                f"{ct}: GCM independence ({gcm}) is not the largest method "
                f"contributor; the load-bearing claim would be false "
                f"(others {others})"
            )

    # S4A: genes-under-all-four counts.
    for ct, expected in _ANCHOR_ALL_FOUR.items():
        got = support[ct]["n_all_four"]
        if got != expected:
            raise ValueError(
                f"{ct} genes-under-all-four = {got} disagrees with source "
                f"anchor {expected}"
            )

    # S4B: Deep-layer IT and Splatter RRA consensus-gene counts.
    rra = localization["rra_by_ct"]
    if rra[dlit] != _ANCHOR_DLIT_RRA:
        raise ValueError(
            f"Deep-layer IT RRA consensus genes = {rra[dlit]} disagrees with "
            f"source anchor {_ANCHOR_DLIT_RRA}"
        )
    if rra[_SPLATTER_LABEL] != _ANCHOR_SPLATTER_RRA:
        raise ValueError(
            f"{_SPLATTER_LABEL} RRA consensus genes = {rra[_SPLATTER_LABEL]} "
            f"disagrees with source anchor {_ANCHOR_SPLATTER_RRA}"
        )

    # S4B: the coverage-control claim is that Splatter, despite comparable
    # coverage, yields fewer consensus genes than every focal cortical type.
    for ct in _FOCAL_CELL_TYPES:
        if not rra[ct] > rra[_SPLATTER_LABEL]:
            raise ValueError(
                f"{ct} RRA consensus genes ({rra[ct]}) do not exceed "
                f"{_SPLATTER_LABEL} ({rra[_SPLATTER_LABEL]}); the coverage "
                "control would be uninformative"
            )


# ---------------------------------------------------------------------------
# Panel S4A: per-method support (grouped bars by method)
# ---------------------------------------------------------------------------


def _render_per_method_panel(ax, support: dict) -> None:
    """Render grouped per-method significant-gene bars (panel S4A).

    Four bars per focal cell-type group (one per moderation method, colored by
    method), of the 4785 genes tested. The genes-significant-under-all-four
    count is annotated above each group so the convergence is legible alongside
    the per-method contributions.
    """
    group_centers = np.arange(len(_FOCAL_CELL_TYPES), dtype=float)
    n_methods = len(_METHODS)
    bar_w = 0.20
    # Center the four bars on each group.
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * bar_w

    method_handles: dict[str, object] = {}
    group_tops: list[float] = []
    for gi, ct in enumerate(_FOCAL_CELL_TYPES):
        rec = support[ct]
        cx = group_centers[gi]
        for mi, method in enumerate(_METHODS):
            val = rec["per_method"][method]
            b = ax.bar(
                cx + offsets[mi], val, width=bar_w,
                color=_METHOD_COLORS[method], edgecolor="white",
                linewidth=0.5, zorder=3,
            )
            method_handles.setdefault(method, b)
            ax.annotate(
                f"{val}", xy=(cx + offsets[mi], val),
                xytext=(0, 1.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=5.6,
                color=_METHOD_COLORS[method],
            )
        group_tops.append(max(rec["per_method"].values()))

    # Annotate the genes-under-all-four count above each group.
    top_overall = max(group_tops)
    for gi, ct in enumerate(_FOCAL_CELL_TYPES):
        cx = group_centers[gi]
        n_all = support[ct]["n_all_four"]
        ax.annotate(
            f"all 4: {n_all}", xy=(cx, top_overall),
            xytext=(0, 14), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.22", facecolor="#f2f2f2",
                edgecolor="#cccccc", linewidth=0.5,
            ),
        )

    ax.set_xticks(group_centers)
    ax.set_xticklabels(
        [_FOCAL_SHORT_LABELS[ct] for ct in _FOCAL_CELL_TYPES], fontsize=7.5,
    )
    ax.set_ylabel(f"genes significant (own method, of {_N_GENES})")
    ax.set_xlim(-0.55, len(_FOCAL_CELL_TYPES) - 0.45)
    # Top headroom so the per-group "all 4" annotations clear the bar tops.
    ax.set_ylim(0.0, top_overall * 1.30)
    # Horizontal legend placed above the axes (below the panel title) so it
    # never collides with the tall GCM bars or the per-group "all 4"
    # annotations that sit at the top of the data area.
    ax.legend(
        [method_handles[m] for m in _METHODS],
        [_METHOD_LABELS[m] for m in _METHODS],
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
        fontsize=6.4, frameon=True, handlelength=1.3, columnspacing=1.0,
        handletextpad=0.5,
    )
    ax.set_title(
        "Per-method support (GCM load-bearing, others corroborating)",
        fontsize=9, pad=22,
    )
    fmt_axes(ax, grid_major=True)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------------------
# Panel S4B: coverage control (RRA consensus genes, cortical vs Splatter)
# ---------------------------------------------------------------------------


def _render_coverage_panel(ax, localization: dict) -> None:
    """Render the RRA consensus-gene coverage control (panel S4B).

    Horizontal bars of the rank-aggregation consensus-gene count per cell type
    for the top cortical types and the Splatter quality-control cluster, in
    RRA-rank order. Bars are colored by a neutral sequential scale (by data
    rank); the Splatter control bar is grey and annotated as the
    comparable-coverage, zero-consensus reference.
    """
    rra_by_ct = localization["rra_by_ct"]
    rank_by_ct = localization["rank_by_ct"]

    # Show the leading cortical / convergent block plus the Splatter control.
    # Take the top consensus cell types by rank, then ensure Splatter is in the
    # display set so the contrast is visible. The display is ordered by rank.
    top_block = [ct for ct in localization["order"][:8]]
    display = list(top_block)
    if _SPLATTER_LABEL not in display:
        display.append(_SPLATTER_LABEL)
    # Order the displayed CTs by their RRA rank (best rank at the top of the
    # horizontal axis).
    display = sorted(display, key=lambda c: rank_by_ct[c])

    counts = [rra_by_ct[c] for c in display]
    y_pos = np.arange(len(display))[::-1]  # rank 1 at the top

    # Neutral sequential color by rank position among the displayed bars; the
    # Splatter control bar is overridden to grey.
    cmap = plt.get_cmap(_S4B_BAR_CMAP)
    n_disp = len(display)
    colors = []
    for i, ct in enumerate(display):
        if ct == _SPLATTER_LABEL:
            colors.append(_SPLATTER_COLOR)
        else:
            # Map rank position to the sequential scale (best rank = darker).
            frac = 0.15 + 0.65 * (i / max(n_disp - 1, 1))
            colors.append(cmap(frac))

    ax.barh(
        y_pos, counts, color=colors, edgecolor="white", linewidth=0.5,
        zorder=3,
    )
    for yi, ct in zip(y_pos, display):
        val = rra_by_ct[ct]
        ax.annotate(
            f"{val}", xy=(val, yi),
            xytext=(3, 0), textcoords="offset points",
            ha="left", va="center", fontsize=6.6,
            color="#333333", fontweight="bold" if ct == _SPLATTER_LABEL
            else "normal",
        )

    short = dict(_FOCAL_SHORT_LABELS)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [short.get(ct, ct) for ct in display], fontsize=7.0,
    )
    ax.set_xlabel("rank-aggregation consensus genes (q < 0.10)")
    ax.set_xlim(0, max(counts) * 1.18)

    # Annotate the Splatter coverage-control point.
    splat_y = float(y_pos[display.index(_SPLATTER_LABEL)])
    ax.annotate(
        "Splatter: comparable method coverage,\n"
        "zero rank-aggregation consensus genes",
        xy=(rra_by_ct[_SPLATTER_LABEL], splat_y),
        xytext=(max(counts) * 0.30, splat_y + 1.6),
        textcoords="data", ha="left", va="center", fontsize=6.4,
        color="#333333",
        arrowprops=dict(
            arrowstyle="-|>", color="#555555", linewidth=0.8,
            shrinkA=2.0, shrinkB=3.0, mutation_scale=9,
        ),
        bbox=dict(
            boxstyle="round,pad=0.30", facecolor="white",
            edgecolor="#cccccc", linewidth=0.6, alpha=0.95,
        ),
    )

    ax.set_title(
        "Coverage control (localization tracks signal, not coverage)",
        fontsize=9, pad=6,
    )
    fmt_axes(ax, grid_major=True)
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------


def build_figure() -> "plt.Figure":
    """Assemble the two-panel Figure S4 side by side and return it."""
    apply_theme("paper")
    summary = _load_json(_SUMMARY_JSON)
    per_ct = _load_csv(_PER_CT_CSV)

    support = _build_per_method_support(summary)
    localization = _build_rra_localization(per_ct)
    _guard(support, localization)

    fig, (ax_a, ax_b) = plt.subplots(
        nrows=1, ncols=2, figsize=(11.0, 4.6),
    )

    _render_per_method_panel(ax_a, support)
    _render_coverage_panel(ax_b, localization)

    for ax, letter in ((ax_a, "A"), (ax_b, "B")):
        ax.text(
            -0.13, 1.04, letter, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="bottom", ha="left",
        )

    fig.tight_layout()
    return fig


def render_figure(out_stem: Path) -> list[Path]:
    """Build Figure S4 and write png plus pdf at 600 DPI."""
    fig = build_figure()
    # save_fig writes PNG at 600 DPI (it strips "pdf" from formats by design).
    written = save_fig(fig, out_stem, dpi=600, formats=("png",))
    # Write the PDF explicitly so the manuscript has a vector copy.
    pdf_path = Path(out_stem).with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight")
    written.append(pdf_path)
    plt.close(fig)
    return written


def main() -> int:
    out_stem = _OUT_STEM
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    written = render_figure(out_stem)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
