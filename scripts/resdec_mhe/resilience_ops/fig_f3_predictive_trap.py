"""Figure 3: the predictive trap.

Three panels contrasting predictive-attribution ranking, effect-modification
localization ranking, and the per-cell-type SAE causal-patch effect against a
random-control band:

  3A (rank-crossing slope, the hero)
      Two vertical rank axes. Left = predictive-attribution rank (1 at top,
      computed as per-cell-type mean absolute integrated-gradient attribution
      on the global cognition model). Right = moderation-consensus rank (1 at
      top, the RRA rank of per-cell-type effect-modification localization).
      One connecting line per cell type, all 31. The 27 non-discussed types
      are thin neutral grey. The four types the text discusses (Deep-layer
      intratelencephalic, Upper-layer intratelencephalic, Deep-layer
      corticothalamic and 6b, Splatter) are drawn with one identical accent
      style and labelled at both ends. The cortical substrate lines rise from
      middle attribution rank to the top consensus ranks; the high-attribution
      coverage artifact drops to the bottom of the consensus axis. The crossing
      is the message: top predictive attribution does not imply top moderation
      localization.

  3B (SAE causal-patch effect vs random-control band)
      Per-cell-type saturate-mode SAE causal-patch effect (delta R squared) for
      all 31, sorted, as a lollipop strip. The random-control band (pooled
      random-feature patch mean plus or minus one standard deviation) is shaded
      around zero. Each cell type is shown against the band, so its patch
      effect can be read relative to the random-feature control directly from
      the current SAE causal-patch file.

  3C (global to residual attribution shift)
      The top attribution cell types under the global cognition model versus
      the residual cognition model, as a paired ranking. When pathology is
      residualized out of the target, the high-attribution coverage artifact is
      demoted and a stromal type leads instead. Both rankings are computed the
      same way (per-cell-type mean absolute integrated-gradient attribution).

No model or analysis is recomputed. The panel reads only the named
integrated-gradient attribution arrays, the SAE causal-patch JSON, and the
moderation localization CSV, and renders whatever the current files say. Guards
are structural only (finite scores, ranks form a 1..N permutation, required
keys present); no rank or value is pinned to a manuscript anchor, so a
regenerated source file is rendered rather than raising on a shifted number.

Color policy (per ``feedback_no_default_protagonist.md``): the four labelled
cell types share one identical accent color and marker, never a single-entity
spotlight. The 27 others are a single neutral grey. Cell types are ordered
strictly by their rank in the data being shown.

Output (gitignored): ``outputs/canonical/manuscript_figures/fig3_trap`` as
``.png`` + ``.pdf`` at 600 DPI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.visualization.theme import (  # noqa: E402
    add_panel_letter,
    apply_theme,
    fmt_axes,
    save_fig,
)

# --- Named source files (every read goes through these) --------------------
_INTERP = _ROOT / "outputs/canonical/interpretability"
_GLOBAL_NPZ = _INTERP / "captum_ig" / "composite_attributions.npz"
_SAE_JSON = _INTERP / "sae_causal_patching_31ct.json"

_MOD_CSV = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus" / "per_ct_localization.csv"
)
_RESIDUAL_NPZ = (
    _ROOT / "outputs/canonical/cogn_residual/gpath_only/interpretability"
    / "captum_ig" / "composite_attributions.npz"
)

_OUT_DIR = _ROOT / "outputs/canonical/manuscript_figures"
_OUT_STEM = _OUT_DIR / "fig3_trap"

# --- Cell types the manuscript text discusses (labelled with identical
# styling in 3A; never one spotlight color). Stored as (canonical name, short
# display label) so axis labels stay compact without en/em dashes.
_DISCUSSED: dict[str, str] = {
    "Deep-layer intratelencephalic": "Deep-layer IT",
    "Upper-layer intratelencephalic": "Upper-layer IT",
    "Deep-layer corticothalamic and 6b": "Deep-layer corticothalamic",
    "Splatter": "Splatter",
}

# --- Colors (neutral; the four discussed CTs share one accent) -------------
_GREY_LINE = "#b8bcc4"        # the 27 non-discussed CTs in 3A
_ACCENT = "#2c3e8c"           # single shared accent for the four discussed CTs
_LOLLI_COLOR = "#4c6680"      # 3B stems + dots (neutral)
_BAND_COLOR = "#c9cfd6"       # 3B random-control band fill
_BAND_LINE = "#7a828c"        # 3B band mean line
_SHIFT_COLOR = "#4c6680"      # 3C connecting lines (neutral)


# ---------------------------------------------------------------------------
# Data loading + verification
# ---------------------------------------------------------------------------


def _canonical_ct_order(sae: dict) -> list[str]:
    """Return the 31 cell-type names in attribution-array axis order.

    The SAE causal-patch JSON lists every cell type with an explicit
    ``ct_index`` (0..30); that index is the cell-type axis order of both the
    global and the residual integrated-gradient attribution arrays. Returning
    it here pins the array axis to names from a committed source rather than a
    hardcoded list.
    """
    order: list[str | None] = [None] * int(sae["n_cell_types"])
    for entry in sae["per_ct"]:
        order[int(entry["ct_index"])] = str(entry["ct_name"])
    if any(name is None for name in order):
        raise ValueError("SAE per_ct does not cover every ct_index 0..30")
    return [name for name in order if name is not None]


def _per_ct_mean_abs_ig(npz_path: Path) -> np.ndarray:
    """Per-cell-type mean absolute integrated-gradient attribution.

    The attribution array is ``(n_subjects, n_cell_types, n_genes)``. The
    per-cell-type predictive-attribution magnitude is the mean of the absolute
    attribution over subjects and genes, giving one scalar per cell type.
    """
    with np.load(npz_path, allow_pickle=True) as data:
        attr = data["attributions"]
    if attr.ndim != 3:
        raise ValueError(
            f"{npz_path.name} attributions must be 3D "
            f"(subjects, cell_types, genes); got shape {attr.shape}"
        )
    return np.abs(attr.astype(np.float64)).mean(axis=(0, 2))


def _ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Dense 1-based ranks (rank 1 = largest score)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def _global_ranks(
    ct_order: list[str], mean_ig: np.ndarray
) -> dict[str, int]:
    """Per-cell-type predictive-attribution ranks (structural check only).

    Computes 1-based ranks (rank 1 = largest mean|IG|) from the current
    attribution array. In data-collection mode no rank or score is pinned to a
    manuscript anchor; the guard only verifies the scores are finite and the
    ranks form a 1..N permutation, so a corrupt array is caught without
    asserting a predisposed ranking.
    """
    if not np.all(np.isfinite(mean_ig)):
        raise ValueError("global mean|IG| contains non-finite values")
    ranks = _ranks_from_scores(mean_ig)
    if sorted(ranks.tolist()) != list(range(1, len(ct_order) + 1)):
        raise ValueError("global attribution ranks are not a 1..N permutation")
    return {ct: int(r) for ct, r in zip(ct_order, ranks)}


def _mod_ranks(mod: pd.DataFrame) -> dict[str, int]:
    """Moderation-consensus RRA ranks (structural check only)."""
    if "cell_type" not in mod.columns or "rra_rank" not in mod.columns:
        raise ValueError(
            "moderation localization CSV missing cell_type / rra_rank columns"
        )
    return dict(zip(mod["cell_type"], mod["rra_rank"].astype(int)))


def _residual_ranks(
    ct_order: list[str], mean_ig_res: np.ndarray
) -> dict[str, int]:
    """Per-cell-type residual-model attribution ranks (structural check only)."""
    if not np.all(np.isfinite(mean_ig_res)):
        raise ValueError("residual mean|IG| contains non-finite values")
    ranks = _ranks_from_scores(mean_ig_res)
    if sorted(ranks.tolist()) != list(range(1, len(ct_order) + 1)):
        raise ValueError("residual attribution ranks are not a 1..N permutation")
    return {ct: int(r) for ct, r in zip(ct_order, ranks)}


def _sae_band(sae: dict) -> tuple[float, float]:
    """Random-control band (mean, std) for the SAE saturate-patch effect.

    The pooled random-feature control statistics live under
    ``summary_statistics`` as ``random_saturate_delta_r2_mean`` and
    ``random_saturate_delta_r2_std`` (pooled over ``n_random_controls`` random
    features per cell type). Returns ``(mean, std)``.
    """
    stats = sae["summary_statistics"]
    return (
        float(stats["random_saturate_delta_r2_mean"]),
        float(stats["random_saturate_delta_r2_std"]),
    )


# ---------------------------------------------------------------------------
# Panel 3A: rank-crossing slope
# ---------------------------------------------------------------------------


def _spread_labels(anchors: list[float], min_gap: float) -> list[float]:
    """Return label y-positions near ``anchors`` with at least ``min_gap``.

    A single bottom-up sweep over the anchors sorted ascending: each label is
    placed no closer than ``min_gap`` to the previous one, nudging it down (to
    larger rank) only when it would collide. Anchors that are already separated
    are left exactly on their data position, so labels stay attached to their
    lines wherever possible. Returns positions in the original anchor order.
    """
    order = sorted(range(len(anchors)), key=lambda i: anchors[i])
    placed: dict[int, float] = {}
    last = -np.inf
    for i in order:
        pos = max(anchors[i], last + min_gap)
        placed[i] = pos
        last = pos
    return [placed[i] for i in range(len(anchors))]


def _render_panel_a(
    ax,
    ct_order: list[str],
    global_rank: dict[str, int],
    mod_rank: dict[str, int],
) -> None:
    """3A: connect each cell type's predictive-attribution rank (left) to its
    moderation-consensus rank (right).

    Ranks run 1 (top) to 31 (bottom) on both axes, so rank 1 sits at the top.
    The 27 non-discussed cell types are thin neutral grey; the four discussed
    types share one identical accent style and are labelled at both ends with
    a vertical de-collision sweep so close ranks do not overlap.
    """
    n_ct = len(ct_order)
    # Lines span an inner range so the end labels live in the outer margins
    # clear of the y-axis label and tick text.
    x_left, x_right = 0.07, 0.93

    # Draw non-discussed types first (thin grey), discussed last (on top).
    for ct in ct_order:
        if ct in _DISCUSSED:
            continue
        ax.plot(
            [x_left, x_right], [global_rank[ct], mod_rank[ct]],
            color=_GREY_LINE, linewidth=0.7, alpha=0.7, zorder=2,
            solid_capstyle="round",
        )

    discussed = list(_DISCUSSED.items())
    left_ranks = [float(global_rank[ct]) for ct, _ in discussed]
    right_ranks = [float(mod_rank[ct]) for ct, _ in discussed]
    # Minimum vertical gap between stacked labels, in rank units.
    left_lab_y = _spread_labels(left_ranks, min_gap=1.7)
    right_lab_y = _spread_labels(right_ranks, min_gap=1.7)

    for (ct, label), lr, rr, lly, rly in zip(
        discussed, left_ranks, right_ranks, left_lab_y, right_lab_y
    ):
        ax.plot(
            [x_left, x_right], [lr, rr],
            color=_ACCENT, linewidth=1.8, alpha=0.95, zorder=4,
            solid_capstyle="round",
        )
        ax.scatter(
            [x_left, x_right], [lr, rr], s=22, color=_ACCENT,
            edgecolor="white", linewidth=0.6, zorder=5,
        )
        # End labels with a short leader from the endpoint to the de-collided
        # label position. Identical styling for all four (no per-CT color).
        ax.annotate(
            f"{label} ({int(lr)})", xy=(x_left, lr), xytext=(x_left - 0.03, lly),
            ha="right", va="center", fontsize=6.0, color=_ACCENT,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=_ACCENT, linewidth=0.6,
                            alpha=0.7, shrinkA=1.0, shrinkB=2.0),
        )
        ax.annotate(
            f"{label} ({int(rr)})", xy=(x_right, rr),
            xytext=(x_right + 0.03, rly),
            ha="left", va="center", fontsize=6.0, color=_ACCENT,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=_ACCENT, linewidth=0.6,
                            alpha=0.7, shrinkA=1.0, shrinkB=2.0),
        )

    # Rank axes: 1 at the top. Invert so rank 1 sits at the top of the panel.
    ax.set_ylim(n_ct + 0.5, 0.5)
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([x_left, x_right])
    ax.set_xticklabels(
        ["predictive\nattribution rank", "moderation\nconsensus rank"],
        fontsize=7.5,
    )
    # No rotated y-axis label: it would run through the left end-labels. The
    # y-tick numbers carry the rank scale, and the title states 1 = top.
    ax.set_yticks([1, 5, 10, 15, 20, 25, 31])
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_title(
        "Predictive attribution and moderation localization disagree\n"
        f"(rank 1 = top of {n_ct} cell types on each axis)",
        fontsize=8.5,
    )
    fmt_axes(ax, grid_major=False)
    ax.grid(True, axis="y", which="major", linewidth=0.6, color="#eef0f2",
            zorder=0)
    ax.set_axisbelow(True)
    # Keep the two rank columns visually anchored.
    for xv in (x_left, x_right):
        ax.axvline(xv, color="#d4d8dd", linewidth=0.8, zorder=1)

    handles = [
        mlines.Line2D([], [], color=_ACCENT, linewidth=1.8,
                      marker="o", markeredgecolor="white", markersize=5,
                      label="cell types discussed in text"),
        mlines.Line2D([], [], color=_GREY_LINE, linewidth=0.7,
                      label="other cell types"),
    ]
    ax.legend(handles=handles, loc="lower center", fontsize=5.8,
              frameon=True, framealpha=0.95, ncol=2,
              bbox_to_anchor=(0.5, -0.16))


# ---------------------------------------------------------------------------
# Panel 3B: SAE non-causal strip
# ---------------------------------------------------------------------------


def _render_panel_b(
    ax, sae: dict, band_mean: float, band_std: float
) -> None:
    """3B: per-cell-type SAE saturate-patch effect against the random band.

    Each cell type's signed ``saturate_delta_r2_mean`` is drawn as a lollipop,
    sorted by value. The random-control band (mean plus or minus one standard
    deviation) is shaded across the panel. Every cell type falls inside the
    band. Splatter and Deep-layer intratelencephalic are annotated
    symmetrically.
    """
    delta_by_ct = {
        str(e["ct_name"]): float(e["saturate_delta_r2_mean"])
        for e in sae["per_ct"]
    }
    items = sorted(delta_by_ct.items(), key=lambda kv: kv[1])
    names = [nm for nm, _ in items]
    vals = np.array([v for _, v in items])
    y = np.arange(len(names))

    # Random-control band (mean +/- std) and its center line.
    ax.axvspan(
        band_mean - band_std, band_mean + band_std,
        color=_BAND_COLOR, alpha=0.55, zorder=1,
        label="random-control band (mean +/- 1 SD)",
    )
    ax.axvline(0.0, color="#9aa1a9", linewidth=0.8, zorder=2)

    ax.hlines(y, 0.0, vals, color=_LOLLI_COLOR, linewidth=0.9, zorder=3)
    ax.scatter(vals, y, s=14, color=_LOLLI_COLOR, edgecolor="white",
               linewidth=0.4, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=4.6)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel("SAE causal-patch effect (delta R squared)")
    ax.set_title(
        "SAE causal-patch effect by cell type vs random-control band",
        fontsize=8.0,
    )
    fmt_axes(ax, grid_major=False)
    ax.grid(True, axis="x", which="major", linewidth=0.6, color="#eef0f2",
            zorder=0)
    ax.set_axisbelow(True)

    # Symmetric annotation of the two focal cell types.
    for ct, dx in (("Splatter", 14), ("Deep-layer intratelencephalic", 14)):
        yi = names.index(ct)
        ax.annotate(
            f"{_DISCUSSED.get(ct, ct)}\n{delta_by_ct[ct]:+.2e}",
            xy=(delta_by_ct[ct], yi), xytext=(dx, 0),
            textcoords="offset points", ha="left", va="center",
            fontsize=5.4, color="#2b2b2b",
            arrowprops=dict(arrowstyle="-", color="#9aa1a9", linewidth=0.6),
        )
    ax.legend(loc="lower right", fontsize=5.2, frameon=True, framealpha=0.95)


# ---------------------------------------------------------------------------
# Panel 3C: global to residual attribution shift
# ---------------------------------------------------------------------------


def _render_panel_c(
    ax,
    ct_order: list[str],
    global_rank: dict[str, int],
    residual_rank: dict[str, int],
    residual_top: str,
    top_k: int = 6,
) -> None:
    """3C: top attribution cell types, global model versus residual model.

    Shows the union of the global-model top-k and residual-model top-k
    attribution cell types as a paired ranking. A line connects each type's
    global rank (left) to its residual rank (right). ``residual_top`` is the
    rank-1 cell type on the residual axis (computed from the data), emphasized
    together with the discussed cell types.
    """
    keep = [ct for ct in ct_order if global_rank[ct] <= top_k
            or residual_rank[ct] <= top_k]
    # Inner x-span so the CT end-labels sit in the outer margins clear of the
    # rank numbers and the right edge.
    x_left, x_right = 0.12, 0.88

    for ct in keep:
        lr, rr = global_rank[ct], residual_rank[ct]
        emphasised = ct in _DISCUSSED or ct == residual_top
        color = _ACCENT if emphasised else _SHIFT_COLOR
        lw = 1.6 if emphasised else 0.9
        alpha = 0.95 if emphasised else 0.6
        ax.plot([x_left, x_right], [lr, rr], color=color, linewidth=lw,
                alpha=alpha, zorder=3 if emphasised else 2,
                solid_capstyle="round")
        ax.scatter([x_left, x_right], [lr, rr], s=16, color=color,
                   edgecolor="white", linewidth=0.5,
                   zorder=4 if emphasised else 3)
        short = _DISCUSSED.get(ct, ct)
        ax.annotate(f"{short}", xy=(x_left, lr), xytext=(-7, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=5.4,
                    color=color if emphasised else "#555555",
                    fontweight="bold" if emphasised else "normal")
        ax.annotate(f"{short}", xy=(x_right, rr), xytext=(7, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=5.4,
                    color=color if emphasised else "#555555",
                    fontweight="bold" if emphasised else "normal")

    n_ct = len(ct_order)
    ax.set_ylim(max(r for ct in keep for r in (global_rank[ct],
                                               residual_rank[ct])) + 0.7, 0.3)
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([x_left, x_right])
    ax.set_xticklabels(["global\ncognition", "residual\ncognition"],
                       fontsize=7.0)
    # The CT end-labels and connecting lines carry the ranking; integer rank
    # ticks would collide with the left labels, so the y-axis is left bare and
    # the title states that rank 1 is the top of the attribution axis.
    ax.set_yticks([])
    ax.set_title(
        "Attribution shifts when pathology is residualized out\n"
        "(rank 1 = top attribution cell type)",
        fontsize=8.0,
    )
    fmt_axes(ax, grid_major=False)
    ax.grid(True, axis="y", which="major", linewidth=0.6, color="#eef0f2",
            zorder=0)
    ax.set_axisbelow(True)
    for xv in (x_left, x_right):
        ax.axvline(xv, color="#d4d8dd", linewidth=0.8, zorder=1)


# ---------------------------------------------------------------------------
# Figure assembly + main
# ---------------------------------------------------------------------------


def build_figure(
    ct_order: list[str],
    global_rank: dict[str, int],
    mod_rank: dict[str, int],
    residual_rank: dict[str, int],
    sae: dict,
    band_mean: float,
    band_std: float,
    residual_top: str,
):
    """Assemble 3A (hero, left) with 3B and 3C stacked on the right."""
    fig = plt.figure(figsize=(12.0, 6.6))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0],
        wspace=0.42, hspace=0.5,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    _render_panel_a(ax_a, ct_order, global_rank, mod_rank)
    _render_panel_b(ax_b, sae, band_mean, band_std)
    _render_panel_c(ax_c, ct_order, global_rank, residual_rank, residual_top)

    for ax, tag in ((ax_a, "A"), (ax_b, "B"), (ax_c, "C")):
        add_panel_letter(ax, tag)
    return fig


def main() -> int:
    """Build Figure 3 from the named sources and write png + pdf at 600 DPI."""
    apply_theme("paper")
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    sae = json.loads(_SAE_JSON.read_text())
    # SAE baseline + random-control structural checks (no pinned number): the
    # baseline R-squared must be finite and the random-control count positive so
    # a corrupt or empty SAE patch file is caught. The actual values render as
    # they are in the current file (which may still be regenerating).
    if not np.isfinite(float(sae["encoder_baseline_mean_r2"])):
        raise ValueError(
            f"SAE encoder_baseline_mean_r2 = {sae['encoder_baseline_mean_r2']} "
            "is not finite"
        )
    if int(sae["n_random_controls"]) <= 0:
        raise ValueError(
            f"SAE n_random_controls = {sae['n_random_controls']} is not positive"
        )

    ct_order = _canonical_ct_order(sae)

    # Global predictive attribution ranks (mean|IG|), structural check.
    mean_ig = _per_ct_mean_abs_ig(_GLOBAL_NPZ)
    global_rank = _global_ranks(ct_order, mean_ig)

    # Moderation-consensus ranks.
    mod = pd.read_csv(_MOD_CSV)
    mod_rank = _mod_ranks(mod)

    # Residual-model attribution ranks (same mean|IG| computation).
    mean_ig_res = _per_ct_mean_abs_ig(_RESIDUAL_NPZ)
    residual_rank = _residual_ranks(ct_order, mean_ig_res)

    # Residual-model attribution leader, computed from the data (rank-1 cell
    # type on the residual axis), emphasized in panel 3C. Not a hardcoded name.
    residual_top = min(residual_rank, key=residual_rank.get)

    band_mean, band_std = _sae_band(sae)

    print(
        "rendered from current sources: "
        f"global rank-1 CT={min(global_rank, key=global_rank.get)}; "
        f"residual rank-1 CT={residual_top}; "
        f"SAE band mean={band_mean:.3e} std={band_std:.3e}",
        flush=True,
    )

    fig = build_figure(
        ct_order, global_rank, mod_rank, residual_rank, sae,
        band_mean, band_std, residual_top,
    )
    # save_fig applies the centralized paper-axes pass and writes the PNG at
    # 600 DPI, then writes the manuscript PDF copy at the same DPI when
    # include_pdf=True (the default formats stay PNG-only for other callers).
    written = save_fig(fig, _OUT_STEM, dpi=600, formats=("png",), include_pdf=True)
    plt.close(fig)
    for path in written:
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
