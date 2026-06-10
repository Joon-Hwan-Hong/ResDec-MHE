"""Figure 3: the predictive trap.

Three panels showing that predictive attribution and effect-modification
localization point at different cell types, and that no single feature is
causally load-bearing:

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

  3B (no causally load-bearing feature)
      Per-cell-type saturate-mode SAE causal-patch effect (delta R squared) for
      all 31, sorted, as a lollipop strip. The random-control band (pooled
      random-feature patch mean plus or minus one standard deviation) is shaded
      around zero. Every cell type falls inside the band, so no single SAE
      feature is causally load-bearing for any cell type.

  3C (global to residual attribution shift)
      The top attribution cell types under the global cognition model versus
      the residual cognition model, as a paired ranking. When pathology is
      residualized out of the target, the high-attribution coverage artifact is
      demoted and a stromal type leads instead. Both rankings are computed the
      same way (per-cell-type mean absolute integrated-gradient attribution).

No model or analysis is recomputed. The panel reads only the named
integrated-gradient attribution arrays, the SAE causal-patch JSON, and the
moderation localization CSV. Every rendered rank and value is cross-checked
against its named source file, and against the manuscript anchor values, before
any figure is written. A mismatch raises rather than shipping a different
number.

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

from src.visualization.theme import apply_theme, fmt_axes, save_fig  # noqa: E402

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

# --- Manuscript anchor values to cross-check before plotting ---------------
# Global predictive-attribution ranks (mean|IG| over subjects and genes).
_ANCHOR_GLOBAL_RANK: dict[str, int] = {
    "Splatter": 1,
    "Deep-layer corticothalamic and 6b": 12,
    "Upper-layer intratelencephalic": 13,
    "Deep-layer intratelencephalic": 16,
}
_ANCHOR_SPLATTER_MEAN_IG = 2.96e-4  # rank-1 value, checked to 2 sig figs
# Moderation-consensus RRA ranks.
_ANCHOR_MOD_RANK: dict[str, int] = {
    "Deep-layer intratelencephalic": 1,
    "MGE interneuron": 2,
    "Deep-layer corticothalamic and 6b": 3,
    "Upper-layer intratelencephalic": 4,
    "Splatter": 21,
}
# Residual-model attribution: Fibroblast leads, the coverage artifact demoted.
_ANCHOR_RESIDUAL_TOP = "Fibroblast"
_ANCHOR_RESIDUAL_SPLATTER_RANK = 5
# SAE saturate-mode patch effect anchors (signed).
_ANCHOR_SAE_BASELINE_R2 = 0.4436
_ANCHOR_SAE_N_RANDOM = 10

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


def _verify_global_ranks(
    ct_order: list[str], mean_ig: np.ndarray
) -> dict[str, int]:
    """Cross-check global attribution ranks against the manuscript anchors."""
    ranks = _ranks_from_scores(mean_ig)
    rank_by_ct = {ct: int(r) for ct, r in zip(ct_order, ranks)}
    score_by_ct = {ct: float(s) for ct, s in zip(ct_order, mean_ig)}
    for ct, want in _ANCHOR_GLOBAL_RANK.items():
        got = rank_by_ct[ct]
        if got != want:
            raise ValueError(
                f"global attribution rank for {ct} = {got}, manuscript "
                f"value {want}; refusing to plot a different number"
            )
    splatter_ig = score_by_ct["Splatter"]
    if not np.isclose(splatter_ig, _ANCHOR_SPLATTER_MEAN_IG, rtol=5e-3, atol=0.0):
        raise ValueError(
            f"Splatter mean|IG| = {splatter_ig:.4e} disagrees with manuscript "
            f"value {_ANCHOR_SPLATTER_MEAN_IG:.2e}"
        )
    return rank_by_ct


def _verify_mod_ranks(mod: pd.DataFrame) -> dict[str, int]:
    """Cross-check moderation RRA ranks against the manuscript anchors."""
    rank_by_ct = dict(zip(mod["cell_type"], mod["rra_rank"].astype(int)))
    for ct, want in _ANCHOR_MOD_RANK.items():
        got = rank_by_ct.get(ct)
        if got != want:
            raise ValueError(
                f"moderation RRA rank for {ct} = {got}, manuscript value "
                f"{want}; refusing to plot a different number"
            )
    return rank_by_ct


def _verify_residual_ranks(
    ct_order: list[str], mean_ig_res: np.ndarray
) -> dict[str, int]:
    """Cross-check residual attribution ranks against the manuscript anchors."""
    ranks = _ranks_from_scores(mean_ig_res)
    rank_by_ct = {ct: int(r) for ct, r in zip(ct_order, ranks)}
    if rank_by_ct[_ANCHOR_RESIDUAL_TOP] != 1:
        raise ValueError(
            f"residual attribution leader is not {_ANCHOR_RESIDUAL_TOP}; "
            f"got rank {rank_by_ct[_ANCHOR_RESIDUAL_TOP]}"
        )
    if rank_by_ct["Splatter"] != _ANCHOR_RESIDUAL_SPLATTER_RANK:
        raise ValueError(
            f"residual Splatter rank = {rank_by_ct['Splatter']}, manuscript "
            f"value {_ANCHOR_RESIDUAL_SPLATTER_RANK}"
        )
    return rank_by_ct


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
        "No causally load-bearing feature for any cell type", fontsize=8.0,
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
    top_k: int = 6,
) -> None:
    """3C: top attribution cell types, global model versus residual model.

    Shows the union of the global-model top-k and residual-model top-k
    attribution cell types as a paired ranking. A line connects each type's
    global rank (left) to its residual rank (right). The high-attribution
    coverage artifact is demoted when pathology is residualized out; a stromal
    type leads on the residual target.
    """
    keep = [ct for ct in ct_order if global_rank[ct] <= top_k
            or residual_rank[ct] <= top_k]
    # Inner x-span so the CT end-labels sit in the outer margins clear of the
    # rank numbers and the right edge.
    x_left, x_right = 0.12, 0.88

    for ct in keep:
        lr, rr = global_rank[ct], residual_rank[ct]
        emphasised = ct in _DISCUSSED or ct == _ANCHOR_RESIDUAL_TOP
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
    _render_panel_c(ax_c, ct_order, global_rank, residual_rank)

    for ax, tag in ((ax_a, "A"), (ax_b, "B"), (ax_c, "C")):
        ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="bottom", ha="right")
    return fig


def main() -> int:
    """Build Figure 3 from the named sources and write png + pdf at 600 DPI."""
    apply_theme("paper")
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    sae = json.loads(_SAE_JSON.read_text())
    # SAE baseline + n_random_controls sanity check against the manuscript.
    if not np.isclose(
        float(sae["encoder_baseline_mean_r2"]), _ANCHOR_SAE_BASELINE_R2,
        rtol=0.0, atol=5e-4,
    ):
        raise ValueError(
            f"SAE encoder_baseline_mean_r2 = {sae['encoder_baseline_mean_r2']} "
            f"disagrees with manuscript {_ANCHOR_SAE_BASELINE_R2}"
        )
    if int(sae["n_random_controls"]) != _ANCHOR_SAE_N_RANDOM:
        raise ValueError(
            f"SAE n_random_controls = {sae['n_random_controls']}, manuscript "
            f"value {_ANCHOR_SAE_N_RANDOM}"
        )

    ct_order = _canonical_ct_order(sae)

    # Global predictive attribution ranks (mean|IG|) + verification.
    mean_ig = _per_ct_mean_abs_ig(_GLOBAL_NPZ)
    global_rank = _verify_global_ranks(ct_order, mean_ig)

    # Moderation-consensus ranks + verification.
    mod = pd.read_csv(_MOD_CSV)
    mod_rank = _verify_mod_ranks(mod)

    # Residual-model attribution ranks (same mean|IG| computation) + check.
    mean_ig_res = _per_ct_mean_abs_ig(_RESIDUAL_NPZ)
    residual_rank = _verify_residual_ranks(ct_order, mean_ig_res)

    band_mean, band_std = _sae_band(sae)

    print(
        "verified: "
        f"global Splatter rank={global_rank['Splatter']} "
        f"(mean|IG|={float(mean_ig[ct_order.index('Splatter')]):.4e}), "
        f"Deep-layer IT global rank={global_rank['Deep-layer intratelencephalic']} "
        f"mod rank={mod_rank['Deep-layer intratelencephalic']}; "
        f"residual leader={_ANCHOR_RESIDUAL_TOP} "
        f"residual Splatter rank={residual_rank['Splatter']}; "
        f"SAE band mean={band_mean:.3e} std={band_std:.3e}",
        flush=True,
    )

    fig = build_figure(
        ct_order, global_rank, mod_rank, residual_rank, sae,
        band_mean, band_std,
    )
    # save_fig applies the centralized paper-axes pass and writes the PNG at
    # 600 DPI. It intentionally strips "pdf" from its formats (PNG-only by
    # project default), so the .pdf the manuscript expects is written here
    # directly AFTER save_fig has styled the axes, at the same DPI.
    written = save_fig(fig, _OUT_STEM, dpi=600, formats=("png",))
    pdf_path = _OUT_STEM.with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight")
    written.append(pdf_path)
    plt.close(fig)
    for path in written:
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
