"""Manuscript Figure 4: tail calibration of quantile-regression intervals.

Two-panel figure read entirely from one existing canonical output (no model or
analysis recompute). At the upper tail (tau = 0.9) it contrasts three
confidence-interval constructions for the per-(cell type, gene) quantile
slopes, on two matched sets of 175 cells each:

  significant
      cells whose analytic interval excludes zero at the sig threshold.
  control
      cells drawn at the control threshold (expected to include zero).

  4A (interval width)
      The median CI width ratio of the analytic interval over the studentized
      bootstrap interval at tau = 0.9, for the significant and control cell
      sets. A ratio below 1.0 means the analytic interval is narrower. The
      significant value (0.728) reads as the analytic interval being about 27
      percent narrower than studentized. A reference line marks ratio = 1.0.

  4B (significance agreement)
      For the 175 significant cells and the 175 control cells, the fraction of
      cells whose interval excludes zero under the analytic, studentized, and
      percentile constructions. Grouped bars colored by interval method. On the
      significant cells the studentized construction agrees with the analytic
      construction on 1.000 of cells, while the control cells continue to
      include zero. A companion inset overlays the studentized median tail
      t-star interval against the nominal plus or minus 1.96 to show the tail
      t-star is wider than nominal.

Input (read-only):
  outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference/
    quantile_regression/tail_calibration/tail_calibration.json

Output:
  outputs/canonical/manuscript_figures/fig4_tail.{png,pdf}

Style: src/visualization/theme.py (apply_theme + save_fig at 600 DPI). No em
dashes or en dashes in any rendered text; hyphens only in compound words. No
cell-type or gene highlight; color encodes the interval method (analytic,
percentile, studentized) only. pathlib for all paths.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.visualization.theme import (  # noqa: E402
    apply_theme,
    fmt_axes,
    save_fig,
)

# ---------------------------------------------------------------------------
# Paths (one read-only input; one output stem)
# ---------------------------------------------------------------------------

_TAIL_JSON = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cohort_inference/quantile_regression/tail_calibration"
    / "tail_calibration.json"
)
_OUT_STEM = _ROOT / "outputs/canonical/manuscript_figures/fig4_tail"

# Interval-method colors (Dark2 slice): one stable hue per construction so the
# legend reads by method, never by cell type or gene. Order matches the
# panel-4B grouped bars and the ratio-panel labels.
_METHOD_COLORS = {
    "analytic": "#1b9e77",     # Dark2 teal
    "percentile": "#d95f02",   # Dark2 orange
    "studentized": "#7570b3",  # Dark2 purple
}

# Neutral hues for the two matched cell sets in panel 4A (NOT cell-type
# identities; these are the significant / control groupings the JSON defines).
_GROUP_COLORS = {
    "significant": "#4d4d4d",  # dark neutral grey
    "control": "#bdbdbd",      # light neutral grey
}

_TAU = 0.9


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _load_tail(json_path: Path) -> dict:
    """Load the tail-calibration summary JSON; return the parsed dict."""
    if not json_path.is_file():
        raise FileNotFoundError(
            f"tail_calibration.json not found at {json_path}; "
            "run the tail-calibration step first"
        )
    return json.loads(json_path.read_text())


# Manuscript anchor values for the tail-calibration headline numbers. The guard
# below reads each quantity back from the loaded JSON groups and asserts it is
# within tolerance of these hardcoded anchors, so an upstream regeneration that
# shifts a headline number is caught here rather than silently shipped into the
# figure.
_ANCHOR_N_CELLS = 175  # both significant and control matched sets
_ANCHOR_SIG_WIDTH_RATIO = (0.728, 5e-3)  # analytic over studentized, tau = 0.9
_ANCHOR_NOMINAL_T_STAR = (1.959964, 1e-3)


def _guard_tail_groups(groups: dict) -> None:
    """Assert the tail-calibration headline numbers match their anchors.

    Reads each value straight from the loaded JSON groups and compares it to the
    hardcoded manuscript anchor. Raises ValueError naming the offending quantity
    on any mismatch, so a regenerated source file that moved a headline number
    cannot silently ship a different figure.
    """
    sig = groups["significant"]
    ctrl = groups["control"]

    for label, n_cells in (
        ("significant", int(sig["n_cells"])),
        ("control", int(ctrl["n_cells"])),
    ):
        if n_cells != _ANCHOR_N_CELLS:
            raise ValueError(
                f"{label} n_cells = {n_cells} disagrees with manuscript anchor "
                f"{_ANCHOR_N_CELLS}; refusing to plot a different number"
            )

    ratio = float(sig["median_ci_width_ratio_analytic_over_stud"])
    anchor, atol = _ANCHOR_SIG_WIDTH_RATIO
    if not np.isclose(ratio, anchor, rtol=0.0, atol=atol):
        raise ValueError(
            f"significant median_ci_width_ratio_analytic_over_stud = {ratio!r} "
            f"disagrees with manuscript anchor {anchor} (atol {atol})"
        )

    frac_agree = float(sig["frac_stud_agrees_with_analytic_significance"])
    if frac_agree != 1.0:
        raise ValueError(
            "significant frac_stud_agrees_with_analytic_significance = "
            f"{frac_agree!r} disagrees with manuscript anchor 1.0"
        )

    t_nom = float(sig["nominal_t_star"])
    anchor_t, atol_t = _ANCHOR_NOMINAL_T_STAR
    if not np.isclose(t_nom, anchor_t, rtol=0.0, atol=atol_t):
        raise ValueError(
            f"nominal_t_star = {t_nom!r} disagrees with manuscript anchor "
            f"{anchor_t} (atol {atol_t})"
        )


# ---------------------------------------------------------------------------
# Panel 4A: interval width ratio (analytic over studentized)
# ---------------------------------------------------------------------------


def _render_width_panel(ax, groups: dict) -> None:
    """Render the analytic-over-studentized median CI width ratio.

    One bar per matched cell set (significant, control). A reference line at
    ratio 1.0 separates "analytic narrower" (below) from "analytic wider"
    (above). The significant bar is annotated with its percent-narrower
    reading.
    """
    order = ["significant", "control"]
    ratios = [
        float(groups[g]["median_ci_width_ratio_analytic_over_stud"])
        for g in order
    ]
    x = np.arange(len(order))
    colors = [_GROUP_COLORS[g] for g in order]

    bars = ax.bar(
        x, ratios, width=0.6, color=colors,
        edgecolor="black", linewidth=0.8, zorder=3,
    )

    # Reference line: ratio = 1.0 means the two intervals are equally wide.
    ax.axhline(
        1.0, color="#404040", linestyle="--", linewidth=1.0, zorder=2,
    )
    ax.text(
        len(order) - 0.5, 1.005, "equal width (ratio 1.0)",
        ha="right", va="bottom", fontsize=6.5, color="#404040",
    )

    # Value labels above each bar.
    for rect, val in zip(bars, ratios):
        ax.text(
            rect.get_x() + rect.get_width() / 2, val + 0.012,
            f"{val:.3f}", ha="center", va="bottom", fontsize=7.5,
        )

    # Percent-narrower annotation tied to the significant bar.
    sig_pct = (1.0 - ratios[0]) * 100.0
    ax.annotate(
        f"analytic about {sig_pct:.0f} percent\nnarrower than studentized",
        xy=(0, ratios[0]),
        xytext=(0.05, 0.45),
        textcoords="axes fraction",
        fontsize=7.0, ha="left", va="center",
        arrowprops=dict(
            arrowstyle="-|>", color="black", linewidth=0.8,
            shrinkA=2.0, shrinkB=3.0, mutation_scale=10,
        ),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{g}\n(n = {int(groups[g]['n_cells'])})" for g in order],
        fontsize=8,
    )
    ax.set_ylabel("median CI width ratio\n(analytic over studentized)")
    ax.set_ylim(0.0, 1.18)
    ax.set_title(
        f"Tail interval width at tau = {_TAU:g}", fontsize=9,
    )
    fmt_axes(ax)


# ---------------------------------------------------------------------------
# Panel 4B: significance agreement across the three constructions
# ---------------------------------------------------------------------------


def _render_agreement_panel(ax, groups: dict) -> None:
    """Render grouped bars of frac-excludes-zero by interval method.

    Two cell-set clusters (significant, control); within each, one bar per
    construction (analytic, studentized, percentile), colored by method. The
    studentized-vs-analytic agreement on the significant set and the
    zero-inclusion of the controls are annotated.
    """
    methods = ["analytic", "studentized", "percentile"]
    method_keys = {
        "analytic": "frac_analytic_excludes_zero",
        "studentized": "frac_stud_excludes_zero",
        "percentile": "frac_pct_excludes_zero",
    }
    cell_sets = ["significant", "control"]

    n_methods = len(methods)
    bar_w = 0.24
    cluster_x = np.arange(len(cell_sets))

    for m_idx, method in enumerate(methods):
        offset = (m_idx - (n_methods - 1) / 2.0) * bar_w
        vals = [
            float(groups[cs][method_keys[method]]) for cs in cell_sets
        ]
        bars = ax.bar(
            cluster_x + offset, vals, width=bar_w,
            color=_METHOD_COLORS[method], edgecolor="black", linewidth=0.7,
            label=method, zorder=3,
        )
        for rect, val in zip(bars, vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2, val + 0.015,
                f"{val:.3f}", ha="center", va="bottom", fontsize=6.0,
            )

    # Agreement annotation: on the significant set the studentized construction
    # matches the analytic construction exactly. Placed over the significant
    # cluster, below the legend.
    frac_agree = float(
        groups["significant"]["frac_stud_agrees_with_analytic_significance"]
    )
    ax.annotate(
        f"studentized agreement\nwith analytic = {frac_agree:.3f}\n"
        "on significant cells",
        xy=(cluster_x[0], 1.0),
        xytext=(0.075, 0.70),
        textcoords="axes fraction",
        fontsize=6.8, ha="left", va="center",
        arrowprops=dict(
            arrowstyle="-|>", color="black", linewidth=0.8,
            shrinkA=2.0, shrinkB=3.0, mutation_scale=9,
        ),
    )
    # Controls-include-zero note sits in the mid gap, pointing down-right to
    # the (tiny) control bars; kept clear of the legend above it.
    ax.annotate(
        "controls continue\nto include zero",
        xy=(cluster_x[1] - 0.30, 0.063),
        xytext=(0.46, 0.14),
        textcoords="axes fraction",
        ha="center", va="bottom", fontsize=6.8, color="#303030",
        arrowprops=dict(
            arrowstyle="-|>", color="#303030", linewidth=0.7,
            shrinkA=1.5, shrinkB=2.0, mutation_scale=8,
        ),
    )

    ax.set_xticks(cluster_x)
    ax.set_xticklabels(
        [
            f"{cs}\n(n = {int(groups[cs]['n_cells'])})"
            for cs in cell_sets
        ],
        fontsize=8,
    )
    ax.set_ylabel("fraction of cells whose\ninterval excludes zero")
    ax.set_ylim(0.0, 1.16)
    ax.set_title(
        f"Significance agreement at tau = {_TAU:g}", fontsize=9,
    )
    ax.legend(
        title="interval method", fontsize=6.5, title_fontsize=7,
        loc="lower right", bbox_to_anchor=(0.998, 0.40), ncol=1,
        handlelength=1.2, framealpha=0.95,
    )
    fmt_axes(ax)

    # Inset: studentized median tail t-star interval vs the nominal interval.
    # Placed in the upper-right empty region (above the control cluster) so it
    # does not overlap the significant-cluster bars.
    _render_tstar_inset(ax, groups["significant"])


def _render_tstar_inset(ax, sig_group: dict) -> None:
    """Inset overlay: studentized tail t-star interval vs nominal +/- 1.96.

    Reuses the significant-group median studentized critical values
    (median_t_star_lo, median_t_star_hi) against the symmetric nominal
    interval (plus or minus nominal_t_star). The wider tail t-star is the
    point: the bootstrap critical values exceed the normal-theory ones.
    """
    ins = ax.inset_axes([0.575, 0.56, 0.40, 0.30])

    t_lo = float(sig_group["median_t_star_lo"])
    t_hi = float(sig_group["median_t_star_hi"])
    t_nom = float(sig_group["nominal_t_star"])

    # Two stacked horizontal interval bars.
    ins.plot(
        [t_lo, t_hi], [1, 1], color=_METHOD_COLORS["studentized"],
        linewidth=2.6, solid_capstyle="butt", zorder=3,
    )
    ins.plot(
        [-t_nom, t_nom], [0, 0], color="#404040",
        linewidth=2.6, solid_capstyle="butt", zorder=3,
    )
    # Endpoint ticks.
    for xv, yv, col in (
        (t_lo, 1, _METHOD_COLORS["studentized"]),
        (t_hi, 1, _METHOD_COLORS["studentized"]),
        (-t_nom, 0, "#404040"),
        (t_nom, 0, "#404040"),
    ):
        ins.plot(
            [xv, xv], [yv - 0.18, yv + 0.18], color=col,
            linewidth=1.2, zorder=4,
        )
    ins.axvline(0.0, color="#999999", linewidth=0.6, zorder=1)

    ins.set_yticks([0, 1])
    ins.set_yticklabels(
        [f"nominal +/- {t_nom:.2f}", "studentized\ntail t-star"],
        fontsize=5.2,
    )
    ins.set_ylim(-0.6, 1.6)
    ins.set_xlim(min(t_lo, -t_nom) - 0.35, max(t_hi, t_nom) + 0.35)
    ins.tick_params(axis="x", labelsize=5.2)
    ins.set_title("tail t-star wider than nominal", fontsize=5.6, pad=2)
    for spine in ("top", "right"):
        ins.spines[spine].set_visible(False)
    ins.grid(False)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------


def render_figure(json_path: Path, out_stem: Path) -> list[Path]:
    """Build the two-panel tail-calibration figure and write png plus pdf."""
    apply_theme("paper")
    data = _load_tail(json_path)
    groups = data["groups"]
    _guard_tail_groups(groups)

    fig, (ax_a, ax_b) = plt.subplots(
        nrows=1, ncols=2, figsize=(8.6, 4.0),
    )

    _render_width_panel(ax_a, groups)
    _render_agreement_panel(ax_b, groups)

    # Panel letters.
    for ax, letter in ((ax_a, "A"), (ax_b, "B")):
        ax.text(
            -0.16, 1.04, letter, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom", ha="left",
        )

    fig.tight_layout()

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
    written = render_figure(_TAIL_JSON, out_stem)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
