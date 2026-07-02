"""Supplementary Figure S1: calibration of the composite predictive intervals.

Two-panel figure read entirely from one existing canonical output (no model or
analysis recompute). It documents that the per-subject TabPFN-sigma proxy is
over-confident in absolute scale yet still ranks predictive risk:

  S1A (reliability diagram)
      Empirical coverage on the y axis against the nominal level on the x axis
      for seven nominal levels (0.1, 0.25, 0.5, 0.68, 0.8, 0.9, 0.95), with the
      identity diagonal. The coverage curve sits below the diagonal at every
      level, the signature of an over-confident interval. The per-level
      shortfall (nominal minus empirical) lands between 3 and 7 percentage
      points across the 0.5 to 0.95 levels.

  S1B (uncertainty ranks risk)
      Mean absolute residual by TabPFN-sigma quartile (Q1 low sigma to Q4 high
      sigma). The mean absolute residual rises monotonically across the four
      quartiles, so although the absolute scale is over-confident the
      uncertainty ordering is informative. Annotated with the Spearman rho
      between absolute residual and sigma.

Input (read-only):
  outputs/canonical/interpretability/calibration_summary.json

Output:
  outputs/canonical/manuscript_figures/figS1_calibration.{png,pdf}

Style: src/visualization/theme.py (apply_theme + save_fig at 600 DPI). No em
dashes or en dashes in any rendered text or comment; hyphens only in compound
words. No cell-type or gene highlight. pathlib for all paths.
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
    add_panel_letter,
    apply_theme,
    fmt_axes,
    save_fig,
)

# ---------------------------------------------------------------------------
# Paths (one read-only input; one output stem)
# ---------------------------------------------------------------------------

_CALIB_JSON = (
    _ROOT / "outputs/canonical/interpretability/calibration_summary.json"
)
_OUT_STEM = _ROOT / "outputs/canonical/manuscript_figures/figS1_calibration"

# Colors: one neutral hue for the empirical coverage curve, one for the quartile
# bars. These encode the figure content only, not any cell-type or gene
# identity, so no per-entity highlight is implied.
_COVERAGE_COLOR = "#1f77b4"   # tab10 blue: empirical coverage curve
_QUARTILE_COLOR = "#7570b3"   # Dark2 purple: residual by sigma quartile
_DIAGONAL_COLOR = "#404040"   # neutral grey: identity diagonal


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _load_calibration(json_path: Path) -> dict:
    """Load the calibration-summary JSON; return the parsed dict."""
    if not json_path.is_file():
        raise FileNotFoundError(
            f"calibration_summary.json not found at {json_path}; "
            "run the calibration step first"
        )
    return json.loads(json_path.read_text())


def _coverage_curve(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (nominal_levels, empirical_coverage) aligned arrays.

    The empirical coverage is looked up per nominal level via the
    ``coverage_at_{level}`` key so the curve order follows ``nominal_levels``
    exactly (no reliance on dict insertion order).
    """
    levels = np.asarray(data["nominal_levels"], dtype=float)
    cov_map = data["coverage_by_nominal"]
    coverage = np.asarray(
        [float(cov_map[f"coverage_at_{lvl:g}"]) for lvl in levels],
        dtype=float,
    )
    return levels, coverage


def _quartile_residuals(data: dict) -> tuple[list[str], np.ndarray]:
    """Return (quartile_labels, mean_abs_residual) in Q1 to Q4 order."""
    per_q = data["per_sigma_quartile_residual"]
    keys = ["Q1 (low sigma)", "Q2", "Q3", "Q4 (high sigma)"]
    labels = ["Q1\n(low sigma)", "Q2", "Q3", "Q4\n(high sigma)"]
    residuals = np.asarray(
        [float(per_q[k]["mean_abs_residual"]) for k in keys], dtype=float
    )
    return labels, residuals


def _guard_calibration(data: dict) -> None:
    """Assert every plotted calibration quantity is present and valid.

    Structural only: in data-collection mode the figure renders whatever the
    current calibration_summary.json says, so no headline number, monotonicity,
    or over-confidence direction is pinned. The guard verifies the coverage
    curve aligns with the nominal levels and lies in [0, 1], the quartile
    residuals are finite, the PIT KS p and Spearman p are valid probabilities,
    and the Spearman rho is in [-1, 1]. A corrupt or mis-keyed source file is
    caught without asserting a predisposed claim.
    """
    levels, coverage = _coverage_curve(data)
    if levels.shape != coverage.shape or levels.ndim != 1 or levels.size == 0:
        raise ValueError(
            f"nominal_levels / coverage shape mismatch: {levels.shape} vs "
            f"{coverage.shape}"
        )
    if not np.all(np.isfinite(coverage)) or np.any(coverage < 0.0) or np.any(
        coverage > 1.0
    ):
        raise ValueError(
            f"empirical coverage outside [0, 1] or non-finite: "
            f"{coverage.tolist()!r}"
        )

    pit_p = float(data["pit_ks_pvalue"])
    if not (0.0 <= pit_p <= 1.0):
        raise ValueError(f"pit_ks_pvalue = {pit_p!r} is not a valid probability")

    rho = float(data["abs_residual_vs_sigma_spearman_rho"])
    if not (-1.0 <= rho <= 1.0):
        raise ValueError(
            f"abs_residual_vs_sigma_spearman_rho = {rho!r} is outside [-1, 1]"
        )
    rho_p = float(data["abs_residual_vs_sigma_spearman_pvalue"])
    if not (0.0 <= rho_p <= 1.0):
        raise ValueError(
            f"abs_residual_vs_sigma_spearman_pvalue = {rho_p!r} is not a "
            "valid probability"
        )

    _labels, residuals = _quartile_residuals(data)
    if not np.all(np.isfinite(residuals)) or residuals.size != 4:
        raise ValueError(
            f"per-sigma-quartile mean_abs_residual invalid: {residuals.tolist()!r}"
        )


# ---------------------------------------------------------------------------
# Panel S1A: reliability diagram (empirical coverage vs nominal level)
# ---------------------------------------------------------------------------


def _render_reliability_panel(ax, data: dict) -> None:
    """Render empirical coverage against nominal level with the identity line.

    The coverage curve sits below the identity diagonal at every level (the
    over-confidence signature). A shaded band between the diagonal and the
    coverage curve makes the per-level shortfall visible, and a text box reports
    the shortfall range and the PIT KS p value.
    """
    levels, coverage = _coverage_curve(data)
    pit_p = float(data["pit_ks_pvalue"])

    # Identity diagonal (perfect calibration).
    ax.plot(
        [0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.0,
        color=_DIAGONAL_COLOR, zorder=2, label="perfect calibration",
    )
    # Shade the gap between the diagonal and the empirical curve so the
    # over-confidence shortfall reads at a glance.
    ax.fill_between(
        levels, coverage, levels, color=_COVERAGE_COLOR, alpha=0.12,
        linewidth=0, zorder=1,
    )
    # Empirical coverage curve with filled markers (white edge per house style).
    ax.plot(
        levels, coverage, marker="o", linewidth=1.4, color=_COVERAGE_COLOR,
        markeredgecolor="white", markeredgewidth=0.8, zorder=3,
        label="empirical coverage",
    )

    # Per-level shortfall band over the 0.5 to 0.95 levels, plus the PIT KS p.
    mask = levels >= 0.5
    shortfall_pp = (levels[mask] - coverage[mask]) * 100.0
    lo_pp = float(np.min(shortfall_pp))
    hi_pp = float(np.max(shortfall_pp))
    ax.text(
        0.04, 0.96,
        "nominal minus empirical coverage:\n"
        f"{lo_pp:.0f} to {hi_pp:.0f} percentage points\n"
        "(0.5 to 0.95 levels)\n"
        f"PIT KS p = {pit_p:.1e}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="white",
            edgecolor="#cccccc", linewidth=0.6, alpha=0.95,
        ),
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlabel("nominal level")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Reliability diagram", fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(
        fontsize=6.8, loc="lower right", handlelength=1.6, framealpha=0.95,
    )
    fmt_axes(ax)


# ---------------------------------------------------------------------------
# Panel S1B: mean absolute residual by TabPFN-sigma quartile
# ---------------------------------------------------------------------------


def _render_quartile_panel(ax, data: dict) -> None:
    """Render mean absolute residual by TabPFN-sigma quartile.

    One bar per sigma quartile (Q1 low to Q4 high). The monotone rise shows the
    uncertainty ordering tracks predictive risk even though the absolute scale
    is over-confident. Annotated with the Spearman rho between absolute residual
    and sigma and its p value.
    """
    labels, residuals = _quartile_residuals(data)
    rho = float(data["abs_residual_vs_sigma_spearman_rho"])
    rho_p = float(data["abs_residual_vs_sigma_spearman_pvalue"])

    x = np.arange(len(labels))
    bars = ax.bar(
        x, residuals, width=0.62, color=_QUARTILE_COLOR,
        edgecolor="black", linewidth=0.8, zorder=3,
    )
    for rect, val in zip(bars, residuals):
        ax.text(
            rect.get_x() + rect.get_width() / 2, val + 0.012,
            f"{val:.3f}", ha="center", va="bottom", fontsize=7.5,
        )

    # Spearman annotation: the uncertainty ordering is informative even with the
    # absolute scale over-confident.
    ax.text(
        0.04, 0.96,
        f"Spearman rho = {rho:.3f}\n(p = {rho_p:.1e})\n"
        "uncertainty ordering\nranks residual size",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="white",
            edgecolor="#cccccc", linewidth=0.6, alpha=0.95,
        ),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("TabPFN-sigma quartile")
    ax.set_ylabel("mean absolute residual")
    ax.set_ylim(0.0, max(residuals) * 1.18)
    ax.set_title("Uncertainty ranks predictive risk", fontsize=9)
    fmt_axes(ax)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------


def render_figure(json_path: Path, out_stem: Path) -> list[Path]:
    """Build the two-panel calibration figure and write png plus pdf."""
    apply_theme("paper")
    data = _load_calibration(json_path)
    _guard_calibration(data)

    fig, (ax_a, ax_b) = plt.subplots(
        nrows=1, ncols=2, figsize=(8.6, 4.0),
    )

    _render_reliability_panel(ax_a, data)
    _render_quartile_panel(ax_b, data)

    # Panel letters.
    for ax, letter in ((ax_a, "A"), (ax_b, "B")):
        add_panel_letter(ax, letter, x=-0.16, fontsize=12, ha="left")

    fig.tight_layout()

    # save_fig writes PNG at 600 DPI and the manuscript PDF copy at the same
    # DPI when include_pdf=True.
    written = save_fig(fig, out_stem, dpi=600, formats=("png",), include_pdf=True)

    plt.close(fig)
    return written


def main() -> int:
    out_stem = _OUT_STEM
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    written = render_figure(_CALIB_JSON, out_stem)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
