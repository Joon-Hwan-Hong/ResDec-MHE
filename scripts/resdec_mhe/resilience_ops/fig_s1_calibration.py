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


# Manuscript anchor values for the calibration headline numbers. The guard below
# reads each quantity back from the loaded JSON and asserts it is within
# tolerance of these hardcoded anchors, so an upstream regeneration that shifts a
# headline number is caught here rather than silently shipped into the figure.
_ANCHOR_COVERAGE_AT_050 = (0.4302, 1e-3)
_ANCHOR_COVERAGE_AT_090 = (0.8547, 1e-3)
_ANCHOR_PIT_KS_PVALUE = (5.93e-4, 1e-4)
_ANCHOR_SPEARMAN_RHO = (0.263, 1e-3)
_ANCHOR_SPEARMAN_PVALUE = (1.3e-9, 1e-10)
# Quartile mean absolute residuals (Q1 low sigma to Q4 high sigma).
_ANCHOR_QUARTILE_RESIDUALS = ((0.503, 0.589, 0.702, 0.885), 1e-3)
# Per-level shortfall (nominal minus empirical) in percentage points for the
# 0.5, 0.68, 0.8, 0.9, 0.95 levels. The reliability annotation states the
# shortfall sits in the 3 to 7 pp band, so the guard pins both the band and the
# exact per-level values.
_ANCHOR_SHORTFALL_PP = ((7.0, 5.4, 4.6, 4.5, 3.3), 0.05)
_SHORTFALL_BAND_PP = (3.0, 7.0)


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
    """Assert the calibration headline numbers match their anchors.

    Reads each value straight from the loaded JSON and compares it to the
    hardcoded manuscript anchor. Raises ValueError naming the offending quantity
    on any mismatch, so a regenerated source file that moved a headline number
    cannot silently ship a different figure.
    """
    levels, coverage = _coverage_curve(data)

    cov_map = data["coverage_by_nominal"]
    for level_key, (anchor, atol) in (
        ("coverage_at_0.5", _ANCHOR_COVERAGE_AT_050),
        ("coverage_at_0.9", _ANCHOR_COVERAGE_AT_090),
    ):
        value = float(cov_map[level_key])
        if not np.isclose(value, anchor, rtol=0.0, atol=atol):
            raise ValueError(
                f"{level_key} = {value!r} disagrees with manuscript anchor "
                f"{anchor} (atol {atol})"
            )

    pit_p = float(data["pit_ks_pvalue"])
    anchor_p, atol_p = _ANCHOR_PIT_KS_PVALUE
    if not np.isclose(pit_p, anchor_p, rtol=0.0, atol=atol_p):
        raise ValueError(
            f"pit_ks_pvalue = {pit_p!r} disagrees with manuscript anchor "
            f"{anchor_p} (atol {atol_p})"
        )

    rho = float(data["abs_residual_vs_sigma_spearman_rho"])
    anchor_rho, atol_rho = _ANCHOR_SPEARMAN_RHO
    if not np.isclose(rho, anchor_rho, rtol=0.0, atol=atol_rho):
        raise ValueError(
            f"abs_residual_vs_sigma_spearman_rho = {rho!r} disagrees with "
            f"manuscript anchor {anchor_rho} (atol {atol_rho})"
        )

    rho_p = float(data["abs_residual_vs_sigma_spearman_pvalue"])
    anchor_rho_p, atol_rho_p = _ANCHOR_SPEARMAN_PVALUE
    if not np.isclose(rho_p, anchor_rho_p, rtol=0.0, atol=atol_rho_p):
        raise ValueError(
            f"abs_residual_vs_sigma_spearman_pvalue = {rho_p!r} disagrees with "
            f"manuscript anchor {anchor_rho_p} (atol {atol_rho_p})"
        )

    _labels, residuals = _quartile_residuals(data)
    anchor_q, atol_q = _ANCHOR_QUARTILE_RESIDUALS
    if not np.allclose(residuals, np.asarray(anchor_q), rtol=0.0, atol=atol_q):
        raise ValueError(
            f"per-sigma-quartile mean_abs_residual = {residuals.tolist()!r} "
            f"disagrees with manuscript anchor {list(anchor_q)} (atol {atol_q})"
        )
    if not np.all(np.diff(residuals) > 0):
        raise ValueError(
            "per-sigma-quartile mean_abs_residual is not strictly increasing "
            f"across Q1 to Q4: {residuals.tolist()!r}; the monotone-risk claim "
            "would be false"
        )

    # Reliability shortfall: nominal minus empirical (in pp) for the 0.5 to 0.95
    # levels. Verify both the exact per-level values and the 3 to 7 pp band that
    # the panel annotation states.
    mask = levels >= 0.5
    shortfall_pp = (levels[mask] - coverage[mask]) * 100.0
    anchor_sf, atol_sf = _ANCHOR_SHORTFALL_PP
    if not np.allclose(shortfall_pp, np.asarray(anchor_sf), rtol=0.0, atol=atol_sf):
        raise ValueError(
            f"per-level shortfall (pp) = {shortfall_pp.tolist()!r} disagrees "
            f"with manuscript anchor {list(anchor_sf)} (atol {atol_sf})"
        )
    lo_band, hi_band = _SHORTFALL_BAND_PP
    if not (np.all(shortfall_pp >= lo_band - atol_sf)
            and np.all(shortfall_pp <= hi_band + atol_sf)):
        raise ValueError(
            f"per-level shortfall (pp) = {shortfall_pp.tolist()!r} leaves the "
            f"{lo_band:g} to {hi_band:g} pp band asserted by the annotation"
        )
    # Over-confidence direction: empirical coverage below nominal at every one
    # of the seven levels.
    if not np.all(coverage < levels):
        raise ValueError(
            "empirical coverage is not below nominal at every level; the "
            f"over-confidence claim would be false: coverage={coverage.tolist()!r}"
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
        "empirical coverage "
        f"{lo_pp:.0f} to {hi_pp:.0f} percentage points\n"
        "below nominal at every level\n"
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
    written = render_figure(_CALIB_JSON, out_stem)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
