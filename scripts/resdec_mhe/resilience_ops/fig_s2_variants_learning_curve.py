"""Supplementary Figure S2: residual-cognition variant models and learning curve.

Two-panel figure read entirely from existing canonical outputs (no model or
analysis recompute). It documents two robustness checks behind the predictor:

  S2A (variant models)
      R-squared of the three prediction targets, ordered from the easiest,
      most pathology-coupled target to the hardest, most pathology-orthogonal
      one: global cognition (R-squared 0.444), residual cognition residualized
      on global pathology (gpath_only, stacked R-squared 0.280), and residual
      cognition residualized on global pathology plus square-root tangle and
      amyloid burden (multi_axis, R-squared 0.184). Each target is paired with
      the TabPFN baseline trained on that same target, with 5-fold std
      whiskers. Removing more pathology variance leaves a smaller, harder
      resilience signal, which is the point of the panel.

  S2B (learning curve)
      R-squared against training-cohort size N for the global predictor.
      The four sub-sampled sizes (100, 200, 300, 400) each carry a cross-seed
      mean over 5 random subsamples with a std-across-seed-means band; the full
      N = 516 cohort is the single canonical run drawn with its 5-fold std
      whisker. The only robust claim, annotated on the panel, is that the full
      cohort beats every smaller sample. Pairwise differences among the
      sub-sampled sizes are not significant (all Wilcoxon p > 0.05 in
      k5_paired_stats.json), so the sub-N regime is noise-equivalent.

Inputs (read-only):
  outputs/canonical/p5_canonical_seed42/best_vs_tabpfn_summary.json
  outputs/canonical/cogn_residual/gpath_only/p5_rf_stacked_vs_canonical_summary.json
  outputs/canonical/cogn_residual/multi_axis/p5_seed42/best_vs_tabpfn_summary.json
  outputs/canonical/cogn_residual/multi_axis/p5_tabpfn_base_seed42/best_vs_tabpfn_summary.json
  outputs/canonical/learning_curve_k5/learning_curve_results.json
  outputs/canonical/learning_curve_k5/k5_paired_stats.json

Output:
  outputs/canonical/manuscript_figures/figS2_variants_learning_curve.{png,pdf}

Pairing note. Each residual model is paired with the TabPFN baseline trained on
the SAME residual target. For gpath_only that base is the tabpfn_only_base
column of p5_rf_stacked_vs_canonical_summary.json (mean 0.249). For multi_axis
that base is the tab_ge column of p5_tabpfn_base_seed42 (mean 0.142), whose
TabPFN cache is the multi_axis residual cache. The tab_ge column inside
multi_axis/p5_seed42 is TabPFN on the GLOBAL target (its tabpfn_dir is
data/canonical), so it is deliberately not used as the multi_axis residual base.

Style: src/visualization/theme.py (apply_theme + save_fig at 600 DPI). save_fig
strips "pdf" from formats by design, so the PDF is written explicitly at the
same DPI. No em dashes or en dashes in any rendered text or comment; hyphens
only in compound words. No cell-type or gene highlight (entities are models /
targets). pathlib for all paths.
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
    baseline_color,
    fmt_axes,
    save_fig,
)

# ---------------------------------------------------------------------------
# Paths (all read-only inputs; one output stem)
# ---------------------------------------------------------------------------

_GLOBAL_SUMMARY = (
    _ROOT / "outputs/canonical/p5_canonical_seed42/best_vs_tabpfn_summary.json"
)
_GPATH_STACKED = (
    _ROOT / "outputs/canonical/cogn_residual/gpath_only"
    / "p5_rf_stacked_vs_canonical_summary.json"
)
_MULTI_SUMMARY = (
    _ROOT / "outputs/canonical/cogn_residual/multi_axis/p5_seed42"
    / "best_vs_tabpfn_summary.json"
)
_MULTI_TABPFN_BASE = (
    _ROOT / "outputs/canonical/cogn_residual/multi_axis/p5_tabpfn_base_seed42"
    / "best_vs_tabpfn_summary.json"
)
_LEARNING_CURVE = (
    _ROOT / "outputs/canonical/learning_curve_k5/learning_curve_results.json"
)
_LEARNING_STATS = (
    _ROOT / "outputs/canonical/learning_curve_k5/k5_paired_stats.json"
)
_OUT_STEM = (
    _ROOT / "outputs/canonical/manuscript_figures"
    / "figS2_variants_learning_curve"
)

# Colors come from theme.py so identity is consistent across the figure set.
# The model bars use the paper accent (its own method); the TabPFN bars use the
# primary baseline color. Neither encodes any cell-type or gene identity.
_ACCENT = baseline_color("ResDec-MHE")        # "#1f77b4" tab10 blue
_TABPFN_COLOR = baseline_color("TabPFN-2.6")  # "#d62728" tab10 red
_CURVE_COLOR = "#1f77b4"                       # learning-curve sub-N line
_CANON_COLOR = "#d62728"                       # full-cohort N=516 marker
_SUBN_SEED_COLOR = "#9e9e9e"                   # per-seed jitter dots (sub-N)

# Sub-sampled cohort sizes that carry 5 seeds each; the full cohort is N=516.
_SUB_NS = (100, 200, 300, 400)
_FULL_N = 516


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"required input not found: {path}")
    return json.loads(path.read_text())


def _mean_std(values) -> tuple[float, float]:
    """Sample mean and std (ddof=1) of a 1D sequence, as plain floats."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1))


def _ours_per_fold_r2(summary: dict) -> list[float]:
    """Per-fold ResDec-MHE R-squared from a best_vs_tabpfn_summary dict."""
    return [float(f["ours"]["r2"]) for f in summary["per_fold"]]


def _tab_ge_per_fold_r2(summary: dict) -> list[float]:
    """Per-fold TabPFN (gene-expression) R-squared from a summary dict."""
    return [float(f["tab_ge"]["r2"]) for f in summary["per_fold"]]


# ---------------------------------------------------------------------------
# Manuscript anchors (guard reads each value back and asserts the match)
# ---------------------------------------------------------------------------

_ANCHOR_GLOBAL_R2 = (0.444, 3e-3)
_ANCHOR_GPATH_R2 = (0.280, 3e-3)
_ANCHOR_MULTI_R2 = (0.184, 5e-3)
_ANCHOR_LC_FULL_R2 = (0.444, 3e-3)
# Residual-target TabPFN bases. These pin each residual model to the TabPFN
# trained on its OWN residual target (the apples-to-apples base), so a
# regeneration that repointed a base at the global cache (0.399) is caught.
_ANCHOR_GPATH_TABPFN_R2 = (0.249, 3e-3)
_ANCHOR_MULTI_TABPFN_R2 = (0.142, 5e-3)
# Cross-seed means quoted in the manuscript / memory for the four sub-Ns.
_ANCHOR_LC_SUBN = ((0.346, 0.370, 0.353, 0.356), 2e-3)


def _build_variant_summary() -> dict:
    """Assemble the three-target R-squared comparison for panel S2A.

    Returns an ordered dict of target -> {"ours": (mean, std), "tabpfn":
    (mean, std)}. Targets are ordered global, gpath_only, multi_axis (easiest
    to hardest). Every value is derived from the named JSON files; the TabPFN
    base for each residual target is the TabPFN trained on that same residual
    target (see module docstring pairing note).
    """
    global_summary = _load_json(_GLOBAL_SUMMARY)
    gpath = _load_json(_GPATH_STACKED)
    multi_summary = _load_json(_MULTI_SUMMARY)
    multi_tab_base = _load_json(_MULTI_TABPFN_BASE)

    # gpath_only stacked-base R2 equals best_vs_tabpfn "ours"; tabpfn_only_base
    # is the TabPFN trained on the gpath residual target.
    gpath_ours = _mean_std(gpath["stacked_avg_base"])
    gpath_tab = _mean_std(gpath["tabpfn_only_base"])

    return {
        "global": {
            "label": "Global\ncognition",
            "ours": _mean_std(_ours_per_fold_r2(global_summary)),
            "tabpfn": _mean_std(_tab_ge_per_fold_r2(global_summary)),
        },
        "gpath_only": {
            "label": "Residual cognition\n(global pathology)",
            "ours": gpath_ours,
            "tabpfn": gpath_tab,
        },
        "multi_axis": {
            "label": "Residual cognition\n(pathology + tangle\n+ amyloid)",
            "ours": _mean_std(_ours_per_fold_r2(multi_summary)),
            "tabpfn": _mean_std(_tab_ge_per_fold_r2(multi_tab_base)),
        },
    }


def _build_learning_curve() -> dict:
    """Assemble the learning-curve series for panel S2B.

    Returns a dict with, for the sub-sampled sizes, the per-N cross-seed mean,
    std across the seed-level means, the per-seed means (for jitter dots), and
    the min and max seed-level mean; plus the full-cohort N=516 mean and its
    5-fold std. All values are read from learning_curve_results.json (per-seed)
    and k5_paired_stats.json (canonical reference).
    """
    records = _load_json(_LEARNING_CURVE)
    stats = _load_json(_LEARNING_STATS)

    sub: dict[int, dict] = {}
    for n in _SUB_NS:
        seed_means = [
            float(rec["mean_r2"]) for rec in records if int(rec["N"]) == n
        ]
        if not seed_means:
            raise ValueError(f"no learning-curve records for N={n}")
        mean, std = _mean_std(seed_means)
        sub[n] = {
            "mean": mean,
            "std": std,
            "seed_means": seed_means,
            "min": float(np.min(seed_means)),
            "max": float(np.max(seed_means)),
        }

    # Canonical full-cohort reference: mean plus 5-fold std (single run).
    canon_per_fold = [float(v) for v in stats["canonical_per_fold_r2"]]
    canon_mean = float(stats["canonical_mean"])
    canon_std = float(np.asarray(canon_per_fold, dtype=np.float64).std(ddof=1))

    # Largest pairwise p among the sub-N comparisons drives the noise-equivalent
    # annotation; carry the min so the annotation can state "all p >= min".
    pair_ps = [
        float(rec["p_two_sided"]) for rec in stats["per_n_pair_wilcoxon"]
    ]

    return {
        "sub": sub,
        "canon": {"mean": canon_mean, "std": canon_std},
        "min_pairwise_p": float(np.min(pair_ps)) if pair_ps else float("nan"),
    }


def _guard(variant: dict, curve: dict) -> None:
    """Assert each headline number matches its manuscript anchor.

    Raises ValueError naming the offending quantity on any mismatch, so a
    regenerated source file that moved a headline number cannot silently ship a
    different figure.
    """
    checks = [
        ("global R2", variant["global"]["ours"][0], _ANCHOR_GLOBAL_R2),
        ("gpath_only stacked R2",
         variant["gpath_only"]["ours"][0], _ANCHOR_GPATH_R2),
        ("multi_axis R2", variant["multi_axis"]["ours"][0], _ANCHOR_MULTI_R2),
        # Residual-target TabPFN bases: pin each to its own residual target so a
        # base repointed at the global cache (0.399) is caught here.
        ("gpath_only TabPFN base R2",
         variant["gpath_only"]["tabpfn"][0], _ANCHOR_GPATH_TABPFN_R2),
        ("multi_axis TabPFN base R2",
         variant["multi_axis"]["tabpfn"][0], _ANCHOR_MULTI_TABPFN_R2),
        ("learning-curve full N=516 R2",
         curve["canon"]["mean"], _ANCHOR_LC_FULL_R2),
    ]
    for name, got, (anchor, atol) in checks:
        if not np.isclose(got, anchor, rtol=0.0, atol=atol):
            raise ValueError(
                f"{name} = {got!r} disagrees with manuscript anchor "
                f"{anchor} (atol {atol}); refusing to plot a different number"
            )

    sub_means = np.asarray(
        [curve["sub"][n]["mean"] for n in _SUB_NS], dtype=np.float64
    )
    anchor_sub, atol_sub = _ANCHOR_LC_SUBN
    if not np.allclose(sub_means, np.asarray(anchor_sub), rtol=0.0, atol=atol_sub):
        raise ValueError(
            f"sub-N cross-seed means = {sub_means.tolist()!r} disagree with "
            f"manuscript anchor {list(anchor_sub)} (atol {atol_sub})"
        )

    # The robust claim: the full cohort beats every sub-N cross-seed mean.
    if not np.all(curve["canon"]["mean"] > sub_means):
        raise ValueError(
            "full-cohort mean does not exceed every sub-N mean; the "
            f"learning-curve claim would be false: canon={curve['canon']['mean']!r}"
            f" sub={sub_means.tolist()!r}"
        )
    # Noise-equivalent claim: every pairwise sub-N difference is non-significant.
    if not (curve["min_pairwise_p"] > 0.05):
        raise ValueError(
            "a pairwise sub-N Wilcoxon p is <= 0.05; the noise-equivalent "
            f"claim would be false (min p = {curve['min_pairwise_p']!r})"
        )


# ---------------------------------------------------------------------------
# Panel S2A: variant models (three targets, each with its TabPFN base)
# ---------------------------------------------------------------------------


def _render_variant_panel(ax, variant: dict) -> None:
    """Render the three-target R-squared bars with TabPFN bases (panel S2A).

    Two bars per target group (ResDec-MHE model, TabPFN base) with 5-fold std
    whiskers, ordered global, gpath_only, multi_axis from left to right. The
    descending model heights show progressively harder, more pathology
    orthogonal targets.
    """
    order = ["global", "gpath_only", "multi_axis"]
    group_centers = np.arange(len(order), dtype=float)
    bar_w = 0.34
    offsets = {"ours": -bar_w / 2 - 0.02, "tabpfn": bar_w / 2 + 0.02}

    ours_handle = None
    tab_handle = None
    for gi, key in enumerate(order):
        d = variant[key]
        cx = group_centers[gi]

        om, osd = d["ours"]
        b1 = ax.bar(
            cx + offsets["ours"], om, width=bar_w,
            yerr=osd, color=_ACCENT, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#333333", elinewidth=0.8, capsize=2.5,
                          capthick=0.8),
            zorder=3,
        )
        tm, tsd = d["tabpfn"]
        b2 = ax.bar(
            cx + offsets["tabpfn"], tm, width=bar_w,
            yerr=tsd, color=_TABPFN_COLOR, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#333333", elinewidth=0.8, capsize=2.5,
                          capthick=0.8),
            zorder=3,
        )
        if ours_handle is None:
            ours_handle, tab_handle = b1, b2

        ax.annotate(
            f"{om:.3f}", xy=(cx + offsets["ours"], om + osd),
            xytext=(0, 2), textcoords="offset points",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold",
            color=_ACCENT,
        )
        ax.annotate(
            f"{tm:.3f}", xy=(cx + offsets["tabpfn"], tm + tsd),
            xytext=(0, 2), textcoords="offset points",
            ha="center", va="bottom", fontsize=6.5, color=_TABPFN_COLOR,
        )

    ax.axhline(0.0, color="#777777", linewidth=0.7, zorder=2)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([variant[k]["label"] for k in order], fontsize=7.0)
    ax.set_ylabel("R-squared (5-fold mean)")
    ax.set_xlim(-0.65, len(order) - 0.35)
    # Headroom for the value labels above the tallest whisker.
    top = max(d["ours"][0] + d["ours"][1] for d in variant.values())
    ax.set_ylim(0.0, top * 1.22)
    ax.legend(
        [ours_handle, tab_handle],
        ["ResDec-MHE", "TabPFN base"],
        loc="upper right", fontsize=6.5, frameon=True, handlelength=1.6,
    )
    ax.set_title(
        "Progressively harder, more pathology-orthogonal targets",
        fontsize=9, pad=6,
    )
    fmt_axes(ax, grid_major=True)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------------------
# Panel S2B: learning curve (R-squared vs training-cohort size)
# ---------------------------------------------------------------------------


def _render_learning_curve_panel(ax, curve: dict) -> None:
    """Render R-squared against training-cohort size N (panel S2B).

    Sub-sampled sizes show the cross-seed mean with a std-across-seed-means
    ribbon and faint per-seed dots; the full N = 516 cohort is the single
    canonical run with a 5-fold std whisker. The robust claim (full cohort
    beats every sub-sample, sub-N regime noise-equivalent) is annotated.
    """
    xs = np.asarray(_SUB_NS, dtype=float)
    means = np.asarray([curve["sub"][n]["mean"] for n in _SUB_NS], dtype=float)
    stds = np.asarray([curve["sub"][n]["std"] for n in _SUB_NS], dtype=float)

    # Std-across-seed-means ribbon behind the curve.
    ax.fill_between(
        xs, means - stds, means + stds, color=_CURVE_COLOR, alpha=0.18,
        linewidth=0, zorder=1,
    )
    # Faint per-seed dots so the seed spread is visible, not just summarized.
    for n in _SUB_NS:
        seed_means = curve["sub"][n]["seed_means"]
        ax.scatter(
            np.full(len(seed_means), float(n)), seed_means,
            s=9, color=_SUBN_SEED_COLOR, alpha=0.7, linewidths=0, zorder=2,
        )
    # Sub-N mean curve with filled markers (white edge per house style).
    ax.plot(
        xs, means, marker="o", linewidth=1.4, color=_CURVE_COLOR,
        markeredgecolor="white", markeredgewidth=0.8, zorder=3,
        label="sub-sampled cohort (5-seed mean)",
    )

    # Full-cohort N=516: single canonical run, 5-fold std whisker.
    cm = curve["canon"]["mean"]
    csd = curve["canon"]["std"]
    ax.errorbar(
        [float(_FULL_N)], [cm], yerr=[csd], fmt="D", color=_CANON_COLOR,
        markeredgecolor="white", markeredgewidth=0.8, markersize=6.0,
        ecolor="#333333", elinewidth=0.8, capsize=3.0, capthick=0.8,
        zorder=4, label="full cohort N=516 (5-fold std)",
    )
    ax.annotate(
        f"{cm:.3f}", xy=(float(_FULL_N), cm + csd),
        xytext=(0, 3), textcoords="offset points",
        ha="center", va="bottom", fontsize=6.5, fontweight="bold",
        color=_CANON_COLOR,
    )

    # Horizontal guide at the full-cohort mean to make the gap to every sub-N
    # read at a glance.
    ax.axhline(
        cm, color=_CANON_COLOR, linewidth=0.8, linestyle="--", alpha=0.5,
        zorder=1,
    )

    # Annotation: the only robust claim plus the noise-equivalent sub-N regime.
    min_p = curve["min_pairwise_p"]
    ax.text(
        0.04, 0.04,
        "full N=516 cohort beats every smaller sample\n"
        "sub-N differences not significant\n"
        f"(all pairwise Wilcoxon p >= {min_p:.2f})",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.6,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="white",
            edgecolor="#cccccc", linewidth=0.6, alpha=0.95,
        ),
    )

    ax.set_xlabel("training-cohort size N")
    ax.set_ylabel("R-squared (5-fold mean)")
    ax.set_xticks([*_SUB_NS, _FULL_N])
    ax.set_xlim(60, 560)
    ax.set_ylim(0.30, 0.50)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, handlelength=1.6)
    ax.set_title("Learning curve (global predictor)", fontsize=9, pad=6)
    fmt_axes(ax, grid_major=True)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------


def build_figure() -> "plt.Figure":
    """Assemble the two-panel Figure S2 side by side and return it."""
    apply_theme("paper")
    variant = _build_variant_summary()
    curve = _build_learning_curve()
    _guard(variant, curve)

    fig, (ax_a, ax_b) = plt.subplots(
        nrows=1, ncols=2, figsize=(10.4, 4.4),
    )

    _render_variant_panel(ax_a, variant)
    _render_learning_curve_panel(ax_b, curve)

    for ax, letter in ((ax_a, "A"), (ax_b, "B")):
        ax.text(
            -0.14, 1.04, letter, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="bottom", ha="left",
        )

    fig.tight_layout()
    return fig


def render_figure(out_stem: Path) -> list[Path]:
    """Build Figure S2 and write png plus pdf at 600 DPI."""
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
