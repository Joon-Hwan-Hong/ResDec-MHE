"""Figure 2: the resilience substrate.

Two panels for the manuscript's resilience-substrate claim:

  2A (localization)
      Horizontal bar of ``n_sig_rra_q`` (consensus genes at RRA q < 0.10) per
      cell type, all 31, sorted by the per-CT consensus-gene count descending.
      The cortical intratelencephalic / corticothalamic types land on top by
      the data; the zero-count types (including the Splatter coverage control)
      sit at the bottom. A single neutral bar color, no per-CT highlight.

  2B (calibrated null)
      Histogram of the 50 scoped-shuffle null RRA minimum-p values, with the
      real value marked and annotated as below all 50 nulls (empirical
      p = 1/51). The 50 raw null values are not stored in ``summary.json``, so
      they are recomputed DETERMINISTICALLY here by importing the committed
      consensus helpers and replaying ``run_scoped_rra_null`` at the module's
      ``seed = 0``, ``n_perm = 50``. This is the same procedure with the same
      seed, so the recomputed empirical p reproduces the reported 0.0196. A
      compact mmd corroboration inset reports the independent per-CT
      mmd-permutation ranks of the three focal cortical types.

No model or analysis is recomputed beyond the deterministic null replay. The
panel reads only ``per_ct_localization.csv`` + ``summary.json`` plus the
seed-0 null replay. Every rendered number is verified against its named source
file; a mismatch raises before any figure is written.

Color policy (per ``feedback_no_default_protagonist.md``): a single neutral
bar color, cell types ordered strictly by their rank in the data, no
single-entity color spotlight or highlight marker.

Output (gitignored): ``outputs/canonical/manuscript_figures/fig2_substrate``
as ``.png`` + ``.pdf`` at 600 DPI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.visualization.theme import apply_theme, fmt_axes, save_fig  # noqa: E402
from scripts.resdec_mhe.resilience_ops.run_moderation_only_consensus import (  # noqa: E402
    load_moderation_p_matrix,
    rra,
    scoped_shuffle_p_matrix,
)

# Paths to the two named source files (all reads go through these).
_MOD_DIR = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus"
)
_PER_CT_CSV = _MOD_DIR / "per_ct_localization.csv"
_SUMMARY_JSON = _MOD_DIR / "summary.json"

_OUT_DIR = _ROOT / "outputs/canonical/manuscript_figures"
_OUT_STEM = _OUT_DIR / "fig2_substrate"

# Null replay constants mirror run_moderation_only_consensus (seed 0, N=50).
# The add-one empirical-p floor at N=50 is 1/51.
_N_PERM = 50
_PERM_SEED = 0

# Neutral single bar color for 2A (no per-CT highlight).
_BAR_COLOR = "#4c6680"
# Null histogram fill + the marker color for the real statistic. Distinct hues
# separate "null mass" from "observed", neither is a cell-type spotlight.
_NULL_COLOR = "#9aa7b5"
_REAL_COLOR = "#b5403a"

# Tolerance for cross-checking the recomputed null against summary.json. The
# cross-check recomputes the null with the identical procedure and seed, so
# machine-precision agreement is expected; this tolerance is deliberately loose
# in the safe direction (a real divergence is orders of magnitude larger).
_REL_TOL = 1e-9


def _recompute_scoped_rra_null() -> dict:
    """Replay ``run_scoped_rra_null`` at seed 0, N=50 and return its stats.

    Imports the committed loader + RRA + scoped-shuffle helpers and reproduces
    the exact per-iteration seeding ``seed * 100 + k`` the module uses (with
    ``seed = 0`` this is ``k``). Returns the real RRA min-p, the array of 50
    null min-p values, and the Phipson-Smyth add-one empirical p. Same
    procedure, same seed, so these reproduce the values in ``summary.json``.
    """
    _key_df, p_matrix, sign_matrix, _methods = load_moderation_p_matrix()
    real_min = float(rra(p_matrix).min())
    null_mins = np.empty(_N_PERM, dtype=np.float64)
    for k in range(_N_PERM):
        rng = np.random.default_rng(_PERM_SEED * 100 + k)
        p_shuf, _sign_shuf = scoped_shuffle_p_matrix(
            p_matrix=p_matrix, sign_matrix=sign_matrix, rng=rng,
        )
        null_mins[k] = float(rra(p_shuf).min())
    n_at_or_below = int((null_mins <= real_min).sum())
    emp_p = (1.0 + n_at_or_below) / (_N_PERM + 1.0)
    return {
        "real_min": real_min,
        "null_mins": null_mins,
        "n_at_or_below": n_at_or_below,
        "empirical_p": emp_p,
    }


def _verify_against_summary(null: dict, summary: dict) -> None:
    """Verify the replayed null matches the committed ``summary.json``.

    Cross-checks the real min-p, null mean / std / min / max, and the empirical
    p against ``scoped_rra_null`` in the summary. A disagreement means the
    replay diverged from the committed procedure, so we raise rather than ship
    a figure whose numbers differ from the manuscript source.
    """
    ref = summary["scoped_rra_null"]
    null_mins = null["null_mins"]
    checks = {
        "real_rra_min_p": (null["real_min"], ref["real_rra_min_p"]),
        "null_rra_min_p_mean": (
            float(null_mins.mean()), ref["null_rra_min_p_mean"],
        ),
        "null_rra_min_p_std": (
            float(null_mins.std(ddof=1)), ref["null_rra_min_p_std"],
        ),
        "null_rra_min_p_min": (
            float(null_mins.min()), ref["null_rra_min_p_min"],
        ),
        "null_rra_min_p_max": (
            float(null_mins.max()), ref["null_rra_min_p_max"],
        ),
        "rra_empirical_p": (null["empirical_p"], ref["rra_empirical_p"]),
    }
    for name, (got, want) in checks.items():
        if not np.isclose(got, want, rtol=_REL_TOL, atol=0.0):
            raise ValueError(
                f"recomputed {name} = {got!r} disagrees with summary.json "
                f"value {want!r}; refusing to plot mismatched numbers"
            )


def _fmt_p(value: float) -> str:
    """Format a small p-value as ``m.mm x 10^-e`` for annotations.

    Uses mathtext (no LaTeX) so the exponent renders cleanly. Avoids the
    ``e-07`` form in user-facing text.
    """
    mant, exp = f"{value:.2e}".split("e")
    return rf"{mant} $\times$ 10$^{{{int(exp)}}}$"


def _render_panel_a(ax, per_ct: pd.DataFrame) -> None:
    """2A: per-CT consensus-gene count, all 31, sorted descending.

    ``per_ct`` is the localization CSV already ordered by ``rra_rank`` (which
    sorts by ``n_sig_rra_q`` descending, ties broken by ``min_rra_p``). The
    highest-count cell type is drawn at the top of the axis.
    """
    # CSV is rank-ordered ascending (rank 1 = highest count). Reverse so the
    # top cell type sits at the top of a horizontal bar axis.
    ordered = per_ct.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(ordered))
    counts = ordered["n_sig_rra_q"].to_numpy()

    ax.barh(
        y, counts, color=_BAR_COLOR, edgecolor="white", linewidth=0.3,
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["cell_type"].tolist(), fontsize=6)
    ax.set_ylim(-0.6, len(ordered) - 0.4)
    ax.set_xlabel("consensus genes (RRA q < 0.10)")
    ax.set_title("Per-cell-type moderation localization", fontsize=8.5)
    # Grid on the value axis only (horizontal bars).
    fmt_axes(ax, grid_major=False)
    ax.grid(True, axis="x", which="major", linewidth=0.6, color="#e6e6e6",
            zorder=0)
    ax.set_axisbelow(True)

    # Annotate the count at the end of every bar so zeros (including the
    # coverage-control cell types) read explicitly.
    xmax = float(counts.max())
    for yi, c in zip(y, counts):
        ax.text(
            c + xmax * 0.012, yi, str(int(c)), va="center", ha="left",
            fontsize=5.2, color="#333333",
        )
    ax.set_xlim(0, xmax * 1.08)


def _render_panel_b(ax, null: dict, summary: dict) -> None:
    """2B: null RRA min-p histogram with the observed value marked.

    The 50 deterministic null min-p values form the histogram; the real
    statistic is drawn as a vertical line to the left of the entire null mass.
    A small mmd-permutation corroboration inset reports the three focal
    cortical types' independent per-CT ranks.
    """
    null_mins = null["null_mins"]
    real_min = null["real_min"]
    null_mean = float(null_mins.mean())
    emp_p = null["empirical_p"]

    # Raw-p x-axis on a log scale: the observed value (smallest p) sits to the
    # LEFT of the null mass, smaller p = more significant. Log-spaced bins span
    # the observed value through the largest null so all 51 points are visible.
    lo = float(real_min) / 1.6
    hi = float(null_mins.max()) * 1.4
    bins = np.logspace(np.log10(lo), np.log10(hi), 16)
    ax.set_xscale("log")
    ax.hist(
        null_mins, bins=bins, color=_NULL_COLOR, edgecolor="white",
        linewidth=0.4, zorder=3, label="scoped-shuffle null (n = 50)",
    )
    ax.axvline(
        real_min, color=_REAL_COLOR, linewidth=1.6, zorder=5,
        label="observed consensus",
    )
    # Null-mean reference line so the gap to the observed value is legible.
    ax.axvline(
        null_mean, color="#555555", linewidth=0.8, linestyle=(0, (4, 2)),
        zorder=4, label="null mean",
    )

    ax.set_xlim(lo, hi)
    ax.set_xlabel("RRA minimum p across cells")
    ax.set_ylabel("null permutations")
    ax.set_title("Calibrated permutation null", fontsize=8.5)
    fmt_axes(ax, grid_major=False)
    ax.grid(True, axis="y", which="major", linewidth=0.6, color="#e6e6e6",
            zorder=0)
    ax.set_axisbelow(True)

    # Annotation: observed value sits to the left of (more extreme than) all 50
    # nulls. Anchored over the null mass and pointing left to the observed line.
    ymax = ax.get_ylim()[1]
    ax.annotate(
        "observed " + _fmt_p(real_min) + "\nbelow all 50 nulls\nempirical "
        f"p = 1/51 = {emp_p:.4f}",
        xy=(real_min, ymax * 0.5),
        xytext=(null_mean, ymax * 0.82),
        fontsize=6.0, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=_REAL_COLOR, linewidth=1.0,
                        shrinkA=2.0, shrinkB=4.0, mutation_scale=9),
    )
    ax.legend(loc="upper right", fontsize=5.4, frameon=True, framealpha=0.95)

    _add_mmd_inset(ax, summary)


def _add_mmd_inset(ax, summary: dict) -> None:
    """Inset mini-bar of the focal CTs' independent per-CT mmd ranks.

    Reads ``mmd_permutation_per_ct.focal_cell_type_ranks`` from the summary and
    renders a compact horizontal mini-bar of each focal cortical type's rank
    out of 31 (shorter bar = stronger rank). This is an independent per-CT
    distributional contrast, corroborating the per-gene consensus.
    """
    mmd = summary.get("mmd_permutation_per_ct", {})
    focal = mmd.get("focal_cell_type_ranks", {})
    n_ct = int(mmd.get("n_cell_types", 31))
    if not focal:
        return

    # Short display labels so the inset stays compact (no en/em dashes).
    label_map = {
        "Upper-layer intratelencephalic": "Upper-layer IT",
        "Deep-layer intratelencephalic": "Deep-layer IT",
        "Deep-layer corticothalamic and 6b": "Deep-layer corticothalamic",
    }
    items = sorted(focal.items(), key=lambda kv: kv[1])  # best rank first
    names = [label_map.get(k, k) for k, _ in items]
    ranks = [int(v) for _, v in items]

    inset = ax.inset_axes([0.52, 0.12, 0.44, 0.34])
    yi = np.arange(len(names))
    inset.barh(yi, ranks, color=_BAR_COLOR, edgecolor="white", linewidth=0.3,
               zorder=3)
    inset.set_xlim(0, n_ct)
    inset.set_yticks(yi)
    inset.set_yticklabels(names, fontsize=5.0)
    inset.invert_yaxis()
    inset.set_xlabel(f"mmd per-CT rank (of {n_ct})", fontsize=5.2)
    inset.set_title("independent per-CT corroboration", fontsize=5.4)
    inset.tick_params(labelsize=4.6, length=2.0)
    for yy, rr in zip(yi, ranks):
        inset.text(rr + n_ct * 0.02, yy, str(rr), va="center", ha="left",
                   fontsize=4.8, color="#333333")
    for spine in ("top", "right"):
        inset.spines[spine].set_visible(False)
    inset.grid(True, axis="x", which="major", linewidth=0.4, color="#eeeeee",
               zorder=0)
    inset.set_axisbelow(True)


def build_figure(per_ct: pd.DataFrame, null: dict, summary: dict):
    """Assemble the two-panel figure (2A wider than 2B) and return it."""
    fig, (ax_a, ax_b) = plt.subplots(
        ncols=2, figsize=(10.5, 5.6),
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.32},
    )
    _render_panel_a(ax_a, per_ct)
    _render_panel_b(ax_b, null, summary)
    # Panel tags.
    for ax, tag in ((ax_a, "A"), (ax_b, "B")):
        ax.text(
            -0.02, 1.04, tag, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="right",
        )
    return fig


def main() -> int:
    """Build Figure 2 from the named sources and write png + pdf at 600 DPI."""
    apply_theme("paper")
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    per_ct = pd.read_csv(_PER_CT_CSV)
    summary = json.loads(_SUMMARY_JSON.read_text())

    # Cross-check the localization CSV against the manuscript anchor values
    # before plotting (rank-1 cortical type carries 225 genes; the Splatter
    # coverage control carries 0).
    top = per_ct.sort_values("rra_rank").iloc[0]
    if not (
        top["cell_type"] == "Deep-layer intratelencephalic"
        and int(top["n_sig_rra_q"]) == 225
    ):
        raise ValueError(
            "per_ct_localization top row is not Deep-layer intratelencephalic "
            f"with 225 genes; got {top['cell_type']} / {top['n_sig_rra_q']}"
        )
    splatter = per_ct.loc[per_ct["cell_type"] == "Splatter"]
    if splatter.empty or int(splatter["n_sig_rra_q"].iloc[0]) != 0:
        raise ValueError(
            "Splatter consensus-gene count is not 0 in per_ct_localization; "
            f"got {None if splatter.empty else splatter['n_sig_rra_q'].iloc[0]}"
        )

    # Deterministic null replay + verification against summary.json.
    null = _recompute_scoped_rra_null()
    _verify_against_summary(null, summary)
    print(
        f"null replay OK: real_min={null['real_min']:.6g} "
        f"null_mean={float(null['null_mins'].mean()):.6g} "
        f"n_at_or_below={null['n_at_or_below']} "
        f"empirical_p={null['empirical_p']:.6g}",
        flush=True,
    )

    fig = build_figure(per_ct, null, summary)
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
