"""tau=0.9 tail-calibration cross-check for the quantile-regression
inter-quantile interaction contrast.

The per-(CT, gene) quantile-regression helper
(:mod:`src.analysis.cohort_inference.quantile_regression`) reports, for the
estimand ``Delta_delta = delta(tau=0.9) - delta(tau=0.5)``, an analytic
Koenker-2005 inter-quantile Wald CI (``delta_beta_ci_lo/hi_95``). That analytic
SE rests on the iid-error simplification and on the kernel sparsity estimate
``s(0.9)``; the tail quantile s(0.9) is the documented weak point (noisier
Hall-Sheather kernel density in the tail at n=516).

This script cross-checks the analytic Wald CI against two bootstrap CIs on a
small set of cells:

- the ANALYTIC-SIGNIFICANT cells (``q_storey < 0.10`` in the on-disk
  ``per_ct_gene.csv``), and
- a size-matched random CONTROL drawn from clearly non-significant cells
  (``q_storey >= 0.50`` with finite p), seeded for reproducibility.

For each selected (CT, gene) it recomputes, from the raw per-subject
pseudobulk + cohort covariates:

1. the analytic Wald CI (``_fit_delta`` + ``_analytic_var_delta_diff``;
   ``delta +- 1.959964 * sqrt(var)``);
2. the PERCENTILE bootstrap CI (2.5/97.5 percentiles of the Delta_delta draws);
3. the STUDENTIZED (bootstrap-t, Davison & Hinkley 1997 §5.2) CI: with ``delta``
   the analytic point estimate, ``se_an = sqrt(analytic var)``, and per-draw
   ``t_b = (delta_b - delta) / se_b``,

       lo = delta - quantile_{0.975}(t_b) * se_an
       hi = delta - quantile_{0.025}(t_b) * se_an .

   Both bootstrap CIs come from a single ``_bootstrap_delta_diff_with_se`` pass
   at B=2000: one QuantReg refit set per resample yields the Delta_delta draws
   (percentile) and their per-draw analytic SEs (studentized).

   The studentized interval is the one that directly calibrates the analytic
   Wald band: under exact normal-pivot behavior its t* quantiles equal
   ``+-1.959964`` and the studentized CI coincides with the Wald CI; departure
   of the t* quantiles from ``+-1.959964`` quantifies the tail mis-calibration
   of the analytic SE.

Outputs (under ``.../quantile_regression/tail_calibration/``):
- ``tail_calibration.json`` — per-group (significant vs control) summaries:
  median analytic/percentile and analytic/studentized CI width ratios,
  fraction of cells where the bootstrap CI agrees with the analytic CI on
  significance (excludes 0 or not), and the median studentized t* quantiles vs
  the nominal +-1.959964.
- ``per_cell_table.csv`` — one row per evaluated cell with all three CIs, the
  exclude-zero flags, the width ratios, and the studentized t* quantiles.
- ``tail_calibration.png`` (DPI=600) — two panels (significant | control),
  each plotting per-cell analytic / percentile / studentized CIs side by side.

This module is import-safe: only ``main()`` loads data or runs bootstraps. The
pure metric helper ``_calibration_row`` is unit-testable without any data.

References:
- Koenker (2005), *Quantile Regression*, Cambridge University Press, ch. 3-4.
- Davison & Hinkley (1997), *Bootstrap Methods and their Application*,
  Cambridge University Press, ch. 5 (studentized / bootstrap-t intervals).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.run_cohort_inference import (  # noqa: E402
    _DEFAULT_COHORT_PARQUET,
    _DEFAULT_GENE_NAMES,
    _DEFAULT_PRECOMPUTED,
    _load_inputs,
)
from src.analysis.cohort_inference.quantile_regression import (  # noqa: E402
    _analytic_var_delta_diff,
    _bootstrap_delta_diff_with_se,
    _design_matrix,
    _fit_delta,
)
from src.analysis.cohort_inference._design import is_ill_conditioned  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("quant_tail_calibration")

# Two-sided 95% normal multiplier (Phi^-1(0.975)); the analytic Wald CI uses
# exactly this and the studentized CI is benchmarked against it.
_Z_95 = 1.959964

# Storey-q cutoffs defining the two cell groups cross-checked here. The
# significant group mirrors the helper's q_threshold=0.10 stability cutoff; the
# control group is drawn from clearly-null cells (q >= 0.50) so the contrast is
# "tail-significant" vs "central-null", not "significant" vs "barely missed".
_SIG_Q = 0.10
_CONTROL_Q = 0.50

_DEFAULT_PER_CT_GENE = (
    _ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cohort_inference/quantile_regression/per_ct_gene.csv"
)
_DEFAULT_OUT_DIR = (
    _ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cohort_inference/quantile_regression/tail_calibration"
)


def _excludes_zero(ci: tuple[float, float]) -> bool:
    """``True`` iff the CI ``(lo, hi)`` does not bracket 0.

    A finite CI excludes 0 when both endpoints share a strict sign (both > 0 or
    both < 0). A CI touching 0 at an endpoint, or with a non-finite endpoint, is
    treated as NOT excluding 0 (cannot claim significance).
    """
    lo, hi = float(ci[0]), float(ci[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    return (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)


def _ci_width(ci: tuple[float, float]) -> float:
    """Sign-agnostic CI width ``hi - lo`` (NaN if either endpoint non-finite)."""
    lo, hi = float(ci[0]), float(ci[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")
    return hi - lo


def _calibration_row(
    *,
    delta: float,
    se_analytic: float,
    ci_an: tuple[float, float],
    ci_pct: tuple[float, float],
    ci_stud: tuple[float, float],
    t_star_lo: float = float("nan"),
    t_star_hi: float = float("nan"),
) -> dict[str, object]:
    """Per-cell calibration metrics from the three CIs (pure; data-free).

    Computes, for one evaluated (CT, gene):

    - ``analytic_excludes_zero`` / ``pct_excludes_zero`` / ``stud_excludes_zero``
      — whether each CI does NOT bracket 0 (i.e. would call the cell significant);
    - ``ci_width_ratio_analytic_over_pct`` — analytic / percentile CI width;
    - ``ci_width_ratio_analytic_over_stud`` — analytic / studentized CI width;
    - ``t_star_lo`` / ``t_star_hi`` — the studentized bootstrap-t quantiles
      ``quantile_{0.025}(t_b)`` / ``quantile_{0.975}(t_b)`` (passed through; the
      bootstrap stage computes them, this helper only records them so the row is
      self-contained). Under exact normal-pivot behavior these equal
      ``-/+ 1.959964``; departure quantifies the tail mis-calibration.

    Width ratios are NaN if the denominator width is non-finite or zero. The
    helper takes no data and is unit-testable in isolation.
    """
    w_an = _ci_width(ci_an)
    w_pct = _ci_width(ci_pct)
    w_stud = _ci_width(ci_stud)

    def _ratio(num: float, den: float) -> float:
        if not (np.isfinite(num) and np.isfinite(den)) or den == 0.0:
            return float("nan")
        return float(num / den)

    return {
        "delta": float(delta),
        "se_analytic": float(se_analytic),
        "ci_analytic_lo": float(ci_an[0]),
        "ci_analytic_hi": float(ci_an[1]),
        "ci_pct_lo": float(ci_pct[0]),
        "ci_pct_hi": float(ci_pct[1]),
        "ci_stud_lo": float(ci_stud[0]),
        "ci_stud_hi": float(ci_stud[1]),
        "analytic_excludes_zero": _excludes_zero(ci_an),
        "pct_excludes_zero": _excludes_zero(ci_pct),
        "stud_excludes_zero": _excludes_zero(ci_stud),
        "ci_width_analytic": float(w_an),
        "ci_width_pct": float(w_pct),
        "ci_width_stud": float(w_stud),
        "ci_width_ratio_analytic_over_pct": _ratio(w_an, w_pct),
        "ci_width_ratio_analytic_over_stud": _ratio(w_an, w_stud),
        "t_star_lo": float(t_star_lo),
        "t_star_hi": float(t_star_hi),
    }


def _select_cells(
    per_ct_gene: pd.DataFrame, *, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the analytic-significant cells + a size-matched random control.

    Significant: ``q_storey < _SIG_Q`` (finite). Control: a random sample of the
    SAME size, drawn (seeded) from the clearly-null cells
    ``q_storey >= _CONTROL_Q`` with finite ``p``. Both subframes carry the
    columns needed to look up the raw pseudobulk later (``cell_type``, ``gene``).
    Returns ``(significant_df, control_df)``.
    """
    q = pd.to_numeric(per_ct_gene["q_storey"], errors="coerce")
    p = pd.to_numeric(per_ct_gene["p"], errors="coerce")

    sig = per_ct_gene[q < _SIG_Q].copy()
    n_sig = len(sig)
    logger.info("analytic-significant cells (q_storey < %.2f): %d", _SIG_Q, n_sig)

    control_pool = per_ct_gene[(q >= _CONTROL_Q) & np.isfinite(p)].copy()
    logger.info(
        "control pool (q_storey >= %.2f, finite p): %d", _CONTROL_Q,
        len(control_pool),
    )
    if n_sig == 0:
        return sig, control_pool.iloc[:0].copy()
    n_control = min(n_sig, len(control_pool))
    if n_control < n_sig:
        logger.warning(
            "control pool (%d) smaller than significant set (%d); sampling %d",
            len(control_pool), n_sig, n_control,
        )
    rng = np.random.default_rng(seed)
    take = rng.choice(len(control_pool), size=n_control, replace=False)
    control = control_pool.iloc[np.sort(take)].copy()
    return sig, control


def _evaluate_cell(
    *,
    gene_vec: np.ndarray,
    cogn: np.ndarray,
    path: np.ndarray,
    n_bootstrap: int,
    seed: int,
    max_iter: int = 5000,
) -> dict[str, object] | None:
    """Recompute analytic + percentile + studentized CIs for one cell.

    Joint NaN-drop across ``gene_vec`` / ``cogn`` / ``path``, fit both
    QuantReg, assemble the three CIs, and return the per-cell metric row
    (``_calibration_row`` keyed on the analytic point estimate). Returns
    ``None`` if the cell cannot be fit (too few subjects, rank-deficient design,
    failed fit, or degenerate analytic variance) — such cells are skipped, not
    NaN-filled, since the calibration is over fittable cells only.
    """
    valid = np.isfinite(gene_vec) & np.isfinite(cogn) & np.isfinite(path)
    if int(valid.sum()) < 5:
        return None
    gene_v = gene_vec[valid]
    cogn_v = cogn[valid]
    path_v = path[valid]

    X = _design_matrix(path_v, gene_v)
    # Same admissibility guard as the production point fit (_process_one_pair):
    # is_ill_conditioned subsumes the bare rank check and also drops near-singular
    # (near-constant-gene) designs, so the cross-check screens the cell exactly as
    # the analytic pipeline it calibrates would.
    if is_ill_conditioned(X):
        return None
    fit = _fit_delta(cogn_v, X, max_iter=max_iter)
    if fit is None:
        return None
    var = _analytic_var_delta_diff(X, fit["sparsity_hi"], fit["sparsity_lo"])
    if var is None:
        return None
    delta = fit["delta_diff"]
    se_an = float(np.sqrt(var))
    ci_an = (delta - _Z_95 * se_an, delta + _Z_95 * se_an)

    # One bootstrap pass yields both CIs: the percentile CI from the Delta_delta
    # draws and the studentized CI from their per-draw analytic SEs (computing
    # them separately would double the QuantReg refits for the same resamples).
    boot_deltas, boot_ses = _bootstrap_delta_diff_with_se(
        cogn_v, path_v, gene_v, n_bootstrap, seed, max_iter=max_iter
    )
    if boot_deltas.size > 0:
        ci_pct = (
            float(np.percentile(boot_deltas, 2.5)),
            float(np.percentile(boot_deltas, 97.5)),
        )
    else:
        ci_pct = (float("nan"), float("nan"))

    # Studentized (bootstrap-t) CI from the draws with a finite analytic SE:
    # t_b = (delta_b - delta) / se_b, then invert (upper t* quantile maps to the
    # LOWER CI endpoint).
    se_finite = np.isfinite(boot_ses)
    if se_finite.any():
        t_b = (boot_deltas[se_finite] - delta) / boot_ses[se_finite]
        t_lo = float(np.quantile(t_b, 0.025))
        t_hi = float(np.quantile(t_b, 0.975))
        ci_stud = (delta - t_hi * se_an, delta - t_lo * se_an)
    else:
        t_lo = t_hi = float("nan")
        ci_stud = (float("nan"), float("nan"))

    return _calibration_row(
        delta=delta,
        se_analytic=se_an,
        ci_an=ci_an,
        ci_pct=ci_pct,
        ci_stud=ci_stud,
        t_star_lo=t_lo,
        t_star_hi=t_hi,
    )


def _summarize_group(rows: list[dict[str, object]]) -> dict[str, object]:
    """Per-group summary of the per-cell calibration rows.

    Aggregates median CI width ratios (analytic/percentile, analytic/
    studentized), the fraction of cells where the percentile / studentized CI
    AGREES with the analytic CI on significance (both exclude 0 or both do not),
    the marginal exclude-zero fractions, and the median studentized t*
    quantiles vs the nominal +-1.959964.
    """
    n = len(rows)
    if n == 0:
        return {"n_cells": 0}

    def _med(key: str) -> float:
        vals = np.array([float(r[key]) for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if vals.size else float("nan")

    an_excl = np.array([bool(r["analytic_excludes_zero"]) for r in rows])
    pct_excl = np.array([bool(r["pct_excludes_zero"]) for r in rows])
    stud_excl = np.array([bool(r["stud_excludes_zero"]) for r in rows])

    return {
        "n_cells": int(n),
        "median_ci_width_ratio_analytic_over_pct": _med(
            "ci_width_ratio_analytic_over_pct"
        ),
        "median_ci_width_ratio_analytic_over_stud": _med(
            "ci_width_ratio_analytic_over_stud"
        ),
        "frac_analytic_excludes_zero": float(an_excl.mean()),
        "frac_pct_excludes_zero": float(pct_excl.mean()),
        "frac_stud_excludes_zero": float(stud_excl.mean()),
        "frac_pct_agrees_with_analytic_significance": float(
            (pct_excl == an_excl).mean()
        ),
        "frac_stud_agrees_with_analytic_significance": float(
            (stud_excl == an_excl).mean()
        ),
        "median_t_star_lo": _med("t_star_lo"),
        "median_t_star_hi": _med("t_star_hi"),
        "nominal_t_star": _Z_95,
    }


def _plot_calibration(
    sig_rows: list[dict[str, object]],
    control_rows: list[dict[str, object]],
    sig_labels: list[str],
    control_labels: list[str],
    out_stem: Path,
) -> Path:
    """Two-panel per-cell CI comparison (significant | control), DPI=600.

    Each panel shows, for every evaluated cell (y-axis: ``(cell_type, gene)``
    label), the analytic / percentile / studentized 95% CIs as three
    vertically-offset horizontal bars, plus the point estimate. NO single cell
    type is highlighted, marked, boxed, or given a distinct color: all three CI
    series use fixed neutral series-colors shared across both panels and both
    groups, and cells are labeled plainly by ``(cell_type, gene)``. A vertical
    reference line at 0 aids reading whether each CI excludes 0.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from src.visualization.theme import save_fig

    # Three fixed, method-distinguishing (NOT cell-type-distinguishing) colors.
    # Same three colors in both panels so no cell type is ever singled out.
    series_colors = {
        "analytic": "#4C72B0",
        "percentile": "#55A868",
        "studentized": "#C44E52",
    }
    offsets = {"analytic": 0.22, "percentile": 0.0, "studentized": -0.22}

    panels = [
        ("Analytic-significant (q_storey < %.2f)" % _SIG_Q, sig_rows, sig_labels),
        ("Control (q_storey >= %.2f)" % _CONTROL_Q, control_rows, control_labels),
    ]
    max_cells = max(len(sig_rows), len(control_rows), 1)
    fig_h = max(4.0, 0.30 * max_cells + 1.5)
    fig, axes = plt.subplots(
        1, 2, figsize=(14.0, fig_h), sharex=False, squeeze=False
    )

    for ax, (title, rows, labels) in zip(axes[0], panels):
        if not rows:
            ax.text(
                0.5, 0.5, "no fittable cells", ha="center", va="center",
                transform=ax.transAxes,
            )
            ax.set_title(title)
            ax.set_yticks([])
            continue
        y = np.arange(len(rows))
        for series, (lo_key, hi_key) in (
            ("analytic", ("ci_analytic_lo", "ci_analytic_hi")),
            ("percentile", ("ci_pct_lo", "ci_pct_hi")),
            ("studentized", ("ci_stud_lo", "ci_stud_hi")),
        ):
            color = series_colors[series]
            off = offsets[series]
            for yi, r in zip(y, rows):
                lo = float(r[lo_key])
                hi = float(r[hi_key])
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot(
                        [lo, hi], [yi + off, yi + off],
                        color=color, linewidth=1.6, solid_capstyle="butt",
                        zorder=2,
                    )
        ax.plot(
            [float(r["delta"]) for r in rows], y,
            linestyle="none", marker="|", markersize=8, color="#333333",
            zorder=3,
        )
        ax.axvline(0.0, color="#999999", linewidth=0.9, linestyle="--", zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel(r"$\Delta_\delta = \delta(\tau{=}0.9) - \delta(\tau{=}0.5)$")
        ax.set_title(title)
        ax.invert_yaxis()

    legend_handles = [
        Line2D([0], [0], color=series_colors["analytic"], lw=2,
               label="Analytic Wald CI"),
        Line2D([0], [0], color=series_colors["percentile"], lw=2,
               label="Percentile bootstrap CI"),
        Line2D([0], [0], color=series_colors["studentized"], lw=2,
               label="Studentized bootstrap-t CI"),
        Line2D([0], [0], color="#333333", lw=0, marker="|", markersize=8,
               label=r"point estimate $\Delta_\delta$"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=4,
        frameon=False, bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle(
        "tau=0.9 tail calibration: analytic Wald vs bootstrap CIs", y=1.06,
    )
    written = save_fig(fig, out_stem, dpi=600)
    plt.close(fig)
    return written[0]


def _evaluate_group(
    df_sel: pd.DataFrame,
    *,
    pseudobulk: np.ndarray,
    cogn: np.ndarray,
    path: np.ndarray,
    ct_index: dict[str, int],
    gene_index: dict[str, int],
    n_bootstrap: int,
    seed: int,
    group_name: str,
    n_jobs: int = -1,
    max_iter: int = 5000,
) -> tuple[list[dict[str, object]], list[str]]:
    """Evaluate every selected cell in ``df_sel``; return (rows, labels).

    Each cell gets a deterministic per-cell seed ``seed + ct_idx*7919 + g_idx``,
    so the bootstrap draws are reproducible and independent of row order /
    parallelism. The per-cell evaluations run on a process-based ``loky`` pool
    (``n_jobs``): each cell is a B-iteration QuantReg bootstrap, and QuantReg's
    IRLS holds the GIL, so a process pool is required — a threading backend (or a
    serial loop) collapses the whole group onto ~1 effective core. ``Parallel``
    preserves input order, so the rows match the serial enumeration exactly;
    non-fittable cells are skipped (their label is dropped too, so rows and
    labels stay aligned).
    """
    # Resolve the work-list first (skip cells absent from the pseudobulk axes),
    # so each loky task receives only the small per-cell vectors, not the frame.
    work: list[tuple[str, str, int, int, int]] = []
    for _, rec in df_sel.iterrows():
        ct = str(rec["cell_type"])
        gene = str(rec["gene"])
        if ct not in ct_index or gene not in gene_index:
            logger.warning(
                "[%s] cell (%s, %s) not found in pseudobulk axes; skipping",
                group_name, ct, gene,
            )
            continue
        ct_idx = ct_index[ct]
        g_idx = gene_index[gene]
        work.append((ct, gene, ct_idx, g_idx, seed + ct_idx * 7919 + g_idx))

    logger.info(
        "[%s] evaluating %d cells on loky n_jobs=%d (B=%d each)",
        group_name, len(work), n_jobs, n_bootstrap,
    )
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_evaluate_cell)(
            gene_vec=pseudobulk[:, ct_idx, g_idx],
            cogn=cogn,
            path=path,
            n_bootstrap=n_bootstrap,
            seed=cell_seed,
            max_iter=max_iter,
        )
        for (_, _, ct_idx, g_idx, cell_seed) in work
    )

    rows: list[dict[str, object]] = []
    labels: list[str] = []
    for (ct, gene, _ct_idx, _g_idx, _cell_seed), row in zip(work, results):
        if row is None:
            logger.warning(
                "[%s] cell (%s, %s) not fittable; skipping", group_name, ct, gene,
            )
            continue
        rows.append({"cell_type": ct, "gene": gene, "group": group_name, **row})
        labels.append(f"{ct} | {gene}")
    logger.info(
        "[%s] %d/%d cells fittable", group_name, len(rows), len(work),
    )
    return rows, labels


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__.strip().split("\n\n")[0].replace("\n", " ")
    )
    p.add_argument(
        "--per-ct-gene", type=Path, default=_DEFAULT_PER_CT_GENE,
        help="Analytic quantile_regression per_ct_gene.csv to calibrate.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=_DEFAULT_OUT_DIR,
        help="Output directory for tail_calibration.{json,png} + per_cell_table.csv.",
    )
    p.add_argument(
        "--cohort-parquet", type=Path, default=_DEFAULT_COHORT_PARQUET,
        help="Cohort metadata parquet (ROSMAP_IndividualID + covariates).",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_DEFAULT_PRECOMPUTED,
        help="Per-subject pseudobulk .pt directory.",
    )
    p.add_argument(
        "--gene-names-npy", type=Path, default=_DEFAULT_GENE_NAMES,
        help="gene_names.npy (length n_gene, axis-2 of pseudobulk).",
    )
    p.add_argument(
        "--n-bootstrap", type=int, default=2000,
        help="Bootstrap iterations for BOTH percentile and studentized CIs.",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Master RNG seed (control sampling + per-cell bootstrap seeds).",
    )
    p.add_argument(
        "--load-jobs", type=int, default=None,
        help="Threads for the per-subject pseudobulk loader; default min(8, ncpu).",
    )
    p.add_argument(
        "--max-iter", type=int, default=5000,
        help="IRLS iteration cap forwarded to every QuantReg.fit.",
    )
    p.add_argument(
        "--n-jobs", type=int, default=-1,
        help="loky workers for the per-cell bootstrap (default -1 = all cores). "
             "QuantReg IRLS holds the GIL, so this is a process pool, not "
             "threads (a threading/serial path collapses onto ~1 core).",
    )
    args = p.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.per_ct_gene.is_file():
        raise FileNotFoundError(
            f"analytic per_ct_gene.csv missing: {args.per_ct_gene}"
        )
    per_ct_gene = pd.read_csv(args.per_ct_gene)
    for col in ("cell_type", "gene", "q_storey", "p"):
        if col not in per_ct_gene.columns:
            raise ValueError(
                f"per_ct_gene.csv missing required column {col!r}; got "
                f"{list(per_ct_gene.columns)}"
            )
    logger.info("loaded analytic per_ct_gene.csv: %d rows -> %s",
                len(per_ct_gene), args.per_ct_gene)

    sig_df, control_df = _select_cells(per_ct_gene, seed=args.seed)
    logger.info("selected %d significant + %d control cells",
                len(sig_df), len(control_df))

    # Load raw pseudobulk + cohort once (shared across both groups).
    pseudobulk, cohort_df, cell_type_names, gene_names = _load_inputs(
        cohort_parquet=args.cohort_parquet,
        precomputed_dir=args.precomputed_dir,
        gene_names_npy=args.gene_names_npy,
        n_jobs=args.load_jobs,
    )
    cogn = cohort_df["cogn_global"].to_numpy(dtype=np.float64)
    path = cohort_df["gpath"].to_numpy(dtype=np.float64)
    ct_index = {name: i for i, name in enumerate(cell_type_names)}
    gene_index = {name: i for i, name in enumerate(gene_names)}

    sig_rows, sig_labels = _evaluate_group(
        sig_df,
        pseudobulk=pseudobulk,
        cogn=cogn,
        path=path,
        ct_index=ct_index,
        gene_index=gene_index,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        group_name="significant",
        n_jobs=args.n_jobs,
        max_iter=args.max_iter,
    )
    control_rows, control_labels = _evaluate_group(
        control_df,
        pseudobulk=pseudobulk,
        cogn=cogn,
        path=path,
        ct_index=ct_index,
        gene_index=gene_index,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        group_name="control",
        n_jobs=args.n_jobs,
        max_iter=args.max_iter,
    )

    # Per-cell table (both groups stacked).
    per_cell = pd.DataFrame(sig_rows + control_rows)
    per_cell_path = out_dir / "per_cell_table.csv"
    per_cell.to_csv(per_cell_path, index=False)
    logger.info("wrote per_cell_table.csv: %d rows -> %s",
                len(per_cell), per_cell_path)

    # Group summaries.
    summary = {
        "per_ct_gene_source": str(args.per_ct_gene),
        "n_bootstrap": int(args.n_bootstrap),
        "seed": int(args.seed),
        "max_iter": int(args.max_iter),
        "sig_q_threshold": _SIG_Q,
        "control_q_threshold": _CONTROL_Q,
        "nominal_t_star": _Z_95,
        "n_subj": int(pseudobulk.shape[0]),
        "groups": {
            "significant": _summarize_group(sig_rows),
            "control": _summarize_group(control_rows),
        },
    }
    summary_path = out_dir / "tail_calibration.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("wrote tail_calibration.json -> %s", summary_path)

    fig_path = _plot_calibration(
        sig_rows, control_rows, sig_labels, control_labels,
        out_dir / "tail_calibration",
    )
    logger.info("wrote tail_calibration.png -> %s", fig_path)

    logger.info("DONE: tail calibration over %d significant + %d control cells",
                len(sig_rows), len(control_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
