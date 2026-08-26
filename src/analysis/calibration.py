"""Calibration data assembly and metrics for the composite predictor.

MOVED OUT OF A PLOTTING SCRIPT 2026-08-10, on the standing rule that computation must not
live in figure code. This is the same correction previously applied to
``make_consensus_heatmap_figure.py``, whose ``compute_consensus`` and path resolution moved to
``src/analysis/whole_model/method_registry.py``.

``scripts/resdec_mhe/interpretability/make_calibration_figure.py`` derived quantities the
project quotes (pooled R2, median absolute residual per sigma-quartile, and the Spearman
correlation between per-subject absolute residual and the TabPFN sigma) inside the script that
draws the panels. A number that is reported has to be derivable without importing matplotlib,
and has to be testable without rendering anything.

**This is pure code motion. No arithmetic, no ordering, and no default was changed.** The
figure script now imports these and renders only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

from src.analysis.resdec_io import load_all_folds

logger = logging.getLogger(__name__)

# Quantile levels to evaluate calibration coverage.  Includes the four
# canonical levels reported in statistical_rigor.json (0.5 / 0.68 / 0.8 /
# 0.95) plus three lower-tail levels (0.1, 0.25, 0.9) for a richer curve.
DEFAULT_NOMINAL: tuple[float, ...] = (0.10, 0.25, 0.50, 0.68, 0.80, 0.90, 0.95)

# Reportable canonical levels (subset of DEFAULT_NOMINAL) -- these are the
# four levels reproduced from statistical_rigor.json and reported in the
# script's terminal output / report block.
CANONICAL_LEVELS: tuple[float, ...] = (0.50, 0.68, 0.80, 0.95)

# AD-dx threshold from ROSMAP cogdx: {4, 5} are AD-positive (with or
# without other dementia); 1/2/3/6 are non-AD (NCI / MCI / other).
AD_COGDX_VALUES: frozenset[int] = frozenset({4, 5})


def pooled_r2(y_true, y_pred) -> float:
    """R2 pooled over all subjects at once, NOT the mean of per-fold R2.

    The two differ whenever folds have unequal size or unequal target variance, and
    this project reports both in different places, so which one a number is has to be
    unambiguous. This is the pooled form, the same point estimate ``bootstrap_r2_ci``
    reports.

    Added 2026-08-10 as the single definition. It previously existed twice: inline in
    ``compute_calibration_metrics`` below, and again in
    ``scripts/resdec_mhe/interpretability/make_figures.py``, where a figure TITLE
    derived its own headline number. A figure that computes the statistic it displays
    can disagree with the canonical one and nothing would catch it.
    """
    return float(r2_score(y_true, y_pred))


@dataclass(frozen=True)
class CalibrationData:
    """Per-subject calibration tensor across all folds (already joined)."""

    subject_id: np.ndarray  # str, [N]
    fold: np.ndarray        # int,  [N]
    y_true: np.ndarray      # float, [N]
    y_pred: np.ndarray      # float, [N]   (composite predictions)
    sigma: np.ndarray       # float, [N]   (sigma_tabpfn proxy)
    is_ad: np.ndarray       # bool,  [N]   (cogdx in {4, 5})


def load_calibration_data(
    pred_root: Path, tabpfn_dir: Path, metadata_csv: Path, n_folds: int = 5,
) -> CalibrationData:
    """Build the (true, pred, sigma, is_ad) tensor across all 5 folds.

    Joins our composite predictions to TabPFN sigma via
    ``ROSMAP_IndividualID`` (same join the canonical
    ``paired_tests_and_bootstrap.py`` performs), and merges in cogdx
    from the ROSMAP metadata for AD-dx coloring.
    """
    df = load_all_folds(pred_root, tabpfn_dir, n_folds=n_folds)
    sigma_frames = []
    for f in range(n_folds):
        path = tabpfn_dir / f"tabpfn_outer_fold{f}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing TabPFN outer-fold cache: {path}")
        d = np.load(path, allow_pickle=True)
        sigma_frames.append(pd.DataFrame({
            "ROSMAP_IndividualID": d["val_subject_ids"].astype(str),
            "sigma_tabpfn": d["sigma_tabpfn"].astype(np.float64),
        }))
    sigma_df = pd.concat(sigma_frames, ignore_index=True)
    merged = df.merge(sigma_df, on="ROSMAP_IndividualID", how="inner")
    if len(merged) != len(df):
        raise RuntimeError(
            "[calibration] sigma_tabpfn join dropped subjects: "
            f"{len(df)} ours -> {len(merged)} after join."
        )

    if not metadata_csv.exists():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_csv}")
    md = pd.read_csv(metadata_csv)[["ROSMAP_IndividualID", "cogdx"]]
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    merged = merged.merge(md, on="ROSMAP_IndividualID", how="left")
    cogdx_int = pd.to_numeric(merged["cogdx"], errors="coerce")
    is_ad = cogdx_int.isin(AD_COGDX_VALUES).to_numpy(dtype=bool)

    finite = (
        np.isfinite(merged["y_true"].to_numpy())
        & np.isfinite(merged["y_composite"].to_numpy())
        & np.isfinite(merged["sigma_tabpfn"].to_numpy())
        & (merged["sigma_tabpfn"].to_numpy() > 0.0)
    )
    if not finite.all():
        n_drop = int((~finite).sum())
        logger.warning(
            "[calibration] dropping %d subjects with non-finite or "
            "non-positive sigma", n_drop,
        )
    merged = merged.loc[finite].reset_index(drop=True)
    is_ad = is_ad[finite]

    return CalibrationData(
        subject_id=merged["ROSMAP_IndividualID"].to_numpy(),
        fold=merged["fold"].to_numpy(dtype=np.int64),
        y_true=merged["y_true"].to_numpy(dtype=np.float64),
        y_pred=merged["y_composite"].to_numpy(dtype=np.float64),
        sigma=merged["sigma_tabpfn"].to_numpy(dtype=np.float64),
        is_ad=is_ad,
    )


def compute_calibration_metrics(
    data: CalibrationData, nominal: tuple[float, ...] = DEFAULT_NOMINAL,
) -> dict:
    """Return coverage at each nominal level + PIT KS test + summary stats.

    Coverage is defined under a Gaussian assumption: at level p,
    ``z = Phi^{-1}(0.5 + p/2)`` and ``coverage_p = mean(|y_true - y_pred|
    <= z * sigma)``.  PIT = ``Phi((y_true - y_pred) / sigma)``; under
    correct calibration PIT is uniform on [0, 1]; KS test compares the
    empirical PIT distribution to the uniform reference.
    """
    abs_resid = np.abs(data.y_true - data.y_pred)
    coverage: dict[str, float] = {}
    for p in nominal:
        if not (0.0 < p < 1.0):
            raise ValueError(f"Nominal level must be in (0, 1); got {p}")
        z = float(stats.norm.ppf(0.5 + p / 2.0))
        coverage[f"coverage_at_{p}"] = float(np.mean(abs_resid <= z * data.sigma))

    z_resid = (data.y_true - data.y_pred) / data.sigma
    pit = stats.norm.cdf(z_resid)
    ks_stat, ks_p = stats.kstest(pit, "uniform")

    # Pooled R^2 across all 5 folds (same point estimate as bootstrap_r2_ci).
    # Routed through the shared helper above so this file holds ONE definition;
    # the expression is unchanged (`float(r2_score(y_true, y_pred))`).
    pooled_r2_value = pooled_r2(data.y_true, data.y_pred)

    # Per-sigma-quartile residual stats.
    q = np.quantile(data.sigma, [0.25, 0.5, 0.75])
    q_labels = ["Q1 (low sigma)", "Q2", "Q3", "Q4 (high sigma)"]
    q_idx = np.searchsorted(q, data.sigma, side="right")  # 0..3 inclusive
    q_idx = np.clip(q_idx, 0, 3)
    per_quartile_residual: dict[str, dict[str, float]] = {}
    for i, lbl in enumerate(q_labels):
        m = q_idx == i
        per_quartile_residual[lbl] = {
            "n": int(m.sum()),
            "mean_abs_residual": float(abs_resid[m].mean()) if m.any() else float("nan"),
            "median_abs_residual": float(np.median(abs_resid[m])) if m.any() else float("nan"),
            "mean_sigma": float(data.sigma[m].mean()) if m.any() else float("nan"),
        }

    # Spearman correlation between per-subject |residual| and sigma --
    # if sigma is informative, this should be > 0. A constant input (e.g.
    # uniform sigma) leaves the coefficient undefined; scipy returns NaN and
    # warns, so we short-circuit to the same NaN without the warning. The
    # exact-zero std check matches scipy's trigger precisely (it warns only on
    # exactly-constant input); do not loosen to np.isclose, which would
    # over-suppress near-constant inputs scipy scores fine.
    if np.std(abs_resid) == 0.0 or np.std(data.sigma) == 0.0:
        spearman_rho = float("nan")
        spearman_p = float("nan")
    else:
        spearman = stats.spearmanr(abs_resid, data.sigma)
        spearman_rho = float(spearman.statistic)
        spearman_p = float(spearman.pvalue)
    return {
        "n": int(len(data.y_true)),
        "n_ad": int(data.is_ad.sum()),
        "pooled_r2": pooled_r2_value,
        "mean_sigma": float(data.sigma.mean()),
        "mean_abs_residual": float(abs_resid.mean()),
        "coverage_by_nominal": coverage,
        "pit_ks_statistic": float(ks_stat),
        "pit_ks_pvalue": float(ks_p),
        "abs_residual_vs_sigma_spearman_rho": spearman_rho,
        "abs_residual_vs_sigma_spearman_pvalue": spearman_p,
        "per_sigma_quartile_residual": per_quartile_residual,
        "nominal_levels": list(nominal),
    }
