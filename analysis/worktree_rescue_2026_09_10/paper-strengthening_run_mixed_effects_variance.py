"""Mixed-effects variance decomposition + Levene's test for K=5 learning curve.

Combines two data sources to fit a mixed-effects model on per-fold R²:

  outputs/redesign/learning_curve_k5/learning_curve_results.json
    20 records (5 seeds × 4 sub-N {100, 200, 300, 400}), each with
    per_fold_r2 (length 5).

  outputs/redesign/interpretability/seed_variance_decomposition.json
    25 cells (5 seeds × 5 folds) at canonical N=516, the matrix_seed_x_fold.

Total long-format observations: 5 × 5 × 5 = 125 rows.

Two analyses:

1. **Mixed-effects model**: ``R² ~ C(N) + (1|seed) + (1|fold)`` via
   statsmodels MixedLM. Reports random-effect variances σ²_seed,
   σ²_fold, σ²_residual and their fraction of the total variance —
   the formal answer to "is across-seed std smaller than within-seed
   cross-fold std?". Bonus: F-test of the C(N) fixed effect.

2. **Levene's test** for equality of variances across N groups,
   using each (seed, fold) within an N as a sample. Tests the
   null that variance does not depend on N.

Output: ``outputs/redesign/interpretability/mixed_effects_variance.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

logger = logging.getLogger(__name__)


def _load_long_format(
    k5_path: Path, seedvar_path: Path
) -> pd.DataFrame:
    """Build (subject, N, seed, fold, r2) long-format frame."""
    rows: list[dict] = []
    with k5_path.open() as f:
        k5 = json.load(f)
    for r in k5:
        N = int(r["N"])
        seed = int(r["rng_seed"])
        for fold, r2 in enumerate(r["per_fold_r2"]):
            rows.append({"N": N, "seed": seed, "fold": fold, "r2": float(r2)})
    with seedvar_path.open() as f:
        seedvar = json.load(f)
    seeds = seedvar["seed_index"]
    mat = seedvar["matrix_seed_x_fold"]
    for i, seed in enumerate(seeds):
        for fold, r2 in enumerate(mat[i]):
            rows.append({"N": 516, "seed": int(seed), "fold": fold,
                         "r2": float(r2)})
    return pd.DataFrame(rows)


def _fit_mixed_effects(df: pd.DataFrame) -> dict:
    """Fit R² ~ C(N) + (1|seed) + (1|fold) — variance components.

    statsmodels MixedLM only supports one random grouping variable, so we
    fit two separate models and report variance-component estimates from
    each:
      M1: r2 ~ C(N) + (1|seed)
      M2: r2 ~ C(N) + (1|fold)
    The residual of M1 captures (fold + true noise); the residual of M2
    captures (seed + true noise). We report both for comparison with
    a third model M3 fit by treating fold as fixed effect to absorb its
    variance, leaving seed-only random.
    """
    import statsmodels.formula.api as smf
    out: dict = {}

    df = df.copy()
    df["N"] = df["N"].astype("category")
    df["seed_str"] = df["seed"].astype(str)
    df["fold_str"] = df["fold"].astype(str)

    # M1: random intercept by seed
    m1 = smf.mixedlm("r2 ~ C(N)", df, groups=df["seed_str"]).fit(reml=True)
    out["m1_seed_random"] = {
        "var_seed": float(m1.cov_re.iloc[0, 0]),
        "var_residual": float(m1.scale),
        "loglike": float(m1.llf),
        "fixed_effects_C_N_pvalues": m1.pvalues.to_dict(),
    }

    # M2: random intercept by fold
    m2 = smf.mixedlm("r2 ~ C(N)", df, groups=df["fold_str"]).fit(reml=True)
    out["m2_fold_random"] = {
        "var_fold": float(m2.cov_re.iloc[0, 0]),
        "var_residual": float(m2.scale),
        "loglike": float(m2.llf),
    }

    # M3: fold fixed (absorb variance), seed random
    m3 = smf.mixedlm(
        "r2 ~ C(N) + C(fold)", df, groups=df["seed_str"]
    ).fit(reml=True)
    out["m3_fold_fixed_seed_random"] = {
        "var_seed": float(m3.cov_re.iloc[0, 0]),
        "var_residual": float(m3.scale),
        "loglike": float(m3.llf),
    }

    # Variance decomposition summary: σ²_seed (M1), σ²_fold (M2), σ²_resid (M3)
    var_seed = float(m1.cov_re.iloc[0, 0])
    var_fold = float(m2.cov_re.iloc[0, 0])
    var_resid = float(m3.scale)
    total = var_seed + var_fold + var_resid
    out["variance_components"] = {
        "var_seed": var_seed,
        "var_fold": var_fold,
        "var_residual": var_resid,
        "total": total,
        "frac_seed": var_seed / total if total > 0 else None,
        "frac_fold": var_fold / total if total > 0 else None,
        "frac_residual": var_resid / total if total > 0 else None,
        "ratio_fold_to_seed": (
            var_fold / var_seed if var_seed > 0 else float("inf")
        ),
        "interpretation": (
            "var_fold / var_seed gives the formal answer to "
            "'how much larger is fold variance than seed variance.' "
            "ratio > 1 means train/val split drives more noise than seed."
        ),
    }
    return out


def _levene_across_N(df: pd.DataFrame) -> dict:
    """Levene's test of homogeneity of variance across N groups.

    Tests the null H0: variance(R²) is the same for every N.
    Uses the median-centered (Brown-Forsythe) variant — robust.
    """
    Ns = sorted(df["N"].unique())
    groups = [df.loc[df["N"] == N, "r2"].values for N in Ns]
    stat, p = stats.levene(*groups, center="median")
    per_N_var = {int(N): float(np.var(g, ddof=1)) for N, g in zip(Ns, groups)}
    per_N_std = {int(N): float(np.std(g, ddof=1)) for N, g in zip(Ns, groups)}
    return {
        "Ns_compared": [int(N) for N in Ns],
        "levene_brown_forsythe_W": float(stat),
        "p_value": float(p),
        "per_N_variance": per_N_var,
        "per_N_std": per_N_std,
        "interpretation": (
            "p < 0.05 → variances differ across N. p > 0.05 → variances "
            "indistinguishable across N (consistent with 'noise floor "
            "is set by fold split, not by N')."
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--k5-path",
        default="outputs/redesign/learning_curve_k5/learning_curve_results.json",
    )
    p.add_argument(
        "--seedvar-path",
        default="outputs/redesign/interpretability/seed_variance_decomposition.json",
    )
    p.add_argument(
        "--out",
        default="outputs/redesign/interpretability/mixed_effects_variance.json",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    df = _load_long_format(Path(args.k5_path), Path(args.seedvar_path))
    logger.info("loaded %d rows: Ns=%s, seeds=%s, folds=%s",
                len(df), sorted(df["N"].unique()), sorted(df["seed"].unique()),
                sorted(df["fold"].unique()))

    me = _fit_mixed_effects(df)
    lev = _levene_across_N(df)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_observations": int(len(df)),
        "Ns_included": sorted(int(N) for N in df["N"].unique()),
        "seeds_included": sorted(int(s) for s in df["seed"].unique()),
        "folds_included": sorted(int(f) for f in df["fold"].unique()),
        "mixed_effects": me,
        "levene": lev,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    logger.info("wrote %s", out_path)
    print(json.dumps({
        "var_components": me["variance_components"],
        "levene": {k: lev[k] for k in (
            "levene_brown_forsythe_W", "p_value", "per_N_std")},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
