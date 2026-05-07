"""Interaction-term differential expression: per-(CT, gene) parametric test of
whether the gene-by-pathology interaction term predicts cognition above the
additive effect.

Per (CT, gene), fits OLS with HC3 robust standard errors:

    cogn_i = beta_0 + beta_1 * gpath_i + beta_2 * gene_i
             + beta_3 * (gpath_i * gene_i) + epsilon_i

Reports the test of beta_3 != 0. Multiple-testing adjustments: Storey 2002
q-values (across all (CT, gene) pairs) and per-CT BH-FDR (within each CT's
gene-level p-values).
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import NDArray


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    beta_interaction: float
    se_interaction: float
    t_stat: float
    p: float
    n_used: int
    effect_size: float
    effect_sign: float


def _bh_style_adjust(p_finite: NDArray, scale: float) -> NDArray:
    """Shared BH-style adjustment: cumulative-min-from-right with optional scaling.

    Implements ``scale * n * p_(i) / i`` on ascending-sorted p-values, then
    enforces monotone non-decreasing q in ascending-p-rank by taking
    ``cumulative-min-from-right`` over the raw_q array, then clamps to 1.

    Parameters
    ----------
    p_finite
        1-D array of finite p-values (no NaN). Order is arbitrary; output is
        re-aligned to match input order.
    scale
        Scalar multiplier applied to the BH adjustment. Use ``1.0`` for
        plain BH-FDR; use the Storey ``pi_0`` estimate for Storey q-values.

    Returns
    -------
    NDArray
        Adjusted q-values aligned to the input ``p_finite`` order.
    """
    n = p_finite.size
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    raw_q = scale * n * ranked / ranks
    # Cumulative-min-from-right: q[i] = min over j>=i of raw_q[j]. Result: q is
    # non-decreasing in ascending-p-rank, matching Storey 2002.
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    q = np.empty(n, dtype=np.float64)
    q[order] = q_sorted
    return q


def _storey_q_value(p: NDArray, lambda_: float = 0.5) -> NDArray:
    """Storey 2002 q-values from a p-value vector.

    pi_0 estimated at ``lambda_=0.5`` via the standard formula
    ``pi_0_hat = (p > lambda_).sum() / (n * (1 - lambda_))``, then clamped
    to ``[1/n, 1.0]``. The 1/n lower clamp prevents a degenerate q=0 when
    all p-values fall below ``lambda_`` (so the raw estimate would be 0).
    Storey q-values are the BH adjustment scaled by pi_0; unlike the
    BH-adjusted-p convention, Storey q can fall below the underlying p
    when pi_0 is small (this is a feature of Storey 2002, not a bug).

    NaN inputs propagate as NaN in the output.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    n_total = p_arr.size
    finite_mask = np.isfinite(p_arr)
    n = int(finite_mask.sum())
    out = np.full(n_total, np.nan, dtype=np.float64)
    if n == 0:
        return out

    p_finite = p_arr[finite_mask]
    pi_0_raw = float((p_finite > lambda_).sum()) / (n * (1.0 - lambda_))
    pi_0 = float(np.clip(pi_0_raw, 1.0 / n, 1.0))

    q_finite = _bh_style_adjust(p_finite, scale=pi_0)
    out[finite_mask] = q_finite
    return out


def _bh_fdr(p: NDArray) -> NDArray:
    """Benjamini-Hochberg FDR-adjusted p-values; NaN-safe."""
    p_arr = np.asarray(p, dtype=np.float64)
    n_total = p_arr.size
    finite_mask = np.isfinite(p_arr)
    n = int(finite_mask.sum())
    out = np.full(n_total, np.nan, dtype=np.float64)
    if n == 0:
        return out
    p_finite = p_arr[finite_mask]
    adj = _bh_style_adjust(p_finite, scale=1.0)
    out[finite_mask] = adj
    return out


def fit_interaction_term_de(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
) -> pd.DataFrame:
    """Per-(CT, gene) OLS interaction-term test with HC3 robust SEs.

    Fits ``cogn = b0 + b1*gpath + b2*gene + b3*(gpath*gene) + eps`` per
    (CT, gene) pair via ``statsmodels.api.OLS`` with
    ``fit(cov_type='HC3')``. Returns a long-format DataFrame.

    HC3 (MacKinnon-White) is a heteroskedasticity-robust SE estimator. It
    is used here in place of default OLS SEs because pseudobulk values
    have known variance heterogeneity across subjects (varying
    per-(subject, CT) cell counts drive sampling-noise variance), violating
    the homoskedasticity assumption of default OLS SEs.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cohort_df
        Per-subject covariate table with required columns ``cogn_global``
        (cognition outcome) and ``gpath`` (pathology covariate). Length
        must equal ``n_subj`` (row order aligns to ``pseudobulk`` axis 0).
    cell_type_names
        Length-``n_ct`` list of CT names. Defaults to
        ``[f"CT{i}" for i in range(n_ct)]`` if ``None``.
    gene_names
        Length-``n_gene`` list of gene names. Defaults to
        ``[f"G{i}" for i in range(n_gene)]`` if ``None``.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``effect_size`` (float, ``abs(beta_interaction)``; Tier-D contract)
        - ``effect_sign`` (float, ``np.sign(beta_interaction)`` with +1 for
          exact 0; Tier-D contract)
        - ``beta_interaction`` (float, OLS estimate of b3)
        - ``se_interaction`` (float, HC3 standard error of b3)
        - ``t_stat`` (float, OLS t-statistic for b3 under HC3 robust SE,
          equal to ``b3 / HC3-bse[3]``)
        - ``p`` (float, two-sided p-value for b3 != 0)
        - ``q_storey`` (float, Storey 2002 q-value across all (CT, gene) p)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_used`` (int, sample size after NaN drop per fit)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    if "cogn_global" not in cohort_df.columns:
        raise ValueError("cohort_df missing required column 'cogn_global'")
    if "gpath" not in cohort_df.columns:
        raise ValueError("cohort_df missing required column 'gpath'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

    cogn_arr = cohort_df["cogn_global"].to_numpy(dtype=np.float64)
    path_arr = cohort_df["gpath"].to_numpy(dtype=np.float64)

    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if gene_names is None:
        gene_names = [f"G{i}" for i in range(n_gene)]

    if len(cell_type_names) != n_ct:
        raise ValueError(
            f"len(cell_type_names)={len(cell_type_names)} != n_ct={n_ct}"
        )
    if len(gene_names) != n_gene:
        raise ValueError(
            f"len(gene_names)={len(gene_names)} != n_gene={n_gene}"
        )

    rows: list[_RowDict] = []
    for ct_idx, ct_name in enumerate(cell_type_names):
        for g_idx, gene_name in enumerate(gene_names):
            gene_vec = pseudobulk_arr[:, ct_idx, g_idx]
            valid = (
                np.isfinite(cogn_arr)
                & np.isfinite(path_arr)
                & np.isfinite(gene_vec)
            )
            n_used = int(valid.sum())
            row: _RowDict = {
                "cell_type": ct_name,
                "gene": gene_name,
                "beta_interaction": float("nan"),
                "se_interaction": float("nan"),
                "t_stat": float("nan"),
                "p": float("nan"),
                "n_used": n_used,
                "effect_size": float("nan"),
                "effect_sign": float("nan"),
            }
            # OLS has 4 parameters; df_residual = n - 4. Need n >= 5 so that
            # df_residual >= 1, otherwise the t-distribution and HC3 SE are
            # undefined.
            if n_used < 5:
                rows.append(row)
                continue
            cogn_i = cogn_arr[valid]
            path_i = path_arr[valid]
            gene_i = gene_vec[valid]
            interaction = path_i * gene_i
            X = np.column_stack([np.ones(n_used), path_i, gene_i, interaction])
            try:
                model = sm.OLS(cogn_i, X)
                res = model.fit(cov_type="HC3")
                beta = float(res.params[3])
                se = float(res.bse[3])
                t = float(res.tvalues[3])
                p = float(res.pvalues[3])
            except (np.linalg.LinAlgError, ValueError):
                # Singular design (e.g., gene_i constant) — leave as NaN.
                rows.append(row)
                continue
            # statsmodels can silently return 0.0 for params/bse on
            # rank-deficient designs without raising. Detect via NaN p or t
            # and overwrite all four fit columns with NaN to avoid shipping
            # misleading 0.0 estimates.
            if not np.isfinite(p) or not np.isfinite(t):
                rows.append(row)
                continue
            row["beta_interaction"] = beta
            row["se_interaction"] = se
            row["t_stat"] = t
            row["p"] = p
            row["effect_size"] = abs(beta)
            # np.sign returns 0 for exact 0; coerce to +1 to keep the sign
            # column non-zero for the Tier-D consensus contract (downstream
            # multiplies by sign and treats 0 as missing).
            sign = float(np.sign(beta))
            row["effect_sign"] = sign if sign != 0.0 else 1.0
            rows.append(row)

    df = pd.DataFrame(rows)
    p_vec = df["p"].to_numpy(dtype=np.float64)
    df["q_storey"] = _storey_q_value(p_vec, lambda_=0.5)

    # Per-CT BH on the gene-level p column.
    q_per_ct = np.full(len(df), np.nan, dtype=np.float64)
    for ct_name in cell_type_names:
        mask = (df["cell_type"] == ct_name).to_numpy()
        q_per_ct[mask] = _bh_fdr(p_vec[mask])
    df["q_per_ct_bh"] = q_per_ct

    return df[
        [
            "cell_type",
            "gene",
            "effect_size",
            "effect_sign",
            "beta_interaction",
            "se_interaction",
            "t_stat",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
