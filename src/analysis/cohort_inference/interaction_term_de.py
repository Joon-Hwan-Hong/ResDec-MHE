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

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import NDArray


def _storey_q_value(p: NDArray, lambda_: float = 0.5) -> NDArray:
    """Storey 2002 q-values from a p-value vector.

    pi_0 estimated at ``lambda_=0.5`` via the standard formula
    ``pi_0_hat = (p > lambda_).sum() / (n * (1 - lambda_))``, then clamped
    to ``[1/n, 1.0]``. The 1/n lower clamp prevents a degenerate q=0 when
    all p-values fall below ``lambda_`` (so the raw estimate would be 0).
    Storey q-values are then the BH adjustment scaled by pi_0.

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

    # Standard BH adjustment, then scale by pi_0.
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    raw_q = pi_0 * n * ranked / ranks
    # Monotonic non-increasing q from largest p to smallest.
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    # Adjusted-p convention: q_(i) >= p_(i). When pi_0 is clamped near
    # 1/n the raw Storey scale can drive q below the underlying p; the
    # max enforces the standard FDR-adjusted-p invariant.
    q_sorted = np.maximum(q_sorted, ranked)

    q_finite = np.empty(n, dtype=np.float64)
    q_finite[order] = q_sorted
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
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    factors = n / (np.arange(n) + 1.0)
    adj_sorted = np.minimum.accumulate((ranked * factors)[::-1])[::-1]
    adj_sorted = np.minimum(adj_sorted, 1.0)
    adj = np.empty(n, dtype=np.float64)
    adj[order] = adj_sorted
    out[finite_mask] = adj
    return out


def fit_interaction_term_de(
    pseudobulk: NDArray,
    *,
    cogn: NDArray,
    pathology: NDArray,
    cell_type_names: list[str],
    gene_names: list[str],
    cov_type: str = "HC3",
) -> pd.DataFrame:
    """Per-(CT, gene) OLS interaction-term test with HC3 robust SEs.

    Fits ``cogn = b0 + b1*gpath + b2*gene + b3*(gpath*gene) + eps`` per
    (CT, gene) pair via ``statsmodels.api.OLS`` with
    ``fit(cov_type='HC3')``. Returns a long-format DataFrame.

    HC3 (MacKinnon-White) is a heteroskedasticity-robust SE estimator. It
    is used here in place of default OLS SEs because the canonical-task
    pseudobulk has known variance heterogeneity across subjects (varying
    cell counts per (subject, CT) cell drive sampling-noise variance in
    the pseudobulk values), violating the homoskedasticity assumption of
    default OLS SEs.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cogn
        Cognition outcome per subject. Shape ``(n_subj,)``.
    pathology
        Pathology covariate (e.g., gpath) per subject. Shape ``(n_subj,)``.
    cell_type_names
        Length-``n_ct`` list of CT names.
    gene_names
        Length-``n_gene`` list of gene names.
    cov_type
        statsmodels ``cov_type`` for OLS fit. Default ``"HC3"``.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``beta_interaction`` (float, OLS estimate of b3)
        - ``se_interaction`` (float, HC3 standard error of b3)
        - ``t_stat`` (float, b3 / se)
        - ``p`` (float, two-sided p-value for b3 != 0)
        - ``q_storey`` (float, Storey 2002 q-value across all (CT, gene) p)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_used`` (int, sample size after NaN drop per fit)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    cogn_arr = np.asarray(cogn, dtype=np.float64)
    path_arr = np.asarray(pathology, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape
    if cogn_arr.shape != (n_subj,):
        raise ValueError(
            f"cogn shape {cogn_arr.shape} != ({n_subj},)"
        )
    if path_arr.shape != (n_subj,):
        raise ValueError(
            f"pathology shape {path_arr.shape} != ({n_subj},)"
        )
    if len(cell_type_names) != n_ct:
        raise ValueError(
            f"len(cell_type_names)={len(cell_type_names)} != n_ct={n_ct}"
        )
    if len(gene_names) != n_gene:
        raise ValueError(
            f"len(gene_names)={len(gene_names)} != n_gene={n_gene}"
        )

    rows: list[dict[str, object]] = []
    for ct_idx, ct_name in enumerate(cell_type_names):
        for g_idx, gene_name in enumerate(gene_names):
            gene_vec = pseudobulk_arr[:, ct_idx, g_idx]
            valid = (
                np.isfinite(cogn_arr)
                & np.isfinite(path_arr)
                & np.isfinite(gene_vec)
            )
            n_used = int(valid.sum())
            row: dict[str, object] = {
                "cell_type": ct_name,
                "gene": gene_name,
                "beta_interaction": float("nan"),
                "se_interaction": float("nan"),
                "t_stat": float("nan"),
                "p": float("nan"),
                "n_used": n_used,
            }
            if n_used < 4:
                # OLS with 4 parameters needs >= 4 observations to fit.
                rows.append(row)
                continue
            cogn_i = cogn_arr[valid]
            path_i = path_arr[valid]
            gene_i = gene_vec[valid]
            interaction = path_i * gene_i
            X = np.column_stack([np.ones(n_used), path_i, gene_i, interaction])
            try:
                model = sm.OLS(cogn_i, X)
                res = model.fit(cov_type=cov_type)
                beta = float(res.params[3])
                se = float(res.bse[3])
                t = float(res.tvalues[3])
                p = float(res.pvalues[3])
            except (np.linalg.LinAlgError, ValueError):
                # Singular design (e.g., gene_i constant) — leave as NaN.
                rows.append(row)
                continue
            row["beta_interaction"] = beta
            row["se_interaction"] = se
            row["t_stat"] = t
            row["p"] = p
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
            "beta_interaction",
            "se_interaction",
            "t_stat",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
