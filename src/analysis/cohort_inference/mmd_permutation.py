"""Per-CT Maximum Mean Discrepancy squared (MMD²) test between resilient and
vulnerable subjects with a permutation null.

Operates on per-(subject, CT) pseudobulk vectors of length ``n_genes``. For
each CT, given a top/bottom-quartile split of ``cogn_global`` into a
resilient set ``X = {x_i in R^{n_gene}}`` and a vulnerable set
``Y = {y_j in R^{n_gene}}``:

1. Gaussian kernel ``k(u, v) = exp(-||u - v||^2 / (2 * sigma^2))``.
2. Bandwidth ``sigma`` via the median heuristic: median of pairwise L2
   distances in the union sample (Schölkopf & Smola 2002; matches the
   ``mmd.htm`` reference at gatsby.ucl.ac.uk/~gretton/mmd/mmd.htm). Uses the
   actual median, not the squared median.
3. Unbiased U-statistic estimator (Gretton et al. 2012, equation 3):

       MMD^2 = 1/(m*(m-1)) * sum_{i!=i'} k(x_i, x_i')
             + 1/(n*(n-1)) * sum_{j!=j'} k(y_j, y_j')
             - 2/(m*n)     * sum_{i,j}  k(x_i, y_j)

   The biased V-statistic form (replacing ``1/(m*(m-1))`` with ``1/m^2`` and
   keeping the diagonal) is NOT used; the U-statistic gives an unbiased
   point estimate at H_0.
4. Permutation null (default ``n_perm=1000``): pool the union sample, shuffle
   the (resilient, vulnerable) labels, recompute MMD². Empirical
   ``p = (sum(MMD2_perm >= MMD2_obs) + 1) / (n_perm + 1)`` with the standard
   add-one floor. The Gram matrix on the union sample is shared across all
   permutations: per shuffle we re-index the same precomputed Gram block
   rather than re-evaluating the kernel.

Multiple-testing adjustments: Storey 2002 q-values across the n_ct CT-level
p-values; per-CT BH is identical at this granularity (one row per CT) but
kept for schema consistency with sibling helpers in this package.

Granularity: per CT only — no per-(CT, gene) breakdown. Per-gene MMD would
be 31 * 4785 = 148K univariate MMD tests, each O(n_subj^2), and the
distributional contrast at the per-gene level is already covered by
``de_resilience`` (Wilcoxon / DESeq2) and ``cohort_inference.gcm_independence``
(Shah-Peters CI test).

Reference: Gretton, Borgwardt, Rasch, Schölkopf, Smola (2012)
"A Kernel Two-Sample Test", JMLR 13: 723-773.
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.spatial.distance import pdist

from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_mmd_permutation"]


class _RowDict(TypedDict):
    cell_type: str
    mmd_squared: float
    p_perm: float
    effect_size: float
    effect_sign: float
    p: float
    n_resilient: int
    n_vulnerable: int


def _median_heuristic_bandwidth(union_sample: NDArray) -> float:
    """Median heuristic ``sigma`` = median of pairwise L2 distances on the union.

    Uses ``scipy.spatial.distance.pdist`` for the upper-triangular pairwise
    distance vector. Returns ``1.0`` when the median is non-positive (all
    points coincide), which makes the Gaussian kernel degenerate to identity
    (all entries 1) but avoids a divide-by-zero.

    Returns the ACTUAL median, not the squared median: the Gaussian kernel
    is parameterized as ``exp(-||u - v||^2 / (2 sigma^2))`` so ``sigma`` is
    a length scale, not a squared length scale.
    """
    if union_sample.shape[0] < 2:
        return 1.0
    dists = pdist(union_sample, metric="euclidean")
    if dists.size == 0:
        return 1.0
    sigma = float(np.median(dists))
    if not np.isfinite(sigma) or sigma <= 0.0:
        return 1.0
    return sigma


def _gaussian_gram(A: NDArray, B: NDArray, *, sigma: float) -> NDArray:
    """Return the Gaussian Gram matrix ``K[i, j] = exp(-||A[i] - B[j]||^2 / (2 sigma^2))``.

    Uses the ``||A - B||^2 = ||A||^2 + ||B||^2 - 2 A.B^T`` identity for an
    O((m+n)*d) speedup over the naive double loop.
    """
    A_sq = np.einsum("ij,ij->i", A, A)
    B_sq = np.einsum("ij,ij->i", B, B)
    sq_dists = A_sq[:, None] + B_sq[None, :] - 2.0 * A @ B.T
    # Numerical roundoff can produce small negatives; clip to 0 before exp.
    np.maximum(sq_dists, 0.0, out=sq_dists)
    return np.exp(-sq_dists / (2.0 * sigma * sigma))


def _mmd2_unbiased(K_xx: NDArray, K_yy: NDArray, K_xy: NDArray) -> float:
    """Unbiased U-statistic MMD² from precomputed Gram matrices.

    Equation 3 of Gretton et al. 2012 JMLR 13: 723-773:

        MMD^2 = 1/(m*(m-1)) * (sum K_xx - tr(K_xx))
              + 1/(n*(n-1)) * (sum K_yy - tr(K_yy))
              - 2/(m*n)     * sum K_xy

    The diagonal subtraction enforces the i != i' constraint of the
    U-statistic (no self-pairs). Returns ``nan`` if either group has fewer
    than 2 samples (U-statistic undefined).
    """
    m = K_xx.shape[0]
    n = K_yy.shape[0]
    if m < 2 or n < 2:
        return float("nan")
    sum_xx = float(K_xx.sum() - np.trace(K_xx))
    sum_yy = float(K_yy.sum() - np.trace(K_yy))
    sum_xy = float(K_xy.sum())
    return (
        sum_xx / (m * (m - 1))
        + sum_yy / (n * (n - 1))
        - 2.0 * sum_xy / (m * n)
    )


def _mmd2_from_full_gram(K: NDArray, idx_x: NDArray, idx_y: NDArray) -> float:
    """Unbiased MMD² computed by indexing into a precomputed full Gram matrix
    on the union sample.

    The K_xx, K_yy, K_xy submatrices are extracted via fancy indexing.
    Equivalent to ``_mmd2_unbiased(K[idx_x][:, idx_x], K[idx_y][:, idx_y], K[idx_x][:, idx_y])``
    but avoids re-evaluating the Gaussian kernel inside the permutation
    loop (the union Gram matrix is fixed across permutations).
    """
    K_xx = K[np.ix_(idx_x, idx_x)]
    K_yy = K[np.ix_(idx_y, idx_y)]
    K_xy = K[np.ix_(idx_x, idx_y)]
    return _mmd2_unbiased(K_xx, K_yy, K_xy)


def _process_one_ct(
    *,
    ct_name: str,
    pb_ct: NDArray,
    res_idx: NDArray,
    vul_idx: NDArray,
    n_perm: int,
    seed: int,
) -> _RowDict:
    """Compute observed MMD² + permutation null for one CT after subject filtering."""
    nan = float("nan")
    n_res = int(res_idx.size)
    n_vul = int(vul_idx.size)
    row: _RowDict = {
        "cell_type": ct_name,
        "mmd_squared": nan,
        "p_perm": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "p": nan,
        "n_resilient": n_res,
        "n_vulnerable": n_vul,
    }
    # U-statistic is undefined with < 2 in either group; n_res + n_vul >= 4
    # is required for a non-degenerate permutation pool.
    if n_res < 2 or n_vul < 2:
        return row

    union_idx = np.concatenate([res_idx, vul_idx])
    union = pb_ct[union_idx]
    valid_rows = np.all(np.isfinite(union), axis=1)
    if int(valid_rows.sum()) < n_res + n_vul:
        # Drop rows with any NaN gene — keeps Gram-matrix arithmetic finite.
        # Re-index with the surviving subset; map original (res, vul) tags onto
        # the filtered union ordering.
        keep = np.where(valid_rows)[0]
        n_res_keep = int(np.sum(keep < n_res))
        n_vul_keep = int(keep.size - n_res_keep)
        if n_res_keep < 2 or n_vul_keep < 2:
            row["n_resilient"] = n_res_keep
            row["n_vulnerable"] = n_vul_keep
            return row
        union = union[keep]
        n_res = n_res_keep
        n_vul = n_vul_keep
        row["n_resilient"] = n_res
        row["n_vulnerable"] = n_vul

    sigma = _median_heuristic_bandwidth(union)
    K = _gaussian_gram(union, union, sigma=sigma)

    # Convention: first n_res rows of the union = resilient, remainder = vulnerable.
    obs_x = np.arange(n_res, dtype=np.int64)
    obs_y = np.arange(n_res, n_res + n_vul, dtype=np.int64)
    mmd2_obs = _mmd2_from_full_gram(K, obs_x, obs_y)
    if not np.isfinite(mmd2_obs):
        return row

    rng = np.random.default_rng(seed)
    n_total = n_res + n_vul
    pool = np.arange(n_total, dtype=np.int64)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pool)
        s_x = perm[:n_res]
        s_y = perm[n_res:]
        mmd2_perm = _mmd2_from_full_gram(K, s_x, s_y)
        if np.isfinite(mmd2_perm) and mmd2_perm >= mmd2_obs:
            ge_count += 1
    p_perm = (ge_count + 1.0) / (n_perm + 1.0)

    row.update(
        mmd_squared=float(mmd2_obs),
        p_perm=float(p_perm),
        # MMD² is non-negative; effect_size is the magnitude; sign is +1 by
        # construction. Matches the consensus-aggregator schema sibling helpers
        # use (e.g. quantile_regression.fit_quantile_regression) where
        # downstream code multiplies effect_size by sign and treats 0 as missing.
        effect_size=float(mmd2_obs),
        effect_sign=1.0,
        p=float(p_perm),
    )
    return row


def _quartile_split(
    cogn: NDArray, *, splitter_quartile: float
) -> tuple[NDArray, NDArray]:
    """Top / bottom-``q`` quantile split of ``cogn`` into resilient / vulnerable.

    Subjects with ``cogn`` strictly above the (1 - q)-quantile are
    resilient; subjects strictly below the q-quantile are vulnerable.
    NaN cogn values are dropped from both groups.
    """
    finite_mask = np.isfinite(cogn)
    cogn_finite = cogn[finite_mask]
    if cogn_finite.size == 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        )
    q_lo = float(np.quantile(cogn_finite, splitter_quartile))
    q_hi = float(np.quantile(cogn_finite, 1.0 - splitter_quartile))
    res_mask = finite_mask & (cogn > q_hi)
    vul_mask = finite_mask & (cogn < q_lo)
    res_idx = np.where(res_mask)[0].astype(np.int64)
    vul_idx = np.where(vul_mask)[0].astype(np.int64)
    return res_idx, vul_idx


def fit_mmd_permutation(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_perm: int = 1000,
    seed: int = 42,
    n_jobs: int = -1,
    splitter_quartile: float = 0.25,
) -> pd.DataFrame:
    """Per-CT MMD² test with permutation null (Gretton et al. 2012).

    For each CT, splits subjects into resilient (top ``splitter_quartile``)
    and vulnerable (bottom ``splitter_quartile``) by ``outcome_col`` and
    computes the unbiased U-statistic MMD² with a Gaussian kernel whose
    bandwidth is set by the median heuristic on the union sample. Empirical
    p comes from a permutation null on the (resilient, vulnerable) labels,
    with the add-one-floor convention.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cohort_df
        Per-subject covariate table with the outcome column named by
        ``outcome_col``; the ``pathology_col`` column is required for schema
        parity with sibling helpers but is not used by the splitter at this
        granularity (Tier-A subject definition is outcome-quartile only).
        Length must equal ``n_subj``.
    cell_type_names
        Length-``n_ct`` list of CT names. Defaults to
        ``[f"CT{i}" for i in range(n_ct)]`` if ``None``.
    outcome_col
        Name of the outcome column the resilient / vulnerable split is taken
        on. Defaults to ``"cogn_global"``, the deployed ROSMAP outcome measured
        once at death. Naming a different column keeps the estimand and changes
        only what the split means: on a rate-of-decline column the top quartile
        is the SLOWEST decliners rather than the highest scorers.
    pathology_col
        Name of the pathology column required for schema parity. Defaults to
        ``"gpath"``. Its presence is validated; its values are not read here.
    n_perm
        Number of label-permutation iterations for the empirical null.
        Default 1000.
    seed
        Master RNG seed; per-CT seed = ``seed + ct_idx * 7919`` for
        reproducibility across joblib workers (mirrors the prime-stride
        convention in sibling helpers ``formal_mediation`` / ``quantile_regression``).
    n_jobs
        ``joblib`` parallel workers across CTs, using the process-based
        ``loky`` backend. Although the Gram-matrix arithmetic is GIL-releasing
        NumPy, the per-CT ``n_perm``-iteration permutation loop is a Python
        ``for`` loop calling ``_mmd2_from_full_gram`` (small fancy-index +
        scalar reductions) that spends enough time holding the GIL that
        threading serializes the CTs — a 31-CT micro-benchmark measured
        ~2.8x speedup for loky over threading on 8 cores. When this helper
        runs inside the stability wrapper's outer loky pool, the inner per-CT
        loop is downgraded to ``n_jobs=1`` (see
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`)
        to avoid loky-inside-loky oversubscription. Per-CT deterministic seeds
        make the result backend-independent.
    splitter_quartile
        Quantile cutoff in [0, 0.5) for the resilient / vulnerable split.
        Default 0.25 (top / bottom quartile of ``outcome_col``).

    Returns
    -------
    pd.DataFrame
        One row per CT. Columns:

        - ``cell_type`` (str)
        - ``mmd_squared`` (float, unbiased U-statistic MMD²)
        - ``p_perm`` (float, permutation empirical p with add-one floor)
        - ``effect_size`` (float, equals ``mmd_squared`` since MMD² is
          non-negative; consensus-aggregator contract)
        - ``effect_sign`` (float, ``+1`` always — MMD² is non-negative;
          consensus-aggregator contract)
        - ``p`` (float, alias for ``p_perm``; consensus-aggregator contract)
        - ``q_storey`` (float, Storey 2002 q computed across the n_ct
          CT-level p-values)
        - ``q_per_ct_bh`` (float, identical to ``q_storey`` here since the
          per-CT BH "within each CT's gene-level p" reduces to the single
          row's own p; kept for schema consistency with the sibling helpers
          where this column carries gene-level structure)
        - ``n_resilient`` (int, count of subjects in the resilient set after
          NaN drop)
        - ``n_vulnerable`` (int, count of subjects in the vulnerable set after
          NaN drop)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    if pseudobulk_arr.ndim != 3:
        raise ValueError(
            f"pseudobulk must be (n_subj, n_ct, n_gene); got shape {pseudobulk_arr.shape}"
        )
    n_subj, n_ct, _ = pseudobulk_arr.shape

    if outcome_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{outcome_col}'")
    if pathology_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{pathology_col}'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if len(cell_type_names) != n_ct:
        raise ValueError(
            f"len(cell_type_names)={len(cell_type_names)} != n_ct={n_ct}"
        )
    if not (0.0 < splitter_quartile < 0.5):
        raise ValueError(
            f"splitter_quartile must be in (0, 0.5); got {splitter_quartile}"
        )

    cogn_arr = cohort_df[outcome_col].to_numpy(dtype=np.float64)
    res_idx, vul_idx = _quartile_split(cogn_arr, splitter_quartile=splitter_quartile)

    ct_args = [
        {
            "ct_name": ct_name,
            "pb_ct": pseudobulk_arr[:, ct_idx, :],
            "res_idx": res_idx,
            "vul_idx": vul_idx,
            "n_perm": n_perm,
            "seed": seed + ct_idx * 7919,
        }
        for ct_idx, ct_name in enumerate(cell_type_names)
    ]

    # Drop inner pool to n_jobs=1 when nested inside the stability wrapper's
    # outer loky pool (loky-inside-loky oversubscribes the box).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    if inner_n_jobs == 1 or len(ct_args) == 1:
        rows = [_process_one_ct(**args) for args in ct_args]
    else:
        # Process-based loky: the Python permutation loop holds the GIL enough
        # that threading serializes the CTs (~2.8x slower than loky measured).
        rows = Parallel(n_jobs=inner_n_jobs, backend="loky")(
            delayed(_process_one_ct)(**args) for args in ct_args
        )

    df = pd.DataFrame(rows)
    p_vec = df["p"].to_numpy(dtype=np.float64)
    df["q_storey"] = storey_q_value(p_vec, lambda_=0.5)

    q_per_ct = np.full(len(df), np.nan, dtype=np.float64)
    for ct_name in cell_type_names:
        mask = (df["cell_type"] == ct_name).to_numpy()
        q_per_ct[mask] = bh_fdr(p_vec[mask])
    df["q_per_ct_bh"] = q_per_ct

    return df[
        [
            "cell_type",
            "mmd_squared",
            "p_perm",
            "effect_size",
            "effect_sign",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_resilient",
            "n_vulnerable",
        ]
    ]
