"""Per-(CT, gene) conditional mutual information ``I(gene; cogn | pathology)``
via the Frenzel & Pompe 2007 / Vejmelka & Hlaváčková-Schindler 2010 kNN
estimator.

Given per-subject samples ``(x_i, y_i, z_i) = (gene_expr_i, cogn_i,
pathology_i)``, the kNN-CMI estimator finds the Chebyshev distance
``epsilon_i`` from sample i to its k-th nearest neighbour in the JOINT
``(x, y, z)`` space, then counts how many other samples fall within
``epsilon_i`` (open ball, strict inequality) in the ``(x, z)``, ``(y, z)``,
and ``z``-only marginal projections. The Frenzel-Pompe estimate is

    I_hat(X; Y | Z) = psi(k)
                    + < psi(n_z + 1) - psi(n_xz + 1) - psi(n_yz + 1) >

where ``psi`` is the digamma function and ``< . >`` is the average over the
n samples. The Chebyshev (max) metric is used for both the joint k-NN
search and the marginal ε-ball counts, matching the original derivation
that exploits the entropy-decomposition identity for the Chebyshev kernel.

This is mathematically distinct from the residualization-based approximation
in :mod:`src.analysis.conditional_mi` (which decomposes
``I(X; Y | Z) = I(X_resid; Y_resid)`` only under linear-Gaussian
conditions). The kNN-CMI estimator here is distribution-free under the
Frenzel-Pompe regularity conditions; we do NOT substitute a plain mutual
information ``I(X; Y)`` (a different estimand) as a shortcut.

Per (CT, gene), an empirical p-value is obtained by a subject-shuffle
permutation null on Y (cogn): shuffle the cogn vector, recompute CMI, and
compute the empirical p with the standard add-one floor convention.

Multiple-testing adjustments: Storey 2002 q-values across all (CT, gene) p,
and per-CT BH-FDR within each CT's gene-level p.

References
----------
- Frenzel, S., & Pompe, B. (2007). Partial Mutual Information for Coupling
  Analysis of Multivariate Time Series. Phys. Rev. Lett., 99(20), 204101.
  DOI 10.1103/PhysRevLett.99.204101.
- Vejmelka, M., & Paluš, M. (2008). Inferring the directionality of
  coupling with conditional mutual information. Phys. Rev. E, 77, 026214.
  (Vejmelka & Hlaváčková-Schindler 2010 review and consolidate the kNN-CMI
  family.)
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.special import digamma
from sklearn.neighbors import KDTree

from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_per_gene_cmi"]


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    cmi: float
    cmi_unconditional: float
    delta: float
    p: float
    effect_size: float
    effect_sign: float
    n_used: int


def _frenzel_pompe_cmi(
    x: NDArray, y: NDArray, z: NDArray, *, k: int = 3
) -> float:
    """Frenzel & Pompe 2007 kNN estimator of ``I(X; Y | Z)`` (univariate X, Y, Z).

    For each sample i:
      1. Find ``epsilon_i`` = Chebyshev distance to the k-th nearest neighbour
         in the joint ``(x, y, z)`` space.
      2. Count ``n_xz_i`` = number of *other* samples with Chebyshev distance
         strictly less than ``epsilon_i`` in the ``(x, z)`` marginal.
      3. Likewise ``n_yz_i`` in the ``(y, z)`` marginal and ``n_z_i`` in the
         ``z``-only projection.

    Frenzel-Pompe estimator (using strict inequality, i.e. open ε-ball):

        I_hat = psi(k) + mean(psi(n_z + 1) - psi(n_xz + 1) - psi(n_yz + 1))

    The strict-inequality count convention matches the original derivation
    (eq. 5 in Frenzel & Pompe 2007); the offset ``+1`` inside the digamma
    arguments arises from including the sample itself in the marginal
    closed-ball count and then taking ``n_*`` as the count *excluding* the
    sample.

    The KDTree query with ``k+1`` returns the sample itself at index 0 plus
    the k true neighbours; ``epsilon_i`` is the (k)th element (index k after
    self). KDTree always uses Minkowski ``p`` (here Chebyshev = ``p=inf``)
    so the joint-space distance and the marginal ε-ball counts share a
    metric, satisfying the Frenzel-Pompe assumption.

    Parameters
    ----------
    x, y, z
        Length-``n`` 1-D arrays of finite floats. Caller is responsible for
        NaN drop.
    k
        Number of nearest neighbours in the joint space. Default 3.

    Returns
    -------
    float
        ``I_hat(X; Y | Z)`` in nats. Can be slightly negative when the true
        CMI is zero (finite-sample bias of the digamma approximation).
        Returns ``nan`` when ``n <= k`` (estimator undefined).
    """
    n = x.size
    if n <= k:
        return float("nan")

    x = x.astype(np.float64).reshape(-1, 1)
    y = y.astype(np.float64).reshape(-1, 1)
    z = z.astype(np.float64).reshape(-1, 1)

    joint = np.concatenate([x, y, z], axis=1)
    xz = np.concatenate([x, z], axis=1)
    yz = np.concatenate([y, z], axis=1)

    # Chebyshev = Minkowski p=inf. KDTree exposes Chebyshev directly.
    joint_tree = KDTree(joint, metric="chebyshev")
    xz_tree = KDTree(xz, metric="chebyshev")
    yz_tree = KDTree(yz, metric="chebyshev")
    z_tree = KDTree(z, metric="chebyshev")

    # k+1 because the first neighbour is the query point itself (distance 0).
    dists, _ = joint_tree.query(joint, k=k + 1)
    eps = dists[:, k]

    # Strict ε-ball counts in the marginal projections. KDTree.query_radius
    # returns the count of points within the closed ball of radius r; we
    # subtract the sample itself (which is always included) then handle the
    # strict-inequality convention by querying at ``eps - tiny`` so that the
    # k-th joint neighbour (which sits at exactly ``eps`` in the joint, but
    # its marginal projection may sit at a smaller distance) is counted in
    # the marginals iff its marginal distance is strictly < eps.
    #
    # Frenzel-Pompe eq. 5 uses the strict open ball ``< eps``. Numerically,
    # we approximate this with ``query_radius(r=eps, count_only=True) - 1``
    # combined with the open-ball convention via a small epsilon shrinkage
    # equal to ``np.nextafter(eps, -inf) - eps``. The standard NPEET / KSG
    # implementations subtract the trivial self-pair (count of distance 0)
    # and treat the boundary case at the k-th joint nearest neighbour as
    # "outside" the marginal ball when its marginal distance equals eps.
    eps_strict = np.nextafter(eps, -np.inf)

    # query_radius is non-vectorised over r; loop is unavoidable. Numpy
    # broadcasts inside the C extension so the Python overhead is negligible
    # for n in the hundreds.
    n_xz = np.empty(n, dtype=np.float64)
    n_yz = np.empty(n, dtype=np.float64)
    n_z = np.empty(n, dtype=np.float64)
    for i in range(n):
        # Subtract 1 to exclude the sample itself (always at distance 0).
        n_xz[i] = xz_tree.query_radius(
            xz[i : i + 1], r=eps_strict[i], count_only=True
        )[0] - 1
        n_yz[i] = yz_tree.query_radius(
            yz[i : i + 1], r=eps_strict[i], count_only=True
        )[0] - 1
        n_z[i] = z_tree.query_radius(
            z[i : i + 1], r=eps_strict[i], count_only=True
        )[0] - 1

    # Clamp below to 0 so digamma argument >= 1 (n_*=-1 cannot occur in
    # practice but guard floating-point edge cases at the boundary).
    n_xz = np.clip(n_xz, 0, None)
    n_yz = np.clip(n_yz, 0, None)
    n_z = np.clip(n_z, 0, None)

    cmi = (
        digamma(k)
        + float(np.mean(digamma(n_z + 1) - digamma(n_xz + 1) - digamma(n_yz + 1)))
    )
    return float(cmi)


def _ksg_mi(x: NDArray, y: NDArray, *, k: int = 3) -> float:
    """KSG-1 (Kraskov, Stögbauer, Grassberger 2004) estimator of ``I(X; Y)``.

    Used for the unconditional MI baseline (``cmi_unconditional``). KSG-1 form
    matches the Frenzel-Pompe estimator collapsed to no Z:

        I_hat = psi(k) + psi(n) - mean(psi(n_x + 1) + psi(n_y + 1))

    where ``epsilon_i`` is the Chebyshev distance to the k-th NN in the joint
    ``(x, y)`` space and ``n_x``, ``n_y`` are the strict-ε-ball counts in
    each marginal. Same KDTree open-ball convention as ``_frenzel_pompe_cmi``.
    """
    n = x.size
    if n <= k:
        return float("nan")

    x = x.astype(np.float64).reshape(-1, 1)
    y = y.astype(np.float64).reshape(-1, 1)
    joint = np.concatenate([x, y], axis=1)

    joint_tree = KDTree(joint, metric="chebyshev")
    x_tree = KDTree(x, metric="chebyshev")
    y_tree = KDTree(y, metric="chebyshev")

    dists, _ = joint_tree.query(joint, k=k + 1)
    eps = dists[:, k]
    eps_strict = np.nextafter(eps, -np.inf)

    n_x = np.empty(n, dtype=np.float64)
    n_y = np.empty(n, dtype=np.float64)
    for i in range(n):
        n_x[i] = x_tree.query_radius(
            x[i : i + 1], r=eps_strict[i], count_only=True
        )[0] - 1
        n_y[i] = y_tree.query_radius(
            y[i : i + 1], r=eps_strict[i], count_only=True
        )[0] - 1

    n_x = np.clip(n_x, 0, None)
    n_y = np.clip(n_y, 0, None)

    mi = (
        digamma(k)
        + digamma(n)
        - float(np.mean(digamma(n_x + 1) + digamma(n_y + 1)))
    )
    return float(mi)


def _process_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    k: int,
    n_perm: int,
    seed: int,
) -> _RowDict:
    """Compute Frenzel-Pompe CMI + permutation null for one (CT, gene) pair."""
    valid = np.isfinite(cogn) & np.isfinite(path) & np.isfinite(gene_vec)
    n_used = int(valid.sum())
    nan = float("nan")
    row: _RowDict = {
        "cell_type": ct_name,
        "gene": gene_name,
        "cmi": nan,
        "cmi_unconditional": nan,
        "delta": nan,
        "p": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "n_used": n_used,
    }
    # Frenzel-Pompe needs n > k; require >= k + 5 so the permutation null
    # is non-degenerate (n_perm < n! for any moderate n).
    if n_used < k + 5:
        return row

    cogn_v = cogn[valid]
    path_v = path[valid]
    gene_v = gene_vec[valid]

    cmi_obs = _frenzel_pompe_cmi(gene_v, cogn_v, path_v, k=k)
    if not np.isfinite(cmi_obs):
        return row

    mi_unc = _ksg_mi(gene_v, cogn_v, k=k)
    if not np.isfinite(mi_unc):
        mi_unc = nan
    delta = (cmi_obs - mi_unc) if np.isfinite(mi_unc) else nan

    rng = np.random.default_rng(seed)
    ge_count = 0
    finite_perm = 0
    for _ in range(n_perm):
        cogn_shuffled = rng.permutation(cogn_v)
        cmi_perm = _frenzel_pompe_cmi(gene_v, cogn_shuffled, path_v, k=k)
        if np.isfinite(cmi_perm):
            finite_perm += 1
            if cmi_perm >= cmi_obs:
                ge_count += 1
    if finite_perm == 0:
        return row

    # Add-one floor: minimum p = 1 / (n_perm + 1).
    p = float((ge_count + 1.0) / (finite_perm + 1.0))

    # Sign convention: +1 if delta >= 0 (incl. 0 / NaN), else -1.
    if np.isfinite(delta):
        sign = 1.0 if delta >= 0 else -1.0
    else:
        sign = 1.0

    row.update(
        cmi=float(cmi_obs),
        cmi_unconditional=float(mi_unc) if np.isfinite(mi_unc) else nan,
        delta=float(delta) if np.isfinite(delta) else nan,
        p=p,
        effect_size=float(cmi_obs),
        effect_sign=float(sign),
    )
    return row


def fit_per_gene_cmi(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    k: int = 3,
    n_perm: int = 100,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Per-(CT, gene) conditional mutual information ``I(gene; cogn | gpath)``
    via the Frenzel & Pompe 2007 kNN estimator (Vejmelka & Hlaváčková-Schindler 2010).

    Per (CT, gene), with ``X = gene_expr``, ``Y = outcome_col``,
    ``Z = pathology_col`` (default ``cogn_global`` and ``gpath``):

    1. Frenzel-Pompe kNN-CMI estimate:
       ``I_hat(X; Y | Z) = psi(k) + mean(psi(n_z + 1) - psi(n_xz + 1) - psi(n_yz + 1))``
       with Chebyshev metric and open ε-ball counts (eq. 5 of Frenzel &
       Pompe 2007).
    2. KSG-1 unconditional MI estimate ``I_hat(X; Y)`` for the
       ``cmi_unconditional`` column (Kraskov, Stögbauer, Grassberger 2004,
       Phys. Rev. E 69, 066138).
    3. Permutation null on Y (cogn): shuffle cogn, recompute CMI; empirical
       ``p = (sum(CMI_perm >= CMI_obs) + 1) / (n_perm_finite + 1)`` with the
       standard add-one floor convention.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cohort_df
        Per-subject covariate table with the Y + Z columns named by
        ``outcome_col`` / ``pathology_col`` (defaults ``cogn_global`` /
        ``gpath``). Length must equal ``n_subj`` (row order aligns to
        ``pseudobulk`` axis 0).
    cell_type_names
        Length-``n_ct`` list of CT names. Defaults to
        ``[f"CT{i}" for i in range(n_ct)]`` if ``None``.
    gene_names
        Length-``n_gene`` list of gene names. Defaults to
        ``[f"G{i}" for i in range(n_gene)]`` if ``None``.
    outcome_col
        Name of the outcome column read as ``Y``. Defaults to
        ``"cogn_global"``, the deployed ROSMAP outcome measured once at death.
        Naming a different column keeps the estimand and changes only which
        quantity the conditional information is about: a decline-resilience run
        names each donor's own rate of cognitive change, and a cohort adapter
        names its own harmonized composite.
    pathology_col
        Name of the pathology column read as the conditioning variable ``Z``.
        Defaults to ``"gpath"``, the deployed ROSMAP global pathology burden.
        Cohort adapters name their own pathology (a gpath-mirroring neuropath
        composite, or CPS).
    k
        Number of nearest neighbours in the joint ``(X, Y, Z)`` space for the
        kNN estimator. Default 3 (Frenzel-Pompe and KSG default).
    n_perm
        Number of subject-shuffle permutations on cogn for the empirical
        null. Default 100.
    seed
        Master RNG seed; per-pair seed = ``seed + ct_idx * 7919 + g_idx``
        for reproducibility across joblib workers (sibling-helper parity).
    n_jobs
        ``joblib`` parallel workers across (CT, gene) pairs, using the
        process-based ``loky`` backend. Although the KDTree build/query is
        GIL-releasing C, the per-cell ``n_perm``-iteration permutation loop is
        a Python ``for`` loop that re-builds KDTrees and runs per-sample
        ``query_radius`` calls in Python, holding the GIL enough that a
        threading backend serializes the cohort — a 20-cell micro-benchmark
        measured ~12.8x speedup for loky over threading on 8 cores. When this
        helper runs inside the stability wrapper's outer loky pool, the inner
        per-cell loop is downgraded to ``n_jobs=1`` (see
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`)
        to avoid loky-inside-loky oversubscription. Per-pair deterministic
        seeds make the result backend-independent. (Note: this helper is
        skipped in the executed Tier-A set per the design doc — even at loky
        speed the full 148 K-cell grid x n_perm is infeasible — but the
        backend is corrected here for consistency with the sibling helpers.)

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``cmi`` (float, ``I_hat(X; Y | Z)`` in nats; can be slightly
          negative under H_0 due to finite-sample bias of the digamma
          approximation)
        - ``cmi_unconditional`` (float, ``I_hat(X; Y)`` in nats; KSG-1
          baseline)
        - ``delta`` (float, ``cmi - cmi_unconditional``; positive = pathology
          conditioning *increases* MI, negative = pathology absorbs joint
          info)
        - ``p`` (float, two-sided permutation empirical p with add-one floor;
          minimum possible p = ``1 / (n_perm + 1)``)
        - ``effect_size`` (float, equals ``cmi``; consensus-aggregator
          contract)
        - ``effect_sign`` (float, ``+1`` if ``delta >= 0`` (incl. 0 / NaN),
          else ``-1``; consensus-aggregator contract: +1 default keeps
          downstream ``sign * Phi^-1(p/2)`` z unbiased under H_0)
        - ``q_storey`` (float, Storey 2002 q from ``p``)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_used`` (int, sample size after NaN drop per fit)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    if pseudobulk_arr.ndim != 3:
        raise ValueError(
            f"pseudobulk must be (n_subj, n_ct, n_gene); got shape {pseudobulk_arr.shape}"
        )
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    if outcome_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{outcome_col}'")
    if pathology_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{pathology_col}'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

    cogn_arr = cohort_df[outcome_col].to_numpy(dtype=np.float64)
    path_arr = cohort_df[pathology_col].to_numpy(dtype=np.float64)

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

    pair_args = []
    for ct_idx, ct_name in enumerate(cell_type_names):
        for g_idx, gene_name in enumerate(gene_names):
            pair_args.append(
                {
                    "ct_name": ct_name,
                    "gene_name": gene_name,
                    "cogn": cogn_arr,
                    "path": path_arr,
                    "gene_vec": pseudobulk_arr[:, ct_idx, g_idx],
                    "k": k,
                    "n_perm": n_perm,
                    "seed": seed + ct_idx * 7919 + g_idx,
                }
            )

    # Drop inner pool to n_jobs=1 when nested inside the stability wrapper's
    # outer loky pool (loky-inside-loky oversubscribes the box).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    if inner_n_jobs == 1 or len(pair_args) == 1:
        rows = [_process_one_pair(**args) for args in pair_args]
    else:
        # Process-based loky: the Python permutation loop (KDTree rebuilds +
        # per-sample query_radius) holds the GIL, so threading serializes the
        # cohort (~12.8x slower than loky measured).
        rows = Parallel(n_jobs=inner_n_jobs, backend="loky")(
            delayed(_process_one_pair)(**args) for args in pair_args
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
            "gene",
            "cmi",
            "cmi_unconditional",
            "delta",
            "p",
            "effect_size",
            "effect_sign",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
