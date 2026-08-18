"""Task 5.2: composition-matched cognition-label null for SEA-AD replication.

Calibrates the OBSERVED substrate sign-concordance (SEA-AD interaction signs vs
the frozen ROSMAP signs, from :mod:`src.analysis.replication.sign_concordance`)
against a permutation distribution that PRESERVES the pathology distribution and
the composition/depth structure that correlates with pathology, while BREAKING
the genuine cognition-moderation link. Without this calibration the observed
concordance is not interpretable on its own: the ROSMAP substrate is heavily
one-signed (~88% "protective"), so a shared marginal sign bias between the two
cohorts inflates raw concordance. The null permutes the cognition outcome WITHIN
pathology-matched strata (donor stratum membership is fixed; only cognition
labels move within a bin), recomputes the substrate sign-concordance COUNT per
permutation, and reports an add-one empirical p-value. A genuine per-pair
moderation signal makes the observed concordance exceed the null distribution.

Fast, EXACT path (not a simplification)
---------------------------------------
The deployed per-pair estimand
(:func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair`) fits,
over the valid donors::

    cogn = [1, path, gene, path * gene] @ b + eps      (OLS)

and uses ``b3`` (the interaction coefficient) and its SIGN. Across permutations
ONLY ``cogn`` (= y) changes; ``path``, ``gene`` and thus the design
``X = [1, path, gene, path * gene]`` are FIXED per pair. The OLS point estimate
is ``b = (X'X)^-1 X' y``, so ``b3 = c . y`` where
``c = ((X'X)^-1 X')[3, :]`` is a FIXED per-pair row vector. Therefore
``sign(b3)`` for any permuted ``y`` is ``sign(c . y_perm)`` -- the EXACT same
``b3`` as a full refit, with no re-solve. We precompute ``c`` once per pair
(:func:`precompute_projection`) and every permutation becomes a matrix product.
This is byte-equal to the deployed OLS point estimate for the fixed-design case,
verified in ``test_composition_matched_null.py::test_projection_equals_ols``.

The deployed estimand's guards are reproduced identically per pair (computed
ONCE, since ``X`` is fixed): valid donors have finite ``cogn`` AND ``path`` AND
``gene``; a pair with ``n_used < 5`` is INVALID, an ill-conditioned design
(:func:`src.analysis.cohort_inference._design.is_ill_conditioned`) is INVALID,
and a singular ``X'X`` (LinAlgError from the solve) is INVALID. INVALID pairs are
excluded from the concordance denominator exactly as a NaN ``_fit_one_pair`` row
would be. The analysis is restricted UP FRONT to donors with finite ``cogn`` AND
finite ``path`` so the valid mask does not change under permutation (``gene`` is
finite for every donor: absent-CT pseudobulk rows are zeros and the panel has no
missing genes); cognition is permuted only among these included donors. A pair
whose ``gene`` slice is non-finite for some included donor (a contract violation,
never on real data) makes ``X'X`` non-finite and is caught by the conditioning
guard -> INVALID.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.cohort_inference._design import is_ill_conditioned

__all__ = ["composition_matched_null", "precompute_projection"]


def _add_one_p(null_counts: NDArray, obs_count: float) -> float:
    """Add-one one-sided empirical p (observed concordance HIGHER than null).

    ``p = (1 + #{null_count >= obs_count}) / (n_perm + 1)``, mirroring the
    add-one floor in :mod:`src.analysis.cohort_inference.per_method_perm_null`.
    The minimum attainable p is ``1 / (n_perm + 1)``.
    """
    null_counts = np.asarray(null_counts)
    n_perm = int(null_counts.shape[0])
    n_ge = int(np.sum(null_counts >= obs_count))
    return float((1 + n_ge) / (n_perm + 1))


def _pathology_strata(path_incl: NDArray, n_strata: int) -> tuple[NDArray, int]:
    """Bin included donors into ``n_strata`` pathology quantile strata.

    Uses ``pd.qcut(path_incl, n_strata, duplicates="drop")`` so heavily tied
    pathology collapses to fewer, non-empty strata rather than erroring. When
    the pathology is (near-)constant so no quantile edges are distinct, all
    donors fall into a single global stratum (``n_strata_effective == 1``),
    which degrades gracefully to an unstratified within-cohort permutation.

    Returns
    -------
    codes
        Length-``n_included`` integer stratum label per donor.
    n_strata_effective
        Number of distinct strata actually formed.
    """
    path_incl = np.asarray(path_incl, dtype=np.float64)
    n = int(path_incl.shape[0])
    if n == 0:
        return np.zeros(0, dtype=int), 0
    try:
        raw = pd.qcut(path_incl, n_strata, duplicates="drop", labels=False)
    except (ValueError, IndexError):
        # Too few distinct values to form any quantile bin -> single stratum.
        return np.zeros(n, dtype=int), 1
    codes_f = np.asarray(raw, dtype=np.float64)
    nan_mask = ~np.isfinite(codes_f)
    if nan_mask.all():
        # Constant pathology: qcut returns all-NaN codes -> single stratum.
        return np.zeros(n, dtype=int), 1
    codes = np.zeros(n, dtype=int)
    codes[~nan_mask] = codes_f[~nan_mask].astype(int)
    if nan_mask.any():
        # All donors qcut could not place are collapsed into a SINGLE shared
        # fallback stratum (one common code = max existing code + 1), not a
        # per-donor stratum; does not arise on finite pathology, kept as a
        # total-function safety net.
        codes[nan_mask] = int(codes[~nan_mask].max()) + 1
    return codes, int(np.unique(codes).size)


def _stratified_permute(
    cogn_incl: NDArray, codes: NDArray, n_perm: int, rng: np.random.Generator
) -> NDArray:
    """Build the ``[n_included, n_perm]`` within-stratum permuted-cognition matrix.

    Each column is one permutation of ``cogn_incl`` in which the cognition
    values are rearranged only WITHIN each pathology stratum (a donor never
    receives a cognition value from another stratum). Vectorized per stratum via
    ``rng.permuted(..., axis=0)`` (each column an independent within-stratum
    shuffle). A singleton stratum contributes a fixed value (a length-1 shuffle
    is the identity), which is the correct behavior for a donor alone in its bin.
    """
    cogn_incl = np.asarray(cogn_incl, dtype=np.float64)
    n = int(cogn_incl.shape[0])
    out = np.empty((n, n_perm), dtype=np.float64)
    for code in np.unique(codes):
        pos = np.where(codes == code)[0]
        block = np.tile(cogn_incl[pos][:, None], (1, n_perm))
        out[pos, :] = rng.permuted(block, axis=0)
    return out


def precompute_projection(
    pseudobulk: NDArray,
    cell_types: list[str],
    genes: list[str],
    path: NDArray,
    frozen_pairs: pd.DataFrame,
    included_mask: NDArray,
) -> tuple[NDArray, NDArray, NDArray]:
    """Precompute the fixed per-pair OLS projection row ``c`` for every frozen pair.

    For each frozen ``(cell_type, gene)`` pair, builds the deployed design
    ``X = [1, path, gene, path * gene]`` over the INCLUDED donors, applies the
    deployed guards (``n_used >= 5``, not :func:`is_ill_conditioned`, ``X'X``
    invertible), and stores ``c = ((X'X)^-1 X')[3]`` (length ``n_included``) so
    that ``b3 = c . cogn_incl`` reproduces the deployed OLS interaction
    coefficient exactly for any (permuted) cognition vector.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk. Shape ``(n_subj, n_ct, n_gene)``.
    cell_types, genes
        Labels for pseudobulk axes 1 and 2.
    path
        Length-``n_subj`` pathology, aligned to pseudobulk row order.
    frozen_pairs
        DataFrame with ``cell_type`` and ``gene`` columns (frozen substrate order).
    included_mask
        Length-``n_subj`` boolean; ``True`` for donors with finite cognition AND
        finite pathology. ``X`` is built over these donors only, so the valid
        mask is invariant under a cognition permutation.

    Returns
    -------
    C
        ``[n_valid_pairs, n_included]`` stacked projection rows, ordered by
        ``pair_index``.
    valid_mask
        Length-``n_frozen_pairs`` boolean over ``frozen_pairs`` order; ``True``
        where the pair passed all guards (has a projection row).
    pair_index
        Integer positions (into ``frozen_pairs``) of the valid pairs, in the
        same order as ``C``'s rows.
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape
    path_arr = np.asarray(path, dtype=np.float64)
    included_mask = np.asarray(included_mask, dtype=bool)

    if path_arr.shape != (n_subj,):
        raise ValueError(f"path shape {path_arr.shape} != (n_subj,)=({n_subj},)")
    if included_mask.shape != (n_subj,):
        raise ValueError(
            f"included_mask shape {included_mask.shape} != (n_subj,)=({n_subj},)"
        )
    if len(cell_types) != n_ct:
        raise ValueError(f"len(cell_types)={len(cell_types)} != n_ct={n_ct}")
    if len(genes) != n_gene:
        raise ValueError(f"len(genes)={len(genes)} != n_gene={n_gene}")

    ct_to_idx = {name: i for i, name in enumerate(cell_types)}
    gene_to_idx = {name: i for i, name in enumerate(genes)}

    path_incl = path_arr[included_mask]
    n_incl = int(included_mask.sum())
    ones = np.ones(n_incl, dtype=np.float64)

    ct_names = frozen_pairs["cell_type"].astype(str).tolist()
    gene_names = frozen_pairs["gene"].astype(str).tolist()
    n_pairs = len(ct_names)

    valid_mask = np.zeros(n_pairs, dtype=bool)
    c_rows: list[NDArray] = []
    pair_index: list[int] = []

    for pos, (ct_name, gene_name) in enumerate(zip(ct_names, gene_names)):
        ct_idx = ct_to_idx.get(ct_name)
        g_idx = gene_to_idx.get(gene_name)
        if ct_idx is None or g_idx is None:
            # Absent CT/gene: no expression column to slice -> INVALID, exactly
            # as fit_frozen_pairs emits a NaN-sign row for an absent pair.
            continue
        gene_incl = pseudobulk_arr[included_mask, ct_idx, g_idx]
        # Deployed n_used guard: valid donors are finite in cogn (guaranteed by
        # included_mask) AND path (guaranteed) AND gene. On the panel contract
        # gene is finite for all donors, so n_used == n_incl; the finiteness
        # count is kept as a faithful mirror of _fit_one_pair's valid mask.
        n_used = int(np.isfinite(gene_incl).sum())
        if n_used < 5:
            continue
        interaction = path_incl * gene_incl
        X = np.column_stack([ones, path_incl, gene_incl, interaction])
        # A non-finite gene entry (contract violation) makes X'X non-finite ->
        # cond is nan -> is_ill_conditioned True -> INVALID (never on real data).
        # _fit_one_pair has a 4th guard beyond n_used/rank/conditioning: it drops
        # a pair whose HC3 p or t comes back non-finite (statsmodels can silently
        # return 0.0 params/bse on a rank-deficient design). That guard has no
        # analogue here because it is unreachable under cond(X) <= 1e3: a
        # non-finite HC3 p/t requires a zero HC3 variance, i.e. a unit-leverage
        # (h_ii = 1) point, which cannot occur on continuous N~80 pseudobulk once
        # the design is this well-conditioned. So cond(X) <= 1e3 implies finite
        # HC3 inference, the 4th-guard branch never fires, and the valid-pair set
        # here matches the deployed _fit_one_pair fit exactly.
        if is_ill_conditioned(X):
            continue
        try:
            projection = np.linalg.solve(X.T @ X, X.T)  # (X'X)^-1 X', shape (4, n)
        except np.linalg.LinAlgError:
            # Singular X'X -> INVALID, matching _fit_one_pair's LinAlgError path.
            continue
        c = projection[3]
        if not np.all(np.isfinite(c)):
            continue
        valid_mask[pos] = True
        c_rows.append(c)
        pair_index.append(pos)

    if c_rows:
        C = np.vstack(c_rows)
    else:
        C = np.empty((0, n_incl), dtype=np.float64)
    return C, valid_mask, np.asarray(pair_index, dtype=int)


def composition_matched_null(
    pseudobulk: NDArray,
    cell_types: list[str],
    genes: list[str],
    cogn: NDArray,
    path: NDArray,
    frozen_df: pd.DataFrame,
    *,
    n_perm: int = 1000,
    n_strata: int = 4,
    seed: int = 42,
    n_jobs: int = 1,  # noqa: ARG001 -- accepted for driver-kwarg parity; the
    #                    vectorized matrix-product path needs no parallelism.
    return_null_counts: bool = False,
) -> dict:
    """Composition-matched cognition-label null for the substrate sign-concordance.

    Permutes cognition WITHIN pathology-matched strata, recomputes the substrate
    sign-concordance COUNT per permutation via the fixed per-pair projection
    (byte-equal to a full OLS refit), and returns add-one empirical p-values for
    both the all-valid and the frozen ``sign_interpretable`` (PRIMARY) subsets.

    Parameters
    ----------
    pseudobulk
        SEA-AD per-(subject, CT, gene) pseudobulk. Shape ``(n_subj, n_ct, n_gene)``.
    cell_types, genes
        Labels for pseudobulk axes 1 and 2.
    cogn
        Length-``n_subj`` cognition outcome, aligned to pseudobulk row order.
    path
        Length-``n_subj`` pathology, aligned to pseudobulk row order.
    frozen_df
        Frozen ROSMAP substrate; needs ``cell_type, gene, effect_sign,
        sign_interpretable``.
    n_perm
        Number of within-stratum cognition permutations. Default 1000.
    n_strata
        Requested number of pathology quantile strata. Default 4. The effective
        count (after ``duplicates="drop"``) is reported as ``n_strata_effective``.
    seed
        RNG seed for the permutations (``np.random.default_rng(seed)``).
    n_jobs
        Accepted for driver-kwarg parity; unused. The permutation is a single
        vectorized matrix product (``C @ Cogn_perm``), which needs no parallelism.
    return_null_counts
        Also return the per-permutation concordance-count vectors
        (``null_count_all`` / ``null_count_interp``, length ``n_perm``) that the
        quantiles and p-values are computed from. Off by default: the drivers
        serialize this dict straight to JSON, where an ndarray is not representable,
        and one test compares two whole dicts with ``==``.

        The reason to want them is that the permutation draws depend only on
        ``(cogn, path, n_strata, seed)`` and NOT on ``frozen_df``, so two pair sets
        run over the same donors with the same seed see the identical shuffles.
        Their count vectors are therefore PAIRED draw-for-draw, which is what makes a
        null for the DIFFERENCE between two substrates (a substrate against a
        negative control) computable at all. Comparing each one's summary gap to the
        other's is a description; differencing the paired vectors is a test.

    Returns
    -------
    dict
        ``obs_count_all/interp`` (observed concordance counts), ``n_valid_all/
        interp`` (evaluable denominators), ``obs_concordance_all/interp``
        (fractions, nan on empty denominator), ``null_mean_all/interp``,
        ``null_q05/q50/q95`` (quantiles of the PRIMARY interp null count),
        ``null_q05_all/q50_all/q95_all`` (quantiles of the all-valid null count),
        ``p_all``, ``p_interp`` (add-one one-sided), ``n_perm``,
        ``n_strata_effective``, ``n_donors_included``, ``seed``.
    """
    required = {"cell_type", "gene", "effect_sign", "sign_interpretable"}
    missing = required - set(frozen_df.columns)
    if missing:
        raise ValueError(f"frozen_df missing required columns: {sorted(missing)}")

    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj = pseudobulk_arr.shape[0]
    cogn_arr = np.asarray(cogn, dtype=np.float64)
    path_arr = np.asarray(path, dtype=np.float64)
    if cogn_arr.shape != (n_subj,):
        raise ValueError(f"cogn shape {cogn_arr.shape} != (n_subj,)=({n_subj},)")
    if path_arr.shape != (n_subj,):
        raise ValueError(f"path shape {path_arr.shape} != (n_subj,)=({n_subj},)")

    # 1. Included = finite cognition AND finite pathology (invariant under a
    #    cognition permutation); restrict cognition/pathology to these donors.
    included_mask = np.isfinite(cogn_arr) & np.isfinite(path_arr)
    n_incl = int(included_mask.sum())
    cogn_incl = cogn_arr[included_mask]
    path_incl = path_arr[included_mask]

    frozen_pairs = frozen_df[["cell_type", "gene"]]
    frozen_sign_all = frozen_df["effect_sign"].to_numpy(dtype=np.float64)
    interp_all = frozen_df["sign_interpretable"].fillna(False).astype(bool).to_numpy()

    # 2. Precompute the fixed per-pair projection C over the included donors.
    C, valid_mask, pair_index = precompute_projection(
        pseudobulk_arr, cell_types, genes, path_arr, frozen_pairs, included_mask
    )
    frozen_sign_valid = frozen_sign_all[pair_index]
    interp_valid = interp_all[pair_index]
    # A pair can only be concordant if its frozen sign is finite AND non-zero
    # (mirrors sign_concordance's evaluable rule; frozen sign is fixed).
    base_frozen = np.isfinite(frozen_sign_valid) & (frozen_sign_valid != 0)

    # Observed concordance counts (seed-independent). np.sign matches
    # sign_concordance's "both signs non-zero and equal" evaluable/concordant
    # rule; an exact-zero b3 never arises on continuous data.
    b3_obs = C @ cogn_incl if C.shape[0] else np.zeros(0, dtype=np.float64)
    sign_obs = np.sign(b3_obs)
    eval_obs = base_frozen & (sign_obs != 0)
    conc_obs = eval_obs & (np.sign(frozen_sign_valid) == sign_obs)
    obs_count_all = int(conc_obs.sum())
    n_valid_all = int(eval_obs.sum())
    obs_count_interp = int((conc_obs & interp_valid).sum())
    n_valid_interp = int((eval_obs & interp_valid).sum())

    # 3-4. Stratify + permute cognition within pathology strata, then recompute
    #      the concordance COUNT per permutation as one matrix product.
    codes, n_strata_effective = _pathology_strata(path_incl, n_strata)
    rng = np.random.default_rng(seed)
    if C.shape[0] and n_incl:
        cogn_perm = _stratified_permute(cogn_incl, codes, n_perm, rng)  # [n_incl, n_perm]
        b3_perm = C @ cogn_perm  # [n_valid_pairs, n_perm]
        sign_perm = np.sign(b3_perm)
        eval_perm = base_frozen[:, None] & (sign_perm != 0)
        conc_perm = eval_perm & (np.sign(frozen_sign_valid)[:, None] == sign_perm)
        null_count_all = conc_perm.sum(axis=0).astype(np.float64)  # [n_perm]
        null_count_interp = (conc_perm & interp_valid[:, None]).sum(axis=0).astype(
            np.float64
        )
    else:
        # No valid pairs (or no included donors): every permutation scores 0.
        null_count_all = np.zeros(n_perm, dtype=np.float64)
        null_count_interp = np.zeros(n_perm, dtype=np.float64)

    def _frac(num: int, den: int) -> float:
        return float(num) / float(den) if den > 0 else float("nan")

    q_interp = np.quantile(null_count_interp, [0.05, 0.5, 0.95])
    q_all = np.quantile(null_count_all, [0.05, 0.5, 0.95])

    extra = (
        {"null_count_all": null_count_all, "null_count_interp": null_count_interp}
        if return_null_counts
        else {}
    )

    return {
        **extra,
        "obs_count_all": obs_count_all,
        "obs_count_interp": obs_count_interp,
        "n_valid_all": n_valid_all,
        "n_valid_interp": n_valid_interp,
        "obs_concordance_all": _frac(obs_count_all, n_valid_all),
        "obs_concordance_interp": _frac(obs_count_interp, n_valid_interp),
        "null_mean_all": float(null_count_all.mean()),
        "null_mean_interp": float(null_count_interp.mean()),
        "null_q05": float(q_interp[0]),
        "null_q50": float(q_interp[1]),
        "null_q95": float(q_interp[2]),
        "null_q05_all": float(q_all[0]),
        "null_q50_all": float(q_all[1]),
        "null_q95_all": float(q_all[2]),
        "p_all": _add_one_p(null_count_all, obs_count_all),
        "p_interp": _add_one_p(null_count_interp, obs_count_interp),
        "n_perm": int(n_perm),
        "n_strata_effective": int(n_strata_effective),
        "n_donors_included": n_incl,
        "seed": int(seed),
    }
