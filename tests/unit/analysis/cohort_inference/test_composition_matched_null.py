"""Tests for ``composition_matched_null.py`` (Task 5.2).

Synthetic and real-data-free. Pin that:
- The fast projection path is BYTE-EQUAL to the deployed OLS point estimate
  (``test_projection_equals_ols`` -- the anti-simplification anchor), and the
  whole observed concordance count matches the deployed
  ``_fit_one_pair``/``sign_concordance`` pipeline.
- Invalid pairs (ill-conditioned, n<5) are excluded exactly as a NaN
  ``_fit_one_pair`` row.
- A planted moderation signal recovers a small p; pure noise recovers a
  non-tiny p with the observed count inside the null 90% interval.
- Cognition is permuted only WITHIN pathology strata (multiset per bin fixed).
- The add-one p formula is hand-checkable.
- The null is deterministic given the seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.cohort_inference._design import is_ill_conditioned
from src.analysis.cohort_inference._helpers import consensus_sign
from src.analysis.cohort_inference.composition_matched_null import (
    _add_one_p,
    _pathology_strata,
    _stratified_permute,
    composition_matched_null,
    precompute_projection,
)
from src.analysis.cohort_inference.interaction_term_de import _fit_one_pair


def _planted_dataset(seed: int = 0, n_subj: int = 70, strength: float = 1.2):
    """Cognition genuinely moderated by path*gene on 12 (CT, gene) pairs, with
    known signs that a synthetic frozen table mirrors. Genes are independent
    so each pair's own interaction is recoverable despite the shared cognition."""
    rng = np.random.default_rng(seed)
    cts = ["CTa", "CTb", "CTc"]
    genes = [f"G{i}" for i in range(6)]
    pb = rng.standard_normal((n_subj, len(cts), len(genes)))
    path = rng.standard_normal(n_subj)
    pairs: list[tuple[str, str, int, int, float]] = []
    k = 0
    for ci, ct in enumerate(cts):
        for gi, g in enumerate(genes):
            if k < 12:
                s = 1.0 if (k % 2 == 0) else -1.0
                pairs.append((ct, g, ci, gi, s))
            k += 1
    cogn = 0.3 * path + rng.standard_normal(n_subj) * 0.5
    for (_ct, _g, ci, gi, s) in pairs:
        cogn = cogn + s * strength * path * pb[:, ci, gi]
    frozen_df = pd.DataFrame(
        {
            "cell_type": [p[0] for p in pairs],
            "gene": [p[1] for p in pairs],
            "effect_sign": [p[4] for p in pairs],
            "sign_interpretable": [True] * len(pairs),
        }
    )
    return pb, cts, genes, cogn, path, frozen_df


def test_projection_equals_ols():
    """THE anti-simplification anchor: ``c @ cogn`` from the precomputed
    projection equals the deployed ``_fit_one_pair`` interaction beta for every
    well-conditioned pair, to atol=1e-8 (same OLS point estimate, vectorized)."""
    pb, cts, genes, cogn, path, frozen_df = _planted_dataset(seed=3)
    included = np.ones(pb.shape[0], dtype=bool)
    frozen_pairs = frozen_df[["cell_type", "gene"]]
    C, valid_mask, pair_index = precompute_projection(
        pb, cts, genes, path, frozen_pairs, included
    )
    # All 12 planted pairs are well-conditioned -> all valid.
    assert valid_mask.all()
    assert C.shape[0] == len(frozen_df)

    cogn_incl = cogn[included]
    for row_i, pos in enumerate(pair_index):
        ct = frozen_df.iloc[pos]["cell_type"]
        g = frozen_df.iloc[pos]["gene"]
        ci = cts.index(ct)
        gi = genes.index(g)
        direct = _fit_one_pair(
            ct_name=ct, gene_name=g, cogn=cogn, path=path, gene_vec=pb[:, ci, gi]
        )
        b3_fast = float(C[row_i] @ cogn_incl)
        assert np.isfinite(direct["beta_interaction"])
        assert np.isclose(b3_fast, direct["beta_interaction"], atol=1e-8, rtol=0.0)
        # Sign therefore matches the deployed effect_sign too.
        assert np.sign(b3_fast) == direct["effect_sign"]


def test_projection_sign_faithful_near_conditioning_boundary():
    """Anti-simplification anchor, HARD case: with ONE moderately COLLINEAR pair
    (gene ~ 0.999*path, so cond(X) ~ a few x 1e2, still under the
    is_ill_conditioned cond<=1e3 guard), the fast projection's sign(c @ cogn)
    STILL matches the deployed ``_fit_one_pair`` effect_sign EXACTLY. The
    normal-equations solve ``np.linalg.solve(X.T @ X, X.T)`` squares cond(X), so
    this pins that the projection stays sign-faithful right up against the
    conditioning boundary, not only for the well-conditioned cond~1 pairs in
    ``test_projection_equals_ols``."""
    rng = np.random.default_rng(11)
    n = 80
    path = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    # Nearly parallel to path (moderately collinear) but not degenerate.
    gene = 0.999 * path + 1e-2 * noise
    cogn = 0.3 * path + 0.4 * path * gene + rng.standard_normal(n) * 0.5

    cts = ["CTa"]
    genes = ["Gcol"]
    pb = np.empty((n, 1, 1), dtype=np.float64)
    pb[:, 0, 0] = gene
    frozen_df = pd.DataFrame(
        {
            "cell_type": ["CTa"],
            "gene": ["Gcol"],
            "effect_sign": [1.0],
            "sign_interpretable": [True],
        }
    )
    included = np.ones(n, dtype=bool)

    # The design is near-singular yet PASSES the deployed cond<=1e3 guard, so the
    # pair is kept (not excluded) by both the fast path and _fit_one_pair.
    X = np.column_stack([np.ones(n), path, gene, path * gene])
    cond = float(np.linalg.cond(X))
    assert 1e2 <= cond <= 1e3, cond  # near the boundary, two+ orders above cond~1
    assert not is_ill_conditioned(X)

    C, valid_mask, pair_index = precompute_projection(
        pb, cts, genes, path, frozen_df[["cell_type", "gene"]], included
    )
    assert valid_mask.tolist() == [True]
    assert C.shape == (1, n)

    b3_fast = float(C[0] @ cogn[included])
    deployed = _fit_one_pair(
        ct_name="CTa", gene_name="Gcol", cogn=cogn, path=path, gene_vec=gene
    )
    assert np.isfinite(deployed["beta_interaction"])
    # Value agreement can loosen near the boundary (normal-equations squares
    # cond), so allow a relative tolerance, but the SIGN must match exactly.
    assert np.isclose(
        b3_fast, deployed["beta_interaction"], rtol=1e-4, atol=0.0
    )
    assert np.sign(b3_fast) == deployed["effect_sign"]


def test_obs_count_matches_deployed_pipeline():
    """The null's OBSERVED concordance count equals the deployed
    ``_fit_one_pair`` + sign_concordance semantics, so the statistic the null
    calibrates is the one actually reported (byte-equal, not an approximation)."""
    pb, cts, genes, cogn, path, frozen_df = _planted_dataset(seed=0)
    res = composition_matched_null(
        pb, cts, genes, cogn, path, frozen_df, n_perm=200, seed=42
    )

    # Recompute observed concordance the deployed way (consensus_sign + the
    # sign_concordance evaluable/concordant rule).
    concord = 0
    evaluable = 0
    for _, r in frozen_df.iterrows():
        ci = cts.index(r["cell_type"])
        gi = genes.index(r["gene"])
        row = _fit_one_pair(
            ct_name=r["cell_type"],
            gene_name=r["gene"],
            cogn=cogn,
            path=path,
            gene_vec=pb[:, ci, gi],
        )
        ss = row["effect_sign"]
        fs = float(r["effect_sign"])
        if np.isfinite(ss) and ss != 0 and np.isfinite(fs) and fs != 0:
            evaluable += 1
            if np.sign(ss) == np.sign(fs):
                concord += 1
    assert res["obs_count_interp"] == concord
    assert res["n_valid_interp"] == evaluable
    assert res["obs_count_all"] == concord
    assert res["n_valid_all"] == evaluable


def test_invalid_pair_excluded():
    """A constant-gene (ill-conditioned) pair and an n<5 configuration are marked
    invalid and excluded from the denominator, matching a NaN ``_fit_one_pair``."""
    rng = np.random.default_rng(5)
    n = 40
    cts = ["CTa", "CTb"]
    genes = ["Ga", "Gb", "Gc"]
    pb = rng.standard_normal((n, len(cts), len(genes)))
    pb[:, 0, 1] = 3.14  # (CTa, Gb): constant gene -> ill-conditioned
    path = rng.standard_normal(n)
    cogn = 0.3 * path + rng.standard_normal(n) * 0.5
    frozen_df = pd.DataFrame(
        {
            "cell_type": ["CTa", "CTa", "CTb"],
            "gene": ["Ga", "Gb", "Gc"],
            "effect_sign": [1.0, 1.0, -1.0],
            "sign_interpretable": [True, True, True],
        }
    )
    included = np.ones(n, dtype=bool)
    C, valid_mask, pair_index = precompute_projection(
        pb, cts, genes, path, frozen_df[["cell_type", "gene"]], included
    )
    # The constant-gene pair (position 1) is invalid; the two normal pairs valid.
    assert valid_mask.tolist() == [True, False, True]
    assert pair_index.tolist() == [0, 2]
    assert C.shape == (2, n)
    # The deployed estimand also returns a NaN sign for the constant gene.
    bad = _fit_one_pair(
        ct_name="CTa", gene_name="Gb", cogn=cogn, path=path, gene_vec=pb[:, 0, 1]
    )
    assert np.isnan(bad["effect_sign"])

    # It is excluded from the denominator in the full null too.
    res = composition_matched_null(
        pb, cts, genes, cogn, path, frozen_df, n_perm=100, seed=1
    )
    assert res["n_valid_all"] <= 2  # only the 2 valid pairs can be evaluable

    # n<5: fewer than 5 finite donors -> every pair invalid.
    cogn_few = cogn.copy()
    cogn_few[4:] = np.nan  # only 4 finite-cognition donors remain
    C2, valid2, pidx2 = precompute_projection(
        pb, cts, genes, path, frozen_df[["cell_type", "gene"]],
        np.isfinite(cogn_few) & np.isfinite(path),
    )
    assert not valid2.any()
    assert C2.shape[0] == 0


def test_planted_signal_low_p():
    """A genuine moderation signal -> observed concordance exceeds the null 95th
    percentile and the interp p is small (<= a few / (n_perm + 1))."""
    pb, cts, genes, cogn, path, frozen_df = _planted_dataset(seed=0)
    n_perm = 500
    res = composition_matched_null(
        pb, cts, genes, cogn, path, frozen_df, n_perm=n_perm, seed=42
    )
    assert res["n_valid_interp"] == 12
    assert res["obs_count_interp"] >= 11
    assert res["obs_count_interp"] > res["null_q95"]
    assert res["obs_concordance_interp"] > 0.9
    assert res["p_interp"] <= 5.0 / (n_perm + 1)
    # The all subset (identical to interp here, all pairs interpretable) agrees.
    assert res["p_all"] <= 5.0 / (n_perm + 1)


def test_pure_noise_uniform_p():
    """Cognition independent of path*expression -> observed concordance sits
    inside the null 90% interval and the interp p is not tiny (> 0.2)."""
    rng = np.random.default_rng(1)
    n_subj = 70
    cts = ["CTa", "CTb", "CTc"]
    genes = [f"G{i}" for i in range(6)]
    pb = rng.standard_normal((n_subj, len(cts), len(genes)))
    path = rng.standard_normal(n_subj)
    cogn = 0.3 * path + rng.standard_normal(n_subj) * 1.0  # NO interaction term
    pairs: list[tuple[str, str, float]] = []
    k = 0
    for ct in cts:
        for g in genes:
            if k < 12:
                pairs.append((ct, g, 1.0 if k % 2 == 0 else -1.0))
            k += 1
    frozen_df = pd.DataFrame(
        {
            "cell_type": [p[0] for p in pairs],
            "gene": [p[1] for p in pairs],
            "effect_sign": [p[2] for p in pairs],
            "sign_interpretable": [True] * len(pairs),
        }
    )
    res = composition_matched_null(
        pb, cts, genes, cogn, path, frozen_df, n_perm=500, seed=42
    )
    assert res["null_q05"] <= res["obs_count_interp"] <= res["null_q95"]
    assert res["p_interp"] > 0.2


def test_within_stratum_permutation():
    """Permuted cognition is a within-stratum rearrangement: the multiset of
    cognition values inside each pathology bin is unchanged for every column,
    so a donor never receives a value from another bin."""
    rng = np.random.default_rng(9)
    n = 48
    path_incl = rng.standard_normal(n)
    cogn_incl = rng.standard_normal(n)
    codes, n_eff = _pathology_strata(path_incl, 4)
    assert n_eff == 4
    # Distinct, exhaustive strata.
    assert set(np.unique(codes)) == {0, 1, 2, 3}

    n_perm = 25
    perm = _stratified_permute(cogn_incl, codes, n_perm, np.random.default_rng(2))
    assert perm.shape == (n, n_perm)
    # Global multiset preserved AND each stratum's multiset preserved per column.
    for col in range(n_perm):
        assert sorted(perm[:, col].tolist()) == sorted(cogn_incl.tolist())
        for code in np.unique(codes):
            pos = np.where(codes == code)[0]
            assert sorted(perm[pos, col].tolist()) == sorted(cogn_incl[pos].tolist())
    # A donor's stratum is fixed: a permuted value at a donor must belong to that
    # donor's stratum's value multiset (no cross-bin leakage).
    for code in np.unique(codes):
        pos = np.where(codes == code)[0]
        allowed = set(np.round(cogn_incl[pos], 12).tolist())
        got = set(np.round(perm[pos, :].ravel(), 12).tolist())
        assert got <= allowed


def test_constant_pathology_single_stratum():
    """Constant pathology -> qcut forms no distinct edges -> one global stratum
    (graceful fallback to an unstratified permutation)."""
    codes, n_eff = _pathology_strata(np.full(10, 2.5), 4)
    assert n_eff == 1
    assert set(np.unique(codes)) == {0}


def test_add_one_p_formula():
    """Hand-checkable add-one p: null [0,1,2,3], obs=2 -> (1 + #>=2)/(4+1) = 3/5."""
    assert _add_one_p(np.array([0, 1, 2, 3]), 2) == 3 / 5
    # obs above every null draw -> the add-one floor 1/(n_perm+1).
    assert _add_one_p(np.array([0, 1, 2, 3]), 10) == 1 / 5
    # obs at or below every null draw -> p = 1.0.
    assert _add_one_p(np.array([5, 6, 7, 8]), 0) == 5 / 5


def test_determinism():
    """Same seed -> identical result dict; different seed -> different null draws
    but a stable (small) p for a planted signal. The observed count is
    seed-independent (a deterministic matrix product)."""
    pb, cts, genes, cogn, path, frozen_df = _planted_dataset(seed=0)
    a = composition_matched_null(pb, cts, genes, cogn, path, frozen_df, n_perm=500, seed=42)
    b = composition_matched_null(pb, cts, genes, cogn, path, frozen_df, n_perm=500, seed=42)
    assert a == b

    c = composition_matched_null(pb, cts, genes, cogn, path, frozen_df, n_perm=500, seed=123)
    # Observed statistic does not depend on the permutation seed.
    assert c["obs_count_interp"] == a["obs_count_interp"]
    assert c["n_valid_interp"] == a["n_valid_interp"]
    # Different seed draws a different null (mean differs) ...
    assert c["null_mean_interp"] != a["null_mean_interp"]
    # ... yet the planted-signal p stays in the same (small) ballpark.
    assert a["p_interp"] < 0.05
    assert c["p_interp"] < 0.05


def test_null_counts_are_opt_in_and_absent_by_default():
    """The arrays must not appear unless asked for.

    ``test_determinism`` compares two result dicts with ``a == b``; a numpy array in
    the dict by default makes that comparison raise on an ambiguous truth value. The
    drivers also serialize this dict straight to JSON, where an array is not
    representable. Opt-in is what keeps both working.
    """
    pb, cts, genes, cogn, path, frozen_df = _planted_dataset(seed=0)
    default = composition_matched_null(
        pb, cts, genes, cogn, path, frozen_df, n_perm=200, seed=42
    )
    assert "null_count_interp" not in default
    assert "null_count_all" not in default

    asked = composition_matched_null(
        pb, cts, genes, cogn, path, frozen_df, n_perm=200, seed=42,
        return_null_counts=True,
    )
    assert asked["null_count_interp"].shape == (200,)
    assert asked["null_count_all"].shape == (200,)
    # The retained vector must be the one the summaries were computed from.
    assert np.quantile(asked["null_count_interp"], 0.5) == asked["null_q50"]
    assert np.isclose(
        asked["null_count_interp"].mean(), asked["null_mean_interp"], atol=1e-12
    )


def test_permutation_draws_do_not_depend_on_the_frozen_SET():
    """Two pair sets under one seed must see the IDENTICAL permutations.

    This is the property that licenses a PAIRED comparison of a substrate against a
    control substrate: permutation i has to apply the same shuffled cognition to both,
    or their per-permutation counts are not comparable draw-for-draw and differencing
    them is meaningless.

    The check is additivity over disjoint pair sets. For frozen sets A and B with no
    shared pairs, the union's per-permutation concordance count equals the sum of the
    two individual counts EXACTLY, and only if the same permutation matrix produced
    all three. Independently drawn permutations would break the equality on nearly
    every draw, so this fails loudly if the RNG ever starts depending on frozen_df
    (for instance by being seeded after a frozen-dependent branch).
    """
    pb, cts, genes, cogn, path, frozen_df = _planted_dataset(seed=0)
    assert len(frozen_df) >= 4, "need enough pairs to split"
    half = len(frozen_df) // 2
    a_df = frozen_df.iloc[:half].reset_index(drop=True)
    b_df = frozen_df.iloc[half:].reset_index(drop=True)
    union_df = pd.concat([a_df, b_df], ignore_index=True)

    kw = dict(n_perm=300, seed=7, return_null_counts=True)
    a = composition_matched_null(pb, cts, genes, cogn, path, a_df, **kw)
    b = composition_matched_null(pb, cts, genes, cogn, path, b_df, **kw)
    u = composition_matched_null(pb, cts, genes, cogn, path, union_df, **kw)

    assert np.array_equal(
        u["null_count_all"], a["null_count_all"] + b["null_count_all"]
    ), "union != A + B per permutation, so the two runs did NOT share draws"
    assert np.array_equal(
        u["null_count_interp"], a["null_count_interp"] + b["null_count_interp"]
    )
    # Sanity that the halves are non-degenerate: the counts actually vary across
    # permutations, so the equality above is not the trivial 0 == 0 + 0.
    assert a["null_count_all"].std() > 0
    assert b["null_count_all"].std() > 0


def test_consensus_sign_never_zero_note():
    """Guard the invariant this module relies on: the deployed effect_sign is
    never exactly 0 (consensus_sign coerces 0 -> +1), so the only difference
    between np.sign(b3) and the deployed effect_sign is an exact-0 b3, which
    does not arise on continuous data."""
    assert consensus_sign(0.0) == 1.0
    assert consensus_sign(-0.0) == 1.0
