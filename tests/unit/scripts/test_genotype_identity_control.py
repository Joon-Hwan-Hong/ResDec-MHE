"""The genotype-identity control must reduce to the producer's statistic when it changes nothing."""
from __future__ import annotations

import numpy as np

from scripts.audit import genotype_identity_control as G
from scripts.connection.monocyte import peripheral_vs_central_myeloid as P


def test_no_dosage_residualization_is_the_producers():
    rng = np.random.default_rng(0)
    M, Z = rng.standard_normal((20, 7)), rng.standard_normal((20, 3))
    res, fit = G.residualize_with_dosages(M, Z, [None] * 7)
    assert np.array_equal(res, P.residualize(M, Z))
    assert not fit.any()


def test_dosage_residualization_is_the_per_gene_projection():
    rng = np.random.default_rng(1)
    n = 25
    M, Z = rng.standard_normal((n, 3, 4)), rng.standard_normal((n, 2))
    d = rng.integers(0, 3, (n, 2)).astype(float)
    res, fit = G.residualize_with_dosages(M, Z, [None, d, None, d[:, :1]])
    A = np.column_stack([np.ones(n), G.standardize(Z), G.standardize(d)])
    want = M[:, :, 1] - A @ np.linalg.lstsq(A, M[:, :, 1], rcond=None)[0]
    assert np.allclose(res[:, :, 1], want, atol=1e-12)
    assert np.allclose(res + fit, P.residualize(M.transpose(0, 2, 1).reshape(n, -1), Z)
                       .reshape(n, 4, 3).transpose(0, 2, 1), atol=1e-12)
    assert np.abs(res[:, :, 1].T @ d).max() < 1e-9        # orthogonal to its own dosages
    assert not fit[:, :, 0].any() and not fit[:, :, 2].any()


def test_matrix_bootstrap_observed_equals_row_gap_mean():
    rng = np.random.default_rng(2)
    mats = rng.standard_normal((3, 9, 9))
    n = 9
    rows = np.stack([np.diag(m) - (m.sum(1) - np.diag(m)) / (n - 1) for m in mats], 1)
    a = G.bootstrap_matrices(mats, 0, 1, 50, 0)
    b = G.bootstrap_rows(rows, 0, 1, 50, 0)
    assert np.isclose(a["microglia_minus_runner_up"]["observed"],
                      b["microglia_minus_runner_up"]["observed"], atol=1e-12)


def test_expression_matched_draws_keep_the_per_bin_counts():
    mask = np.ones(40, bool)
    mask[:5] = False
    bins = np.where(mask, np.arange(40) % 4, -1)
    removed = np.zeros(40, bool)
    removed[[5, 6, 9, 13, 21]] = True
    for t in G.random_tasks(mask, removed, bins, 20, 0, matched=True):
        assert len(set(t)) == 5 and mask[t].all()
        for b in range(4):
            assert (bins[t] == b).sum() == (removed & (bins == b)).sum()


def test_alleles_match_allows_strand_flip_only():
    assert G.alleles_match("A", "G", "G", "A")
    assert G.alleles_match("T", "C", "A", "G")
    assert not G.alleles_match("A", "C", "A", "G")


def test_reassignment_never_keeps_a_gene_on_its_own_chromosome():
    chrom = np.array(["chr1"] * 10 + ["chr2"] * 6 + ["chr3"] * 4)
    hidx = np.arange(20)
    for seed in range(20):
        perm = G.reassign(hidx, chrom, seed)
        assert sorted(perm) == list(hidx)
        assert (chrom[perm] != chrom[hidx]).all()
