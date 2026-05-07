"""Tests for src/analysis/cohort_inference/per_method_perm_null.py."""
from __future__ import annotations

import numpy as np

from src.analysis.cohort_inference.per_method_perm_null import (
    _abs_mean,
    _signed_mean,
    compute_per_method_perm_null,
)


def test_perm_null_uniform_under_random_labels():
    """Under random labels (no real effect), empirical p-values should be
    approximately uniform across (CT, gene) cells."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 60, 5, 20
    arr = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float32)
    subject_ids = [f"s{i:02d}" for i in range(n_subj)]
    res = subject_ids[:30]
    vul = subject_ids[30:]
    p_emp = compute_per_method_perm_null(
        attribution=arr, subject_ids=subject_ids,
        resilient_ids=res, vulnerable_ids=vul,
        n_perm=100, seed=0, n_jobs=2,
    )
    assert p_emp.shape == (n_ct, n_gene)
    # Mean p under null should be near 0.5 (uniform on [1/(n+1), 1]).
    assert 0.3 < p_emp.mean() < 0.7


def test_perm_null_recovers_known_signed_signal():
    """When the resilient subset has a clear positive signal in cell (0, 0),
    the signed effect_statistic should yield a small p there (recovers the
    real effect; sign is preserved)."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 40, 3, 5
    arr = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float32) * 0.3
    arr[:20, 0, 0] += 3.0  # large positive shift in resilient subjects, cell (0, 0)
    subject_ids = [f"s{i:02d}" for i in range(n_subj)]
    res = subject_ids[:20]
    vul = subject_ids[20:]
    p_emp = compute_per_method_perm_null(
        attribution=arr, subject_ids=subject_ids,
        resilient_ids=res, vulnerable_ids=vul,
        effect_statistic=_signed_mean,
        n_perm=200, seed=0, n_jobs=2,
    )
    # Cell (0, 0) should be very small; all others approximately uniform.
    assert p_emp[0, 0] < 0.05
    other_mean = (p_emp.sum() - p_emp[0, 0]) / (n_ct * n_gene - 1)
    assert 0.3 < other_mean < 0.7


def test_perm_null_dispatches_per_method_effect_statistic():
    """When _signed_mean and _abs_mean are passed, the perm null distribution
    differs because they collapse signed cancellation differently."""
    rng = np.random.default_rng(0)
    n_subj, n_ct = 30, 4
    arr = rng.standard_normal((n_subj, n_ct)).astype(np.float32)
    subject_ids = [f"s{i:02d}" for i in range(n_subj)]
    res = subject_ids[:15]
    vul = subject_ids[15:]
    p_signed = compute_per_method_perm_null(
        attribution=arr, subject_ids=subject_ids,
        resilient_ids=res, vulnerable_ids=vul,
        effect_statistic=_signed_mean,
        n_perm=100, seed=0, n_jobs=2,
    )
    p_abs = compute_per_method_perm_null(
        attribution=arr, subject_ids=subject_ids,
        resilient_ids=res, vulnerable_ids=vul,
        effect_statistic=_abs_mean,
        n_perm=100, seed=0, n_jobs=2,
    )
    # Both arrays match input cell shape.
    assert p_signed.shape == p_abs.shape == (n_ct,)
    # Different effect_statistics yield different p-vectors (not identical).
    assert not np.allclose(p_signed, p_abs)


def test_perm_null_returns_uniform_when_too_few_subjects():
    """When res or vul has < 2 valid subjects, returns p=1.0 array (no perm)."""
    arr = np.zeros((4, 3, 5), dtype=np.float32)
    subject_ids = ["s0", "s1", "s2", "s3"]
    p_emp = compute_per_method_perm_null(
        attribution=arr, subject_ids=subject_ids,
        resilient_ids=["s0"], vulnerable_ids=["s1"],
        n_perm=10, seed=0, n_jobs=2,
    )
    assert p_emp.shape == (3, 5)
    assert (p_emp == 1.0).all()
