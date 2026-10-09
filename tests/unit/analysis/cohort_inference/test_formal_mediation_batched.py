"""The stacked mediation bootstrap against the per-replicate statsmodels reference."""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.cohort_inference import formal_mediation as fm


def _cases():
    rng = np.random.default_rng(0)
    n = 120
    path = rng.normal(size=n)
    Z = rng.normal(size=(n, 4))
    dense = rng.normal(size=n) + 0.3 * path
    sparse = np.zeros(n)
    sparse[rng.choice(n, 15, replace=False)] = rng.gamma(2.0, size=15)
    three = np.zeros(n)
    three[[3, 40, 77]] = [1.0, 2.0, 3.0]
    single = np.zeros(n)
    single[7] = 5.0
    one_donor = Z.copy()
    one_donor[:, 0] = 0.0
    one_donor[11, 0] = 1.0
    return [
        ("dense", path, dense, Z),
        ("sparse", path, sparse, Z),
        ("three donors", path, three, Z),
        ("one donor", path, single, Z),
        ("one-donor covariate", path, dense, one_donor),
        ("no covariates", path, dense, None),
    ]


@pytest.mark.parametrize("name,path,gene,cov", _cases(), ids=[c[0] for c in _cases()])
def test_batched_bootstrap_keeps_the_same_replicates_and_values(name, path, gene, cov):
    rng = np.random.default_rng(1)
    cogn = rng.normal(size=path.size) - 0.3 * path + 0.2 * gene
    with np.errstate(all="ignore"):
        ref = fm._bootstrap_acme(cogn, path, gene, 300, 42, cov)
    bat = fm._bootstrap_acme_batched(cogn, path, gene, 300, 42, cov, chunk=64)
    assert bat.size == ref.size
    np.testing.assert_allclose(bat, ref, rtol=1e-9, atol=1e-14)
    assert fm.empirical_two_sided_p(bat) == fm.empirical_two_sided_p(ref)


def test_the_degenerate_cases_drop_replicates():
    """Guard that the comparisons above exercise the acceptance rule, not only full-rank fits."""
    dropped = 0
    for _name, path, gene, cov in _cases():
        cogn = np.random.default_rng(1).normal(size=path.size)
        dropped += 300 - fm._bootstrap_acme_batched(cogn, path, gene, 300, 42, cov).size
    assert dropped > 0
