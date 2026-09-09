"""Guards for the encoder-basis seam in `serum_vs_model_representation.py`.

THE DEFECT THIS FILE EXISTS FOR. Five separately trained encoders produce five different
64-dimensional bases, so dimension d from fold 0 is not the same coordinate as dimension d from
fold 4. The producer used to stack all 516 held-out rows into one target matrix and fit one ridge
across a fresh split over donors. Measured on the shipped activations, the median between-fold
variance fraction of an attended dimension is 0.7230 on the 253 scored donors and the outcome's own
is 0.0215, so pooling adds noise to the target and attenuates any association while leaving a
permutation null's spread where it was.

THE LAZY WRONG VERSION is therefore the one that groups by nothing.
`test_within_fold_never_pools_two_bases_into_one_design` fails on it, and
`test_pooled_and_within_fold_are_different_measurements` makes sure the two are not accidentally
the same call.

THE SECOND LAZY VERSION is a control that cannot fail. A control immune to a defect cannot detect
it: serum against the resilience residual tests the PREDICTOR, not the statistic, and the residual
is fold-invariant, so it passed at full strength while all 64 real targets were halved.
`test_the_instrument_control_runs_the_same_apparatus_as_the_arm` fixes that the control shares the
grouping, the donors, the aggregation and the family-wise maximum, differing only in the predictor.

THE THIRD permutes across bases, which builds a null for a design nobody runs.
`test_the_permutation_stays_inside_a_basis` fails on it.
"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.connection.modalities import serum_vs_model_representation as m


def _world(n_per_fold: int = 40, n_folds: int = 5, n_feat: int = 40, n_dim: int = 6, seed: int = 0):
    """A cohort whose bases genuinely differ: each fold's targets get their own offset and sign."""
    rng = np.random.default_rng(seed)
    n = n_per_fold * n_folds
    RAW = np.abs(rng.normal(5.0, 1.0, size=(n, n_feat))) + 0.5
    mf = np.repeat(np.arange(n_folds), n_per_fold)
    signal = RAW[:, :n_dim] - RAW[:, :n_dim].mean(0)
    E = np.empty((n, n_dim))
    for f in range(n_folds):
        g = mf == f
        flip = 1.0 if f % 2 == 0 else -1.0
        E[g] = flip * signal[g] * 0.8 + rng.normal(0, 0.5, size=(g.sum(), n_dim)) + (f - 2) * 1.5
    R = (signal.sum(1) * 0.3 + rng.normal(0, 1.0, n))[:, None]
    Y = np.hstack([E, R])
    groups = [np.flatnonzero(mf == f) for f in range(n_folds)]
    return RAW, Y, groups, mf, n_dim


def test_within_fold_never_pools_two_bases_into_one_design():
    """Each group is scored on its own donors only, and the aggregate counts every (group, fold)."""
    RAW, Y, groups, mf, n_dim = _world()
    out = m.run_apparatus(RAW, Y, groups, m.prep_fold, True, n_dim, 5,
                          np.random.default_rng(0), "t")
    assert out["basis_groups"] == len(groups)
    assert out["group_sizes"] == [int(len(g)) for g in groups]
    assert out["n_scores_aggregated"] == len(groups) * m.K
    pooled = m.run_apparatus(RAW, Y, [np.arange(len(RAW))], m.prep_fold, True, n_dim, 5,
                             np.random.default_rng(0), "t")
    assert pooled["basis_groups"] == 1
    assert pooled["n_scores_aggregated"] == m.K


def test_pooled_and_within_fold_are_different_measurements():
    """If the grouping were ignored the two calls would agree, and the repair would be cosmetic."""
    RAW, Y, groups, mf, n_dim = _world()
    a = m.run_apparatus(RAW, Y, groups, m.prep_fold, True, n_dim, 5,
                        np.random.default_rng(0), "t")
    b = m.run_apparatus(RAW, Y, [np.arange(len(RAW))], m.prep_fold, True, n_dim, 5,
                        np.random.default_rng(0), "t")
    ra = {d["dim"]: d["r"] for d in a["per_dimension_r_sorted"]}
    rb = {d["dim"]: d["r"] for d in b["per_dimension_r_sorted"]}
    assert ra != rb, "the grouping changed nothing; the fit is still pooling bases"
    # the fixture's bases differ by a sign flip and an offset, so pooling MUST cost signal
    assert np.mean([abs(v) for v in ra.values()]) > np.mean([abs(v) for v in rb.values()])


def test_the_permutation_stays_inside_a_basis():
    """A null built by shuffling donors across bases scores a design nobody runs.

    Under a within-basis shuffle the null's centre must sit near zero. A cross-basis shuffle drags
    the target's fold offsets into the shuffled rows, which is a different and easier null.
    """
    RAW, Y, groups, mf, n_dim = _world()
    out = m.run_apparatus(RAW, Y, groups, m.prep_fold, True, n_dim, 60,
                          np.random.default_rng(1), "t")
    single = out["single_dimension_null"]
    assert single["mean"] < 0.5, "the within-basis null is not centred near zero"
    assert out["family_wise"]["null_mean"] > single["mean"], (
        "the null of the maximum must sit above the null of one dimension")


def test_the_apparatus_reports_the_family_wise_maximum_and_its_own_null():
    RAW, Y, groups, mf, n_dim = _world()
    out = m.run_apparatus(RAW, Y, groups, m.prep_fold, True, n_dim, 20,
                          np.random.default_rng(0), "t")
    fw = out["family_wise"]
    assert 0.0 <= fw["observed"] <= 1.0
    assert 0 <= fw["best_dim"] < n_dim
    assert 0.0 < fw["p"] <= 1.0
    assert len(out["per_dimension_r_sorted"]) == n_dim
    rs = [abs(d["r"]) for d in out["per_dimension_r_sorted"]]
    assert rs == sorted(rs, reverse=True), "the per-dimension list is not sorted by |r|"
    assert abs(fw["observed"] - rs[0]) < 1e-9


def test_the_instrument_control_runs_the_same_apparatus_as_the_arm():
    """The control differs from the arm in the PREDICTOR and in nothing else."""
    RAW, Y, groups, mf, n_dim = _world()
    rng = np.random.default_rng(2)
    TIS = np.hstack([Y[:, :n_dim] * 1.0 + rng.normal(0, 0.2, (len(RAW), n_dim)),
                     rng.normal(0, 1.0, (len(RAW), 25))])
    arm = m.run_apparatus(RAW, Y, groups, m.prep_fold, True, n_dim, 20,
                          np.random.default_rng(0), "arm")
    ctl = m.run_apparatus(TIS, Y, groups, m.prep_tissue, False, n_dim, 20,
                          np.random.default_rng(0), "ctl")
    assert ctl["basis_groups"] == arm["basis_groups"]
    assert ctl["group_sizes"] == arm["group_sizes"]
    assert ctl["n_scores_aggregated"] == arm["n_scores_aggregated"]
    assert set(ctl["family_wise"]) == set(arm["family_wise"])
    # THE CONTROL MUST BE ABLE TO PASS. A predictor that is the target plus noise has to clear the
    # family-wise null, or the apparatus could not detect anything and no null it produces is
    # readable.
    assert ctl["family_wise"]["observed"] > arm["family_wise"]["observed"]
    # the p in the payload is rounded to five places, so the floor it can reach is the ROUNDED
    # 1/(n_perm+1) rather than the exact value
    assert ctl["family_wise"]["p"] <= round(1.0 / (20 + 1), 5)


def test_the_control_can_fail_when_the_predictor_carries_nothing():
    """A control that always passes is not a control, so pure noise must not clear the null."""
    RAW, Y, groups, mf, n_dim = _world()
    rng = np.random.default_rng(3)
    NOISE = rng.normal(0, 1.0, (len(RAW), 30))
    ctl = m.run_apparatus(NOISE, Y, groups, m.prep_tissue, False, n_dim, 60,
                          np.random.default_rng(0), "noise")
    assert ctl["family_wise"]["p"] > round(1.0 / (60 + 1), 5), (
        "a noise predictor cleared the family-wise null at the floor; the null is not calibrated")


def test_prep_tissue_fits_every_constant_on_the_training_rows():
    rng = np.random.default_rng(4)
    tr = rng.normal(3.0, 2.0, (30, 12))
    te = rng.normal(9.0, 5.0, (10, 12))
    a, b, kept = m.prep_tissue(tr, te)
    assert kept == 12
    assert np.allclose(a.mean(0), 0.0, atol=1e-9)
    assert np.allclose(a.std(0), 1.0, atol=1e-9)
    # the held-out block is transformed by the TRAINING constants, so it is not itself standardised
    assert not np.allclose(b.mean(0), 0.0, atol=1e-2)


def test_prep_tissue_drops_a_column_with_no_training_variance():
    tr = np.tile(np.arange(5.0), (20, 1))
    tr[:, 2] = 7.0
    tr[:, [0, 1, 3, 4]] += np.random.default_rng(5).normal(0, 1, (20, 4))
    te = tr[:5].copy()
    a, b, kept = m.prep_tissue(tr, te)
    assert kept == 4 and a.shape[1] == 4 and b.shape[1] == 4
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_the_parser_defaults_to_the_repaired_basis():
    p = m.build_parser()
    assert p.parse_args([]).basis == "within-fold"
    assert p.parse_args(["--basis", "pooled"]).basis == "pooled"
    assert p.parse_args([]).no_instrument_control is False
    assert p.parse_args(["--no-instrument-control"]).no_instrument_control is True
    with pytest.raises(SystemExit):
        p.parse_args(["--basis", "whatever"])
