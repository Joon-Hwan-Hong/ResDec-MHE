"""Tests for ``src/analysis/replication/within_seaad_ceiling.py`` (Task 3.5).

The within-SEA-AD predictability ceiling is a SEA-AD-native upper bound: base TabPFN
V2_6 under a WITHIN-SEA-AD k-fold CV, pooled out-of-fold, reported with the Task-2.4
metrics. It loads NO ROSMAP context. The TabPFN regressor is stubbed so no GPU is
needed.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.analysis.replication import base_transport
from src.analysis.replication.within_seaad_ceiling import within_seaad_ceiling

_N_FLAT = 148_335


class _StubLinReg:
    def __init__(self):
        self._lr = LinearRegression()

    def fit(self, X, y):
        self._lr.fit(np.asarray(X), np.asarray(y))
        return self

    def predict(self, X):
        return self._lr.predict(np.asarray(X))


@pytest.fixture
def seaad_planted(monkeypatch):
    signal_cols = [0, 1, 2, 3, 4]
    w = np.array([1.5, -2.0, 1.0, 0.7, -1.2])
    rng = np.random.default_rng(0)
    n = 40
    X = rng.standard_normal((n, _N_FLAT))
    y = X[:, signal_cols] @ w + rng.normal(scale=0.1, size=n)

    factory_calls: list[dict] = []

    def stub_factory(**kwargs):
        factory_calls.append(kwargs)
        return _StubLinReg()

    def fake_predict(reg, X):
        p = reg.predict(X)
        return p, np.full(len(p), 0.5)

    # transport_one_fold resolves predict_with_sigma by name in base_transport.
    monkeypatch.setattr(base_transport, "predict_with_sigma", fake_predict)

    return {
        "X": X,
        "y": y,
        "signal_cols": signal_cols,
        "factory": stub_factory,
        "factory_calls": factory_calls,
    }


def test_pools_oof_and_returns_seaad_native_metrics(seaad_planted):
    s = seaad_planted
    res = within_seaad_ceiling(
        s["X"], s["y"], top_k_indices=s["signal_cols"], k=5, seed=0,
        regressor_factory=s["factory"], n_boot=200,
    )
    assert res["k"] == 5
    assert res["n_donors"] == len(s["y"])
    # report_bracket-style block (Spearman primary, CV-recal R^2 + CIs, zero-shot)
    m = res["metrics"]
    assert m["n"] == len(s["y"])
    assert list(m.keys())[1] == "spearman"
    assert m["spearman"] > 0.9  # SEA-AD cognition is predictable in this fixture
    assert isinstance(m["spearman_ci"], tuple)
    assert "cv_recal_r2" in m and "zero_shot_r2" in m


def test_pooled_oof_covers_every_donor_exactly_once(seaad_planted):
    s = seaad_planted
    res = within_seaad_ceiling(
        s["X"], s["y"], top_k_indices=s["signal_cols"], k=5, seed=0,
        regressor_factory=s["factory"], n_boot=50,
    )
    oof = np.asarray(res["oof_pred"])
    assert oof.shape == (len(s["y"]),)
    assert np.all(np.isfinite(oof))  # every donor predicted once, no gaps


def test_uses_only_seaad_and_pins_v2_6(seaad_planted):
    s = seaad_planted
    within_seaad_ceiling(
        s["X"], s["y"], top_k_indices=s["signal_cols"], k=5, seed=0,
        regressor_factory=s["factory"], n_boot=50,
    )
    # one context fit per fold, SEA-AD only (no ROSMAP loader is ever touched)
    assert len(s["factory_calls"]) == 5
    for kw in s["factory_calls"]:
        assert kw["model_version"] == "V2_6"
        assert kw["ignore_pretraining_limits"] is False


def test_k_below_5_raises(seaad_planted):
    s = seaad_planted
    with pytest.raises(ValueError, match="k"):
        within_seaad_ceiling(
            s["X"], s["y"], top_k_indices=s["signal_cols"], k=4, seed=0,
            regressor_factory=s["factory"],
        )


def test_higher_k_is_honored(seaad_planted):
    s = seaad_planted
    res = within_seaad_ceiling(
        s["X"], s["y"], top_k_indices=s["signal_cols"], k=8, seed=0,
        regressor_factory=s["factory"], n_boot=50,
    )
    assert res["k"] == 8
    assert len(s["factory_calls"]) == 8
