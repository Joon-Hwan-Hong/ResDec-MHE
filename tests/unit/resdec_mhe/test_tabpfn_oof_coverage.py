"""OOF coverage contract for compute_oof.process_oof_fold.

The inner-OOF loop must write every position of ``oof_mean`` exactly once: the
union of the inner-fold validation index sets must cover ``arange(n_train)``
with no overlap, and no position may retain the ``np.zeros`` sentinel. The
inner train/val index sets must also be disjoint within each fold. A gap would
leave a residual target poisoned by the 0.0 sentinel for un-predicted subjects.

TabPFNRegressor is mocked so each prediction echoes the row's embedded global
index (column 0 carries the subject's position), making coverage observable
without loading any weights.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import json
import numpy as np
import pytest


# Sentinel offset so a legitimately predicted value is never 0.0 and the
# "no un-written 0.0 sentinel" assertion is meaningful.
_PRED_OFFSET = 100.0


@pytest.mark.parametrize("n_train,n_inner", [(20, 5), (13, 4)])
def test_process_oof_fold_covers_every_position_once(monkeypatch, tmp_path, n_train, n_inner):
    from scripts.resdec_mhe.tabpfn import _helpers
    from scripts.resdec_mhe.tabpfn import compute_oof

    n_feats_total = 8
    top_k = 4
    subject_ids = [f"s{i:03d}" for i in range(n_train)]
    # Every column of subject i's feature vector equals i, so after top-k
    # subsetting column 0 still carries the subject's global row index.
    features = {
        s: np.full(n_feats_total, i, dtype=np.float32)
        for i, s in enumerate(subject_ids)
    }
    targets = {s: float(i) for i, s in enumerate(subject_ids)}

    # Mock TabPFNRegressor: record per-call train/val index sets and echo the
    # embedded row index (column 0) + offset as the prediction.
    tr_calls: list[np.ndarray] = []
    va_calls: list[np.ndarray] = []

    mock_instance = MagicMock()

    def _fit(X, y):
        tr_calls.append(np.asarray(X)[:, 0].astype(int))
        return None

    def _predict(X, output_type=None, quantiles=None):
        idx = np.asarray(X)[:, 0].astype(int)
        va_calls.append(idx)
        median = idx.astype(np.float32) + _PRED_OFFSET
        return {
            "median": median,
            "quantiles": [median - 0.1, median + 0.1],
        }

    mock_instance.fit.side_effect = _fit
    mock_instance.predict.side_effect = _predict
    mock_cls = MagicMock(return_value=mock_instance)
    # build_regressor constructs via the create_default_for_version factory under
    # tabpfn v8, so the factory must yield the same instance as the constructor.
    mock_cls.create_default_for_version.return_value = mock_instance
    monkeypatch.setattr(_helpers, "TabPFNRegressor", mock_cls)

    # Validated top-K JSON for this feature dimension and feature set.
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    (top_k_dir / f"top_{top_k}_features_fold0.json").write_text(
        json.dumps({
            "indices": list(range(top_k)),
            "n_features_total": n_feats_total,
            "feature_set": "A",
        })
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    class _Args:
        top_k = None
        feature_set = "A"
        seed = 42
        zscore = False
        ignore_pretraining_limits = False
        n_inner_folds = None

    a = _Args()
    a.top_k = top_k
    a.n_inner_folds = n_inner

    compute_oof.process_oof_fold(
        fold_idx=0,
        fold_split={"train": subject_ids, "val": []},
        features=features,
        targets=targets,
        args=a,
        device="cpu",
        output_dir=output_dir,
        top_k_dir=top_k_dir,
    )

    # The number of inner folds drives the number of fit/predict pairs.
    assert len(va_calls) == n_inner
    assert len(tr_calls) == n_inner

    # (1) Union of val index sets covers arange(n_train) exactly, no overlap.
    union = np.concatenate(va_calls)
    assert sorted(union.tolist()) == list(range(n_train)), (
        "every oof_mean position must be written exactly once"
    )
    assert len(union) == len(set(union.tolist())), "val index sets must not overlap"

    # (3) Within each inner fold, train and val index sets are disjoint.
    for tr_idx, va_idx in zip(tr_calls, va_calls):
        assert set(tr_idx.tolist()).isdisjoint(set(va_idx.tolist())), (
            "inner tr_idx and va_idx must be disjoint"
        )

    # (2) No oof_mean position keeps the 0.0 sentinel. Read it back from the
    # written NPZ; every position equals its row index + offset.
    saved = np.load(output_dir / "tabpfn_oof_fold0.npz", allow_pickle=True)
    oof_mean = saved["y_tabpfn_oof"]
    assert not np.any(oof_mean == 0.0), "no position may retain the 0.0 sentinel"
    expected = np.arange(n_train, dtype=np.float32) + _PRED_OFFSET
    np.testing.assert_array_equal(oof_mean, expected)
