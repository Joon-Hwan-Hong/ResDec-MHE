"""Top-K provenance guard for the TabPFN compute scripts.

compute_oof / compute_outer read top-K column indices from a JSON written by
compute_top_k_features and slice the feature matrix with them. A stale cache
built on a different feature dimension, a cache for a different feature set, or
an out-of-bounds index would silently select a wrong-but-valid subset and
corrupt the stage-1 residual target. ``load_validated_top_k`` guards all three.

TabPFNRegressor is mocked so no weights load.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import json
import numpy as np
import pytest


def _write_topk(top_k_dir: Path, top_k: int, fold_idx: int, payload: dict, feature_set: str = "A") -> Path:
    if feature_set == "A":
        name = f"top_{top_k}_features_fold{fold_idx}.json"
    else:
        name = f"top_{top_k}_features_fold{fold_idx}_{feature_set}.json"
    path = top_k_dir / name
    path.write_text(json.dumps(payload))
    return path


def _make_fold_args(top_k: int, feature_set: str = "A"):
    class _Args:
        pass
    a = _Args()
    a.top_k = top_k
    a.feature_set = feature_set
    a.seed = 42
    a.zscore = False
    a.ignore_pretraining_limits = False
    a.n_inner_folds = 2
    return a


def _mock_regressor(monkeypatch, captured_X: list | None = None):
    from scripts.resdec_mhe.tabpfn import _helpers

    mock_instance = MagicMock()

    def _predict(X, output_type=None, quantiles=None):
        if captured_X is not None:
            captured_X.append(np.asarray(X).copy())
        n = len(X)
        median = np.zeros(n, dtype=np.float32)
        return {"median": median, "quantiles": [median - 0.1, median + 0.1]}

    mock_instance.predict.side_effect = _predict
    mock_instance.fit.return_value = None
    mock_cls = MagicMock(return_value=mock_instance)
    # build_regressor constructs via the create_default_for_version factory under
    # tabpfn v8, so the factory must yield the same instance as the constructor.
    mock_cls.create_default_for_version.return_value = mock_instance
    monkeypatch.setattr(_helpers, "TabPFNRegressor", mock_cls)
    return mock_cls


def test_out_of_bounds_index_raises(monkeypatch, tmp_path):
    """An index >= n_features_total in the cache makes process_oof_fold raise."""
    from scripts.resdec_mhe.tabpfn import compute_oof

    n_feats_total = 6
    top_k = 3
    subject_ids = [f"s{i:03d}" for i in range(8)]
    features = {
        s: np.arange(n_feats_total, dtype=np.float32) for s in subject_ids
    }
    targets = {s: float(i) for i, s in enumerate(subject_ids)}

    _mock_regressor(monkeypatch)
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    # n_features_total matches the live width, but one index is out of bounds.
    _write_topk(
        top_k_dir, top_k, 0,
        {
            "indices": [0, 1, n_feats_total],
            "n_features_total": n_feats_total,
            "feature_set": "A",
        },
    )

    with pytest.raises(ValueError, match="out of bounds"):
        compute_oof.process_oof_fold(
            fold_idx=0,
            fold_split={"train": subject_ids, "val": []},
            features=features,
            targets=targets,
            args=_make_fold_args(top_k),
            device="cpu",
            output_dir=tmp_path / "out",
            top_k_dir=top_k_dir,
        )


def test_n_features_total_mismatch_raises(monkeypatch, tmp_path):
    """A cache built on a larger feature dim is rejected, not silently sliced."""
    from scripts.resdec_mhe.tabpfn import compute_oof

    live_n_feats = 6
    top_k = 3
    subject_ids = [f"s{i:03d}" for i in range(8)]
    features = {
        s: np.arange(live_n_feats, dtype=np.float32) for s in subject_ids
    }
    targets = {s: float(i) for i, s in enumerate(subject_ids)}

    _mock_regressor(monkeypatch)
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    # Indices are individually in range for live width, but the cache claims a
    # different (larger) total, so the subset would not correspond to the live
    # columns.
    _write_topk(
        top_k_dir, top_k, 0,
        {
            "indices": [0, 1, 2],
            "n_features_total": live_n_feats + 100,
            "feature_set": "A",
        },
    )

    with pytest.raises(ValueError, match="n_features_total"):
        compute_oof.process_oof_fold(
            fold_idx=0,
            fold_split={"train": subject_ids, "val": []},
            features=features,
            targets=targets,
            args=_make_fold_args(top_k),
            device="cpu",
            output_dir=tmp_path / "out",
            top_k_dir=top_k_dir,
        )


def test_mismatched_feature_set_is_missing_file(monkeypatch, tmp_path):
    """Requesting a non-A feature set must not silently read the 'A' cache."""
    from scripts.resdec_mhe.tabpfn import compute_oof

    n_feats_total = 6
    top_k = 3
    subject_ids = [f"s{i:03d}" for i in range(8)]
    features = {
        s: np.arange(n_feats_total, dtype=np.float32) for s in subject_ids
    }
    targets = {s: float(i) for i, s in enumerate(subject_ids)}

    _mock_regressor(monkeypatch)
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    # Only the 'A' cache exists on disk.
    _write_topk(
        top_k_dir, top_k, 0,
        {
            "indices": [0, 1, 2],
            "n_features_total": n_feats_total,
            "feature_set": "A",
        },
        feature_set="A",
    )

    # Asking for feature_set "A+C" routes to a non-existent filename.
    with pytest.raises(FileNotFoundError):
        compute_oof.process_oof_fold(
            fold_idx=0,
            fold_split={"train": subject_ids, "val": []},
            features=features,
            targets=targets,
            args=_make_fold_args(top_k, feature_set="A+C"),
            device="cpu",
            output_dir=tmp_path / "out",
            top_k_dir=top_k_dir,
        )


def test_selected_matrix_equals_requested_indices(monkeypatch, tmp_path):
    """With column j == j, the sliced matrix columns equal the cache indices."""
    from scripts.resdec_mhe.tabpfn import compute_oof

    n_feats_total = 10
    top_k = 4
    requested = [7, 2, 5, 9]
    subject_ids = [f"s{i:03d}" for i in range(8)]
    # column j holds value j for every subject, so a row sliced by `requested`
    # equals `requested`.
    features = {
        s: np.arange(n_feats_total, dtype=np.float32) for s in subject_ids
    }
    targets = {s: float(i) for i, s in enumerate(subject_ids)}

    captured_X: list[np.ndarray] = []
    _mock_regressor(monkeypatch, captured_X=captured_X)
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    _write_topk(
        top_k_dir, top_k, 0,
        {
            "indices": requested,
            "n_features_total": n_feats_total,
            "feature_set": "A",
        },
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    compute_oof.process_oof_fold(
        fold_idx=0,
        fold_split={"train": subject_ids, "val": []},
        features=features,
        targets=targets,
        args=_make_fold_args(top_k),
        device="cpu",
        output_dir=output_dir,
        top_k_dir=top_k_dir,
    )

    assert captured_X, "the mocked regressor should have received a sliced matrix"
    expected_row = np.array(requested, dtype=np.float32)
    for X in captured_X:
        # Every row is identical (all subjects share the arange vector).
        for row in X:
            np.testing.assert_array_equal(row, expected_row)
