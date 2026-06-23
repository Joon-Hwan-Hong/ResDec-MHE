"""Sanity-check tests for TabPFN OOF output files produced by
scripts/resdec_mhe/tabpfn/compute_oof.py.

Skipped if the files haven't been generated yet (first-run setup).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest
from sklearn.metrics import r2_score

OOF_DIR = Path("data/canonical")

def _have_all_folds() -> bool:
    return all((OOF_DIR / f"tabpfn_oof_fold{f}.npz").exists() for f in range(5))

# Applied per-test (not module-wide) so the pure-invariant synthetic test below
# still runs in a clean checkout where the canonical .npz files are absent.
_needs_oof_files = pytest.mark.skipif(
    not _have_all_folds(),
    reason="TabPFN OOF files not yet generated (run scripts/resdec_mhe/tabpfn/compute_oof.py)",
)


def test_tabpfn_oof_synthetic_schema(tmp_path):
    """Schema/shape/sigma invariants on a synthetic OOF .npz (no real data).

    Constructs a tiny .npz with the documented schema (subject_ids, y_true,
    y_tabpfn_oof, sigma_tabpfn_oof) and asserts the per-fold contract the
    on-disk checks rely on: equal lengths and strictly positive sigma. This
    runs even when the canonical artifacts are absent.
    """
    n = 4
    subject_ids = np.array([f"s{i:03d}" for i in range(n)], dtype=object)
    y_true = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32)
    y_tabpfn_oof = np.array([0.05, -0.1, 0.25, 0.02], dtype=np.float32)
    sigma_tabpfn_oof = np.array([0.5, 0.4, 0.6, 0.45], dtype=np.float32)

    npz_path = tmp_path / "tabpfn_oof_fold0.npz"
    np.savez(
        npz_path,
        subject_ids=subject_ids,
        y_true=y_true,
        y_tabpfn_oof=y_tabpfn_oof,
        sigma_tabpfn_oof=sigma_tabpfn_oof,
    )

    d = np.load(npz_path, allow_pickle=True)
    m = len(d["subject_ids"])
    assert m == n
    assert len(d["y_true"]) == m
    assert len(d["y_tabpfn_oof"]) == m
    assert len(d["sigma_tabpfn_oof"]) == m
    assert (d["sigma_tabpfn_oof"] > 0).all()


@_needs_oof_files
def test_tabpfn_oof_shapes_consistent():
    for fold_idx in range(5):
        d = np.load(OOF_DIR / f"tabpfn_oof_fold{fold_idx}.npz", allow_pickle=True)
        n = len(d["subject_ids"])
        assert len(d["y_true"]) == n
        assert len(d["y_tabpfn_oof"]) == n
        assert len(d["sigma_tabpfn_oof"]) == n
        assert n > 0

@_needs_oof_files
def test_tabpfn_oof_no_nan_and_sensible_range():
    for fold_idx in range(5):
        d = np.load(OOF_DIR / f"tabpfn_oof_fold{fold_idx}.npz", allow_pickle=True)
        assert not np.any(np.isnan(d["y_tabpfn_oof"])), f"NaN in fold {fold_idx} predictions"
        assert not np.any(np.isnan(d["sigma_tabpfn_oof"])), f"NaN in fold {fold_idx} sigmas"
        # Predictions should fall within a few std of training-target range
        y_min, y_max = d["y_true"].min(), d["y_true"].max()
        assert d["y_tabpfn_oof"].min() >= y_min - 3, f"fold {fold_idx}: suspiciously low"
        assert d["y_tabpfn_oof"].max() <= y_max + 3, f"fold {fold_idx}: suspiciously high"

@_needs_oof_files
def test_tabpfn_oof_sigma_positive():
    for fold_idx in range(5):
        d = np.load(OOF_DIR / f"tabpfn_oof_fold{fold_idx}.npz", allow_pickle=True)
        assert (d["sigma_tabpfn_oof"] > 0).all(), f"fold {fold_idx}: non-positive sigma"

@_needs_oof_files
def test_tabpfn_oof_r2_sensible_range():
    """Mean inner-OOF R² across folds should be reasonably high (sanity window 0.15–0.80).

    Note: this is the 5-fold-within-train inner OOF, not outer-fold CV. Expect it
    to be higher than outer-fold R² because each inner fold sees 80% of train to
    predict 20%. XGBoost outer R²=0.358 for reference; our initial inner-OOF was
    ~0.586, suggesting TabPFN fits this data well.
    """
    r2s = []
    for fold_idx in range(5):
        d = np.load(OOF_DIR / f"tabpfn_oof_fold{fold_idx}.npz", allow_pickle=True)
        r2s.append(r2_score(d["y_true"], d["y_tabpfn_oof"]))
    mean_r2 = float(np.mean(r2s))
    assert 0.15 < mean_r2 < 0.80, f"TabPFN OOF mean R²={mean_r2:.4f} outside expected range"
