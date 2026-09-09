"""Tests for src/analysis/tabpfn_attribution.py (Captum FeatureAblation on TabPFN)."""

import json
import os
from pathlib import Path

import pytest

from tests.conftest import reserve_free_gpu
import numpy as np

import src.analysis.tabpfn_attribution as tm
from src.analysis.tabpfn_attribution import (
    hydrate_feature_indices,
    attribute_tabpfn_fold,
    N_GENES,
    N_CT,
)

# ---------------------------------------------------------------------------
# hydrate_feature_indices — pure Python, fast, always run
# ---------------------------------------------------------------------------

def test_hydrate_indices_basic():
    df = hydrate_feature_indices([0, 4785, 9570, 148334])
    assert len(df) == 4
    # Index 0 -> (ct=0, gene=0)
    assert df.iloc[0]["ct_id"] == 0
    assert df.iloc[0]["gene_id"] == 0
    assert df.iloc[0]["feature_idx"] == 0
    # Index 4785 -> (ct=1, gene=0)
    assert df.iloc[1]["ct_id"] == 1
    assert df.iloc[1]["gene_id"] == 0
    # Index 9570 -> (ct=2, gene=0)
    assert df.iloc[2]["ct_id"] == 2
    assert df.iloc[2]["gene_id"] == 0
    # Last possible index: 30 * 4785 + 4784 = 148_334
    assert df.iloc[3]["ct_id"] == 30
    assert df.iloc[3]["gene_id"] == 4784

def test_hydrate_indices_columns_and_schema():
    df = hydrate_feature_indices([17, 2_500])
    # Must have exactly these three columns
    assert list(df.columns) == ["feature_idx", "ct_id", "gene_id"]
    # ct_id < 31 and gene_id < 4785 always
    assert (df["ct_id"] < N_CT).all()
    assert (df["gene_id"] < N_GENES).all()
    # Round-trip: ct * 4785 + gene == feature_idx
    assert (df["ct_id"] * N_GENES + df["gene_id"] == df["feature_idx"]).all()

def test_hydrate_indices_empty():
    df = hydrate_feature_indices([])
    assert len(df) == 0
    # Schema still correct
    assert list(df.columns) == ["feature_idx", "ct_id", "gene_id"]

# ---------------------------------------------------------------------------
# CPU-only fast path: mocks TabPFN + the FeatureAblation attributor so the
# (CT, gene)-ranking contract of attribute_tabpfn_fold runs in default CI
# without weights, cuda, or the TABPFN_MODEL_CACHE_DIR env var.
# ---------------------------------------------------------------------------


def test_attribute_tabpfn_fold_mocked_shapes(monkeypatch, tmp_path):
    """attribute_tabpfn_fold output contract, with TabPFN + ablation mocked.

    Stubs the data loaders, the top-K JSON, the TabPFN fit, and the
    FeatureAblation attribution with deterministic arrays so the shape, schema,
    per-subject record, and mean_abs_attrib aggregation are asserted on CPU.
    """
    top_k = 2000
    n_train, n_val = 5, 3
    n_features_total = N_CT * N_GENES

    # Deterministic top-K indices in [0, N_CT * N_GENES). Spaced so several
    # cell types and genes appear in the hydrated schema.
    top_k_indices = list(range(0, top_k * 7, 7))[:top_k]
    assert max(top_k_indices) < n_features_total
    (tmp_path / "top_2000_features_fold0.json").write_text(
        json.dumps({"indices": top_k_indices})
    )

    train_ids = [f"tr_{i:03d}" for i in range(n_train)]
    val_ids = [f"va_{i:03d}" for i in range(n_val)]

    def _fake_load_splits(_path):
        return {"folds": [{"train": train_ids, "val": val_ids}]}

    def _fake_load_flat_features(_dir, ids):
        rng = np.random.default_rng(0)
        return {s: rng.standard_normal(n_features_total).astype(np.float32) for s in ids}

    def _fake_load_targets(_csv, ids):
        return {s: float(i) for i, s in enumerate(ids)}

    class _DummyReg:
        pass

    def _fake_fit_tabpfn(
        X_train, y_train, device="cpu", seed=42, model_version="V2_6"
    ):
        assert X_train.shape == (n_train, top_k)
        assert model_version == "V2_6"  # canonical default threaded through
        return _DummyReg()

    # Deterministic attributions: attr[i, j] = i - j so np.abs(...).mean(axis=0)
    # is checkable and argsort over |attr| is well-defined.
    fake_attr = (
        np.arange(n_val)[:, None] - np.arange(top_k)[None, :]
    ).astype(np.float32)

    def _fake_compute_attributions(reg, X_val, *, baselines, device):
        assert X_val.shape == (n_val, top_k)
        assert baselines.shape == (top_k,)
        return fake_attr

    monkeypatch.setattr(tm, "load_splits", _fake_load_splits)
    monkeypatch.setattr(tm, "load_flat_features", _fake_load_flat_features)
    monkeypatch.setattr(tm, "load_targets", _fake_load_targets)
    monkeypatch.setattr(tm, "_fit_tabpfn", _fake_fit_tabpfn)
    monkeypatch.setattr(tm, "_compute_attributions", _fake_compute_attributions)
    # Set the cache dir via monkeypatch (auto-restored at test teardown) and
    # pass None, so attribute_tabpfn_fold does not write os.environ unrestored
    # (an unrestored write leaks into the slow/cuda smoke test on 1-GPU hosts).
    monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(tmp_path / "tabpfn_cache"))

    result = attribute_tabpfn_fold(
        fold_idx=0,
        precomputed_dir=tmp_path,
        meta_csv=tmp_path / "metadata.csv",
        splits_path=tmp_path / "splits.json",
        top_k_dir=tmp_path,
        device="cpu",
        tabpfn_model_cache_dir=None,
    )

    # Shapes
    assert result["attributions"].shape == (n_val, top_k)
    assert result["mean_abs_attrib"].shape == (top_k,)
    # Feature schema: top-K hydrated to (feature_idx, ct_id, gene_id).
    assert result["feature_schema"].shape == (top_k, 3)
    # Subjects
    assert result["val_subject_ids"] == val_ids
    # mean_abs_attrib is the per-feature mean of |attributions| over subjects.
    np.testing.assert_allclose(
        result["mean_abs_attrib"], np.abs(fake_attr).mean(axis=0), rtol=1e-6
    )
    # Per-subject top-20 record schema.
    assert len(result["top_attrib_per_subject"]) == n_val
    for sid, tops in result["top_attrib_per_subject"].items():
        assert len(tops) == 20
        for t in tops:
            assert 0 <= t["ct_id"] < N_CT
            assert 0 <= t["gene_id"] < N_GENES
            assert "score" in t
            assert "feature_idx" in t
    assert result["method"] == "feature_ablation"
    assert result["fold_idx"] == 0


# ---------------------------------------------------------------------------
# End-to-end smoke — fits TabPFN on fold 0, runs attribution on 3 val subjects.
# Marked slow + cuda: skipped in default runs, run explicitly with `-m slow`.
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.cuda
def test_attribute_tabpfn_fold0_smoke():
    """Smoke-run attribution on 3 val subjects for fold 0.

    Asserts shapes, schema, and that top-attribution records are well-formed.
    """
    cache_dir = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if not cache_dir:
        pytest.skip(
            "TABPFN_MODEL_CACHE_DIR env var not set — required after the "
            "host-specific default was removed in the 2026-05-02 review."
        )
    result = attribute_tabpfn_fold(
        fold_idx=0,
        precomputed_dir=Path("data/precomputed"),
        meta_csv=Path("data/metadata_ROSMAP/metadata.csv"),
        splits_path=Path("outputs/splits.json"),
        top_k_dir=Path("data/canonical"),
        tabpfn_model_cache_dir=Path(cache_dir),
        n_val_subjects=3,
        # Not a hardcoded card: see reserve_free_gpu. This test is marker-skipped by default, so
        # it has never fired, but a card named in a test is a landmine whoever runs it next.
        device=reserve_free_gpu()["in_process_device"],
    )
    # Shapes
    assert result["attributions"].shape == (3, 2000)
    assert result["mean_abs_attrib"].shape == (2000,)
    # Subjects
    assert len(result["val_subject_ids"]) == 3
    # Feature schema (top-2K hydrated to (ct, gene)) has 2000 rows and 3 cols
    assert result["feature_schema"].shape == (2000, 3)
    # Per-subject top-20 records
    assert len(result["top_attrib_per_subject"]) == 3
    for sid, tops in result["top_attrib_per_subject"].items():
        assert len(tops) == 20
        for t in tops:
            assert 0 <= t["ct_id"] < N_CT
            assert 0 <= t["gene_id"] < N_GENES
            assert "score" in t
            assert "feature_idx" in t
    # Method tag is present
    assert "method" in result
