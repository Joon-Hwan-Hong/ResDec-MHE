"""Version-selectable TabPFN regressor construction (V2_6 vs V3 under pkg v8).

Under tabpfn v8 a bare ``TabPFNRegressor()`` loads V3 by default. The canonical
ResDec-MHE baseline is TabPFN-2.6, so ``build_regressor`` MUST explicitly select
V2_6 by default. These tests pin that contract and the A/B swap to V3.

Runs CPU-only. Requires the V2_6 and V3 checkpoints to be reachable via
``TABPFN_MODEL_CACHE_DIR`` for the fit/predict assertions; the construction
(model-version selection) assertions need no weights.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from tabpfn.constants import ModelVersion

from scripts.resdec_mhe.tabpfn._helpers import build_regressor

# V3 lives only in the tabpfn v8 ModelVersion enum. The deployed venv is tabpfn
# 7.1.1 (V2_6-only), so constructing V3 raises KeyError there. V3 tests skip when
# V3 is unavailable and run in the v8 worktree (or any future v8 adoption); the
# V2_6 path runs everywhere. The A/B verdict (REVERT v3) does not depend on them.
_HAS_V3 = "V3" in ModelVersion.__members__
requires_v3 = pytest.mark.skipif(
    not _HAS_V3,
    reason="TabPFN V3 requires tabpfn package v8 (this venv's ModelVersion has no V3)",
)

# The external cache holds both the v2.6 and v3 checkpoints (the default
# ~/.cache/tabpfn holds only v2.6). Point fit/predict at it when present so the
# end-to-end path runs offline on CPU.
_EXTERNAL_TABPFN_CACHE = Path("/host/milan/tank/Joon/__external_programs/tabpfn")


def _model_path_str(reg) -> str:
    """Return the constructed estimator's model_path as a string."""
    return str(getattr(reg, "model_path"))


def test_build_regressor_default_is_v2_6():
    """Omitting model_version selects V2_6 (canonical baseline, unchanged).

    Critical under tabpfn v8: a bare ``TabPFNRegressor()`` would load V3, so the
    default MUST be the explicitly-selected 2.6 model.
    """
    reg = build_regressor(device="cpu", seed=42, ignore_pretraining_limits=False)
    mp = _model_path_str(reg).lower()
    assert "v2.6" in mp, f"default model_path should be v2.6, got {mp!r}"
    assert "v3" not in mp.replace("v2.6", ""), (
        f"default must not select v3, got {mp!r}"
    )


@requires_v3
def test_build_regressor_selects_requested_version():
    """model_version='V2_6' vs 'V3' construct distinct model versions."""
    reg26 = build_regressor(
        device="cpu", seed=42, ignore_pretraining_limits=False,
        model_version="V2_6",
    )
    reg3 = build_regressor(
        device="cpu", seed=42, ignore_pretraining_limits=False,
        model_version="V3",
    )
    mp26 = _model_path_str(reg26).lower()
    mp3 = _model_path_str(reg3).lower()
    assert "v2.6" in mp26, f"V2_6 path should contain v2.6, got {mp26!r}"
    assert "v3" in mp3, f"V3 path should contain v3, got {mp3!r}"
    assert mp26 != mp3, "V2_6 and V3 must resolve to different checkpoints"


@requires_v3
def test_build_regressor_threads_seed_and_override():
    """seed maps to random_state=42 (fixed for both arms, not v3's default 0).

    Also confirms ignore_pretraining_limits threads through (needed for our
    2000-4000 feature regime).
    """
    reg = build_regressor(
        device="cpu", seed=42, ignore_pretraining_limits=True,
        model_version="V3",
    )
    assert getattr(reg, "random_state") == 42
    assert getattr(reg, "ignore_pretraining_limits") is True
    assert getattr(reg, "device") == "cpu"


def _cache_available() -> bool:
    """Both checkpoints reachable for an offline CPU fit/predict?"""
    cache = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if cache:
        base = Path(cache)
    elif _EXTERNAL_TABPFN_CACHE.exists():
        base = _EXTERNAL_TABPFN_CACHE
    else:
        return False
    have_v26 = any(base.glob("*v2.6*regressor*.ckpt"))
    have_v3 = any(base.glob("*v3*regressor*.ckpt"))
    return have_v26 and have_v3


@pytest.mark.parametrize(
    "model_version", ["V2_6", pytest.param("V3", marks=requires_v3)]
)
def test_build_regressor_fit_predict_finite_cpu(monkeypatch, model_version):
    """Both versions fit + predict finite values on tiny CPU data (40x20)."""
    if not _cache_available():
        pytest.skip(
            "TabPFN v2.6 and v3 checkpoints not both reachable "
            "(set TABPFN_MODEL_CACHE_DIR to a dir holding both)."
        )
    if not os.environ.get("TABPFN_MODEL_CACHE_DIR"):
        monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(_EXTERNAL_TABPFN_CACHE))

    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 20)).astype(np.float32)
    y = rng.standard_normal(40).astype(np.float32)

    reg = build_regressor(
        device="cpu", seed=42, ignore_pretraining_limits=True,
        model_version=model_version,
    )
    reg.fit(X, y)
    pred = np.asarray(reg.predict(X[:5]))
    assert pred.shape == (5,)
    assert np.all(np.isfinite(pred)), f"{model_version} predictions not finite"
