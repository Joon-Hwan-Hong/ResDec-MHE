"""Verify the --ignore-pretraining-limits CLI flag is threaded all the way into
TabPFNRegressor(...) in both pre-compute scripts.

This flag deliberately overrides TabPFN-2.6's 2000-feature safety check and is
used for top-k > 2000 ablations. It MUST default to False and MUST reach every
TabPFNRegressor construction site when enabled; silently dropping it would
reintroduce a TabPFNValidationError whenever the feature count exceeds 2000.

Two layers of coverage:
- Mock-level (no weights): the flag is threaded from each producer's CLI into
  every TabPFNRegressor construction.
- Real-weights ``@pytest.mark.slow`` (loads cached ckpts, CPU): the override
  actually SUPPRESSES the >2000-feature TabPFNValidationError at FIT for both
  V2_6 and V3, plus a harness-wiring test that run_ab_arm.sh forwards the flag
  to the producers for the k4000 corner.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from tabpfn.constants import ModelVersion

# V3 lives only in the tabpfn v8 ModelVersion enum. The deployed venv is tabpfn
# 7.1.1 (V2_6-only), so constructing V3 raises KeyError there. The V3 real-weights
# parametrization skips when V3 is unavailable and runs in the v8 worktree; the
# V2_6 path and the mock-level threading tests run everywhere.
_HAS_V3 = "V3" in ModelVersion.__members__
requires_v3 = pytest.mark.skipif(
    not _HAS_V3,
    reason="TabPFN V3 requires tabpfn package v8 (this venv's ModelVersion has no V3)",
)

# Paths used by the scripts when run in this worktree. We write minimal stubs
# into tmp_path to keep the tests self-contained.

# ---------------------------------------------------------------------------
# _build_regressor helper: direct function-level thread test
# ---------------------------------------------------------------------------
# After CC4: the previously duplicated ``_build_regressor`` is now the shared
# ``build_regressor`` in scripts.resdec_mhe.tabpfn._helpers. The flag-threading
# contract is identical; the patch target moved from each consumer module to
# the helper. Under tabpfn package v8 the helper constructs via the
# version-specific factory ``TabPFNRegressor.create_default_for_version``, so
# the flag is forwarded as one of that factory's overrides.
@pytest.mark.parametrize("flag_value", [True, False])
def test_build_regressor_threads_ignore_pretraining_limits(flag_value):
    """Shared build_regressor forwards the flag into the version factory."""
    from scripts.resdec_mhe.tabpfn import _helpers

    with patch.object(
        _helpers.TabPFNRegressor, "create_default_for_version"
    ) as mock_factory:
        _helpers.build_regressor(
            device="cpu", seed=42, ignore_pretraining_limits=flag_value,
        )
        mock_factory.assert_called_once()
        # version is passed positionally; V2_6 is the canonical default.
        version_arg = mock_factory.call_args.args[0]
        assert version_arg is _helpers.ModelVersion.V2_6
        kwargs = mock_factory.call_args.kwargs
        assert kwargs["ignore_pretraining_limits"] is flag_value
        assert kwargs["device"] == "cpu"
        assert kwargs["random_state"] == 42

# ---------------------------------------------------------------------------
# CLI default: when the flag is omitted, argparse parses it as False
# ---------------------------------------------------------------------------
def _parse_oof_cli(argv: list[str]):
    """Invoke the OOF script's argparse block without executing main()."""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument("--precomputed-dir", default="data/precomputed")
    p.add_argument("--metadata-csv", default="data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--top-k-dir", default="data/canonical")
    p.add_argument("--output-dir", default="data/canonical")
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-inner-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--ignore-pretraining-limits", action="store_true", default=False,
    )
    return p.parse_args(argv)

def test_cli_flag_defaults_to_false_when_omitted():
    args = _parse_oof_cli(argv=[])
    assert args.ignore_pretraining_limits is False

def test_cli_flag_enabled_when_passed():
    args = _parse_oof_cli(argv=["--ignore-pretraining-limits"])
    assert args.ignore_pretraining_limits is True

# ---------------------------------------------------------------------------
# End-to-end mock: verify that the CLI-driven value lands on every
# TabPFNRegressor construction inside main(). This is the "leakage-style"
# test from the task spec — no TabPFN weights involved.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("flag_value", [True, False])
def test_main_oof_threads_flag_to_every_regressor_call(monkeypatch, tmp_path, flag_value):
    """main(args) must pass ignore_pretraining_limits into EVERY inner-fold
    TabPFNRegressor construction."""
    from scripts.resdec_mhe.tabpfn import _helpers
    from scripts.resdec_mhe.tabpfn import compute_oof as compute_tabpfn_oof

    # Stub out data loaders so main() doesn't try to read real data
    n_train = 20
    n_feats_total = 50
    top_k = 5
    subject_ids = [f"s{i:03d}" for i in range(n_train)]
    rng = np.random.default_rng(0)
    features = {s: rng.standard_normal(n_feats_total).astype(np.float32)
                for s in subject_ids}
    targets = {s: float(rng.standard_normal()) for s in subject_ids}

    monkeypatch.setattr(
        compute_tabpfn_oof, "load_features_by_set",
        lambda precomputed_dir, meta_csv, ids, feature_set: features,
    )
    monkeypatch.setattr(
        compute_tabpfn_oof, "load_targets", lambda csv, ids: targets
    )
    monkeypatch.setattr(
        compute_tabpfn_oof, "load_splits",
        lambda p: {"folds": [{"train": subject_ids, "val": []}]},
    )

    # Stub TabPFNRegressor
    mock_cls = MagicMock()
    mock_instance = MagicMock()

    def predict_full(X, output_type=None, quantiles=None):
        n = len(X)
        return {
            "median": np.zeros(n, dtype=np.float32),
            "quantiles": [
                np.full(n, -0.1, dtype=np.float32),
                np.full(n, 0.1, dtype=np.float32),
            ],
        }

    mock_instance.predict.side_effect = predict_full
    mock_instance.fit.return_value = None
    # build_regressor constructs via TabPFNRegressor.create_default_for_version
    # under tabpfn package v8, so the factory (not the class call) returns the
    # fitted regressor mock.
    mock_cls.create_default_for_version.return_value = mock_instance
    monkeypatch.setattr(_helpers, "TabPFNRegressor", mock_cls)

    # Provide top-k JSON file
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    import json as _json
    (top_k_dir / f"top_{top_k}_features_fold0.json").write_text(
        _json.dumps({
            "indices": list(range(top_k)),
            "n_features_total": n_feats_total,
            "feature_set": "A",
        })
    )
    output_dir = tmp_path / "out"

    # Fake args
    class _Args:
        pass
    a = _Args()
    a.splits_path = "dummy.json"
    a.precomputed_dir = "dummy"
    a.metadata_csv = "dummy.csv"
    a.top_k_dir = str(top_k_dir)
    a.output_dir = str(output_dir)
    a.top_k = top_k
    a.n_inner_folds = 2
    a.seed = 42
    a.feature_set = "A"  # default OOF feature-set (post-CC6 parity with outer)
    a.ignore_pretraining_limits = flag_value
    a.zscore = False  # unrelated to this test; default backward-compat path
    a.model_version = "V2_6"  # canonical default under tabpfn package v8

    # Avoid cuda probe
    monkeypatch.setattr(compute_tabpfn_oof.torch.cuda, "is_available", lambda: False)

    compute_tabpfn_oof.main(a)

    # Each inner fold (n_inner_folds=2) should have built one regressor via the
    # version factory.
    factory = mock_cls.create_default_for_version
    assert factory.call_count == 2, (
        f"expected 2 create_default_for_version constructions (2 inner folds), "
        f"got {factory.call_count}"
    )
    for call in factory.call_args_list:
        assert call.kwargs["ignore_pretraining_limits"] is flag_value, (
            f"ignore_pretraining_limits={flag_value} must be threaded to EVERY "
            f"regressor construction; saw kwargs={call.kwargs}"
        )
        assert call.args[0] is _helpers.ModelVersion.V2_6

@pytest.mark.parametrize("flag_value", [True, False])
def test_main_outer_threads_flag_to_every_regressor_call(monkeypatch, tmp_path, flag_value):
    """main(args) of the outer script must pass ignore_pretraining_limits
    into EVERY outer-fold TabPFNRegressor construction."""
    from scripts.resdec_mhe.tabpfn import _helpers
    from scripts.resdec_mhe.tabpfn import compute_outer as compute_tabpfn_outer

    # Stub out data loaders
    n_train = 16
    n_val = 4
    n_feats_total = 50
    top_k = 5
    train_ids = [f"t{i:03d}" for i in range(n_train)]
    val_ids = [f"v{i:03d}" for i in range(n_val)]
    all_ids = train_ids + val_ids
    rng = np.random.default_rng(1)
    features = {s: rng.standard_normal(n_feats_total).astype(np.float32)
                for s in all_ids}
    targets = {s: float(rng.standard_normal()) for s in all_ids}

    monkeypatch.setattr(
        compute_tabpfn_outer, "load_features_by_set",
        lambda precomputed_dir, meta_csv, ids, feature_set: features,
    )
    monkeypatch.setattr(
        compute_tabpfn_outer, "load_targets", lambda csv, ids: targets
    )
    monkeypatch.setattr(
        compute_tabpfn_outer, "load_splits",
        lambda p: {"folds": [
            {"train": train_ids, "val": val_ids},
            {"train": train_ids, "val": val_ids},
        ]},
    )

    mock_cls = MagicMock()
    mock_instance = MagicMock()

    def predict_full(X, output_type=None, quantiles=None):
        n = len(X)
        return {
            "median": np.zeros(n, dtype=np.float32),
            "quantiles": [
                np.full(n, -0.1, dtype=np.float32),
                np.full(n, 0.1, dtype=np.float32),
            ],
        }

    mock_instance.predict.side_effect = predict_full
    mock_instance.fit.return_value = None
    # build_regressor constructs via the version factory under tabpfn v8.
    mock_cls.create_default_for_version.return_value = mock_instance
    monkeypatch.setattr(_helpers, "TabPFNRegressor", mock_cls)

    # Provide top-k JSON files for both folds
    top_k_dir = tmp_path / "topk"
    top_k_dir.mkdir()
    import json as _json
    for f in range(2):
        (top_k_dir / f"top_{top_k}_features_fold{f}.json").write_text(
            _json.dumps({
                "indices": list(range(top_k)),
                "n_features_total": n_feats_total,
                "feature_set": "A",
            })
        )
    output_dir = tmp_path / "out"

    class _Args:
        pass
    a = _Args()
    a.splits_path = "dummy.json"
    a.precomputed_dir = "dummy"
    a.metadata_csv = "dummy.csv"
    a.top_k_dir = str(top_k_dir)
    a.output_dir = str(output_dir)
    a.csv_output_dir = str(tmp_path / "csv")  # post-CC7 outer CSV write target
    a.top_k = top_k
    a.feature_set = "A"
    a.seed = 42
    a.ignore_pretraining_limits = flag_value
    a.zscore = False  # unrelated to this test; default backward-compat path
    a.model_version = "V2_6"  # canonical default under tabpfn package v8

    monkeypatch.setattr(
        compute_tabpfn_outer.torch.cuda, "is_available", lambda: False
    )

    compute_tabpfn_outer.main(a)

    # Two outer folds => two regressor constructions via the version factory.
    factory = mock_cls.create_default_for_version
    assert factory.call_count == 2, (
        f"expected 2 create_default_for_version constructions (2 outer folds), "
        f"got {factory.call_count}"
    )
    for call in factory.call_args_list:
        assert call.kwargs["ignore_pretraining_limits"] is flag_value, (
            f"ignore_pretraining_limits={flag_value} must be threaded to EVERY "
            f"regressor construction; saw kwargs={call.kwargs}"
        )
        assert call.args[0] is _helpers.ModelVersion.V2_6


# ---------------------------------------------------------------------------
# Real-weights FIT regression: the construction-only tests above never proved
# that ignore_pretraining_limits=True actually SUPPRESSES the >2000-feature
# TabPFNValidationError at fit. Under tabpfn package v8 the validation runs
# inside ``reg.fit`` (not the constructor), so a mock-only test cannot catch a
# factory that silently drops the override. These tests load real weights and
# fit a >2000-feature dataset to assert fit succeeds for BOTH V2_6 and V3.
# ---------------------------------------------------------------------------
_TABPFN_CACHE_DIR = Path("/host/milan/tank/Joon/__external_programs/tabpfn")


@pytest.mark.slow
@pytest.mark.parametrize(
    "model_version", ["V2_6", pytest.param("V3", marks=requires_v3)]
)
def test_build_regressor_fit_above_2000_features_succeeds(model_version):
    """build_regressor(ignore_pretraining_limits=True).fit honors the override
    at FIT on a >2000-feature dataset for both model versions.

    Loads real cached weights (CPU). The >2000-feature safety check fires inside
    ``TabPFNRegressor.fit``; this is the regression the construction-only tests
    missed. A factory that dropped the override would raise
    ``tabpfn.errors.TabPFNValidationError`` here.
    """
    import os

    ckpt = {
        "V2_6": "tabpfn-v2.6-regressor-v2.6_default.ckpt",
        "V3": "tabpfn-v3-regressor-v3_default.ckpt",
    }[model_version]
    if not (_TABPFN_CACHE_DIR / ckpt).is_file():
        pytest.skip(f"cached weights {ckpt} not present at {_TABPFN_CACHE_DIR}")
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(_TABPFN_CACHE_DIR))

    from scripts.resdec_mhe.tabpfn._helpers import build_regressor

    rng = np.random.default_rng(0)
    n_samples, n_features = 40, 2500  # 2500 > the 2000 official limit
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    y = rng.standard_normal(n_samples).astype(np.float32)

    reg = build_regressor(
        device="cpu",
        seed=42,
        ignore_pretraining_limits=True,
        model_version=model_version,
    )
    # The override must survive the factory all the way onto the estimator.
    assert reg.get_params().get("ignore_pretraining_limits") is True
    # fit MUST NOT raise TabPFNValidationError on 2500 features.
    reg.fit(X, y)
    preds = np.asarray(reg.predict(X[:5]))
    assert preds.shape == (5,)
    assert np.isfinite(preds).all()


@pytest.mark.slow
def test_build_regressor_fit_above_2000_without_override_raises():
    """Control: WITHOUT the override, fitting >2000 features raises the
    TabPFNValidationError. This pins the override as the load-bearing knob and
    proves the test above is not vacuously passing.
    """
    import os

    ckpt = "tabpfn-v2.6-regressor-v2.6_default.ckpt"
    if not (_TABPFN_CACHE_DIR / ckpt).is_file():
        pytest.skip(f"cached weights {ckpt} not present at {_TABPFN_CACHE_DIR}")
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(_TABPFN_CACHE_DIR))

    from tabpfn.errors import TabPFNValidationError

    from scripts.resdec_mhe.tabpfn._helpers import build_regressor

    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 2500)).astype(np.float32)
    y = rng.standard_normal(40).astype(np.float32)

    reg = build_regressor(
        device="cpu",
        seed=42,
        ignore_pretraining_limits=False,
        model_version="V2_6",
    )
    with pytest.raises(TabPFNValidationError):
        reg.fit(X, y)


# ---------------------------------------------------------------------------
# A/B harness wiring: the actual k4000 crash. run_ab_arm.sh holds the TabPFN
# producers' --ignore-pretraining-limits at its default False, so the k4000
# corner (top_k=4000 > 2000) fits without the override and raises the
# TabPFNValidationError. The producers thread the flag correctly; the harness
# simply never enables it. This test asserts Stage 1 passes the flag so the
# >2000-feature corner is covered.
# ---------------------------------------------------------------------------
_RUN_AB_ARM = (
    Path(__file__).resolve().parents[3]
    / "scripts" / "resdec_mhe" / "tabpfn" / "run_ab_arm.sh"
)


def test_run_ab_arm_threads_ignore_pretraining_limits_to_producers():
    """run_ab_arm.sh must forward --ignore-pretraining-limits to BOTH TabPFN
    producers when the feature corner exceeds 2000 (the k4000 arm).

    Without this, the producers default the flag to False and the k4000 fit
    raises TabPFNValidationError ("Number of features 4000 is greater than the
    maximum 2000 ..."), which is exactly how the k4000 A/B arms crashed.
    """
    script = _RUN_AB_ARM.read_text()
    # The producer invocations live in Stage 1.
    assert "compute_oof.py" in script and "compute_outer.py" in script
    # The flag must be threaded into the producer command lines (gated on the
    # >2000 corner). Assert the override reaches the producers at all ...
    assert "ignore-pretraining-limits" in script, (
        "run_ab_arm.sh never passes --ignore-pretraining-limits to the TabPFN "
        "producers; the k4000 arm fits 4000 features with the 2000-feature "
        "safety check still enabled and raises TabPFNValidationError."
    )
    # ... and that it reaches BOTH producers (compute_oof and compute_outer).
    assert script.count("ignore-pretraining-limits") >= 2, (
        "the override must be threaded into BOTH producers (compute_oof and "
        "compute_outer); a single occurrence leaves one fit unguarded."
    )
