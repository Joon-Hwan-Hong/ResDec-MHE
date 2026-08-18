"""Guard that a config's declared residualization axes match the cache it actually consumes.

`cfg.data.residualize_against.axes` was DECORATIVE: measured 2026-08-12, it appeared exactly once in
`src/data/datamodule.py`, inside a `logger.info` call, and `load_residualized_targets` reads only the
per-fold `.npz`. Residualization itself happens in
`scripts/resdec_mhe/cogn_residual/compute_residual_target.py`, driven by its `--axes` CLI argument.

So the config could declare one set of axes while the run consumed a target built from another, and the
only visible sign would be a log line asserting the config's claim as though it were the run's
provenance. That is the failure class already on this project's record: a printed LABEL asserting
something its own output does not support.

The co-pathology target makes the drift likely rather than hypothetical, because its axis list is long,
includes derived `*_bin` and `*_missing` columns, and will be edited across variants.

All 9 configs carrying `residualize_against` were checked against their caches before this guard was
written: 9 MATCH, 0 MISMATCH. The guard therefore constrains future drift and breaks nothing deployed.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from src.data.feature_loaders import load_residualized_targets


def _write_cache(cache_dir, axes, *, summary: bool = True):
    """Build a minimal residual-target cache: one fold .npz, optionally its summary.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_dir / "residual_target_fold0.npz",
        fold=0,
        subject_ids=np.array(["A", "B"], dtype=object),
        target=np.array([0.1, 0.2], dtype=np.float32),
        alpha=0.0,
        **{f"beta_{a}": -0.5 for a in axes},
    )
    if summary:
        (cache_dir / "summary.json").write_text(json.dumps({
            "variant_name": "test", "target": "cogn_global",
            "axes": list(axes), "per_fold": [], "aggregate": {},
            "n_subjects_cohort": 2,
        }))
    return cache_dir


def test_matching_axes_load_normally(tmp_path):
    cache = _write_cache(tmp_path / "cache", ["gpath", "tdp_st4"])
    out = load_residualized_targets(
        subject_ids=["A", "B"], cache_dir=cache, fold_idx=0,
        expected_axes=["gpath", "tdp_st4"],
    )
    assert set(out) == {"A", "B"}


def test_a_config_declaring_different_axes_is_refused(tmp_path):
    """The defect this exists for: config says one thing, the cache was built from another."""
    cache = _write_cache(tmp_path / "cache", ["gpath"])
    with pytest.raises(ValueError) as exc:
        load_residualized_targets(
            subject_ids=["A"], cache_dir=cache, fold_idx=0,
            expected_axes=["gpath", "dlbdx_bin"],
        )
    msg = str(exc.value)
    assert "dlbdx_bin" in msg, "the message must name what differs, not just say 'mismatch'"
    assert "gpath" in msg


def test_a_missing_axis_in_the_config_is_refused_too(tmp_path):
    """Drift in either direction is drift. The cache removing MORE than the config declares is
    just as wrong as it removing less, and is the easier one to miss."""
    cache = _write_cache(tmp_path / "cache", ["gpath", "caa_4gp"])
    with pytest.raises(ValueError, match="caa_4gp"):
        load_residualized_targets(
            subject_ids=["A"], cache_dir=cache, fold_idx=0, expected_axes=["gpath"],
        )


def test_axis_ORDER_is_not_a_mismatch(tmp_path):
    """OLS is invariant to the order of its regressors, so the same axes in a different order are
    the same target. Flagging order would be a false alarm about a value that cannot differ."""
    cache = _write_cache(tmp_path / "cache", ["gpath", "tdp_st4"])
    out = load_residualized_targets(
        subject_ids=["A"], cache_dir=cache, fold_idx=0,
        expected_axes=["tdp_st4", "gpath"],
    )
    assert out


def test_a_duplicated_axis_IS_a_mismatch(tmp_path):
    """Order-insensitivity must not become duplicate-blindness: a repeated axis is a collinear
    design that the cache does not have."""
    cache = _write_cache(tmp_path / "cache", ["gpath"])
    with pytest.raises(ValueError):
        load_residualized_targets(
            subject_ids=["A"], cache_dir=cache, fold_idx=0,
            expected_axes=["gpath", "gpath"],
        )


def test_a_cache_with_no_summary_cannot_be_verified_and_is_refused(tmp_path):
    """Refuse rather than pass silently. A cache with no provenance record is exactly the case
    where the config's claim is unchecked, so treating it as agreement inverts the guard.

    Matched on the DELIBERATE wording, not on the filename: deleting the check leaves
    ``read_text()`` to raise its own FileNotFoundError whose OS message also contains
    "summary.json", so a filename match is satisfied by the absence of the guard. Measured, this
    test passed under exactly that mutation until the assertion was tightened.
    """
    cache = _write_cache(tmp_path / "cache", ["gpath"], summary=False)
    with pytest.raises(FileNotFoundError, match="cannot verify residualization axes"):
        load_residualized_targets(
            subject_ids=["A"], cache_dir=cache, fold_idx=0, expected_axes=["gpath"],
        )


def test_every_shipped_config_agrees_with_the_cache_it_points_at():
    """The guard above is only worth having if the repo's own configs satisfy it.

    This is the concrete instance of plan Task 3 step 3: a typo in a config's axes list fails
    here rather than mid-run. Configs whose cache is not on this machine are skipped rather than
    failed, since `outputs/` is gitignored and a fresh checkout has none of it.
    """
    import yaml

    root = pathlib.Path(__file__).resolve().parents[3]
    checked = []
    for cfg_path in sorted(root.glob("configs/resdec_mhe/**/*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        rcfg = (cfg.get("data") or {}).get("residualize_against")
        if not rcfg:
            continue
        cache = root / rcfg["cache_dir"]
        if not (cache / "residual_target_fold0.npz").is_file():
            continue
        # Raises ValueError if the config's declared axes disagree with the built cache.
        load_residualized_targets(
            subject_ids=[], cache_dir=cache, fold_idx=0,
            expected_axes=list(rcfg["axes"]),
        )
        checked.append(cfg_path.name)
    if not checked:
        pytest.skip("no residual caches on this machine")
    assert "copath_all.yaml" in checked, (
        "the co-pathology config is the one whose 15-column axis list is most likely to drift, "
        "so its absence here would make this test look green while checking nothing that matters"
    )


def test_omitting_expected_axes_keeps_the_old_behaviour(tmp_path):
    """Every pre-existing caller passes no expected_axes and some build caches with no summary.json.
    The guard is opt-in so it adds a check without moving the floor under those callers."""
    cache = _write_cache(tmp_path / "cache", ["gpath"], summary=False)
    out = load_residualized_targets(subject_ids=["A"], cache_dir=cache, fold_idx=0)
    assert set(out) == {"A"}
