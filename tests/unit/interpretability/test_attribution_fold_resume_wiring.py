"""The producers' own ``main`` resumes; the helper being correct is not enough.

``run_folds_with_resume`` is unit-tested against inputs a test builds, which
cannot see whether either driver reaches it, spills where the output guards
expect, or carries the resumed ids into the artifacts a consumer reads. This
drives the real ``main`` with only ``attribute_one_fold`` replaced, so the fold
loop, the spill location, the clobber refusal and the summary stamps are all the
production ones.

The scenario is the one the change exists for: an invocation dies partway
through, and the retry recomputes only what it did not finish.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.resdec_mhe.interpretability import captum_composite_attribution as ig
from src.analysis.whole_model.fold_ensemble import PARTIAL_FOLDS_DIRNAME

_N_CT = 2
_N_GENES = 3
_ROWS_PER_FOLD = 2


def _fake_fold(fold: int) -> dict:
    rng = np.random.default_rng(fold)
    return {
        "subject_ids": np.array(
            [f"R{fold}{i}" for i in range(_ROWS_PER_FOLD)], dtype=object,
        ),
        "attributions": rng.standard_normal(
            (_ROWS_PER_FOLD, _N_CT, _N_GENES)
        ).astype(np.float32),
        "predictions_residual": rng.standard_normal(_ROWS_PER_FOLD).astype(np.float32),
        "fold": np.full(_ROWS_PER_FOLD, fold, dtype=np.int32),
    }


def _args(out_dir):
    args = ig.build_parser().parse_args([])
    args.out_dir = str(out_dir)
    args.cohort = "rosmap"
    return args


def test_the_ig_driver_resumes_the_folds_a_crashed_invocation_finished(
    tmp_path, monkeypatch,
):
    computed: list[int] = []

    def crashing(args, fold, device, **kwargs):
        computed.append(fold)
        if fold == 2:
            raise RuntimeError("simulated OOM on fold 2")
        return _fake_fold(fold)

    monkeypatch.setattr(ig, "attribute_one_fold", crashing)
    with pytest.raises(RuntimeError):
        ig.main(_args(tmp_path))

    assert computed == [0, 1, 2]
    spilled = sorted(p.name for p in (tmp_path / PARTIAL_FOLDS_DIRNAME).iterdir())
    assert spilled == ["fold0.npz", "fold1.npz"], (
        "the crashed fold must leave nothing behind, and the finished ones must"
    )
    assert not (tmp_path / "composite_attributions.npz").exists()

    computed.clear()

    def working(args, fold, device, **kwargs):
        computed.append(fold)
        return _fake_fold(fold)

    monkeypatch.setattr(ig, "attribute_one_fold", working)
    assert ig.main(_args(tmp_path)) == 0

    assert computed == [2, 3, 4], "folds 0 and 1 must come off disk"

    summary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    assert summary["resumed_folds"] == [0, 1]

    # The resumed rows are the ones the first invocation computed, not a re-draw.
    with np.load(tmp_path / "composite_attributions.npz", allow_pickle=True) as data:
        attributions = data["attributions"]
        subject_ids = data["subject_ids"]
    assert list(subject_ids[:_ROWS_PER_FOLD]) == list(_fake_fold(0)["subject_ids"])
    assert np.array_equal(
        attributions[:_ROWS_PER_FOLD], _fake_fold(0)["attributions"],
    )


def test_a_completed_ig_run_is_still_refused_on_a_rerun(tmp_path, monkeypatch):
    """Resume must not have opened a door into a finished result."""
    monkeypatch.setattr(
        ig, "attribute_one_fold", lambda args, fold, device, **kwargs: _fake_fold(fold),
    )
    assert ig.main(_args(tmp_path)) == 0

    with pytest.raises(FileExistsError):
        ig.main(_args(tmp_path))


def test_an_intentional_regeneration_recomputes_rather_than_resuming(
    tmp_path, monkeypatch,
):
    """``--allow-overwrite`` asks for new numbers, so the spills must not answer.

    Left out of the stamp, a completed run's spills would be served straight back
    into the regeneration, rewriting the artifact with the very numbers the
    operator asked to replace and computing nothing.
    """
    computed: list[int] = []

    def working(args, fold, device, **kwargs):
        computed.append(fold)
        return _fake_fold(fold)

    monkeypatch.setattr(ig, "attribute_one_fold", working)
    assert ig.main(_args(tmp_path)) == 0
    assert computed == [0, 1, 2, 3, 4]

    computed.clear()
    regenerate = _args(tmp_path)
    regenerate.allow_overwrite = True
    assert ig.main(regenerate) == 0

    assert computed == [0, 1, 2, 3, 4], (
        "a deliberate regeneration must recompute every fold, not serve the "
        "completed run's spills back"
    )


def test_a_spill_from_another_arm_is_not_served(tmp_path, monkeypatch):
    """The named defect: an artifact silently assembled across two arms."""
    computed: list[int] = []

    def crashing(args, fold, device, **kwargs):
        computed.append(fold)
        if fold == 1:
            raise RuntimeError("stop after fold 0")
        return _fake_fold(fold)

    monkeypatch.setattr(ig, "attribute_one_fold", crashing)
    args = _args(tmp_path)
    args.n_steps = 50
    with pytest.raises(RuntimeError):
        ig.main(args)
    assert (tmp_path / PARTIAL_FOLDS_DIRNAME / "fold0.npz").exists()

    computed.clear()

    def working(args, fold, device, **kwargs):
        computed.append(fold)
        return _fake_fold(fold)

    monkeypatch.setattr(ig, "attribute_one_fold", working)
    other_arm = _args(tmp_path)
    other_arm.n_steps = 8
    assert ig.main(other_arm) == 0

    assert computed == [0, 1, 2, 3, 4], (
        "every fold must be recomputed under the other arm, including fold 0, "
        "whose spill is on disk"
    )
    summary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    assert summary["resumed_folds"] == [], (
        "a spill produced at --n-steps 50 must not be served into an --n-steps 8 run"
    )
