"""Per-fold spill and resume for the gradient attribution producers.

Both producers accumulate ``per_fold[f]`` in memory and write nothing until all
five folds finish, so a crash on fold 4 of a 0.95 to 3.4 h phase-B invocation
discards up to 3.4 GPU-h and the retry restarts at fold 0. Spilling each fold as
it completes, and reading the spill back on a retry, turns that into a resume.

The two failure modes this has to avoid are opposite in direction, and the tests
below separate them:

  * a resumed fold that came from a DIFFERENT arm or a different build produces a
    complete, plausible artifact that is a hybrid of two runs, with nothing in it
    to say so. The spill therefore carries a stamp and is served only on an exact
    match, and every mismatching key is named in the log rather than silently
    swallowed;
  * a resume that reached into a directory holding a COMPLETE prior result would
    clobber an artifact a consumer may already have read. The spill lives in its
    own subdirectory, outside the producer's output roster, so
    ``refuse_existing_outputs`` still fires on a finished run exactly as before
    and resume is reachable only where it did not fire.

A resumed fold is byte-identical to the rows the spilling invocation computed:
an npz round-trips dtype and value exactly. It is NOT a claim that a fresh
recompute would reproduce them bit for bit, which no GPU run reproduces even of
itself, and the stamp is what bounds the difference to arithmetic non-determinism
rather than a different arm.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.fold_ensemble import (
    PARTIAL_FOLDS_DIRNAME,
    PER_FOLD_ATTRIBUTIONS_FILENAME,
    load_spilled_fold,
    run_folds_with_resume,
    spill_fold,
)
from src.analysis.whole_model.inputs import refuse_existing_outputs

_STAMP = {"producer": "test", "git_sha": "abc123", "args": {"n_steps": 50}}


def _fold_dict(fold: int, n_rows: int = 3) -> dict:
    rng = np.random.default_rng(fold)
    return {
        "subject_ids": np.array([f"R{fold}{i}" for i in range(n_rows)], dtype=object),
        "attributions": rng.standard_normal((n_rows, 2, 4)).astype(np.float32),
        "predictions_residual": rng.standard_normal(n_rows).astype(np.float32),
        "fold": np.full(n_rows, fold, dtype=np.int32),
    }


def _assert_same_fold_dict(got: dict, want: dict) -> None:
    assert sorted(got) == sorted(want)
    for key, expected in want.items():
        assert got[key].dtype == expected.dtype, key
        assert np.array_equal(got[key], expected), key


def test_the_spill_lands_outside_the_producers_guarded_output_roster(tmp_path):
    """Resume must not be bought by weakening the clobber refusal."""
    spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)

    spill_dir = tmp_path / PARTIAL_FOLDS_DIRNAME
    assert spill_dir.is_dir()
    assert list(spill_dir.iterdir()), "a spilled fold must leave a file behind"
    # The completed-output guard sees nothing: a partial spill is not a result.
    refuse_existing_outputs(
        tmp_path, (PER_FOLD_ATTRIBUTIONS_FILENAME, "composite_attributions.npz"),
        allow_overwrite=False,
    )


def test_a_complete_prior_result_is_still_refused_even_with_a_spill_present(tmp_path):
    """The two states are distinguished, not merged."""
    spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)
    (tmp_path / "composite_attributions.npz").write_bytes(b"")

    with pytest.raises(FileExistsError):
        refuse_existing_outputs(
            tmp_path, ("composite_attributions.npz",), allow_overwrite=False,
        )


def test_a_spilled_fold_round_trips_exactly(tmp_path):
    want = _fold_dict(2)
    spill_fold(tmp_path, 2, want, stamp=_STAMP)

    got = load_spilled_fold(tmp_path, 2, stamp=_STAMP)

    assert got is not None
    _assert_same_fold_dict(got, want)


def test_an_absent_spill_reads_as_no_resume(tmp_path):
    assert load_spilled_fold(tmp_path, 3, stamp=_STAMP) is None


def test_one_folds_spill_is_never_served_for_another(tmp_path):
    spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)

    assert load_spilled_fold(tmp_path, 1, stamp=_STAMP) is None


def test_a_spill_from_a_different_arm_is_refused(tmp_path, caplog):
    """The named defect: an artifact silently assembled from two different arms."""
    spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)

    other_arm = {**_STAMP, "args": {"n_steps": 8}}
    got = load_spilled_fold(tmp_path, 0, stamp=other_arm)

    assert got is None
    assert "n_steps" in caplog.text or "stamp" in caplog.text.lower(), (
        "a refused spill must say WHY in the log, or an operator sees only an "
        "unexplained recompute"
    )


def test_a_spill_from_a_different_build_is_refused(tmp_path):
    spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)

    assert load_spilled_fold(tmp_path, 0, stamp={**_STAMP, "git_sha": "def456"}) is None


def test_an_unreadable_spill_reads_as_no_resume(tmp_path):
    """A truncated spill from a kill mid-write must recompute, not raise."""
    path = spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)
    path.write_bytes(b"not an npz")

    assert load_spilled_fold(tmp_path, 0, stamp=_STAMP) is None


def test_the_fold_loop_computes_every_fold_on_a_cold_directory(tmp_path):
    computed: list[int] = []

    def compute(fold: int) -> dict:
        computed.append(fold)
        return _fold_dict(fold)

    run = run_folds_with_resume(tmp_path, [0, 1, 2], stamp=_STAMP, compute=compute)

    assert computed == [0, 1, 2]
    assert run.resumed == []
    assert run.completed is True
    assert sorted(run.per_fold) == [0, 1, 2]


def test_the_fold_loop_resumes_the_folds_already_on_disk(tmp_path):
    """The whole point: an interrupted run recomputes only what it did not finish."""
    def crashing(fold: int) -> dict:
        if fold == 2:
            raise RuntimeError("simulated OOM on fold 2")
        return _fold_dict(fold)

    with pytest.raises(RuntimeError):
        run_folds_with_resume(tmp_path, [0, 1, 2, 3], stamp=_STAMP, compute=crashing)

    computed: list[int] = []

    def compute(fold: int) -> dict:
        computed.append(fold)
        return _fold_dict(fold)

    run = run_folds_with_resume(tmp_path, [0, 1, 2, 3], stamp=_STAMP, compute=compute)

    assert computed == [2, 3], "folds 0 and 1 were already on disk"
    assert run.resumed == [0, 1]
    assert run.completed is True
    for fold in (0, 1, 2, 3):
        _assert_same_fold_dict(run.per_fold[fold], _fold_dict(fold))


def test_a_stopping_callback_ends_the_loop_and_reports_it(tmp_path):
    """The GradientSHAP producer's smoke wall-time abort rides on this."""
    seen: list[tuple[int, bool]] = []

    def after_fold(fold: int, fold_dict: dict, resumed: bool) -> bool:
        seen.append((fold, resumed))
        return fold < 1

    run = run_folds_with_resume(
        tmp_path, [0, 1, 2], stamp=_STAMP,
        compute=_fold_dict, after_fold=after_fold,
    )

    assert seen == [(0, False), (1, False)]
    assert run.completed is False
    assert sorted(run.per_fold) == [0, 1]


def test_the_callback_is_told_which_folds_were_resumed(tmp_path):
    spill_fold(tmp_path, 0, _fold_dict(0), stamp=_STAMP)
    seen: list[tuple[int, bool]] = []

    run_folds_with_resume(
        tmp_path, [0, 1], stamp=_STAMP, compute=_fold_dict,
        after_fold=lambda f, d, resumed: seen.append((f, resumed)) or True,
    )

    assert seen == [(0, True), (1, False)]
