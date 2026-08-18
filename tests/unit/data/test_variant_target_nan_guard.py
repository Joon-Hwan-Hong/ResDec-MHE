"""The variant-target override must never silently swap the estimand.

THE DEFECT THIS GUARDS, which was real and was found before it ran, not after.
`CognitiveResilienceDataModule._make_dataset` had a fallback: if the injected per-fold residual
target column held ANY NaN for the requested subjects, it swapped the whole dataset onto
the raw `cogn_global` column and logged "likely holdout_test".

Its premise is that holdout_test subjects are absent from the per-fold residual cache. That
premise fails for a target that is genuinely undefined for part of the TRAINING cohort. The
`slope_cogn_global` panel target is undefined for the 48 subjects with fewer than three
visits, and `outputs/splits.json` has an EMPTY holdout_test, so all 48 sit in the train/val
pool. Training it would have fired the fallback on every fold, finished green, and reported
a "slope resilience" result that was actually raw cognition.

So the laziest wrong implementation is not a deleted check, it is the ORIGINAL check: one
that treats every NaN as a holdout-test artifact. These tests fail against that version and
pass against the narrowed one.
"""
from __future__ import annotations

import logging

import pandas as pd
import pytest

from src.data.datamodule import CognitiveResilienceDataModule


def _dm(nan_ids: list[str], holdout: list[str]) -> CognitiveResilienceDataModule:
    """A datamodule stubbed just far enough to exercise the override branch."""
    ids = [f"R{i:04d}" for i in range(10)]
    meta = pd.DataFrame({
        "ROSMAP_IndividualID": ids,
        "cogn_global": [0.0] * len(ids),
        "_residual_target_fold0": [
            float("nan") if s in nan_ids else 1.0 for s in ids
        ],
    })
    dm = CognitiveResilienceDataModule.__new__(CognitiveResilienceDataModule)
    dm.metadata = meta
    dm.splits = {"holdout_test": holdout}
    dm._target_column_override = "_residual_target_fold0"
    dm._data_cfg = {}
    dm.precomputed_dir = None
    dm.preloaded_cache = None
    dm._train_age_mean = 0.0
    return dm, ids


def test_nan_outside_holdout_raises_instead_of_swapping_the_target():
    """The real defect: undefined targets in the TRAINING pool must not fall back."""
    dm, ids = _dm(nan_ids=["R0003", "R0007"], holdout=[])
    with pytest.raises(ValueError, match="DIFFERENT ESTIMAND"):
        dm._make_dataset(ids)


def test_error_names_the_offending_subjects_and_the_counts():
    dm, ids = _dm(nan_ids=["R0003", "R0007"], holdout=[])
    with pytest.raises(ValueError) as exc:
        dm._make_dataset(ids)
    msg = str(exc.value)
    assert "_residual_target_fold0" in msg
    assert "2 requested subject(s)" in msg
    assert "R0003" in msg


def test_nan_confined_to_holdout_still_falls_back_as_designed(caplog):
    """The narrowing must not remove the fallback's legitimate use."""
    dm, ids = _dm(nan_ids=["R0003"], holdout=["R0003"])
    with caplog.at_level(logging.WARNING):
        # precomputed_dir is None, so _make_dataset proceeds past the guard and then
        # fails constructing a real dataset; reaching that point is the assertion.
        with pytest.raises(Exception) as exc:
            dm._make_dataset(ids)
    assert "DIFFERENT ESTIMAND" not in str(exc.value)
    assert any("falling back" in r.getMessage() for r in caplog.records), \
        "the holdout-only fallback should still warn"


def test_no_nan_at_all_is_untouched():
    dm, ids = _dm(nan_ids=[], holdout=[])
    with pytest.raises(Exception) as exc:
        dm._make_dataset(ids)
    assert "DIFFERENT ESTIMAND" not in str(exc.value)
