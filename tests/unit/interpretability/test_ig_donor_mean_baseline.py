"""The donor-mean IG baseline must be the TRAINING mean, and must abort rather than approximate it.

Each test here names a specific wrong implementation and fails on it. The three that matter:

1. **Averaging over all donors instead of the fold's training donors.** This is the leak: the scored
   fold's own donors end up in the reference it is measured against. It produces a plausible number
   rather than an error, which is exactly why it needs a test.
2. **Averaging over whatever tensors happen to be on disk.** If a chunk of the training set is missing,
   the result is not the training mean, and silently returning it would make the baseline depend on
   which files were present.
3. **Returning the wrong shape.** Captum broadcasts a `[1, n_ct, n_genes]` baseline over the example
   axis; a `[n_ct, n_genes]` tensor would broadcast differently against a batch and a per-donor
   baseline would not broadcast at all.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/resdec_mhe/interpretability/captum_composite_attribution.py"


def _load_module():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("_cca_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cca():
    return _load_module()


class _Args:
    def __init__(self, splits_path):
        self.splits_path = splits_path


class _Cfg:
    class data:
        precomputed_dir = None


def _make_cohort(tmp_path, train, val, *, write=None, n_ct=3, n_genes=5):
    """Write a splits.json and one tensor per donor in `write` (defaults to train + val)."""
    pre = tmp_path / "precomputed"
    pre.mkdir(exist_ok=True)
    for i, sid in enumerate(write if write is not None else [*train, *val]):
        # donor i is the constant tensor i, so the training mean is exactly mean(train indices)
        idx = [*train, *val].index(sid)
        torch.save({"pseudobulk": torch.full((n_ct, n_genes), float(idx))}, pre / f"{sid}.pt")
    # load_splits requires {"holdout_test", "folds"}; a fixture without holdout_test fails in the
    # LOADER before reaching any guard, which is a fixture defect and not an implementation one.
    splits = {"holdout_test": [], "folds": [{"train": list(train), "val": list(val)}]}
    sp = tmp_path / "splits.json"
    sp.write_text(json.dumps(splits))
    cfg = _Cfg()
    cfg.data.precomputed_dir = str(pre)
    return _Args(str(sp)), cfg


def test_baseline_is_the_training_mean_and_excludes_val(cca, tmp_path):
    """DEFECT: averaging over ALL donors. The val donors carry the largest values here, so a
    whole-cohort mean is numerically distinguishable from the training mean."""
    train = [f"T{i}" for i in range(8)]          # indices 0..7
    val = [f"V{i}" for i in range(2)]            # indices 8..9
    args, cfg = _make_cohort(tmp_path, train, val)

    out = cca._fold_donor_mean_baseline(args, cfg, 0, torch.device("cpu"))

    assert out.shape == (1, 3, 5), "baseline must be [1, n_ct, n_genes] so it broadcasts over examples"
    expected_train_only = sum(range(8)) / 8.0            # 3.5
    expected_all_donors = sum(range(10)) / 10.0          # 4.5, the leaked value
    assert out.unique().numel() == 1
    got = float(out.flatten()[0])
    assert got == pytest.approx(expected_train_only), (
        f"expected the TRAINING mean {expected_train_only}, got {got}; "
        f"{expected_all_donors} would mean val donors leaked into the baseline"
    )


def test_aborts_when_train_and_val_overlap(cca, tmp_path):
    """DEFECT: trusting the split file. An overlapping split silently puts the scored donors in the
    reference, so the check must abort rather than warn."""
    train = [f"T{i}" for i in range(6)]
    val = ["T0", "T1"]                            # deliberate overlap
    args, cfg = _make_cohort(tmp_path, train, val)
    with pytest.raises(SystemExit, match="BOTH train and val"):
        cca._fold_donor_mean_baseline(args, cfg, 0, torch.device("cpu"))


def test_aborts_when_most_training_tensors_are_missing(cca, tmp_path):
    """DEFECT: averaging over whatever happens to be on disk. Half the training set present is not
    the training mean, and returning it would make the baseline depend on file availability."""
    train = [f"T{i}" for i in range(10)]
    val = ["V0"]
    args, cfg = _make_cohort(tmp_path, train, val, write=[*train[:4], "V0"])
    with pytest.raises(SystemExit, match="of 10 training donors"):
        cca._fold_donor_mean_baseline(args, cfg, 0, torch.device("cpu"))


def test_aborts_when_no_training_tensor_exists(cca, tmp_path):
    """DEFECT: returning a zero tensor when nothing is found, which would silently restore exactly the
    zero baseline this change exists to remove."""
    train = [f"T{i}" for i in range(4)]
    val = ["V0"]
    args, cfg = _make_cohort(tmp_path, train, val, write=["V0"])
    with pytest.raises(SystemExit):
        cca._fold_donor_mean_baseline(args, cfg, 0, torch.device("cpu"))
