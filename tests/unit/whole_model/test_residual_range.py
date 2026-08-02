"""The residual-range producer's pure functions, and the counterfactual config stamp.

Both exist because of one episode: two checkpoints of the same config produced residual
heads whose ranges differed 3.0x while composite accuracy differed 0.0018, and answering
"was it the same config" needed a git archaeology dig because no run recorded the config
it used.
"""
from __future__ import annotations

import numpy as np
import pytest
from omegaconf import OmegaConf

from scripts.resdec_mhe.interpretability import run_counterfactuals as cf
from scripts.resdec_mhe.whole_model import run_residual_range as rr


def test_spread_reports_all_three_yardsticks_because_they_disagree_in_magnitude():
    """THE DEFECT THIS NAMES: quoting span alone. Span is a two-point statistic, so it
    is the one an absolute target is measured against but also the one most sensitive to
    a single donor. On the two counterfactual checkpoints the three ratios were 2.99x,
    2.39x and 1.84x, agreeing in direction and not in size."""
    got = rr.spread(np.array([0.0, 1.0, 2.0, 3.0, 10.0]))
    assert got["span"] == 10.0
    assert got["min"] == 0.0 and got["max"] == 10.0
    assert got["n"] == 5
    assert got["sd"] == pytest.approx(np.std([0, 1, 2, 3, 10], ddof=1))
    assert got["iqr"] == pytest.approx(2.0)


def test_spread_of_a_single_donor_does_not_divide_by_zero():
    got = rr.spread(np.array([1.5]))
    assert got == {"n": 1, "span": 0.0, "sd": 0.0, "iqr": 0.0, "min": 1.5, "max": 1.5}


def test_the_residual_is_composite_MINUS_base_aligned_by_subject_id(tmp_path):
    """THE DEFECT THIS NAMES, and it has a recorded instance in this project: reading
    ``val_predictions_best.npz['predictions']`` as a residual. It is the COMPOSITE, so
    the TabPFN base must be subtracted. The two caches are also keyed by their own
    subject lists, so a positional zip would mis-pair them."""
    fold_dir = tmp_path / "fold0"
    fold_dir.mkdir()
    np.savez(
        fold_dir / "val_predictions_best.npz",
        subject_ids=np.array(["c", "a", "b"], dtype=object),
        predictions=np.array([3.0, 1.0, 2.0], dtype=np.float32),
    )
    # DELIBERATELY a different order, so a positional zip gives the wrong answer.
    np.savez(
        tmp_path / "tabpfn_outer_fold0.npz",
        val_subject_ids=np.array(["a", "b", "c"], dtype=object),
        y_tabpfn=np.array([0.5, 0.5, 0.5], dtype=np.float32),
    )
    got = rr.residual_from_composite(tmp_path, tmp_path, 0)
    assert got["subject_ids"] == ["a", "b", "c"]
    np.testing.assert_allclose(got["residual"], [0.5, 1.5, 2.5])


def test_a_disjoint_base_cache_RAISES_rather_than_returning_an_empty_residual(tmp_path):
    fold_dir = tmp_path / "fold0"
    fold_dir.mkdir()
    np.savez(fold_dir / "val_predictions_best.npz",
             subject_ids=np.array(["a"], dtype=object),
             predictions=np.array([1.0], dtype=np.float32))
    np.savez(tmp_path / "tabpfn_outer_fold0.npz",
             val_subject_ids=np.array(["zzz"], dtype=object),
             y_tabpfn=np.array([0.5], dtype=np.float32))
    with pytest.raises(ValueError, match="share no subject ids"):
        rr.residual_from_composite(tmp_path, tmp_path, 0)


def test_the_producer_stamps_the_batch_size_because_the_range_depends_on_it():
    """Not a nuisance parameter: the residual head attends across donors, so the same 20
    donors moved by up to 0.209 between batch 1 and batch 24 and their span moved 3.2x.
    A range reported without its batching cannot be compared to anything."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(rr.__file__).read_text())
    keys = {
        k.value for d in ast.walk(tree) if isinstance(d, ast.Dict)
        for k in d.keys if isinstance(k, ast.Constant)
    }
    assert "batch_size" in keys


# --------------------------------------------------------------------------- #
# the counterfactual config stamp
# --------------------------------------------------------------------------- #
def test_the_config_stamp_carries_the_PATH_and_the_resolved_CONTENT():
    """THE DEFECT THIS NAMES: recording only the config path. A path does not pin
    content, which is exactly why establishing that two models shared a config required
    diffing git across two training runs."""
    cfg = OmegaConf.create({"model": {"head": {"type": "deterministic"}}})
    got = cf.config_provenance("configs/resdec_mhe/canonical.yaml", cfg)
    assert got["config_path"] == "configs/resdec_mhe/canonical.yaml"
    assert len(got["config_sha256"]) == 64


def test_the_digest_changes_when_a_VALUE_changes():
    a = cf.config_provenance("x", OmegaConf.create({"model": {"lr": 0.001}}))
    b = cf.config_provenance("x", OmegaConf.create({"model": {"lr": 0.002}}))
    assert a["config_sha256"] != b["config_sha256"]


def test_the_digest_is_INVARIANT_to_key_order_so_a_reformat_is_not_a_change():
    """Otherwise every reordering reads as a config change and the stamp becomes noise
    a reader learns to ignore."""
    a = cf.config_provenance("x", OmegaConf.create({"a": 1, "b": 2}))
    b = cf.config_provenance("x", OmegaConf.create({"b": 2, "a": 1}))
    assert a["config_sha256"] == b["config_sha256"]


def test_the_digest_is_over_the_RESOLVED_config_not_the_file_on_disk():
    """The run applies defaults and CLI overrides (the counterfactual driver forces
    ``head.type = deterministic``), so hashing the file would record something the run
    did not use."""
    base = OmegaConf.create({"model": {"head": {"type": "bayesian"}}})
    forced = OmegaConf.create({"model": {"head": {"type": "deterministic"}}})
    assert (
        cf.config_provenance("same/path.yaml", base)["config_sha256"]
        != cf.config_provenance("same/path.yaml", forced)["config_sha256"]
    )
