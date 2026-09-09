"""The trajectory arm's seams in ResDecLightningModule: opt-in, cross-loading, and the stamp.

The checkpoint half of this file is the one that matters. A training-only module entering the
checkpoint and breaking ``strict=True`` in every deployed loader has already happened here once, and
the fix belongs in ``on_load_checkpoint`` rather than in a consumer loosened to ``strict=False``.
The stamp half exists because a dropped key is silent: a driver that loads a trajectory checkpoint
into a level-only module gets a level model trained under a different loss, and only a stamp in what
it writes says so.
"""
from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from src.training.resdec_lightning_module import ResDecLightningModule


@pytest.fixture
def base_cfg(default_config_path):
    cfg = OmegaConf.load(default_config_path)
    OmegaConf.set_struct(cfg, False)
    OmegaConf.set_struct(cfg.model, False)
    cfg.model.n_genes = 4785
    cfg.model.n_cell_types = 31
    cfg.model.head = OmegaConf.create({"type": "deterministic", "d_hidden": 32})
    cfg.model.resdec_head = OmegaConf.create({"d_metadata": 8, "n_heads": 4})
    cfg.training.lr = 0.0015
    cfg.training.weight_decay = 5.6e-6
    return cfg


def test_a_level_only_module_is_untouched_by_the_trajectory_code(base_cfg):
    """No trajectory key means no rate readout, no new state_dict entry, no changed behaviour."""
    mod = ResDecLightningModule(base_cfg)
    assert mod._trajectory is False
    assert not hasattr(mod.head, "rate_readout")
    assert not any("rate_readout" in k for k in mod.state_dict())


def test_setting_one_half_of_the_switch_raises(base_cfg):
    """A rate output with no visit target trains on nothing; a visit cache with no rate output
    silently runs the deployed arm while the config claims otherwise. Both are refused."""
    head_only = base_cfg.copy()
    head_only.model.resdec_head.trajectory = True
    with pytest.raises(ValueError, match="must be set together"):
        ResDecLightningModule(head_only)

    data_only = base_cfg.copy()
    data_only.data.trajectory = OmegaConf.create({"cache_dir": "nowhere", "axes": []})
    with pytest.raises(ValueError, match="must be set together"):
        ResDecLightningModule(data_only)


def test_a_trajectory_checkpoint_loads_into_a_level_only_module_with_the_key_dropped(base_cfg):
    """The reverse-direction seam, exercised through the hook rather than described.

    The extra key is dropped by ``on_load_checkpoint`` for a module that has no rate readout, which
    is what lets every existing interpretability and transport driver read a trajectory
    checkpoint's LEVEL output with no new code. Loading is still strict, so any OTHER unexpected key
    still raises, which is the whole value of the check.
    """
    mod = ResDecLightningModule(base_cfg)
    state = dict(mod.state_dict())
    d = mod.config.model.d_fused
    state["head.rate_readout.weight"] = torch.zeros(1, d)
    state["head.rate_readout.bias"] = torch.zeros(1)
    ckpt = {"state_dict": state}

    mod.on_load_checkpoint(ckpt)
    assert not any(k.startswith("head.rate_readout.") for k in ckpt["state_dict"])
    mod.load_state_dict(ckpt["state_dict"], strict=True)

    # An unrelated unexpected key is NOT dropped and still raises under strict loading.
    ckpt2 = {"state_dict": dict(mod.state_dict()) | {"head.some_other_thing": torch.zeros(1)}}
    mod.on_load_checkpoint(ckpt2)
    assert "head.some_other_thing" in ckpt2["state_dict"]
    with pytest.raises(RuntimeError, match="some_other_thing"):
        mod.load_state_dict(ckpt2["state_dict"], strict=True)


def test_the_blood_head_drop_still_works_alongside_it(base_cfg):
    """The two drops are independent, so adding one did not disable the other."""
    mod = ResDecLightningModule(base_cfg)
    state = dict(mod.state_dict())
    state["blood_head.net.0.weight"] = torch.zeros(1, 1)
    state["head.rate_readout.weight"] = torch.zeros(1, mod.config.model.d_fused)
    ckpt = {"state_dict": state}
    mod.on_load_checkpoint(ckpt)
    assert not any(k.startswith("blood_head.") for k in ckpt["state_dict"])
    assert not any(k.startswith("head.rate_readout.") for k in ckpt["state_dict"])


def test_a_quadratic_is_refused_explicitly_rather_than_silently_ignored(base_cfg):
    """A config asking for a curve must fail, not train a line and report a curve."""
    cfg = base_cfg.copy()
    cfg.model.resdec_head.trajectory = True
    cfg.data.trajectory = OmegaConf.create(
        {"cache_dir": "nowhere", "axes": [], "degree": 2, "rate_base_dir": "nowhere"}
    )
    with pytest.raises(NotImplementedError, match="degree=2 is not built"):
        ResDecLightningModule(cfg)


def test_an_unknown_visit_loss_reduction_is_refused(base_cfg):
    cfg = base_cfg.copy()
    cfg.model.resdec_head.trajectory = True
    cfg.data.trajectory = OmegaConf.create(
        {"cache_dir": "nowhere", "axes": [], "visit_loss_reduction": "mean",
         "rate_base_dir": "nowhere"}
    )
    with pytest.raises(ValueError, match="visit_loss_reduction must be one of"):
        ResDecLightningModule(cfg)


def test_the_two_outputs_correlation_is_reported_and_has_its_reference(base_cfg, monkeypatch):
    """The death anchor leaves the outputs correlated, so the correlation is a logged diagnostic.

    Per-donor centring would have decorrelated them and made the level a different estimand for
    every donor. Reporting the correlation is what that choice buys, and the reference it is read
    against is the two deployed TARGETS' own agreement, Pearson +0.6732 over 468 donors. A value far
    above that is the two outputs collapsing toward one degree of freedom.
    """
    mod = ResDecLightningModule(base_cfg)
    mod._trajectory = True
    lag = torch.tensor([[0.0, 2.0, 4.0], [1.0, 3.0, 0.0]])
    tgt = torch.tensor([[0.4, 0.1, -0.2], [0.0, 0.5, 0.0]])
    msk = torch.tensor([[True, True, True], [True, True, False]])
    level = torch.tensor([0.5, -0.5])
    rate = torch.tensor([-0.1, 0.2])
    mod._val_visit = [(level, rate, lag, tgt, msk)]
    mod._val_subject_ids = ["A", "B"]

    metrics = mod._trajectory_val_metrics()
    assert "val/r2_within_donor" in metrics
    assert "val/r2_visit" in metrics
    # Two donors cannot support a correlation, so it is absent rather than a fabricated 1.0.
    assert "val/corr_level_rate" not in metrics

    n = 8
    g = torch.Generator().manual_seed(2)
    level = torch.randn(n, generator=g)
    rate = torch.randn(n, generator=g)
    lag = torch.rand(n, 3, generator=g) * 5
    tgt = torch.randn(n, 3, generator=g)
    msk = torch.ones(n, 3, dtype=torch.bool)
    mod._val_visit = [(level, rate, lag, tgt, msk)]
    mod._val_subject_ids = [f"S{i}" for i in range(n)]
    metrics = mod._trajectory_val_metrics()
    want = float(torch.corrcoef(torch.stack([level, rate]))[0, 1])
    assert metrics["val/corr_level_rate"] == pytest.approx(want, abs=1e-6)
