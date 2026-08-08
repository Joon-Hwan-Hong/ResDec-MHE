"""Model parameters are frozen on the gradient-attribution producers.

THERE ARE THREE PRODUCERS UNDER THIS RULE, and the third is asserted elsewhere. The two
covered here are the Captum ones. The counterfactual search
(``scripts/resdec_mhe/interpretability/run_counterfactuals.py``) is the third, and its
freeze is pinned by ``test_run_counterfactuals.py`` where the harness for driving that
``main()`` already lives.

THE THIRD ONE PAYS MORE, and for a different reason. Captum calls
``autograd.grad(out, inputs=[...])``, which already prunes the parameter edge, so freezing
there changes only what gets SAVED. The counterfactual closure calls plain ``.backward()``,
which prunes nothing, so freezing there changes what gets EXECUTED: without it every one
of roughly 21000 inner steps computes and accumulates a ``.grad`` for every parameter and
discards it.

WHAT FREEZING BUYS. Captum differentiates the attributed function with respect to the
INPUT alone (``torch.autograd.grad(out, inputs=[pseudobulk])``), so parameter gradients
are never computed. But ``bmm`` / ``matmul`` decide what to SAVE for backward at FORWARD
time, from ``requires_grad`` on BOTH operands, so a trainable weight makes the other
operand resident for a ``grad_weight`` that is then pruned. The attention key and value
projections and the HGT input projection are the payers.

WHAT IT MUST NOT COST. Freezing changes no forward arithmetic and no backward arithmetic
that is actually executed, so the attribution must be BITWISE identical, not merely close.
That is proved by execution here rather than asserted: the same fixture is attributed with
trainable and with frozen parameters and the two results are compared with
``torch.equal``. A tolerance would hide exactly the failure this test exists to catch.

CPU-only. The composite wrapper, the head and Captum are real; the encoder is a stub, so
the property under test is the freeze rather than the encoder.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import ClassVar

import torch
from captum.attr import IntegratedGradients

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as ig_mod,
)
from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as gs_mod,
)
from tests.support.driver_args import args_for
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
from tests.unit.interpretability.test_captum_chunked_encoder import (
    _full_batch,
    _StubLitModule,
)

_CPU = torch.device("cpu")


def _attribution(*, freeze: bool) -> torch.Tensor:
    """One IG attribution through the REAL composite wrapper, frozen or not.

    The lit module is rebuilt under the same seed for each arm (``_StubLitModule`` seeds
    in ``__init__``), so the two arms differ in ``requires_grad`` and in nothing else.
    """
    lit = _StubLitModule()
    if freeze:
        lit.requires_grad_(False)
    wrapper = ig_mod._ResDecCompositeWrapper(lit)
    batch = _full_batch()
    wrapper.set_fixed_inputs(batch)
    ig = IntegratedGradients(wrapper)
    attr = ig.attribute(
        batch["pseudobulk"],
        baselines=torch.zeros_like(batch["pseudobulk"]),
        n_steps=7,
        internal_batch_size=int(batch["pseudobulk"].shape[0]),
    )
    return torch.as_tensor(attr).detach().clone()


def test_freezing_the_parameters_leaves_the_attribution_bitwise_identical():
    trainable = _attribution(freeze=False)
    frozen = _attribution(freeze=True)

    assert torch.equal(trainable, frozen), (
        "freezing changed the attributed numbers, so something that executes depends on "
        f"parameter requires_grad; max|diff|={(trainable - frozen).abs().max().item()}"
    )


def test_the_fixture_attribution_is_not_trivially_zero():
    """The equality above is only evidence if the two arms computed something."""
    assert _attribution(freeze=False).abs().sum().item() > 0.0


# --------------------------------------------------------------------------- #
# the wiring: both producers freeze the model they just loaded
# --------------------------------------------------------------------------- #
class _RecordingWrapper(torch.nn.Module):
    """Stands in for the composite wrapper, recording the model's grad state.

    Recorded at CONSTRUCTION, which is the point: a freeze applied after the wrapper is
    built would still leave the first forward saving what it was meant to drop.
    """

    seen: ClassVar[list[bool]] = []

    def __init__(self, model, *args, **kwargs):
        super().__init__()
        self.seen.append(
            any(p.requires_grad for p in model.parameters())
        )
        self.w = torch.nn.Parameter(torch.ones(1))
        # The two members ``_BatchTilingWrapper`` reads off the wrapper it wraps.
        self._fixed_kwargs: dict = {}
        self._active_slot_per_row: torch.Tensor | None = None

    def set_fixed_inputs(self, batch: dict) -> None:
        self._fixed_kwargs = {"cell_type_mask": batch["cell_type_mask"]}
        self._active_slot_per_row = None

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        return (pseudobulk * self.w).sum(dim=(1, 2))


class _LoadedModel(torch.nn.Module):
    """A trainable stand-in for the checkpoint the loader returns."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


class _FakeDataModule:
    def val_dataloader(self, **kwargs):
        return [
            {
                "subject_ids": ["s0"],
                "pseudobulk": torch.linspace(0.1, 1.2, 6).reshape(1, 2, 3),
                "cell_type_mask": torch.ones(1, 2, dtype=torch.bool),
            }
        ]


def _install(monkeypatch, module) -> _LoadedModel:
    model = _LoadedModel()
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(module, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        module, "load_fold_model_and_val_batches",
        lambda *a, **k: (model, _FakeDataModule(), None),
    )
    monkeypatch.setattr(module, "_ResDecCompositeWrapper", _RecordingWrapper)
    _RecordingWrapper.seen = []
    return model


def _args(module, **overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "n_steps": 2,
        "internal_batch_size": 1,
        "metadata_path": None,
        "precomputed_dir": None,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": "none",
    }
    if module is gs_mod:
        base.update({
            "gs_n_samples": 2,
            "gs_n_baselines": 1,
            "gs_stdevs": 0.1,
            "gs_batched_samples": False,
            "sg_n_samples": 2,
            "sg_stdevs": 0.1,
            "sg_nt_batch_size": 1,
            "baseline_seed": 42,
            "attribution_batch_size": 1,
        })
    base.update(overrides)
    # DERIVED from whichever producer this call is for. The two declare different dests (15
    # and 26), which is precisely why a hand-built dict shared between them goes stale
    # asymmetrically: a flag added to one producer leaves the other's fixture correct and
    # this one silently missing a dest.
    return args_for(module, **base)


def test_the_ig_producer_freezes_the_loaded_model(monkeypatch):
    model = _install(monkeypatch, ig_mod)

    ig_mod.attribute_one_fold(_args(ig_mod), fold=0, device=_CPU)

    assert _RecordingWrapper.seen == [False]
    assert not any(p.requires_grad for p in model.parameters())


def test_the_gradient_shap_producer_freezes_the_loaded_model(monkeypatch):
    model = _install(monkeypatch, gs_mod)

    gs_mod.attribute_one_fold(_args(gs_mod), fold=0, device=_CPU)

    assert _RecordingWrapper.seen == [False]
    assert not any(p.requires_grad for p in model.parameters())
