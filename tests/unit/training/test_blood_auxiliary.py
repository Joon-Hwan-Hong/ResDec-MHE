"""The blood auxiliary head must take NOTHING from a donor who has no blood.

WHY THIS TEST EXISTS AND WHAT IT IS GUARDING. 253 of the 516 donors carry a serum metabolome. An
auxiliary head supervised on that signature therefore has to train on a subset, and the lazy version
of "handle the missing ones" is to mean-fill the signature and take the loss over everybody. That
runs, it converges, it produces a number, and it is wrong in a way nothing else would catch: half the
cohort is then supervised toward the panel's mean, which teaches the encoder that a donor with no
blood draw looks average. The mask becomes decorative.

So the property under test is not "the loss is finite". It is that a donor without a signature
contributes EXACTLY zero gradient to the shared representation. That is checkable, and the
mean-filling version fails it.
"""

from __future__ import annotations

import pytest
import torch

from src.training.blood_auxiliary import BloodAuxiliaryHead, masked_signature_loss


def _batch(n: int = 4, d_subject: int = 8, d_sig: int = 3, with_blood=(0, 2)):
    torch.manual_seed(0)
    z = torch.randn(n, d_subject, requires_grad=True)
    target = torch.randn(n, d_sig)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[list(with_blood)] = True
    return z, target, mask


def test_a_donor_without_blood_contributes_exactly_zero_gradient():
    """THE DEFECT: mean-filling the missing signature makes the mask a no-op."""
    z, target, mask = _batch()
    head = BloodAuxiliaryHead(d_subject=8, d_signature=3)
    loss = masked_signature_loss(head(z), target, mask)
    loss.backward()

    assert z.grad is not None
    without = z.grad[~mask]
    assert torch.count_nonzero(without).item() == 0, (
        "a donor with no serum signature moved the shared representation; the mask is not masking")
    assert torch.count_nonzero(z.grad[mask]).item() > 0, (
        "donors WITH a signature must contribute gradient, or the arm trains on nothing")


def test_the_loss_is_the_mean_over_donors_that_have_a_signature():
    """A masked loss that divides by the FULL batch shrinks with missingness.

    Dividing by n instead of by mask.sum() makes the auxiliary weight depend on how many donors in
    the batch happen to carry blood, so the same configuration trains differently batch to batch.
    """
    z, target, mask = _batch()
    head = BloodAuxiliaryHead(d_subject=8, d_signature=3)
    pred = head(z)
    got = masked_signature_loss(pred, target, mask)
    want = torch.nn.functional.mse_loss(pred[mask], target[mask])
    assert torch.allclose(got, want), "the loss must average over the donors that HAVE a signature"


def test_an_all_missing_batch_is_zero_and_still_backpropagates():
    """A batch where nobody has blood must not crash and must not produce NaN.

    `pred[mask].mean()` over an empty selection is NaN, which poisons every parameter on the first
    such batch. With 253 of 516 donors carrying serum, an all-missing batch is not hypothetical.
    """
    z, target, mask = _batch(with_blood=())
    head = BloodAuxiliaryHead(d_subject=8, d_signature=3)
    loss = masked_signature_loss(head(z), target, mask)
    assert torch.isfinite(loss), "an all-missing batch gave a non-finite loss"
    assert loss.item() == 0.0
    loss.backward()
    assert z.grad is not None and torch.count_nonzero(z.grad).item() == 0


def test_the_head_is_not_part_of_the_deployed_model():
    """It lives in the training wrapper, so inference cannot reach it even by accident.

    Making the auxiliary head a member of `FullModel` would put it in every checkpoint and every
    `load_state_dict`, and dropping it at inference would then be a flag someone can forget. Keeping
    it out of that file makes the drop structural.
    """
    import src.models.full_model as fm

    src = fm.__file__
    with open(src) as fh:
        text = fh.read()
    assert "BloodAuxiliaryHead" not in text, (
        "the auxiliary head is referenced from the deployed model file; it must live only in the "
        "training wrapper so that inference cannot reach it")


@pytest.mark.parametrize("hidden", [0, 16])
def test_the_head_maps_the_representation_to_the_signature_width(hidden):
    head = BloodAuxiliaryHead(d_subject=8, d_signature=5, hidden=hidden)
    out = head(torch.randn(3, 8))
    assert out.shape == (3, 5)


@pytest.fixture
def cfg(default_config_path):
    """The deployed module config, minus anything the blood head needs.

    Mirrors `tests/unit/training/test_resdec_lightning_module.py::cfg`: the deterministic head keeps
    Pyro out of a test about state-dict keys.
    """
    from omegaconf import OmegaConf

    base = OmegaConf.load(default_config_path)
    OmegaConf.set_struct(base, False)
    OmegaConf.set_struct(base.model, False)
    base.model.n_genes = 4785
    base.model.n_cell_types = 31
    base.model.head = OmegaConf.create({"type": "deterministic", "d_hidden": 32})
    base.model.resdec_head = OmegaConf.create({"d_metadata": 8, "n_heads": 4})
    base.training.lr = 0.0015
    base.training.weight_decay = 5.6e-6
    return base


def _trained_with_head(cfg):
    from src.training.resdec_lightning_module import ResDecLightningModule

    mod = ResDecLightningModule(cfg)
    mod.blood_head = BloodAuxiliaryHead(d_subject=cfg.model.d_fused, d_signature=8)
    return mod


def test_a_blood_arm_checkpoint_loads_into_a_module_that_has_no_blood_head(cfg):
    """THE DEFECT: Lightning saves the WHOLE module, so the aux head IS in the checkpoint.

    Keeping the head out of `full_model.py` stops inference from CALLING it. It does not stop
    Lightning from SAVING it, because `state_dict()` walks every registered submodule of the
    LightningModule. Every transport and interpretability driver rebuilds the deployed module from
    the deployed config, which has no blood signature and therefore no head, then loads with
    strict=True. Two extra keys make that raise, which is exactly what the first SEA-AD transport of
    the blood arm did.
    """
    from src.training.resdec_lightning_module import ResDecLightningModule

    ckpt = {"state_dict": _trained_with_head(cfg).state_dict()}
    assert any(k.startswith("blood_head.") for k in ckpt["state_dict"]), (
        "the aux head is absent from the trained module's state_dict, so this test is vacuous")

    deployed = ResDecLightningModule(cfg)
    assert deployed.blood_head is None, "the deployed config must build no blood head"
    deployed.on_load_checkpoint(ckpt)
    deployed.load_state_dict(ckpt["state_dict"], strict=True)


def test_resuming_a_blood_run_keeps_the_auxiliary_weights(cfg):
    """The strip is conditional on what the module IS, so a blood run can still resume.

    Dropping the keys unconditionally at save time would make every resumed blood run reinitialise
    its auxiliary head silently.
    """
    trained = _trained_with_head(cfg)
    ckpt = {"state_dict": trained.state_dict()}
    resumed = _trained_with_head(cfg)
    resumed.on_load_checkpoint(ckpt)
    assert any(k.startswith("blood_head.") for k in ckpt["state_dict"]), (
        "the auxiliary keys were stripped from a module that HAS the head; a resume would lose them")
    resumed.load_state_dict(ckpt["state_dict"], strict=True)
    assert torch.equal(resumed.blood_head.net.weight, trained.blood_head.net.weight)


def test_the_hook_strips_the_head_the_real_producer_builds(cfg, tmp_path):
    """THE GAP THE OTHER TWO LEAVE: they assign `blood_head` by hand.

    `on_load_checkpoint` strips keys by the literal prefix `blood_head.`. The tests above build the
    head with `mod.blood_head = BloodAuxiliaryHead(...)`, so they construct the very state-dict keys
    they then check, and renaming the attribute on the module would break every transport driver
    while leaving them green. This one goes through `_load_blood_signature`, the only code that
    creates the head in a real run, so the prefix is tied to what the producer actually registers.
    """
    import numpy as np

    from src.training.resdec_lightning_module import ResDecLightningModule

    npz = tmp_path / "signature.npz"
    n_folds, n_donors, k = 2, 6, 3
    np.savez(npz,
             signature=np.arange(n_folds * n_donors * k, dtype=np.float32).reshape(
                 n_folds, n_donors, k),
             has_serum=np.ones((n_folds, n_donors), dtype=bool),
             subject_ids=np.array([f"R{i}" for i in range(n_donors)], dtype=object), k=k)
    cfg.data.blood_signature_npz = str(npz)
    cfg.data.blood_aux_weight = 0.1
    cfg.data.blood_aux_permute = False
    cfg.data.fold = 0

    trained = ResDecLightningModule(cfg)
    assert trained.blood_head is not None, "the producer built no head, so this test is vacuous"
    ckpt = {"state_dict": trained.state_dict()}
    aux = [k_ for k_ in ckpt["state_dict"] if "blood" in k_.lower()]
    assert aux, "the producer's head is absent from the state dict; this test is vacuous"

    cfg.data.blood_signature_npz = None
    deployed = ResDecLightningModule(cfg)
    assert deployed.blood_head is None
    deployed.on_load_checkpoint(ckpt)
    assert not [k_ for k_ in ckpt["state_dict"] if "blood" in k_.lower()], (
        f"the hook left {aux} behind; its prefix no longer matches what the producer registers")
    deployed.load_state_dict(ckpt["state_dict"], strict=True)
