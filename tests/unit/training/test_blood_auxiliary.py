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
