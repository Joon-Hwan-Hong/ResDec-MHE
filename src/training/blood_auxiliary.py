"""Supervise the encoder on a donor's ante-mortem blood signature, and drop it at inference.

WHAT THIS IS FOR. The project has two studies sharing 516 donors and one target: a cross-attention
encoder reading post-mortem brain tissue, and a ridge regression reading serum metabolites. Nothing
connects them. EXP-324 measured that serum reads NO direction of the encoder's 64-dimensional donor
representation (largest absolute correlation 0.2119 against a null-of-the-maximum of 0.2156,
p 0.4995) while the residual control passes at +0.2005, so the blood carries something the encoder
does not. Supervising on it should ADD rather than duplicate.

WHY IT LIVES HERE AND NOT IN `full_model.py`. The head is owned by the training wrapper, so it never
enters a checkpoint, never appears in a `load_state_dict`, and cannot be reached at inference. That
makes "dropped at inference" a property of where the code sits rather than a flag someone can forget
to set. SEA-AD and PsychAD have no blood, and they are scored by exactly the model that exists today.

WHY THE MASK IS THE WHOLE PROBLEM. 253 of 516 donors carry a serum metabolome. The lazy way to handle
the rest is to mean-fill their signature and take the loss over everybody; it runs, it converges, and
it teaches the encoder that a donor with no blood draw looks average. `tests/unit/training/
test_blood_auxiliary.py` asserts the property that version breaks: a donor without a signature
contributes EXACTLY zero gradient to the shared representation.
"""

from __future__ import annotations

import torch
from torch import nn


class BloodAuxiliaryHead(nn.Module):
    """Map the encoder's donor representation to a compressed serum signature.

    Deliberately small. The point is to shape the representation, not to predict blood well, and a
    wide head would let the auxiliary task absorb capacity the main task needs.
    """

    def __init__(self, d_subject: int, d_signature: int, hidden: int = 0) -> None:
        super().__init__()
        if hidden > 0:
            self.net: nn.Module = nn.Sequential(
                nn.Linear(d_subject, hidden), nn.GELU(), nn.Linear(hidden, d_signature))
        else:
            self.net = nn.Linear(d_subject, d_signature)

    def forward(self, attended: torch.Tensor) -> torch.Tensor:
        return self.net(attended)


def masked_signature_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error over the donors that HAVE a signature, and nothing from the others.

    Three properties, each of which a plausible implementation gets wrong:

    * **Selection, not weighting.** Rows without a signature are indexed out, so they never enter the
      graph and their gradient is exactly zero rather than approximately so.
    * **Averaged over the donors that have one**, not over the batch. Dividing by the batch size
      would make the effective auxiliary weight depend on how many donors in that batch happened to
      carry blood, so the same configuration would train differently from batch to batch.
    * **An all-missing batch returns a differentiable zero**, not NaN. With 253 of 516 donors
      carrying serum, a batch where nobody does is not hypothetical, and `pred[mask].mean()` over an
      empty selection would poison every parameter on the first one.
    """
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be boolean, got {mask.dtype}; an integer mask would silently "
                        f"index rows by position instead of selecting them")
    if not bool(mask.any()):
        return pred.sum() * 0.0
    return nn.functional.mse_loss(pred[mask], target[mask])
