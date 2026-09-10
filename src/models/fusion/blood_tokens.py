"""Ante-mortem blood platforms as tokens on the key-value side of the encoder's cross-attention.

WHAT THIS SEAM IS AND WHY IT IS NOT ONE OF THE FOUR ALREADY MEASURED. FiLM computes gamma and beta
as affine functions of the metadata vector and applies them to the FINISHED 64-dim attended vector,
so no cell type can read a donor's blood while its own representation is forming. The tabular base
puts blood in a TabPFN design, the context seam changes which donors are compared, and the target
seam changes what is predicted. A platform token sits in the key-value set of both pairwise
attentions, which is the one place where a cell type's representation is built partly out of it.

THE MISSINGNESS BIT BECOMES A MASK RATHER THAN A VALUE. A fixed-width vector has to put a number in
an absent platform's slot, and zero there is the training mean of a standardised column, which is an
assertion that the donor sits at the cohort centre. A token can simply be excluded from the softmax,
so a donor missing SomaScan attends over what they have and renormalises. The 31 branch tokens are
never masked, so no query row is ever empty and the softmax cannot produce a NaN; a donor with no
assay at all falls back to exactly the computation the deployed model runs, and so does a whole
cohort with no blood, which is what keeps SEA-AD and PsychAD transport intact.

COST. One `nn.Linear(k_p, d_embed)` and one learned embedding per platform. At five platforms of one
component each into 64 dims that is 5 x (64 + 64) + 5 x 64 = 960 parameters.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class BloodPlatformTokens(nn.Module):
    """Turn a donor's ante-mortem block into one token per platform, plus the mask that admits them.

    Args:
        platforms: platform names, in the block's own order. Held for readable diagnostics and for
            the per-cell-type routing readout, which has to name which token it is reporting.
        slices: ``(start, stop)`` into the block for each platform's components.
        bit_index: the column holding each platform's missingness bit. The mask is True where that
            bit is 0, which is the file's own encoding of "this donor carries this platform".
        d_embed: the branch embedding dimension the tokens have to match.
    """

    def __init__(
        self,
        platforms: Sequence[str],
        slices: Sequence[tuple[int, int]],
        bit_index: Sequence[int],
        d_embed: int,
    ) -> None:
        super().__init__()
        if not (len(platforms) == len(slices) == len(bit_index)):
            raise ValueError(
                f"platforms ({len(platforms)}), slices ({len(slices)}) and bit_index "
                f"({len(bit_index)}) must describe the same platforms")
        if len(platforms) == 0:
            raise ValueError("a blood-token module with no platform has nothing to build")
        self.platforms = tuple(str(p) for p in platforms)
        self.slices = tuple((int(a), int(b)) for a, b in slices)
        self.d_embed = int(d_embed)
        self.register_buffer(
            "bit_index", torch.as_tensor([int(b) for b in bit_index], dtype=torch.long),
            persistent=False,
        )
        self.projections = nn.ModuleList(
            [nn.Linear(stop - start, self.d_embed) for start, stop in self.slices])
        # A learned per-platform embedding, so the attention can tell a metabolome token from a
        # proteome one independently of what the donor's values happen to be. Initialised small for
        # the same reason a positional embedding is: it must not dominate the projected content
        # before either has been trained.
        self.platform_embedding = nn.Parameter(torch.empty(len(self.slices), self.d_embed))
        nn.init.normal_(self.platform_embedding, mean=0.0, std=0.02)

    @property
    def n_platforms(self) -> int:
        return len(self.slices)

    def forward(self, block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``block`` [B, width] -> ``(tokens [B, P, d_embed], mask [B, P])``.

        ``mask`` is True where the platform's missingness bit is 0, which is what the attention
        takes as "this key participates".
        """
        if block.dim() != 2:
            raise ValueError(f"expected a [B, width] blood block, got shape {list(block.shape)}")
        needed = max(max(stop for _, stop in self.slices), int(self.bit_index.max()) + 1)
        if block.shape[1] < needed:
            raise ValueError(
                f"the blood block is {block.shape[1]} wide but this layout reads up to column "
                f"{needed - 1}; the block and the layout come from different files")
        tokens = torch.stack(
            [proj(block[:, start:stop]) for proj, (start, stop) in
             zip(self.projections, self.slices)],
            dim=1,
        ) + self.platform_embedding.unsqueeze(0)
        mask = block.index_select(1, self.bit_index.to(block.device)) == 0
        return tokens, mask

    def extra_repr(self) -> str:
        return (f"platforms={self.platforms}, slices={self.slices}, d_embed={self.d_embed}")
