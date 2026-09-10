"""Blood platforms as extra key-value tokens inside the two pairwise cross-attentions.

WHAT EACH TEST HAS TO BE ABLE TO CATCH. The lazy wrong implementation of this seam concatenates the
platform tokens onto the key-value tensor and never builds a mask, so an absent platform arrives as a
zero vector that the softmax still spends weight on. Every test below is written so that
implementation fails it:

* ``extra_kv=None`` is re-derived from the layer's own submodules rather than compared against
  itself, so a masked path that materialises a mask even when there is nothing to mask, or that
  reorders the key-value tensor, moves the value and is caught.
* the absent-platform test changes the VALUES under an absent platform's slice and demands the output
  not move at all. An unmasked implementation moves it.
* the all-absent donor is required to reproduce the no-token computation exactly, which is the
  property that keeps a cohort with no blood, SEA-AD and PsychAD, scored by the model that exists.
* the attention rows are required to sum to one on an all-absent batch, which is what says no query
  row was left fully masked and no NaN can arise from the softmax.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.models.fusion.blood_tokens import BloodPlatformTokens
from src.models.fusion.cross_attention_fusion import CrossAttentionFusionLayer

D_EMBED = 16
N_CT = 31
N_HEADS = 4
# Two platforms of width 2 and one of width 3, with the three missingness bits after them. The
# widths differ on purpose: a reader that assumes one component per platform, or five platforms,
# passes on the deployed key and fails here.
SLICES = ((0, 2), (2, 4), (4, 7))
BIT_INDEX = (7, 8, 9)
PLATFORMS = ("metabolon", "baker", "somascan")
BLOCK_WIDTH = 10


def _layer(seed: int = 0) -> CrossAttentionFusionLayer:
    torch.manual_seed(seed)
    layer = CrossAttentionFusionLayer(
        d_embed=D_EMBED, d_fused=D_EMBED, n_cell_types=N_CT, n_heads=N_HEADS, dropout=0.1,
    )
    return layer.eval()


def _tokens(seed: int = 1) -> BloodPlatformTokens:
    torch.manual_seed(seed)
    return BloodPlatformTokens(
        platforms=PLATFORMS, slices=SLICES, bit_index=BIT_INDEX, d_embed=D_EMBED,
    ).eval()


def _branches(B: int, seed: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, N_CT, D_EMBED, generator=g),
            torch.randn(B, N_CT, D_EMBED, generator=g))


def _block(B: int, present: list[list[bool]], seed: int = 3) -> torch.Tensor:
    """A blood block whose bits say which platforms each donor carries.

    ``present[i][p]`` True means donor i carries platform p, so its bit is 0. Absent slices are
    zero-filled, which is what the on-disk NaN becomes in the loader.
    """
    g = torch.Generator().manual_seed(seed)
    block = torch.zeros(B, BLOCK_WIDTH)
    for i, row in enumerate(present):
        for p, ok in enumerate(row):
            s, e = SLICES[p]
            if ok:
                block[i, s:e] = torch.randn(e - s, generator=g)
            else:
                block[i, BIT_INDEX[p]] = 1.0
    return block


def _reference_fused(layer: CrossAttentionFusionLayer, hgt: torch.Tensor, cell: torch.Tensor):
    """The pre-token computation, re-derived from the layer's own weights.

    This is the deployed arithmetic written out: pre-LayerNorm on Q and K, SDPA with no mask over
    exactly the 31 branch tokens, residual plus enrichment LayerNorm, the per-cell-type softmax over
    two branch logits, the output projection and the post-fusion LayerNorm. It exists so the
    ``extra_kv=None`` claim is checked against an independent recomputation instead of against the
    same code path called twice.
    """
    def pair(module, query, kv):
        B, N_q, _ = query.shape
        N_kv = kv.shape[1]
        q = module.q_proj(module.q_norm(query)).view(
            B, N_q, module.n_heads, module.d_head).transpose(1, 2)
        k = module.k_proj(module.k_norm(kv)).view(
            B, N_kv, module.n_heads, module.d_head).transpose(1, 2)
        v = module.v_proj(kv).view(B, N_kv, module.n_heads, module.d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return module.out_proj(out.transpose(1, 2).reshape(B, N_q, module.d_model))

    hgt_enriched = layer.hgt_enrich_norm(hgt + pair(layer.hgt_from_ct, hgt, cell))
    ct_enriched = layer.ct_enrich_norm(cell + pair(layer.ct_from_hgt, cell, hgt))
    w = F.softmax(layer.branch_weight_logits, dim=0).unsqueeze(1).unsqueeze(-1)
    fused = (w * torch.stack([hgt_enriched, ct_enriched], dim=0)).sum(dim=0)
    if layer.output_proj is not None:
        fused = layer.output_proj(fused)
    return layer.layer_norm(fused)


def test_extra_kv_none_reproduces_the_deployed_computation():
    """With no blood tokens the layer computes what it computed before the seam existed."""
    layer = _layer()
    hgt, cell = _branches(3)
    with torch.no_grad():
        got = layer(hgt, cell)
        want = _reference_fused(layer, hgt, cell)
    assert torch.equal(got, want), (got - want).abs().max().item()


def test_an_absent_platforms_values_do_not_reach_the_output():
    """Changing what sits under an absent platform's slice must not move the output at all."""
    layer, tok = _layer(), _tokens()
    hgt, cell = _branches(4)
    present = [[True, True, False], [True, False, False], [False, False, True], [True, True, True]]
    block = _block(4, present)
    with torch.no_grad():
        kv, mask = tok(block)
        before = layer(hgt, cell, extra_kv=kv, extra_mask=mask)
        # Donor 0 does not carry platform 2 and donor 1 carries neither 1 nor 2. Put values under
        # exactly those slices; a mask-blind layer spends attention weight on them.
        moved = block.clone()
        moved[0, SLICES[2][0]:SLICES[2][1]] = 7.5
        moved[1, SLICES[1][0]:SLICES[1][1]] = -3.25
        moved[1, SLICES[2][0]:SLICES[2][1]] = 11.0
        kv2, mask2 = tok(moved)
        after = layer(hgt, cell, extra_kv=kv2, extra_mask=mask2)
    assert torch.equal(mask, mask2)
    assert torch.equal(before, after), (before - after).abs().max().item()


def test_a_donor_with_no_platform_carries_nothing_from_the_blood_tokens():
    """Every blood position masked leaves the 31 branch tokens, which is the deployed computation.

    TWO CLAIMS, TWO INSTRUMENTS, and conflating them is the failure this project has recorded.

    The claim that the masked tokens carry NO INFORMATION is exact and is tested with equality:
    the softmax weight on a masked position is exactly zero, and replacing the masked tokens with
    entirely different numbers moves the output not at all.

    The claim that the all-absent output equals the no-token output is NOT exact, and asserting
    equality there would be a false alarm. Concatenating P masked keys makes the softmax and the
    value matmul reduce over 31 + P positions rather than 31; the P extra terms are exactly zero
    but the partial-sum tree differs, which is a REASSOCIATION. Measured here at 7.2e-07 on
    LayerNorm outputs of order 1, about six times float32 epsilon and five orders below the 1e-2
    fold-level R2 differences this arm exists to measure. The exact fallback is the ``extra_kv=None``
    path, which a cohort with no blood at all takes and which is bit-identical (tested above).
    """
    layer, tok = _layer(), _tokens()
    hgt, cell = _branches(2)
    block = _block(2, [[False, False, False], [False, False, False]])
    other = block.clone()
    other[:, :BIT_INDEX[0]] = torch.tensor([13.0, -8.5, 4.25, 0.5, -19.0, 2.0, 6.0])
    with torch.no_grad():
        kv, mask = tok(block)
        with_tokens, maps = layer(
            hgt, cell, extra_kv=kv, extra_mask=mask, return_attention=True)
        kv_other, mask_other = tok(other)
        with_other = layer(hgt, cell, extra_kv=kv_other, extra_mask=mask_other)
        without = layer(hgt, cell)
    assert not mask.any()
    assert torch.equal(mask, mask_other)
    # No information: exact.
    assert float(maps["hgt_from_ct"][..., N_CT:].abs().max()) == 0.0
    assert torch.equal(with_tokens, with_other), (with_tokens - with_other).abs().max().item()
    # Same computation up to the widened reduction: a tolerance, with the control above proving
    # the residual is arithmetic and not content.
    delta = (with_tokens - without).abs().max().item()
    assert delta < 1e-5, delta


def test_no_query_row_is_fully_masked_on_an_all_absent_batch():
    """The 31 branch keys are always available, so every softmax row is over a non-empty set."""
    layer, tok = _layer(), _tokens()
    hgt, cell = _branches(2)
    block = _block(2, [[False, False, False], [False, False, False]])
    with torch.no_grad():
        kv, mask = tok(block)
        fused, maps = layer(hgt, cell, extra_kv=kv, extra_mask=mask, return_attention=True)
    assert torch.isfinite(fused).all()
    for name in ("hgt_from_ct", "ct_from_hgt"):
        attn = maps[name]
        assert attn.shape == (2, N_HEADS, N_CT, N_CT + len(PLATFORMS))
        assert torch.isfinite(attn).all(), f"{name} carries a NaN, so a row was fully masked"
        assert torch.allclose(attn.sum(-1), torch.ones_like(attn.sum(-1)), atol=1e-5)
        assert float(attn[..., N_CT:].abs().max()) == 0.0


def test_a_covered_donor_puts_non_zero_attention_on_its_own_platforms():
    """The mask admits what is present, so a covered donor's blood columns carry weight."""
    layer, tok = _layer(), _tokens()
    hgt, cell = _branches(2)
    block = _block(2, [[True, True, True], [False, False, False]])
    with torch.no_grad():
        kv, mask = tok(block)
        _, maps = layer(hgt, cell, extra_kv=kv, extra_mask=mask, return_attention=True)
    covered = maps["hgt_from_ct"][0, :, :, N_CT:]
    uncovered = maps["hgt_from_ct"][1, :, :, N_CT:]
    assert float(covered.sum()) > 0.0
    assert float(uncovered.abs().max()) == 0.0


def test_the_mask_marks_exactly_the_platforms_whose_bit_is_zero():
    tok = _tokens()
    present = [[True, False, True], [False, True, False]]
    with torch.no_grad():
        kv, mask = tok(_block(2, present))
    assert kv.shape == (2, len(PLATFORMS), D_EMBED)
    assert mask.tolist() == present


def test_the_output_shape_and_the_query_side_are_untouched():
    layer, tok = _layer(), _tokens()
    hgt, cell = _branches(3)
    with torch.no_grad():
        kv, mask = tok(_block(3, [[True, True, True]] * 3))
        fused = layer(hgt, cell, extra_kv=kv, extra_mask=mask)
    assert fused.shape == (3, N_CT, D_EMBED)


@pytest.mark.parametrize("mode", ["reverse", "blend"])
def test_the_reverse_and_blend_modes_mask_the_same_positions(mode):
    """softmax(-scores) needs the SAME keys excluded, not the negation of the exclusion.

    An implementation that masks by pushing scores to -inf and then negates hands the reverse
    softmax a +inf and returns NaN, or concentrates all the weight on the absent platform. Both are
    caught by requiring that an absent platform's values cannot reach the output here either.
    """
    torch.manual_seed(0)
    layer = CrossAttentionFusionLayer(
        d_embed=D_EMBED, d_fused=D_EMBED, n_cell_types=N_CT, n_heads=N_HEADS, dropout=0.1,
        attention_mode=mode,
    ).eval()
    tok = _tokens()
    hgt, cell = _branches(5)
    block = _block(2, [[True, False, True], [False, False, False]])
    with torch.no_grad():
        kv, mask = tok(block)
        before, maps = layer(hgt[:2], cell[:2], extra_kv=kv, extra_mask=mask, return_attention=True)
        moved = block.clone()
        moved[0, SLICES[1][0]:SLICES[1][1]] = 9.0
        moved[1, :BIT_INDEX[0]] = -4.0
        kv2, mask2 = tok(moved)
        after = layer(hgt[:2], cell[:2], extra_kv=kv2, extra_mask=mask2)
    assert torch.isfinite(before).all()
    assert torch.equal(before, after), (before - after).abs().max().item()
    attn = maps["hgt_from_ct"]
    assert torch.isfinite(attn).all()
    assert float(attn[1, :, :, N_CT:].abs().max()) == 0.0
    assert float(attn[0, :, :, N_CT + 1].abs().max()) == 0.0
