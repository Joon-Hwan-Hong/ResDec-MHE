"""The blood block reaching the encoder, on both forward paths, and refusing to be dropped.

WHY THE GUARD IS THE POINT OF THIS FILE. Scoring, occlusion and re-inference all run the encoder
through ``forward_with_cached_cell_emb`` rather than ``forward``. If that path quietly computed
without the tokens whenever the block was absent from the batch, a checkpoint trained with blood
inside its attention would be read by a model that does not have it, and the number produced would
belong to neither arm. So a token-built model with no block raises, on every path.
"""
from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from src.models.full_model import build_model_from_config
from tests.conftest import WORKTREE_ROOT, _build_canonical_batch

SLICES = ((0, 1), (1, 2), (2, 3))
BIT_INDEX = (3, 4, 5)
PLATFORMS = ("metabolon", "baker", "somascan")
BLOCK_WIDTH = 6


def _cfg(with_tokens: bool):
    cfg = OmegaConf.load(WORKTREE_ROOT / "configs" / "default.yaml")
    OmegaConf.set_struct(cfg.model, False)
    cfg.model.n_genes = 64
    cfg.model.n_cell_types = 31
    cfg.model.d_embed = 32
    cfg.model.d_fused = 32
    cfg.model.set_transformer.n_inducing_points = 8
    cfg.model.set_transformer.n_isab_layers = 1
    cfg.model.hgt.n_layers = 1
    if with_tokens:
        cfg.model.blood_tokens = OmegaConf.create({"enabled": True})
    return cfg


def _model(with_tokens: bool):
    cfg = _cfg(with_tokens)
    layout = None
    if with_tokens:
        from src.data.serum_film import BloodTokenLayout
        layout = BloodTokenLayout(
            platforms=PLATFORMS, slices=SLICES, bit_index=BIT_INDEX, width=BLOCK_WIDTH)
    torch.manual_seed(0)
    return build_model_from_config(cfg.model, blood_token_layout=layout).eval()


@pytest.fixture(scope="module")
def batch():
    return _build_canonical_batch(batch_size=2, n_genes=64, cells_per_ct=3, edges_per_subj=8, seed=0)


def _kwargs(batch: dict) -> dict:
    return {k: batch[k] for k in (
        "region_pseudobulk", "region_mask", "ccc_edge_index", "ccc_edge_type", "ccc_edge_attr",
        "cell_type_mask", "cell_data", "cell_offsets", "pathology", "cognition")}


def _block(present: list[list[bool]]) -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    block = torch.zeros(len(present), BLOCK_WIDTH)
    for i, row in enumerate(present):
        for p, ok in enumerate(row):
            s, e = SLICES[p]
            if ok:
                block[i, s:e] = torch.randn(e - s, generator=g)
            else:
                block[i, BIT_INDEX[p]] = 1.0
    return block


def test_a_token_model_refuses_to_run_forward_without_the_block(batch):
    model = _model(with_tokens=True)
    with pytest.raises(ValueError, match="blood"):
        with torch.no_grad():
            model(**_kwargs(batch))


def test_a_token_model_refuses_the_cached_path_without_the_block(batch):
    model = _model(with_tokens=True)
    with torch.no_grad():
        cell_emb = model.compute_cell_emb_only(batch)
        with pytest.raises(ValueError, match="blood"):
            model.forward_with_cached_cell_emb(dict(batch), cell_emb)


def test_a_model_without_tokens_refuses_a_block_it_cannot_use(batch):
    model = _model(with_tokens=False)
    with pytest.raises(ValueError, match="blood"):
        with torch.no_grad():
            model(**_kwargs(batch), blood_block=_block([[True] * 3] * 2))


def test_a_block_of_the_wrong_width_is_refused(batch):
    """d_metadata larger than 8 plus the block width would hand over columns no slice reads."""
    model = _model(with_tokens=True)
    wide = torch.zeros(2, BLOCK_WIDTH + 2)
    with pytest.raises(ValueError, match="wide"):
        with torch.no_grad():
            model(**_kwargs(batch), blood_block=wide)


def test_the_two_forward_paths_agree_with_the_block(batch):
    model = _model(with_tokens=True)
    block = _block([[True, False, True], [False, False, False]])
    with torch.no_grad():
        a = model(**_kwargs(batch), blood_block=block)
        cell_emb = model.compute_cell_emb_only(batch)
        b = model.forward_with_cached_cell_emb({**batch, "blood_block": block}, cell_emb)
    assert torch.equal(a["attended"], b["attended"])


def test_an_all_absent_batch_carries_nothing_from_the_blood_tokens(batch):
    """A donor with no assay is read by the computation that exists today, to reduction noise.

    The no-information half is exact and is asserted as such: replacing the masked block with
    completely different numbers moves the attended vector not at all. The equality with the
    token-free model is NOT exact, because the softmax and value matmul now reduce over 31 + P
    positions instead of 31 and the extra terms, though exactly zero, change the partial-sum tree.
    Measured 6.0e-08 on the attended vector here. The exact fallback for a cohort with no blood at
    all is a model built without tokens, which is the transport path and is untouched.
    """
    tokened = _model(with_tokens=True)
    plain = _model(with_tokens=False)
    plain.load_state_dict(
        {k: v for k, v in tokened.state_dict().items() if not k.startswith("blood_tokens.")},
        strict=True,
    )
    block = _block([[False] * 3] * 2)
    other = block.clone()
    other[:, :BIT_INDEX[0]] = torch.tensor([21.0, -13.0, 6.5])
    with torch.no_grad():
        got = tokened(**_kwargs(batch), blood_block=block)["attended"]
        got_other = tokened(**_kwargs(batch), blood_block=other)["attended"]
        want = plain(**_kwargs(batch))["attended"]
    assert torch.equal(got, got_other), (got - got_other).abs().max().item()
    delta = (got - want).abs().max().item()
    assert delta < 1e-5, delta


def test_the_blood_tokens_add_only_the_priced_parameters():
    """5 platforms at one component each would be 5 x (64 + 64) + 5 x 64; here it is the same shape."""
    tokened = _model(with_tokens=True)
    plain = _model(with_tokens=False)
    extra = sum(p.numel() for p in tokened.blood_tokens.parameters())
    d = tokened.d_embed
    assert extra == sum((stop - start) * d + d for start, stop in SLICES) + len(PLATFORMS) * d
    assert (sum(p.numel() for p in tokened.parameters())
            - sum(p.numel() for p in plain.parameters()) == extra)
