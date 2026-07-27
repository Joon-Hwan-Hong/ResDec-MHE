"""The attribution wrappers must not ask the encoder for attention weights.

``PathologyStratifiedAttention``'s SDPA path derives ``attention_weights`` in a
SECOND einsum plus softmax under ``no_grad``, because SDPA returns no weights.
That block runs whenever the caller asks for weights, and the eval-mode default
asks for them. Both Captum wrappers read ``enc_out["attended"]`` and the head's
``prediction`` and nothing else, so on the attribution path those kernels
produce a tensor that is discarded. At batch size 1, where the path is
kernel-launch bound and one donor costs 521 forward/backward passes, that is
pure launch overhead.

Two properties are pinned here, and they are different in kind:

  * WIRING: each wrapper reaches the encoder with ``return_attention_weights``
    explicitly False. A stub encoder records the flag, so the test sees the
    call the real encoder would receive rather than re-deriving it.
  * INERTNESS: skipping the block changes nothing that is read. ``attended``
    is BIT-IDENTICAL, on CPU with ``torch.equal``, between the two flag values
    on a real encoder. CPU is the only place this can be shown: ``scatter_add_``
    in the HGT forward is non-deterministic on CUDA, so two GPU runs of
    UNCHANGED code already differ and no GPU comparison could establish
    bit-equality for any change, correct or not.

The opt-out is per call site rather than a flipped shared default, because the
weights have real consumers: ``run_attention_attribution.py`` attributes them,
``extract_pathology_attention.py`` writes them to disk, and
``resdec_lightning_module`` feeds them to an entropy regularizer. A default
flip would silently empty those.
"""
from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
    _ChunkedEncoderCompositeWrapper,
    _ResDecCompositeWrapper,
)
from src.data.constants import N_CELL_TYPES, N_REGIONS
from src.models.full_model import build_model_from_config
from tests.conftest import WORKTREE_ROOT, _build_canonical_batch

_G = 4  # gene dim


class _FlagRecordingEncoder(torch.nn.Module):
    """Records the ``return_attention_weights`` each entry point was called with.

    ``None`` is recorded when the caller passed nothing, which is what the
    encoder reads as "apply the eval-mode default", so an absent argument and an
    explicit opt-out stay distinguishable.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cached_flags: list[bool | None] = []
        self.encoder_only_flags: list[bool | None] = []

    def compute_cell_emb_only(self, batch: dict) -> torch.Tensor:
        return torch.zeros(int(batch["cell_offsets"].shape[0]), 2)

    @staticmethod
    def _attend(region_pseudobulk: torch.Tensor) -> dict:
        n = int(region_pseudobulk.shape[0])
        return {
            "attended": region_pseudobulk.reshape(n, -1),
            "attention_weights": None,
        }

    def forward_with_cached_cell_emb(
        self, batch: dict, cell_emb: torch.Tensor,
        return_attention_weights: bool | None = None, **_kwargs,
    ) -> dict:
        self.cached_flags.append(return_attention_weights)
        return self._attend(batch["region_pseudobulk"])

    def forward_encoder_only(
        self, return_attention_weights: bool | None = None, **kwargs,
    ) -> dict:
        self.encoder_only_flags.append(return_attention_weights)
        return self._attend(kwargs["region_pseudobulk"])


class _SumHead(torch.nn.Module):
    def forward(self, z: torch.Tensor, metadata: torch.Tensor) -> dict:
        return {"prediction": z.sum(dim=1)}


class _StubLitModule(torch.nn.Module):
    """The three attributes the wrappers read off a ``ResDecLightningModule``."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FlagRecordingEncoder()
        self.head = _SumHead()
        self._d_metadata = 5


def _stub_batch(n: int, *, single_slot: bool) -> dict:
    """A wrapper-shaped batch. ``single_slot`` puts every row in one region slot."""
    cell_offsets = torch.zeros(n, N_CELL_TYPES + 1, dtype=torch.long)
    batch = {
        "pseudobulk": torch.randn(n, N_CELL_TYPES, _G),
        "cell_data": torch.randn(n, 3),
        "cell_offsets": cell_offsets,
        "pathology": torch.randn(n, 3),
        "cell_type_mask": torch.ones(n, N_CELL_TYPES, dtype=torch.bool),
    }
    if single_slot:
        region_mask = torch.zeros(n, N_REGIONS, dtype=torch.bool)
        region_mask[:, 1] = True
        batch["region_mask"] = region_mask
    return batch


def test_composite_wrapper_opts_out_of_attention_weights():
    """The named defect: the wrapper leaves the eval-mode default in place."""
    batch = _stub_batch(3, single_slot=False)
    wrapper = _ResDecCompositeWrapper(_StubLitModule())
    wrapper.set_fixed_inputs(batch)

    wrapper(batch["pseudobulk"])

    assert wrapper.lit_module.encoder.cached_flags == [False], (
        "the IG / GradientSHAP / SmoothGrad wrapper must reach the encoder with "
        "return_attention_weights=False; it reads only enc_out['attended'], so "
        "any other value pays for a softmax whose result it discards"
    )


def test_chunked_wrapper_opts_out_of_attention_weights():
    """The SEA-AD chunked encoder path, once per donor chunk per forward."""
    chunks = [_stub_batch(2, single_slot=True), _stub_batch(2, single_slot=True)]
    wrapper = _ChunkedEncoderCompositeWrapper(
        _StubLitModule(), chunks, region="DFC",
    )

    wrapper(torch.cat([c["pseudobulk"] for c in chunks], dim=0))

    assert wrapper.lit_module.encoder.encoder_only_flags == [False, False], (
        "the chunked SEA-AD wrapper must reach the encoder with "
        "return_attention_weights=False on every donor chunk"
    )


@pytest.fixture(scope="module")
def real_encoder():
    cfg = OmegaConf.load(WORKTREE_ROOT / "configs" / "default.yaml")
    OmegaConf.set_struct(cfg.model, False)
    cfg.model.n_genes = 64
    cfg.model.n_cell_types = 31
    cfg.model.d_embed = 32
    cfg.model.d_fused = 32
    if "set_transformer" in cfg.model:
        cfg.model.set_transformer.n_inducing_points = 8
        cfg.model.set_transformer.n_isab_layers = 1
    if "hgt" in cfg.model:
        cfg.model.hgt.n_layers = 1
    return build_model_from_config(cfg.model).eval()


def _real_batch(encoder) -> dict:
    return _build_canonical_batch(
        batch_size=2,
        n_genes=encoder.n_genes,
        cells_per_ct=3,
        edges_per_subj=8,
        device=next(encoder.parameters()).device,
        seed=0,
    )


def test_skipping_the_weights_leaves_attended_bit_identical_cached(real_encoder):
    """CPU bit-identity for ``forward_with_cached_cell_emb``, the wrapper's entry point."""
    batch = _real_batch(real_encoder)
    with torch.no_grad():
        cell_emb = real_encoder.compute_cell_emb_only(batch)
        torch.manual_seed(123)
        with_weights = real_encoder.forward_with_cached_cell_emb(batch, cell_emb)
        torch.manual_seed(123)
        without = real_encoder.forward_with_cached_cell_emb(
            batch, cell_emb, return_attention_weights=False,
        )

    assert with_weights["attention_weights"] is not None
    assert without["attention_weights"] is None
    assert torch.equal(with_weights["attended"], without["attended"])
    assert torch.equal(with_weights["mean"], without["mean"])


def test_skipping_the_weights_leaves_attended_bit_identical_encoder_only(real_encoder):
    """CPU bit-identity for ``forward_encoder_only``, the chunked wrapper's entry point."""
    batch = _real_batch(real_encoder)
    kwargs = {
        "region_pseudobulk": batch["region_pseudobulk"],
        "region_mask": batch["region_mask"],
        "ccc_edge_index": batch["ccc_edge_index"],
        "ccc_edge_type": batch["ccc_edge_type"],
        "ccc_edge_attr": batch["ccc_edge_attr"],
        "cell_type_mask": batch["cell_type_mask"],
        "cell_data": batch["cell_data"],
        "cell_offsets": batch["cell_offsets"],
        "pathology": batch["pathology"],
    }
    with torch.no_grad():
        with_weights = real_encoder.forward_encoder_only(**kwargs)
        without = real_encoder.forward_encoder_only(
            **kwargs, return_attention_weights=False,
        )

    assert with_weights["attention_weights"] is not None
    assert without["attention_weights"] is None
    assert torch.equal(with_weights["attended"], without["attended"])


def test_the_eval_mode_default_still_returns_weights(real_encoder):
    """The consumers that DO read the weights are reached through the same default.

    ``run_attention_attribution.py``, the extract scripts and validation all call
    these entry points without the argument, so an opt-out that leaked into the
    default would empty their artifacts.
    """
    batch = _real_batch(real_encoder)
    with torch.no_grad():
        cell_emb = real_encoder.compute_cell_emb_only(batch)
        out = real_encoder.forward_with_cached_cell_emb(batch, cell_emb)

    weights = out["attention_weights"]
    assert weights is not None
    assert weights.shape[0] == 2
    assert weights.shape[2] == real_encoder.n_cell_types
