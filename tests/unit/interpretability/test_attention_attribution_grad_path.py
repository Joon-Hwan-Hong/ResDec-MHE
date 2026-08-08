"""The autograd arrangement, the write guards and the region cache of the
AttnLRP / GMAR / GAF attention-attribution producer.

The load-bearing test here is
:func:`test_grad_a_is_bit_identical_with_the_encoder_out_of_the_graph`: the producer
runs the encoder branches under ``torch.no_grad`` and enters ``enable_grad`` only for
the pathology-attention call and the head, and the claim that licenses that is that the
backward path of ``d prediction / d A`` never traverses the encoder. Exact equality
(``torch.equal``) against the encoder-in-graph arrangement is what proves it, so the
comparison is made on a REAL ``CognitiveResilienceModel`` (small dims, CPU) rather than
on a stub whose graph would not have the encoder in it either way.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE
from src.models.full_model import build_model_from_config
from tests.conftest import WORKTREE_ROOT, _build_canonical_batch

from tests.support.driver_args import args_for
from scripts.resdec_mhe.interpretability import (
    run_attention_attribution as mod,
)


@pytest.fixture(scope="module")
def encoder():
    """A real encoder at CPU-sized dims, otherwise the canonical architecture."""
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


class _RealEncoderModel:
    """The ``model`` surface the producer uses: a real encoder and a scalar head."""

    _d_metadata = 8

    def __init__(self, encoder) -> None:
        self.encoder = encoder
        torch.manual_seed(0)
        self._head = torch.nn.Linear(encoder.pathology_attention.d_fused, 1).eval()

    def head(self, z, metadata):
        return {"prediction": self._head(z).squeeze(-1)}


def _encoder_kwargs(batch: dict) -> dict:
    return {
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


@pytest.fixture(scope="module")
def real_case(encoder):
    """A real model plus one real batch, with the in-graph attention path enabled."""
    model = _RealEncoderModel(encoder)
    batch = _build_canonical_batch(
        batch_size=3, n_genes=encoder.n_genes, cells_per_ct=3,
        edges_per_subj=8, device=torch.device("cpu"), seed=0,
    )
    encoder.pathology_attention.compute_attention_with_grad = True
    return model, _encoder_kwargs(batch)


def _grad_a_with_encoder_in_graph(model, kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    """``A`` and ``d prediction / d A`` with the WHOLE encoder inside the graph.

    The arrangement the producer replaced: one ``enable_grad`` region spanning the
    encoder branches, the attention and the head.
    """
    with torch.enable_grad():
        enc_out = model.encoder.forward_encoder_only(**kwargs)
        attended = enc_out["attended"]
        A = enc_out["attention_weights"]
        metadata = torch.zeros(
            attended.shape[0], model._d_metadata,
            device=attended.device, dtype=attended.dtype,
        )
        scalar = model.head(attended, metadata)["prediction"].sum()
    grad_A = torch.autograd.grad(scalar, A)[0]
    return A.detach(), grad_A.detach()


def test_grad_a_is_bit_identical_with_the_encoder_out_of_the_graph(real_case):
    """Detaching the encoder leaves ``A`` and ``grad_A`` EXACTLY unchanged."""
    model, kwargs = real_case
    A_ref, grad_ref = _grad_a_with_encoder_in_graph(model, kwargs)
    A_new, grad_new, _ = mod.attention_forward_backward(model, kwargs)

    assert torch.equal(A_ref, A_new)
    assert torch.equal(grad_ref, grad_new)
    assert torch.isfinite(grad_new).all()
    assert grad_new.abs().sum() > 0


def test_encoder_branches_run_under_no_grad(real_case, monkeypatch):
    """The encoder entry point is called with grad DISABLED, and its output is detached."""
    model, kwargs = real_case
    seen: dict[str, object] = {}
    real = model.encoder.forward_fusion_only

    def _spy(**inner):
        seen["grad_enabled"] = torch.is_grad_enabled()
        out = real(**inner)
        seen["fused_requires_grad"] = bool(out["fused"].requires_grad)
        return out

    monkeypatch.setattr(model.encoder, "forward_fusion_only", _spy)
    _, grad_A, _ = mod.attention_forward_backward(model, kwargs)

    assert seen["grad_enabled"] is False
    assert seen["fused_requires_grad"] is False
    assert grad_A.abs().sum() > 0


def _expected_scores(model, kwargs) -> torch.Tensor:
    """The attention scores, recomputed from the module's own projections.

    An independent oracle for the captured softmax input. Softmax is shift
    invariant, so ``softmax(scores) == A`` alone would also hold for ``log A`` and
    for any other per-head shift, while AttnLRP's rule is NOT shift invariant: the
    absolute scale of the softmax input is what it multiplies the relevance by. The
    scores therefore have to be pinned to the arithmetic, not to their softmax.
    """
    pa = model.encoder.pathology_attention
    with torch.no_grad():
        branches = model.encoder.forward_fusion_only(**kwargs)
        fused, path_emb = branches["fused"], branches["path_emb"]
        B, C, _ = fused.shape
        query = pa.query_generator(path_emb).view(B, pa.n_heads, 1, pa.d_head)
        keys = pa.key_proj(fused).view(B, C, pa.n_heads, pa.d_head).permute(0, 2, 1, 3)
        bias = pa.pathology_bias(
            torch.cat([path_emb.unsqueeze(1).expand(-1, C, -1), fused], dim=-1)
        )
        scores = torch.einsum("bhqd,bhkd->bhqk", query, keys) / (pa.d_head ** 0.5)
        scores = (scores + bias.permute(0, 2, 1).unsqueeze(2)).squeeze(2)
        mask = kwargs["cell_type_mask"]
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
    return scores


def test_scores_are_the_softmax_input_of_the_canonical_branch(real_case):
    """The captured scores ARE the module's softmax input, not a shifted gauge of it."""
    model, kwargs = real_case
    A, _, scores = mod.attention_forward_backward(model, kwargs)

    assert scores.shape == A.shape
    assert torch.allclose(scores, _expected_scores(model, kwargs), atol=1e-6)
    finite = torch.isfinite(scores)
    assert finite.any()
    recovered = F.softmax(torch.where(finite, scores, torch.full_like(scores, -1e30)), dim=-1)
    assert torch.allclose(recovered, A, atol=1e-6)


def test_softmax_capture_refuses_more_than_one_call():
    """The capture is scoped to ONE attention forward; a wider scope is refused rather
    than silently handing back whichever softmax input came first."""
    x = torch.randn(2, 3, 4)
    with mod._SoftmaxInputCapture() as capture:
        F.softmax(x, dim=-1)
        F.softmax(x * 2.0, dim=-1)
    with pytest.raises(RuntimeError, match="exactly one softmax call"):
        capture.only()

    with mod._SoftmaxInputCapture() as single:
        F.softmax(x, dim=-1)
    assert torch.equal(single.only(), x)


def test_no_instance_level_forward_override(real_case):
    """The producer uses the module's OWN forward, not a per-instance replacement."""
    model, _ = real_case
    pa = model.encoder.pathology_attention
    assert "forward" not in vars(pa)
    assert not hasattr(mod, "_patch_pathology_attention_for_grad")


def test_refuses_the_fast_path_module(real_case):
    """With the in-graph flag off, the producer refuses rather than differentiating a
    tensor the fast path re-derives under ``no_grad``."""
    model, kwargs = real_case
    pa = model.encoder.pathology_attention
    pa.compute_attention_with_grad = False
    try:
        with pytest.raises(ValueError, match="compute_attention_with_grad"):
            mod.attention_forward_backward(model, kwargs)
    finally:
        pa.compute_attention_with_grad = True


def test_forward_fusion_only_composes_into_forward_encoder_only(real_case):
    """``forward_encoder_only`` is exactly its fusion prefix followed by attention."""
    model, kwargs = real_case
    with torch.no_grad():
        enc_out = model.encoder.forward_encoder_only(**kwargs)
        branches = model.encoder.forward_fusion_only(**kwargs)
        attended, weights = model.encoder.pathology_attention(
            branches["fused"], branches["path_emb"],
            cell_type_mask=kwargs["cell_type_mask"],
            return_attention_weights=True,
        )
    assert torch.equal(enc_out["attended"], attended)
    assert torch.equal(enc_out["attention_weights"], weights)


# --------------------------------------------------------------------------- #
# Deployed-tree write guards
# --------------------------------------------------------------------------- #
def _main_args(out_dir: Path, **overrides) -> argparse.Namespace:
    base = {
        "config": Path("configs/resdec_mhe/canonical.yaml"),
        "pred_root": Path("outputs/canonical/p5_canonical_seed42"),
        "splits_path": Path("outputs/splits.json"),
        "out_dir": out_dir,
        "n_folds": 1,
        "top_k": 5,
        "metadata_path": None,
        "precomputed_dir": None,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    # PINS THE UN-CHUNKED WHOLE-ROSTER PATH. `seaad_encoder_chunk` is the ONLY dest this
    # driver's parser supplies that this fixture omitted; deriving without it would switch
    # any seaad case onto the chunked encoder rather than the path these tests have run.
    base.setdefault("seaad_encoder_chunk", None)
    base.update(overrides)
    # DERIVED from the driver's own parser. `_argv` supplies only the two arguments the
    # parser marks REQUIRED; the dict above overrides both with the fixture's own values.
    return args_for(mod, _argv=["--pred-root", "x", "--out-dir", "y"], **base)


def test_main_refuses_a_write_into_the_deployed_tree(tmp_path, monkeypatch):
    """A direct child of outputs/canonical/interpretability is refused, and not created."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "outputs" / "canonical" / "interpretability" / "attention_attribution"
    with pytest.raises(ValueError, match="canonical"):
        mod.main(_main_args(out_dir))
    assert not out_dir.exists()


def test_main_allows_the_deployed_tree_when_asked(tmp_path, monkeypatch):
    """The escape hatch reaches the same directory the refusal names."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "outputs" / "canonical" / "interpretability" / "attention_attribution"
    monkeypatch.setattr(mod, "attribute_one_fold", _stub_fold)
    assert mod.main(_main_args(out_dir, allow_canonical_overwrite=True)) == 0
    assert (out_dir / "per_subject_attribution.npz").exists()


def _stub_fold(args, fold, device, seaad_cache=None):
    import numpy as np
    n, c = 2, 31
    return {
        "subject_ids": np.array([f"s{fold}_{i}" for i in range(n)], dtype=object),
        "fold": np.full(n, fold, dtype=np.int32),
        **{
            k: np.zeros((n, c), dtype=np.float32)
            for k in ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")
        },
    }


def test_main_refuses_to_clobber_its_own_outputs(tmp_path, monkeypatch):
    """An out-dir already holding this producer's npz is refused without the flag."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    (out_dir / "per_subject_attribution.npz").write_bytes(b"")
    monkeypatch.setattr(mod, "attribute_one_fold", _stub_fold)
    with pytest.raises(FileExistsError, match="per_subject_attribution.npz"):
        mod.main(_main_args(out_dir))
    assert mod.main(_main_args(out_dir, allow_overwrite=True)) == 0


def test_main_refuses_an_existing_summary(tmp_path, monkeypatch):
    """The summary counts as an artifact of this producer too."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    (out_dir / "attention_attribution_summary.json").write_text("{}")
    monkeypatch.setattr(mod, "attribute_one_fold", _stub_fold)
    with pytest.raises(FileExistsError, match="attention_attribution_summary.json"):
        mod.main(_main_args(out_dir))
