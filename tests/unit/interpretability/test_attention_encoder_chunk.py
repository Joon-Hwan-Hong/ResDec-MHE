"""The SEA-AD encoder donor-chunk lever on the attention-attribution producer.

The producer's seam has two halves and only ONE of them is splittable. The encoder
branches run under ``torch.no_grad`` and the gradient's backward path never enters
them, so the roster's encoding can be computed one donor-chunk at a time and
concatenated. The attention call and the head call cannot: ``NPTStage`` attends over
the BATCH axis, so a donor's output depends on which donors are co-batched with it and
re-chunking that would change the attributed function rather than its memory profile.

These tests pin both halves. The load-bearing one is
:func:`test_chunked_and_unchunked_agree_on_a_real_encoder`, which runs a REAL encoder
on a real batch and its own exact donor-chunk decomposition, because a stub's
concatenation would agree whatever the chunking did to the CCC edges or the cell
offsets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from src.data.constants import N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX
from src.models.full_model import build_model_from_config
from tests.conftest import WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (
    run_attention_attribution as mod,
)


# --------------------------------------------------------------------------- #
# A real batch and its EXACT donor-chunk decomposition
# --------------------------------------------------------------------------- #
def _donor_parts(n_donors: int, n_genes: int, edges_per_donor: int,
                 seed: int = 0) -> list[dict]:
    """Per-donor primitives, so a roster batch and its chunks share one source.

    ``cells_per_ct`` VARIES across donors on purpose: ``CellTransformer`` pads to each
    batch's own maximum cell count, so a chunked forward pads differently from the
    whole-roster one, and a fixture with a uniform count would hide that.

    CCC edge endpoints are drawn in the per-donor node range ``[0, N_CELL_TYPES)``.
    The batch-relative ``N_CELL_TYPES * row`` offset is applied at ASSEMBLY time by
    :func:`_assemble`, which is what the real collate does and what makes a chunk's
    edges a faithful re-indexing rather than a slice of someone else's numbering.
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    parts = []
    for i in range(n_donors):
        cells_per_ct = 2 + (i % 3)
        parts.append({
            "pseudobulk": torch.randn(N_CELL_TYPES, n_genes, generator=rng),
            "cells_per_ct": cells_per_ct,
            "cell_data": torch.randn(
                cells_per_ct * N_CELL_TYPES, n_genes, generator=rng,
            ),
            "edge_index": torch.randint(
                0, N_CELL_TYPES, (2, edges_per_donor), generator=rng,
            ),
            "edge_type": torch.randint(0, 5, (edges_per_donor,), generator=rng),
            "edge_attr": torch.rand(edges_per_donor, 1, generator=rng),
            "pathology": torch.randn(3, generator=rng),
            "subject_id": f"donor_{i:03d}",
        })
    return parts


def _assemble(parts: list[dict]) -> dict:
    """One batch over ``parts``, with batch-relative cell offsets and CCC node ids."""
    n = len(parts)
    region_pseudobulk = torch.zeros(
        n, N_REGIONS, N_CELL_TYPES, parts[0]["pseudobulk"].shape[-1],
    )
    region_mask = torch.zeros(n, N_REGIONS, dtype=torch.bool)
    edge_index, edge_type, edge_attr = [], [], []
    cell_data, cell_offsets = [], []
    running = 0
    for row, part in enumerate(parts):
        region_pseudobulk[row, PFC_REGION_IDX] = part["pseudobulk"]
        region_mask[row, PFC_REGION_IDX] = True
        edge_index.append(part["edge_index"] + N_CELL_TYPES * row)
        edge_type.append(part["edge_type"])
        edge_attr.append(part["edge_attr"])
        cell_data.append(part["cell_data"])
        cell_offsets.append(
            running + torch.arange(
                0, part["cells_per_ct"] * N_CELL_TYPES + 1, part["cells_per_ct"],
                dtype=torch.long,
            )
        )
        running += part["cell_data"].shape[0]
    return {
        "subject_ids": [p["subject_id"] for p in parts],
        "pseudobulk": region_pseudobulk[:, PFC_REGION_IDX],
        "region_pseudobulk": region_pseudobulk,
        "region_mask": region_mask,
        "ccc_edge_index": torch.cat(edge_index, dim=1),
        "ccc_edge_type": torch.cat(edge_type),
        "ccc_edge_attr": torch.cat(edge_attr, dim=0),
        "cell_type_mask": torch.ones(n, N_CELL_TYPES, dtype=torch.bool),
        "cell_data": torch.cat(cell_data, dim=0),
        "cell_offsets": torch.stack(cell_offsets, dim=0),
        "pathology": torch.stack([p["pathology"] for p in parts], dim=0),
    }


@pytest.fixture(scope="module")
def real_model():
    """A real encoder at CPU-sized dims, otherwise the canonical architecture."""
    cfg = OmegaConf.load(WORKTREE_ROOT / "configs" / "default.yaml")
    OmegaConf.set_struct(cfg.model, False)
    cfg.model.n_genes = 48
    cfg.model.n_cell_types = N_CELL_TYPES
    cfg.model.d_embed = 32
    cfg.model.d_fused = 32
    if "set_transformer" in cfg.model:
        cfg.model.set_transformer.n_inducing_points = 8
        cfg.model.set_transformer.n_isab_layers = 1
    if "hgt" in cfg.model:
        cfg.model.hgt.n_layers = 1
    encoder = build_model_from_config(cfg.model).eval()
    encoder.pathology_attention.compute_attention_with_grad = True

    class _Model:
        _d_metadata = 8

        def __init__(self) -> None:
            self.encoder = encoder
            torch.manual_seed(0)
            self._head = torch.nn.Linear(
                encoder.pathology_attention.d_fused, 1,
            ).eval()

        def head(self, z, metadata):
            return {"prediction": self._head(z).squeeze(-1)}

    return _Model()


# --------------------------------------------------------------------------- #
# The measurement: chunked == unchunked, through a real encoder
# --------------------------------------------------------------------------- #
_CHUNK_TOL = 1e-6


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_chunked_and_unchunked_agree_on_a_real_encoder(real_model, chunk_size):
    """Encoding per donor-chunk reproduces the whole-roster attribution.

    Tolerance rather than equality, and the reason is arithmetic, not sloppiness:
    ``CellTransformer`` pads to each batch's own maximum cell count and the batched
    einsums reduce in a batch-size-dependent order, so the two are the same
    mathematics evaluated in a different order.
    """
    parts = _donor_parts(n_donors=6, n_genes=48, edges_per_donor=12)
    device = torch.device("cpu")

    whole = mod._encoder_kwargs(_assemble(parts), device)
    A_ref, grad_ref, scores_ref = mod.attention_forward_backward(real_model, whole)

    chunks = [
        _assemble(parts[i:i + chunk_size])
        for i in range(0, len(parts), chunk_size)
    ]
    A, grad, scores = mod.attention_forward_backward(
        real_model, mod._encoder_inputs(chunks, device),
    )

    assert A.shape == A_ref.shape
    assert torch.allclose(A, A_ref, atol=_CHUNK_TOL, rtol=_CHUNK_TOL)
    assert torch.allclose(grad, grad_ref, atol=_CHUNK_TOL, rtol=_CHUNK_TOL)
    assert torch.allclose(scores, scores_ref, atol=_CHUNK_TOL, rtol=_CHUNK_TOL)

    # The estimand the summary actually ranks: per-CT mean over donors and heads.
    for name in ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf"):
        got = np.stack([
            mod._per_subject_attribution(
                A[b].numpy(), grad[b].numpy(), scores[b].numpy(),
            )[name]
            for b in range(A.shape[0])
        ]).mean(axis=0)
        ref = np.stack([
            mod._per_subject_attribution(
                A_ref[b].numpy(), grad_ref[b].numpy(), scores_ref[b].numpy(),
            )[name]
            for b in range(A_ref.shape[0])
        ]).mean(axis=0)
        assert np.array_equal(np.argsort(-got, kind="stable"),
                              np.argsort(-ref, kind="stable")), name


def test_one_chunk_is_the_whole_roster_call_unchanged(real_model):
    """A single-batch group takes the mapping path, with no concatenation at all."""
    parts = _donor_parts(n_donors=4, n_genes=48, edges_per_donor=10)
    batch = _assemble(parts)
    device = torch.device("cpu")

    inputs = mod._encoder_inputs([batch], device)
    assert isinstance(inputs, dict)

    A_ref, grad_ref, _ = mod.attention_forward_backward(
        real_model, mod._encoder_kwargs(batch, device),
    )
    A, grad, _ = mod.attention_forward_backward(real_model, inputs)
    assert torch.equal(A, A_ref)
    assert torch.equal(grad, grad_ref)


def test_chunk_row_order_is_the_roster_order(real_model):
    """Chunk concatenation preserves donor order: row b is donor b, chunked or not."""
    parts = _donor_parts(n_donors=5, n_genes=48, edges_per_donor=10)
    device = torch.device("cpu")
    A_ref, _, _ = mod.attention_forward_backward(
        real_model, mod._encoder_kwargs(_assemble(parts), device),
    )
    # Reversing the donor order must move every row, so an order-blind comparison
    # cannot be what the forward test above is passing on.
    A_rev, _, _ = mod.attention_forward_backward(
        real_model, mod._encoder_kwargs(_assemble(parts[::-1]), device),
    )
    assert torch.allclose(A_rev.flip(0), A_ref, atol=_CHUNK_TOL, rtol=_CHUNK_TOL)

    chunks = [_assemble(parts[i:i + 2]) for i in range(0, len(parts), 2)]
    A, _, _ = mod.attention_forward_backward(
        real_model, mod._encoder_inputs(chunks, device),
    )
    assert torch.allclose(A, A_ref, atol=_CHUNK_TOL, rtol=_CHUNK_TOL)


def test_a_partial_cell_type_mask_across_chunks_is_refused():
    """A mask on some chunks and not others cannot be assembled, and is not guessed."""
    mask = torch.ones(2, N_CELL_TYPES, dtype=torch.bool)
    with pytest.raises(ValueError, match="present on some donor chunks"):
        mod._roster_cell_type_mask([mask, None])
    assert mod._roster_cell_type_mask([None, None]) is None
    assert mod._roster_cell_type_mask([mask]) is mask
    assert mod._roster_cell_type_mask([mask, mask]).shape == (4, N_CELL_TYPES)


# --------------------------------------------------------------------------- #
# The flag, the batch split it drives, and the stamp
# --------------------------------------------------------------------------- #
def test_flag_defaults_to_the_unchunked_roster():
    parser = mod._build_argparser()
    args = parser.parse_args(["--pred-root", "x", "--out-dir", "y"])
    assert args.seaad_encoder_chunk is None
    assert parser.parse_args(
        ["--pred-root", "x", "--out-dir", "y", "--seaad-encoder-chunk", "6"],
    ).seaad_encoder_chunk == 6


def test_a_chunk_size_below_one_is_refused_not_clamped():
    args = argparse.Namespace(seaad_encoder_chunk=0)
    with pytest.raises(ValueError, match="seaad-encoder-chunk"):
        mod._seaad_encoder_chunk_size(args)


_FAKE_DONORS = ["donor_0", "donor_1", "donor_2", "donor_3", "donor_4"]


class _FakeCohort:
    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        return cls(region)

    def outcome(self, name):
        return pd.Series(np.arange(len(_FAKE_DONORS), dtype=float),
                         index=_FAKE_DONORS, name=name)

    def covariates(self):
        return pd.DataFrame(
            {"sex": [0.0] * len(_FAKE_DONORS),
             "age": [80.0] * len(_FAKE_DONORS)},
            index=_FAKE_DONORS,
        )


def _seaad_args(**overrides) -> argparse.Namespace:
    base = dict(
        config="configs/resdec_mhe/canonical.yaml",
        pred_root="outputs/canonical/p5_canonical_seed42",
        splits_path="outputs/splits.json",
        out_dir="outputs/tmp",
        n_folds=5,
        top_k=5,
        metadata_path=None,
        precomputed_dir=None,
        cohort="seaad",
        region="MTG",
        seaad_encoder_chunk=None,
        allow_overwrite=False,
        allow_canonical_overwrite=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _install_seaad_fakes(monkeypatch, built: list):
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0),
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(mod, "seaad_region_roster", lambda cohort: list(_FAKE_DONORS))

    def _provider(region, cohort, *, donors, **kwargs):
        built.append(list(donors))
        return {
            "subject_ids": list(donors),
            "pseudobulk": torch.zeros(len(donors), N_CELL_TYPES, 4),
            "metadata": torch.zeros(len(donors), 8),
        }

    monkeypatch.setattr(mod, "build_seaad_region_batch", _provider)


@pytest.mark.parametrize(
    ("chunk_size", "expected"),
    [
        (None, [_FAKE_DONORS]),
        (2, [_FAKE_DONORS[:2], _FAKE_DONORS[2:4], _FAKE_DONORS[4:]]),
        (99, [_FAKE_DONORS]),
    ],
)
def test_the_chunk_size_splits_the_region_batch_build(
    monkeypatch, tmp_path, chunk_size, expected,
):
    """The roster is split into CONTIGUOUS chunks, each built by the provider itself.

    Building per chunk is what keeps the batch-relative quantities (the running
    ``cell_offsets``, the ``N_CELL_TYPES * row`` CCC node offset) correct: they are
    rebuilt for the chunk rather than sliced out of someone else's numbering.
    """
    monkeypatch.chdir(WORKTREE_ROOT)
    built: list = []
    _install_seaad_fakes(monkeypatch, built)
    cfg = OmegaConf.create({"data": {"metadata_path": str(tmp_path)}})
    batches = mod._seaad_val_batches(
        _seaad_args(seaad_encoder_chunk=chunk_size), cfg, fold=0, cache=None,
    )
    assert built == expected
    assert [list(b["subject_ids"]) for b in batches] == expected


def test_the_roster_stays_one_attention_group_however_it_is_chunked(monkeypatch):
    """Chunking splits the ENCODER's input only: the attention call is made ONCE.

    The head attends over the batch axis, so a second call would change the attributed
    function and not merely its memory profile.
    """
    monkeypatch.chdir(WORKTREE_ROOT)
    built: list = []
    _install_seaad_fakes(monkeypatch, built)

    class _FakePA:
        compute_attention_with_grad = False

    class _FakeEncoder:
        def __init__(self):
            self.pathology_attention = _FakePA()

    class _FakeModel:
        _d_metadata = 8

        def __init__(self):
            self.encoder = _FakeEncoder()

    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), None, None),
    )
    calls: list[int] = []

    def _spy(model, encoder_inputs):
        chunks = ([encoder_inputs] if isinstance(encoder_inputs, dict)
                  else list(encoder_inputs))
        calls.append(len(chunks))
        rows = sum(int(c["region_pseudobulk"].shape[0]) for c in chunks)
        H, C = 4, N_CELL_TYPES
        return torch.rand(rows, H, C), torch.rand(rows, H, C), torch.rand(rows, H, C)

    monkeypatch.setattr(mod, "attention_forward_backward", _spy)

    out = mod.attribute_one_fold(
        _seaad_args(seaad_encoder_chunk=2), fold=0, device=torch.device("cpu"),
    )
    assert calls == [3]
    assert list(out["subject_ids"]) == _FAKE_DONORS
    assert out["attnlrp"].shape[0] == len(_FAKE_DONORS)


# --------------------------------------------------------------------------- #
# The stamp, written and read back off disk by the real driver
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
        "seaad_encoder_chunk": None,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _stub_fold(args, fold, device, seaad_cache=None):
    n, c = 2, N_CELL_TYPES
    return {
        "subject_ids": np.array([f"s{fold}_{i}" for i in range(n)], dtype=object),
        "fold": np.full(n, fold, dtype=np.int32),
        **{
            k: np.zeros((n, c), dtype=np.float32)
            for k in ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")
        },
    }


def _run_main(tmp_path, monkeypatch, **overrides) -> dict:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "attribute_one_fold", _stub_fold)
    out_dir = tmp_path / "run"
    assert mod.main(_main_args(out_dir, **overrides)) == 0
    return json.loads((out_dir / "attention_attribution_summary.json").read_text())


@pytest.mark.parametrize("chunk_size", [None, 6])
def test_encoder_chunk_size_is_stamped_on_seaad(tmp_path, monkeypatch, chunk_size):
    payload = _run_main(tmp_path, monkeypatch, cohort="seaad", region="MTG",
                        seaad_encoder_chunk=chunk_size)
    assert payload["encoder_chunk_size"] == chunk_size


def test_encoder_chunk_size_is_absent_on_rosmap(tmp_path, monkeypatch):
    """The stamp's ABSENCE is a content-derived cohort discriminator on ROSMAP."""
    payload = _run_main(tmp_path, monkeypatch, cohort="rosmap",
                        seaad_encoder_chunk=6)
    assert "encoder_chunk_size" not in payload
