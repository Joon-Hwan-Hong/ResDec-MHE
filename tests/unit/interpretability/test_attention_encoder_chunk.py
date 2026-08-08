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
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from src.analysis.replication.seaad_batch import _N_GENES_CHECKPOINT
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE
from src.analysis.whole_model import batch_provider as provider
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX
from src.models.full_model import build_model_from_config
from tests.conftest import WORKTREE_ROOT

from tests.support.driver_args import args_for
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
        real_model, mod._encoder_inputs(chunks, device, context="test"),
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

    inputs = mod._encoder_inputs([batch], device, context="test")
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
        real_model, mod._encoder_inputs(chunks, device, context="test"),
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
    # NOT derived, deliberately: this drives `seaad_encoder_chunk_size` directly rather than
    # `main()`, and a one-field Namespace is the point. Deriving would supply thirteen other
    # dests the function never reads and obscure what the test is holding fixed.
    args = argparse.Namespace(seaad_encoder_chunk=0)
    with pytest.raises(ValueError, match="seaad-encoder-chunk"):
        mod.seaad_encoder_chunk_size(args)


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
        input_shuffle=INPUT_SHUFFLE_NONE,
        allow_overwrite=False,
        allow_canonical_overwrite=False,
    )
    base.update(overrides)
    # Pure derivation: this fixture already lists every dest the parser declares, including
    # `seaad_encoder_chunk`, so the Namespace is identical to the hand-built one. `_argv`
    # supplies only the two arguments the parser marks REQUIRED, both then overridden above.
    return args_for(mod, _argv=["--pred-root", "x", "--out-dir", "y"], **base)


_SEAAD_FAKE_N_GENES = 4


def seaad_fake_pseudobulk(n_donors: int) -> torch.Tensor:
    """The fake region provider's pseudobulk: seeded, and NON-DEGENERATE on purpose.

    An all-zeros pseudobulk is a FIXED POINT of both structural-floor shuffles
    (permuting a constant gene axis returns it, and ``marginal_matched`` redraws at
    mu=0, sd=0), so a floor-arm test built on one would compare a shuffled input with
    itself and pass whatever the shuffle did or failed to do. Seeded rather than
    ``torch.rand`` at call time so a roster and its own donor-chunk decomposition get
    the same values.
    """
    gen = torch.Generator(device="cpu").manual_seed(4242)
    return torch.rand(n_donors, N_CELL_TYPES, _SEAAD_FAKE_N_GENES, generator=gen)


def test_the_fake_seaad_pseudobulk_is_not_a_shuffle_fixed_point():
    """Guards the fixture that every SEA-AD floor-arm assertion below rests on."""
    pseudobulk = seaad_fake_pseudobulk(len(_FAKE_DONORS))
    assert pseudobulk.shape == (len(_FAKE_DONORS), N_CELL_TYPES, _SEAAD_FAKE_N_GENES)
    # Varies ALONG THE GENE AXIS, which is the axis gene_axis permutes, and across
    # donors, which is the axis marginal_matched takes its moments over.
    assert float(pseudobulk.std(dim=-1).min()) > 0.0
    assert float(pseudobulk.std(dim=0).min()) > 0.0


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
            "pseudobulk": seaad_fake_pseudobulk(len(donors)),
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
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    # Pure derivation, same as `_seaad_args` above.
    return args_for(mod, _argv=["--pred-root", "x", "--out-dir", "y"], **base)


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


# --------------------------------------------------------------------------- #
# The REAL collate, crossed on an on-disk fixture
# --------------------------------------------------------------------------- #
_REAL_REGION = "LEC"
_REAL_DONORS = ["D0", "D1", "D2", "D3", "D4"]
_EDGES_PER_DONOR = (3, 5, 2, 4, 6)


class _DiskCohort:
    """The three region-wide reads ``build_seaad_region_batch`` makes, off a roster."""

    def __init__(self, donors: list[str]) -> None:
        self._donors = list(donors)

    def _series(self, name: str, base: float) -> pd.Series:
        return pd.Series(
            [base + i for i in range(len(self._donors))],
            index=pd.Index(self._donors, name="subject_id"), name=name,
        )

    def outcome(self, name: str) -> pd.Series:
        return self._series(name, 0.5)

    def pathology(self, name: str) -> pd.Series:
        return self._series(name, 0.25)

    def covariates(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"sex": [float(i % 2) for i in range(len(self._donors))],
             "age": [80.0 + i for i in range(len(self._donors))]},
            index=pd.Index(self._donors, name="subject_id"),
        )


def _write_seaad_substrate(tmp_path: Path) -> dict:
    """The per-donor ``.pt`` and LIANA parquet substrate the real loader reads.

    Two properties of the fixture are load-bearing and neither is incidental. Cell
    counts VARY across donors, so the collate's running ``cell_offsets`` accumulation
    is not the identity. Every donor carries a NON-EMPTY edge set, so the collate's
    per-sample CCC node offset is exercised rather than skipped on an empty tensor.
    """
    pb_root = tmp_path / "pseudobulk"
    ct_root = tmp_path / "cell_tensors"
    liana_root = tmp_path / "liana"
    (pb_root / _REAL_REGION).mkdir(parents=True, exist_ok=True)
    (ct_root / _REAL_REGION).mkdir(parents=True, exist_ok=True)
    (liana_root / f"seaad_{_REAL_REGION}").mkdir(parents=True, exist_ok=True)
    for i, donor in enumerate(_REAL_DONORS):
        rng = np.random.default_rng(i)
        cells_per_ct = 1 + i
        torch.save(
            {
                "pseudobulk": torch.from_numpy(
                    rng.random((N_CELL_TYPES, _N_GENES_CHECKPOINT), dtype=np.float32)
                ),
                "cell_type_order": list(CELL_TYPE_ORDER),
                "cell_type_mask": torch.ones(N_CELL_TYPES, dtype=torch.bool),
                "cell_counts": torch.full((N_CELL_TYPES,), cells_per_ct,
                                          dtype=torch.long),
                "region_slot": 3,
            },
            pb_root / _REAL_REGION / f"{donor}.pt",
        )
        torch.save(
            {
                "cell_data": torch.from_numpy(
                    rng.random((cells_per_ct * N_CELL_TYPES, _N_GENES_CHECKPOINT),
                               dtype=np.float32)
                ),
                "cell_offsets": torch.arange(
                    0, cells_per_ct * N_CELL_TYPES + 1, cells_per_ct, dtype=torch.long,
                ),
                "cell_type_order": list(CELL_TYPE_ORDER),
            },
            ct_root / _REAL_REGION / f"{donor}.pt",
        )
        n_edges = _EDGES_PER_DONOR[i]
        pd.DataFrame({
            "source": [CELL_TYPE_ORDER[(i + j) % N_CELL_TYPES] for j in range(n_edges)],
            "target": [CELL_TYPE_ORDER[(i + 2 * j + 1) % N_CELL_TYPES]
                       for j in range(n_edges)],
            "ligand_complex": [f"L{j}" for j in range(n_edges)],
            "receptor_complex": [f"R{j}" for j in range(n_edges)],
            "magnitude_rank": [0.1 * (j + 1) for j in range(n_edges)],
        }).to_parquet(
            liana_root / f"seaad_{_REAL_REGION}" / f"liana_{donor}.parquet"
        )
    return {
        "pseudobulk_root": pb_root,
        "cell_tensors_root": ct_root,
        "liana_root": liana_root,
    }


def _real_seaad_batches(tmp_path, monkeypatch, chunk_size):
    """``_seaad_val_batches`` with the REAL provider and collate, on the disk fixture."""
    roots = _write_seaad_substrate(tmp_path)
    cohort = _DiskCohort(_REAL_DONORS)

    class _Stub:
        @staticmethod
        def from_config(config_path, *, region):
            return cohort

    monkeypatch.setattr(mod, "SeaadCohort", _Stub)
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0),
    )
    # The REAL provider, with only its data roots redirected at the fixture. Nothing
    # between the chunk split and the collate is stood in for.
    monkeypatch.setattr(
        mod, "build_seaad_region_batch",
        functools.partial(provider.build_seaad_region_batch, **roots),
    )
    cfg = OmegaConf.create({"data": {"metadata_path": str(tmp_path)}})
    return mod._seaad_val_batches(
        _seaad_args(region=_REAL_REGION, seaad_encoder_chunk=chunk_size),
        cfg, fold=0, cache=None,
    )


@pytest.mark.parametrize("chunk_size", [1, 2, 3])
def test_the_real_collate_rebuilds_chunk_relative_numbering(
    tmp_path, monkeypatch, chunk_size,
):
    """Each chunk's batch is a self-contained re-collation, not a slice of a bigger one.

    The correctness of the split rests on the collate PRODUCING chunk-relative
    numbering rather than a caller repairing it, so this crosses the real
    ``build_seaad_region_batch`` and ``collate_for_hgt_multiregion`` on an on-disk
    fixture. Re-basing each chunk by its own donor start must reconstruct the whole
    roster's batch exactly: cell rows, running cell offsets, CCC node ids, edge types
    and edge attributes.
    """
    whole, = _real_seaad_batches(tmp_path, monkeypatch, None)
    chunks = _real_seaad_batches(tmp_path, monkeypatch, chunk_size)
    assert len(chunks) == -(-len(_REAL_DONORS) // chunk_size)
    # Neither offset rule is exercised by an empty tensor or a single cell per type,
    # so the fixture's own non-degeneracy is asserted rather than assumed.
    assert int(whole["ccc_edge_index"].shape[1]) == sum(_EDGES_PER_DONOR)
    assert int(whole["ccc_edge_index"].max()) >= N_CELL_TYPES
    assert len(set(torch.diff(whole["cell_offsets"], dim=1)[:, 0].tolist())) > 1

    offsets, edges, edge_types, edge_attrs, cells = [], [], [], [], []
    donor_start, cell_start = 0, 0
    for chunk in chunks:
        n_rows = int(chunk["pseudobulk"].shape[0])
        # A chunk's own numbering starts at zero: offsets from its first cell row,
        # node ids inside its own [0, N_CELL_TYPES * n_rows) block.
        assert int(chunk["cell_offsets"][0, 0]) == 0
        assert int(chunk["ccc_edge_index"].max()) < N_CELL_TYPES * n_rows
        offsets.append(chunk["cell_offsets"] + cell_start)
        edges.append(chunk["ccc_edge_index"] + N_CELL_TYPES * donor_start)
        edge_types.append(chunk["ccc_edge_type"])
        edge_attrs.append(chunk["ccc_edge_attr"])
        cells.append(chunk["cell_data"])
        donor_start += n_rows
        cell_start += int(chunk["cell_data"].shape[0])

    assert torch.equal(torch.cat(offsets, dim=0), whole["cell_offsets"])
    assert torch.equal(torch.cat(edges, dim=1), whole["ccc_edge_index"])
    assert torch.equal(torch.cat(edge_types), whole["ccc_edge_type"])
    assert torch.equal(torch.cat(edge_attrs, dim=0), whole["ccc_edge_attr"])
    assert torch.equal(torch.cat(cells, dim=0), whole["cell_data"])
    assert [sid for c in chunks for sid in c["subject_ids"]] == \
        list(whole["subject_ids"])


# --------------------------------------------------------------------------- #
# The two properties the split's memory and G1 arguments rest on
# --------------------------------------------------------------------------- #
class _RecordingAttention(torch.nn.Module):
    """Records the exact tensor objects the attention call receives."""

    def __init__(self, inner) -> None:
        super().__init__()
        self.inner = inner
        self.compute_attention_with_grad = True
        self.seen: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, fused, path_emb, **kwargs):
        self.seen = (fused, path_emb)
        return self.inner(fused, path_emb, **kwargs)


def test_a_whole_roster_call_hands_the_branch_output_through_untouched(
    real_model, monkeypatch,
):
    """One chunk reaches attention as the encoder's OWN tensor, with no concatenation.

    Identity, not equality: a one-element concatenation compares equal to its input, so
    an equality check cannot see the copy. The whole-roster path executing the same
    arithmetic of the whole-roster path is the ROSMAP argument, and every ROSMAP batch
    reaches that path.
    """
    parts = _donor_parts(n_donors=4, n_genes=48, edges_per_donor=10)
    device = torch.device("cpu")
    recorder = _RecordingAttention(real_model.encoder.pathology_attention)
    monkeypatch.setattr(real_model.encoder, "pathology_attention", recorder)

    returned: list[torch.Tensor] = []
    real = real_model.encoder.forward_fusion_only

    def _spy(**inner):
        out = real(**inner)
        returned.append(out["fused"])
        return out

    monkeypatch.setattr(real_model.encoder, "forward_fusion_only", _spy)

    mod.attention_forward_backward(
        real_model, mod._encoder_kwargs(_assemble(parts), device),
    )
    assert len(returned) == 1
    assert recorder.seen[0] is returned[0]

    returned.clear()
    recorder.seen = None
    chunks = [_assemble(parts[i:i + 2]) for i in range(0, len(parts), 2)]
    mod.attention_forward_backward(
        real_model, mod._encoder_inputs(chunks, device, context="test"),
    )
    assert len(returned) == 2
    assert recorder.seen[0] is not returned[0]


def test_the_encoder_loop_consumes_the_chunk_stream_lazily(real_model, monkeypatch):
    """Consumption is lazy, which is the half of the bound production cannot supply.

    A chunk's device tensors must not exist before its own encoder call. Producing a
    lazy stream and then draining it into a list first would leave every chunk resident
    across every forward, which is the state the split exists to avoid, and it changes
    no result anywhere so nothing else can see it.

    The readout is how many chunk mappings the stream has yielded at the moment of each
    encoder call: one more per call when consumption is lazy, all of them at every call
    when it is not.
    """
    parts = _donor_parts(n_donors=8, n_genes=48, edges_per_donor=6)
    device = torch.device("cpu")
    chunks = [_assemble(parts[i:i + 2]) for i in range(0, len(parts), 2)]
    yielded: list[int] = []
    yielded_at_forward: list[int] = []

    def _stream():
        for batch in chunks:
            kwargs = mod._encoder_kwargs(batch, device)
            yielded.append(1)
            yield kwargs

    real = real_model.encoder.forward_fusion_only

    def _spy(**inner):
        yielded_at_forward.append(len(yielded))
        return real(**inner)

    monkeypatch.setattr(real_model.encoder, "forward_fusion_only", _spy)
    mod.attention_forward_backward(real_model, _stream())

    assert yielded_at_forward == [1, 2, 3, 4]


def test_an_empty_attention_group_is_refused_and_names_its_context():
    """An empty roster is a malformed input, and the raise is actionable.

    Left to reach the concatenation it surfaces as ``torch.cat``'s own message, which
    carries no cohort, region or fold to act on.
    """
    with pytest.raises(ValueError, match="attention/seaad/MEC/fold3"):
        mod._encoder_inputs([], torch.device("cpu"),
                            context="attention/seaad/MEC/fold3")


def test_chunk_inputs_are_materialised_one_at_a_time(monkeypatch):
    """The multi-chunk stream is LAZY, which is the whole of why the split bounds peak.

    A list would hold every chunk's device tensors resident at once, which is the state
    the split exists to avoid, and it would pass every equality check in this file.
    """
    built: list[int] = []

    def _fake_kwargs(batch, device):
        built.append(batch["tag"])
        return {"tag": batch["tag"]}

    monkeypatch.setattr(mod, "_encoder_kwargs", _fake_kwargs)
    group = [{"tag": i} for i in range(4)]

    stream = mod._encoder_inputs(group, torch.device("cpu"), context="ctx")
    assert built == []

    iterator = iter(stream)
    assert next(iterator)["tag"] == 0
    assert built == [0]
    assert next(iterator)["tag"] == 1
    assert built == [0, 1]
    assert [item["tag"] for item in iterator] == [2, 3]
    assert built == [0, 1, 2, 3]
