"""Tests for the whole-model attribution brackets (Task 2.6, P13).

P13 pins the scale-align bracket as a REUSE of the EXP-074 full-stack bracket, not a
re-implementation, so these tests assert function IDENTITY against
``run_fullstack_transport`` as well as the transform's behaviour:

  * the module applies the IMPORTED ``_scale_align_apply`` / ``_scale_align_pseudobulk``
    / ``_per_gene_stats`` / ``compute_rosmap_gene_stats``;
  * ``pseudobulk`` is cell-type-mask gated (absent-CT structural zeros untouched) and the
    SEA-AD std floor (1e-8) protects zero-variance genes;
  * ``region_pseudobulk`` is region-mask AND cell-type-mask gated; ``cell_data`` rows are
    all rescaled (and the row-chunked application is exact);
  * a chunked (donor-split) batch list uses ONE set of per-gene stats over the
    concatenated roster, never per-chunk stats;
  * the ``raw`` bracket calls NO scale-align helper and returns the batches untouched;
  * scale-align on ROSMAP raises, and the out-dir separates the brackets.

GPU-free, no model, no real ROSMAP data (``compute_rosmap_gene_stats`` is stubbed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.resdec_mhe.resilience_ops import run_fullstack_transport as fullstack
from src.analysis.whole_model import brackets as mod


_C = 3   # cell types in the fixtures (real run = 31)
_G = 4   # genes in the fixtures (real run = 4785)
_R = 6   # region slots
_PFC = 0


def _batch(donors, *, seed=0, absent_ct=(2,), n_cells=3):
    """A SEA-AD-shaped batch: pseudobulk / region_pseudobulk / cell_data + the masks."""
    rng = np.random.default_rng(seed)
    n = len(donors)
    pb = rng.normal(5.0, 2.0, size=(n, _C, _G)).astype(np.float32)
    mask = np.ones((n, _C), dtype=bool)
    for c in absent_ct:
        mask[:, c] = False
        pb[:, c, :] = 0.0  # absent cell types are structural zero rows
    region_pb = np.zeros((n, _R, _C, _G), dtype=np.float32)
    region_pb[:, _PFC] = pb
    region_mask = np.zeros((n, _R), dtype=bool)
    region_mask[:, _PFC] = True
    return {
        "subject_ids": list(donors),
        "pseudobulk": torch.from_numpy(pb),
        "cell_type_mask": torch.from_numpy(mask),
        "region_pseudobulk": torch.from_numpy(region_pb),
        "region_mask": torch.from_numpy(region_mask),
        "cell_data": torch.from_numpy(
            rng.normal(4.0, 1.5, size=(n * n_cells, _G)).astype(np.float32)
        ),
        "cognition": torch.zeros(n, 1),
    }


_ROSMAP_MEAN = np.array([1.0, 2.0, 3.0, 4.0])
_ROSMAP_STD = np.array([0.5, 1.0, 2.0, 4.0])


def _expected(x, seaad_mean, seaad_std):
    denom = np.where(seaad_std < fullstack._SCALE_ALIGN_STD_FLOOR, 1.0, seaad_std)
    return (np.asarray(x, dtype=np.float64) - seaad_mean) / denom * _ROSMAP_STD + _ROSMAP_MEAN


def _stub_rosmap(monkeypatch, calls=None):
    def _fake(precomputed_dir, train_ids):
        if calls is not None:
            calls.append((str(precomputed_dir), list(train_ids)))
        return _ROSMAP_MEAN, _ROSMAP_STD

    monkeypatch.setattr(mod, "compute_rosmap_gene_stats", _fake)


# --------------------------------------------------------------------------- #
# P13: REUSE, not re-implementation
# --------------------------------------------------------------------------- #
def test_uses_the_imported_exp074_scale_align_functions():
    assert mod._scale_align_apply is fullstack._scale_align_apply
    assert mod._scale_align_pseudobulk is fullstack._scale_align_pseudobulk
    assert mod._per_gene_stats is fullstack._per_gene_stats
    assert mod.compute_rosmap_gene_stats is fullstack.compute_rosmap_gene_stats


def test_scale_align_batch_calls_the_imported_apply(monkeypatch):
    """The transform must flow through the imported helper, not a local formula."""
    seen: list = []
    real = fullstack._scale_align_apply

    def _spy(x, *a, **k):
        seen.append(np.asarray(x).shape)
        return real(x, *a, **k)

    monkeypatch.setattr(mod, "_scale_align_apply", _spy)
    monkeypatch.setattr(fullstack, "_scale_align_apply", _spy)
    batch = _batch(["d0", "d1"])
    mod.scale_align_batch(
        batch,
        seaad_mean=np.zeros(_G), seaad_std=np.ones(_G),
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    assert seen, "the imported _scale_align_apply was never called"


# --------------------------------------------------------------------------- #
# Transform semantics
# --------------------------------------------------------------------------- #
def test_pseudobulk_matches_formula_and_absent_ct_rows_are_untouched():
    batch = _batch(["d0", "d1", "d2"], absent_ct=(2,))
    pb = batch["pseudobulk"].numpy()
    seaad_mean, seaad_std = mod.seaad_pseudobulk_gene_stats([batch])

    out = mod.scale_align_batch(
        batch,
        seaad_mean=seaad_mean, seaad_std=seaad_std,
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    got = out["pseudobulk"].numpy()
    expected = _expected(pb, seaad_mean, seaad_std).astype(np.float32)

    # Present cell types rescaled ...
    np.testing.assert_allclose(got[:, [0, 1]], expected[:, [0, 1]], rtol=1e-6)
    # ... absent cell types (structural zeros) untouched.
    np.testing.assert_array_equal(got[:, 2], pb[:, 2])
    assert np.all(got[:, 2] == 0.0)
    # The input batch is not mutated.
    np.testing.assert_array_equal(batch["pseudobulk"].numpy(), pb)


def test_zero_variance_gene_respects_the_std_floor():
    batch = _batch(["d0", "d1"], absent_ct=())
    pb = batch["pseudobulk"].numpy()
    pb[:, :, 1] = 7.0  # gene 1 constant -> seaad_std == 0
    batch["pseudobulk"] = torch.from_numpy(pb)
    batch["region_pseudobulk"][:, _PFC] = torch.from_numpy(pb)
    seaad_mean, seaad_std = mod.seaad_pseudobulk_gene_stats([batch])
    assert seaad_std[1] == 0.0

    out = mod.scale_align_batch(
        batch,
        seaad_mean=seaad_mean, seaad_std=seaad_std,
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    got = out["pseudobulk"].numpy()[:, :, 1]
    assert np.all(np.isfinite(got))
    # Floor path: divide by 1.0 instead of 0 -> (x - mean) * rosmap_std + rosmap_mean,
    # which at a truly constant gene is exactly rosmap_mean.
    np.testing.assert_allclose(got, _ROSMAP_MEAN[1], rtol=1e-6)
    assert fullstack._SCALE_ALIGN_STD_FLOOR == 1e-8


def test_region_pseudobulk_gated_by_region_and_cell_type_mask():
    batch = _batch(["d0", "d1"], absent_ct=(2,))
    seaad_mean, seaad_std = mod.seaad_pseudobulk_gene_stats([batch])
    out = mod.scale_align_batch(
        batch,
        seaad_mean=seaad_mean, seaad_std=seaad_std,
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    region = out["region_pseudobulk"].numpy()
    # The carried slot holds exactly the scaled pseudobulk ...
    np.testing.assert_allclose(region[:, _PFC], out["pseudobulk"].numpy(), rtol=1e-6)
    # ... and every masked-off slot stays the zero rows the model ignores.
    for r in range(1, _R):
        np.testing.assert_array_equal(region[:, r], np.zeros((2, _C, _G), dtype=np.float32))


def test_per_donor_region_slot_gate_keeps_absent_donor_rows():
    """A donor without a region slot keeps its zero rows even when others carry it."""
    batch = _batch(["d0", "d1"], absent_ct=())
    region_mask = batch["region_mask"].numpy().copy()
    region_mask[1, _PFC] = False  # donor d1 lacks the slot
    batch["region_mask"] = torch.from_numpy(region_mask)
    rpb = batch["region_pseudobulk"].numpy().copy()
    rpb[1, _PFC] = 0.0
    batch["region_pseudobulk"] = torch.from_numpy(rpb)

    seaad_mean, seaad_std = mod.seaad_pseudobulk_gene_stats([batch])
    out = mod.scale_align_batch(
        batch,
        seaad_mean=seaad_mean, seaad_std=seaad_std,
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    region = out["region_pseudobulk"].numpy()
    np.testing.assert_allclose(region[0, _PFC], out["pseudobulk"].numpy()[0], rtol=1e-6)
    np.testing.assert_array_equal(region[1, _PFC], np.zeros((_C, _G), dtype=np.float32))


def test_cell_data_rows_all_rescaled_and_row_chunking_is_exact(monkeypatch):
    monkeypatch.setattr(mod, "_CELL_DATA_ROW_CHUNK", 2)  # force multiple row chunks
    batch = _batch(["d0", "d1"], n_cells=5)  # 10 rows > 2-row chunk
    cd = batch["cell_data"].numpy()
    seaad_mean, seaad_std = mod.seaad_pseudobulk_gene_stats([batch])
    out = mod.scale_align_batch(
        batch,
        seaad_mean=seaad_mean, seaad_std=seaad_std,
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    np.testing.assert_allclose(
        out["cell_data"].numpy(),
        _expected(cd, seaad_mean, seaad_std).astype(np.float32),
        rtol=1e-6,
    )
    assert out["cell_data"].dtype == batch["cell_data"].dtype


def test_unrelated_batch_keys_are_carried_through_unchanged():
    batch = _batch(["d0", "d1"])
    batch["cell_offsets"] = torch.arange(2 * (_C + 1)).reshape(2, _C + 1)
    seaad_mean, seaad_std = mod.seaad_pseudobulk_gene_stats([batch])
    out = mod.scale_align_batch(
        batch,
        seaad_mean=seaad_mean, seaad_std=seaad_std,
        rosmap_mean=_ROSMAP_MEAN, rosmap_std=_ROSMAP_STD,
    )
    assert out["subject_ids"] == batch["subject_ids"]
    assert out["cell_offsets"] is batch["cell_offsets"]
    assert out["cell_type_mask"] is batch["cell_type_mask"]
    assert out["cognition"] is batch["cognition"]


# --------------------------------------------------------------------------- #
# Chunked form: ONE set of stats over the concatenated roster
# --------------------------------------------------------------------------- #
def test_chunked_batches_share_one_set_of_stats(monkeypatch):
    _stub_rosmap(monkeypatch)
    chunks = [_batch(["d0", "d1"], seed=1), _batch(["d2"], seed=2)]
    pb_all = np.concatenate([c["pseudobulk"].numpy() for c in chunks], axis=0)
    shared_mean, shared_std = fullstack._per_gene_stats(pb_all)

    out, _prov = mod.scale_align_seaad_batches(
        chunks, precomputed_dir="unused", train_ids=["s1", "s2"]
    )
    for chunk, aligned in zip(chunks, out):
        expected = _expected(chunk["pseudobulk"].numpy(), shared_mean, shared_std)
        keep = chunk["cell_type_mask"].numpy()[:, :, None]
        expected = np.where(keep, expected, chunk["pseudobulk"].numpy()).astype(np.float32)
        np.testing.assert_allclose(aligned["pseudobulk"].numpy(), expected, rtol=1e-6)


def test_chunked_stats_are_not_per_chunk(monkeypatch):
    """Per-chunk statistics (the Task-2.5 defect) would give a different answer here."""
    _stub_rosmap(monkeypatch)
    chunks = [_batch(["d0", "d1"], seed=1), _batch(["d2"], seed=2)]
    out, _prov = mod.scale_align_seaad_batches(
        chunks, precomputed_dir="unused", train_ids=["s1"]
    )
    own_mean, own_std = fullstack._per_gene_stats(chunks[1]["pseudobulk"].numpy())
    per_chunk = _expected(chunks[1]["pseudobulk"].numpy(), own_mean, own_std)
    keep = chunks[1]["cell_type_mask"].numpy()[:, :, None]
    per_chunk = np.where(keep, per_chunk, chunks[1]["pseudobulk"].numpy())
    assert not np.allclose(out[1]["pseudobulk"].numpy(), per_chunk.astype(np.float32))


def test_rosmap_reference_stats_come_from_the_fold_train_subjects(monkeypatch):
    calls: list = []
    _stub_rosmap(monkeypatch, calls)
    mod.scale_align_seaad_batches(
        [_batch(["d0"])], precomputed_dir="/data/precomputed", train_ids=["s7", "s9"]
    )
    assert calls == [("/data/precomputed", ["s7", "s9"])]


# --------------------------------------------------------------------------- #
# raw path: untouched, no helper called
# --------------------------------------------------------------------------- #
def test_raw_bracket_returns_batches_untouched_and_calls_no_helper(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("the raw path must NOT call any scale-align helper")

    monkeypatch.setattr(mod, "_scale_align_apply", _boom)
    monkeypatch.setattr(mod, "_scale_align_pseudobulk", _boom)
    monkeypatch.setattr(mod, "_per_gene_stats", _boom)
    monkeypatch.setattr(mod, "compute_rosmap_gene_stats", _boom)

    chunks = [_batch(["d0", "d1"]), _batch(["d2"], seed=3)]
    before = [c["pseudobulk"].numpy().copy() for c in chunks]
    out, raw_query_pb = mod.prepare_seaad_batches(
        chunks, mod.RAW, precomputed_dir="unused", train_ids=["s1"]
    )
    assert out is chunks
    assert raw_query_pb is None
    for chunk, prev in zip(chunks, before):
        np.testing.assert_array_equal(chunk["pseudobulk"].numpy(), prev)


def test_prepare_scale_align_returns_raw_query_pseudobulk(monkeypatch):
    """The base arm keeps the RAW query (the bracket governs encoder inputs only)."""
    _stub_rosmap(monkeypatch)
    chunks = [_batch(["d0", "d1"], seed=1), _batch(["d2"], seed=2)]
    raw_expected = np.concatenate([c["pseudobulk"].numpy() for c in chunks], axis=0)
    out, raw_query_pb = mod.prepare_seaad_batches(
        chunks, mod.SCALE_ALIGN, precomputed_dir="unused", train_ids=["s1"]
    )
    np.testing.assert_array_equal(raw_query_pb, raw_expected)
    assert out is not chunks
    assert not np.allclose(
        np.concatenate([b["pseudobulk"].numpy() for b in out], axis=0), raw_expected
    )


# --------------------------------------------------------------------------- #
# Guards + out-dir separation
# --------------------------------------------------------------------------- #
def test_scale_align_on_rosmap_raises():
    with pytest.raises(ValueError, match="REFERENCE cohort"):
        mod.validate_bracket(mod.SCALE_ALIGN, "rosmap")


def test_unknown_bracket_raises():
    with pytest.raises(ValueError, match="unknown bracket"):
        mod.validate_bracket("z-score", "seaad")


def test_valid_brackets_pass():
    mod.validate_bracket(mod.RAW, "rosmap")
    mod.validate_bracket(mod.RAW, "seaad")
    mod.validate_bracket(mod.SCALE_ALIGN, "seaad")


def test_bracket_note_records_the_stat_scope_and_the_unaligned_inputs():
    """I1/M2/M3: the artifact-visible note must carry the caveats, not just the docstring."""
    note = mod.BRACKET_NOTE
    assert "FULL region roster" in note and "77 SCORED donors" in note
    assert "ccc_edge_attr" in note and "pathology" in note and "metadata" in note
    assert "SCALED space" in note and "affine-invariant" in note


# --------------------------------------------------------------------------- #
# Provenance + the fold-independent stats cache
# --------------------------------------------------------------------------- #
def test_provenance_records_the_transform_parameters(monkeypatch):
    _stub_rosmap(monkeypatch)
    chunks = [_batch(["d0", "d1"]), _batch(["d2"], seed=5)]
    state: dict = {}
    mod.prepare_seaad_batches(
        chunks, mod.SCALE_ALIGN,
        precomputed_dir="/data/precomputed", train_ids=["s1", "s2", "s3"],
        stats_cache=state,
    )
    prov = state["provenance"]
    assert prov["n_seaad_donors_for_stats"] == 3      # the FULL roster, both chunks
    assert prov["n_rosmap_train_subjects"] == 3
    assert prov["rosmap_precomputed_dir"] == "/data/precomputed"
    assert prov["std_floor"] == fullstack._SCALE_ALIGN_STD_FLOOR
    assert prov["n_genes"] == _G
    assert "full region roster" in prov["stats_scope"]
    assert "77 SCORED donors" in prov["stats_scope"]


def test_seaad_stats_are_computed_once_across_folds(monkeypatch):
    """I3: the SEA-AD stats are fold-INDEPENDENT (EXP-074 computes them once)."""
    _stub_rosmap(monkeypatch)
    stat_calls: list = []
    real = fullstack._per_gene_stats

    def _spy(x):
        stat_calls.append(np.asarray(x).shape)
        return real(x)

    monkeypatch.setattr(mod, "_per_gene_stats", _spy)

    state: dict = {}
    first = None
    for _fold in range(3):
        chunks = [_batch(["d0", "d1"], seed=1), _batch(["d2"], seed=2)]
        out, _raw = mod.prepare_seaad_batches(
            chunks, mod.SCALE_ALIGN,
            precomputed_dir="unused", train_ids=["s1"], stats_cache=state,
        )
        aligned = np.concatenate([b["pseudobulk"].numpy() for b in out], axis=0)
        if first is None:
            first = aligned
        else:  # reuse must be bit-identical, not merely close
            np.testing.assert_array_equal(aligned, first)
    assert len(stat_calls) == 1, "SEA-AD per-gene stats recomputed per fold"


def test_no_cache_recomputes_every_call(monkeypatch):
    _stub_rosmap(monkeypatch)
    stat_calls: list = []
    real = fullstack._per_gene_stats
    monkeypatch.setattr(
        mod, "_per_gene_stats", lambda x: (stat_calls.append(1), real(x))[1]
    )
    for _ in range(2):
        mod.prepare_seaad_batches(
            [_batch(["d0"])], mod.SCALE_ALIGN,
            precomputed_dir="unused", train_ids=["s1"], stats_cache=None,
        )
    assert len(stat_calls) == 2


def test_roster_is_concatenated_once(monkeypatch):
    """M8: the raw base query and the stats input are the SAME materialisation."""
    _stub_rosmap(monkeypatch)
    concat_calls: list = []
    real_concat = np.concatenate

    def _spy_concat(arrays, *a, **k):
        arrays = list(arrays)
        if arrays and np.asarray(arrays[0]).ndim == 3:
            concat_calls.append(len(arrays))
        return real_concat(arrays, *a, **k)

    monkeypatch.setattr(mod.np, "concatenate", _spy_concat)
    mod.prepare_seaad_batches(
        [_batch(["d0", "d1"]), _batch(["d2"], seed=4)], mod.SCALE_ALIGN,
        precomputed_dir="unused", train_ids=["s1"], stats_cache={},
    )
    assert len(concat_calls) == 1


def test_train_ids_iterator_is_not_consumed_twice(monkeypatch):
    """M7: an iterator argument must survive the stats call and the count."""
    _stub_rosmap(monkeypatch)
    _out, prov = mod.scale_align_seaad_batches(
        [_batch(["d0"])], precomputed_dir="unused", train_ids=iter(["s1", "s2", "s3"]),
    )
    assert prov["n_rosmap_train_subjects"] == 3


def test_bracket_out_dir_separates_the_arms():
    root = Path("/out/occlusion/MTG")
    assert mod.bracket_out_dir(root, mod.RAW) == root
    assert mod.bracket_out_dir(root, mod.SCALE_ALIGN) == root / "scale_align"
