"""Driver-level tests for the raw + scale-align bracket seam (Task 2.6, P13).

The three whole-model attribution drivers (occlusion / LOCO / per-gene) gained a
``--bracket {raw,scale-align}``. These tests drive ``main()`` with the heavy machinery
(ckpt pick, model-load, base context, TabPFN, the encoder forwards, the SEA-AD cohort)
monkeypatched to lightweight fakes, but with the REAL bracket code running (only the
ROSMAP per-gene reference stats are stubbed, so no real ROSMAP ``.pt`` is read). They
pin, for every driver:

  * ``--bracket`` defaults to ``raw``, and the raw path calls NO scale-align helper
    (any call raises) and writes to the unchanged out-dir;
  * ``--bracket scale-align --cohort rosmap`` RAISES (ROSMAP is the reference cohort);
  * on SEA-AD, scale-align rescales the ENCODER inputs, keeps the base-arm TabPFN query
    RAW, records the bracket in the output provenance, and writes under
    ``<out-dir>/scale_align/`` so it can never overwrite the raw result.

GPU-free.
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import run_loco_zero_out as loco_mod
from scripts.resdec_mhe.whole_model import run_occlusion as occ_mod
from scripts.resdec_mhe.whole_model import run_per_gene_faithfulness as pg_mod
from src.analysis.whole_model import brackets as brackets_mod
from tests.support.driver_args import args_for


_C = 3   # fake cell types (real run = 31)
_G = 4   # fake gene panel (real run = 4785)
_ROSTER = ["d0", "d1", "d2", "d3"]

_ROSMAP_MEAN = np.array([1.0, 2.0, 3.0, 4.0])
_ROSMAP_STD = np.array([0.5, 1.0, 2.0, 4.0])


class _FakeCohort:
    last_region = None

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series(range(len(_ROSTER)), index=list(_ROSTER))


def _seaad_batch(donors):
    """A SEA-AD-shaped batch with every key the scale-align transform touches."""
    n = len(donors)
    # crc32, not hash(): builtin hash is PYTHONHASHSEED-dependent, so a hash-seeded
    # fixture would differ between runs (and between the batch the driver builds and the
    # one a test rebuilds to compare against).
    rng = np.random.default_rng(zlib.crc32("".join(donors).encode()))
    pb = rng.normal(5.0, 2.0, size=(n, _C, _G)).astype(np.float32)
    mask = np.ones((n, _C), dtype=bool)
    mask[:, _C - 1] = False
    pb[:, _C - 1, :] = 0.0
    region_pb = np.zeros((n, 6, _C, _G), dtype=np.float32)
    region_pb[:, 0] = pb
    region_mask = np.zeros((n, 6), dtype=bool)
    region_mask[:, 0] = True
    return {
        "subject_ids": list(donors),
        "pseudobulk": torch.from_numpy(pb),
        "cell_type_mask": torch.from_numpy(mask),
        "region_pseudobulk": torch.from_numpy(region_pb),
        "region_mask": torch.from_numpy(region_mask),
        "cell_data": torch.from_numpy(
            rng.normal(4.0, 1.5, size=(n * 2, _G)).astype(np.float32)
        ),
        "cognition": torch.arange(n, dtype=torch.float32).reshape(n, 1),
    }


def _encoder_inputs(chunk_batches) -> dict:
    """Every gene-panel input the encoder actually received, concatenated over chunks."""
    return {
        "pseudobulk": np.concatenate(
            [b["pseudobulk"].numpy() for b in chunk_batches], axis=0
        ),
        "region_pfc": np.concatenate(
            [b["region_pseudobulk"].numpy()[:, 0] for b in chunk_batches], axis=0
        ),
        "cell_data": np.concatenate(
            [b["cell_data"].numpy() for b in chunk_batches], axis=0
        ),
    }


def _raw_inputs() -> dict:
    """The un-transformed fixture inputs, rebuilt in the driver's chunk order."""
    return _encoder_inputs([_seaad_batch(_ROSTER[i:i + 2]) for i in (0, 2)])


def _assert_raw_reached_encoder(enc: dict) -> None:
    raw = _raw_inputs()
    for key in ("pseudobulk", "region_pfc", "cell_data"):
        np.testing.assert_array_equal(enc[key], raw[key])


def _assert_scaled_reached_encoder(enc: dict) -> None:
    """All three gene-panel inputs moved; the absent-CT structural zeros did not."""
    raw = _raw_inputs()
    assert not np.allclose(enc["pseudobulk"][:, :_C - 1], raw["pseudobulk"][:, :_C - 1])
    np.testing.assert_array_equal(
        enc["pseudobulk"][:, _C - 1], raw["pseudobulk"][:, _C - 1]
    )
    # region_pseudobulk's carried slot holds exactly the scaled pseudobulk ...
    np.testing.assert_allclose(enc["region_pfc"], enc["pseudobulk"], rtol=1e-6)
    assert not np.allclose(enc["region_pfc"][:, :_C - 1], raw["region_pfc"][:, :_C - 1])
    # ... and every cell_data row moved (no mask gate there).
    assert not np.allclose(enc["cell_data"], raw["cell_data"])


def _stub_rosmap_stats(monkeypatch, calls=None):
    """Stub ONLY the ROSMAP reference stats (no real .pt); the transform stays real."""
    def _fake(precomputed_dir, train_ids):
        if calls is not None:
            calls.append(list(train_ids))
        return _ROSMAP_MEAN, _ROSMAP_STD

    monkeypatch.setattr(brackets_mod, "compute_rosmap_gene_stats", _fake)


def _ban_scale_align(monkeypatch):
    """Any scale-align helper call becomes an error (the raw-path guard)."""
    def _boom(*a, **k):
        raise AssertionError("the raw bracket must NOT call any scale-align helper")

    monkeypatch.setattr(brackets_mod, "_scale_align_apply", _boom)
    monkeypatch.setattr(brackets_mod, "_scale_align_pseudobulk", _boom)
    monkeypatch.setattr(brackets_mod, "_per_gene_stats", _boom)
    monkeypatch.setattr(brackets_mod, "compute_rosmap_gene_stats", _boom)


def _install_seaad_fakes(mod, monkeypatch):
    """Fakes shared by the three drivers' SEA-AD path (no GPU, no cohort/model IO)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(
        mod, "pick_max_r2_ckpt", lambda p: _WORKTREE_ROOT / "fake" / "best.ckpt"
    )
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda cfg, ckpt, splits, fold, device, **k: (object(), None, None),
    )
    monkeypatch.setattr(mod, "move_batch_to_device", lambda b, d, **k: b)
    monkeypatch.setattr(mod, "resolve_tabpfn_cache_dir", lambda **k: "")
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": [f"s{f}"]} for f in range(5)], "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(
        mod, "build_seaad_region_batch",
        lambda region, cohort, *, donors, age_mean, age_std, **k: _seaad_batch(donors),
    )


# --------------------------------------------------------------------------- #
# Parser defaults + the ROSMAP rejection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mod", [occ_mod, pg_mod, loco_mod])
def test_bracket_defaults_to_raw(mod):
    assert mod.build_parser().parse_args([]).bracket == "raw"


def test_scale_align_on_rosmap_raises_occlusion(tmp_path):
    with pytest.raises(ValueError, match="REFERENCE cohort"):
        occ_mod.main(_occ_args(tmp_path, cohort="rosmap", bracket="scale-align"))


def test_scale_align_on_rosmap_raises_per_gene(tmp_path):
    with pytest.raises(ValueError, match="REFERENCE cohort"):
        pg_mod.main(_pg_args(tmp_path, cohort="rosmap", bracket="scale-align"))


def test_scale_align_on_rosmap_raises_loco(tmp_path):
    with pytest.raises(ValueError, match="REFERENCE cohort"):
        loco_mod.main(_loco_args(tmp_path, cohort="rosmap", bracket="scale-align"))


# --------------------------------------------------------------------------- #
# run_occlusion
# --------------------------------------------------------------------------- #
def _occ_args(tmp_path, **overrides) -> argparse.Namespace:
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        pred_root=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        metadata_path=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        precomputed_dir=_WORKTREE_ROOT / "data/precomputed",
        top_k_dir=_WORKTREE_ROOT / "data/canonical",
        base_oof_dir=_WORKTREE_ROOT / "data/canonical",
        top_k=2000,
        out_dir=tmp_path,
        device="cpu",
        seed=42,
        n_folds=1,
        cohort="seaad",
        region="MTG",
        seaad_encoder_chunk=2,
        check_base=False,
        bracket="raw",
    )
    # The driver reads this at every base call site and stamps it into the artifact
    # provenance, so a fake args namespace must carry it. 1 is the deployed default:
    # one predict per occluded query, reproducing every recorded number exactly.
    base.setdefault("predict_chunk_size", 1)
    base.update(overrides)
    # DERIVED from run_occlusion's parser. The only dest the dict omits is
    # ``residual_per_subject``, whose parser default is False and whose every read site
    # is a ``getattr(args, ..., False)``, so the derived value equals what the absent
    # attribute already resolved to.
    return args_for(occ_mod, **base)


def _install_occ_fakes(monkeypatch, *, base_queries, enc_pseudobulk):
    _install_seaad_fakes(occ_mod, monkeypatch)
    monkeypatch.setattr(
        occ_mod, "_load_base_context",
        lambda cfg, args, fold, splits: (
            np.zeros((3, 5), dtype=np.float32), np.zeros(3, dtype=np.float32), [0, 1],
        ),
    )

    def _fake_base(query_pb, *a, **k):
        base_queries.append(np.asarray(query_pb).copy())
        return np.full((np.asarray(query_pb).shape[0], _C), 10.0)

    def _fake_res_chunked(model, chunk_batches, **k):
        enc_pseudobulk.append(_encoder_inputs(chunk_batches))
        sids = [str(s) for b in chunk_batches for s in b["subject_ids"]]
        return np.full((len(sids), _C), 1.0), sids

    monkeypatch.setattr(occ_mod, "base_ct_deltas", _fake_base)
    monkeypatch.setattr(occ_mod, "residual_ct_deltas_chunked", _fake_res_chunked)


def test_occlusion_raw_is_untouched_and_calls_no_helper(monkeypatch, tmp_path):
    base_queries: list = []
    enc_pb: list = []
    _install_occ_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    _ban_scale_align(monkeypatch)

    assert occ_mod.main(_occ_args(tmp_path, bracket="raw")) == 0
    assert (tmp_path / "occlusion_per_ct_importance.json").is_file()
    assert not (tmp_path / "scale_align").exists()
    # The encoder saw the RAW inputs, and the pseudobulk is identical to the base query.
    _assert_raw_reached_encoder(enc_pb[0])
    np.testing.assert_array_equal(enc_pb[0]["pseudobulk"], base_queries[0])
    summary = json.loads((tmp_path / "occlusion_per_ct_importance.json").read_text())
    assert summary["bracket"] == "raw"
    assert summary["provenance"]["bracket"] == "raw"
    assert summary["provenance"]["scale_align"] is None


def test_occlusion_scale_align_scales_encoder_keeps_base_raw(monkeypatch, tmp_path):
    base_queries: list = []
    enc_pb: list = []
    _install_occ_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    train_calls: list = []
    _stub_rosmap_stats(monkeypatch, train_calls)

    assert occ_mod.main(_occ_args(tmp_path, bracket="scale-align")) == 0

    out_dir = tmp_path / "scale_align"
    assert (out_dir / "occlusion_per_ct_importance.json").is_file()
    assert not (tmp_path / "occlusion_per_ct_importance.json").exists()
    summary = json.loads((out_dir / "occlusion_per_ct_importance.json").read_text())
    assert summary["bracket"] == "scale-align"
    assert summary["provenance"]["bracket"] == "scale-align"
    assert "scale-align" in summary["bracket_note"]

    # The base arm kept the RAW query ...
    np.testing.assert_array_equal(base_queries[0], _raw_inputs()["pseudobulk"])
    # ... while ALL THREE gene-panel encoder inputs were scaled.
    _assert_scaled_reached_encoder(enc_pb[0])
    # ROSMAP reference stats came from the fold-train subjects.
    assert train_calls == [["s0"]]
    # I2: the transform is auditable from the artifact.
    sa = summary["provenance"]["scale_align"]
    assert sa["n_seaad_donors_for_stats"] == len(_ROSTER)
    assert sa["n_rosmap_train_subjects"] == 1
    assert sa["std_floor"] == 1e-8
    assert "full region roster" in sa["stats_scope"]


def test_occlusion_seaad_stats_computed_once_rosmap_stats_per_fold(monkeypatch, tmp_path):
    """I3 end-to-end: the fold-INDEPENDENT SEA-AD stats survive the per-fold loop."""
    base_queries: list = []
    enc_pb: list = []
    _install_occ_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    train_calls: list = []
    _stub_rosmap_stats(monkeypatch, train_calls)
    stat_calls: list = []
    real = brackets_mod._per_gene_stats
    monkeypatch.setattr(
        brackets_mod, "_per_gene_stats", lambda x: (stat_calls.append(1), real(x))[1]
    )

    assert occ_mod.main(_occ_args(tmp_path, bracket="scale-align", n_folds=2)) == 0
    assert len(stat_calls) == 1, "SEA-AD per-gene stats recomputed per fold"
    # The ROSMAP reference IS per-fold (different fold-train subjects each time).
    assert train_calls == [["s0"], ["s1"]]
    # Both folds fed the encoder the identical scaled inputs.
    np.testing.assert_array_equal(enc_pb[0]["pseudobulk"], enc_pb[1]["pseudobulk"])


# --------------------------------------------------------------------------- #
# run_per_gene_faithfulness
# --------------------------------------------------------------------------- #
def _pg_args(tmp_path, **overrides) -> argparse.Namespace:
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        pred_root=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        metadata_path=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        precomputed_dir=_WORKTREE_ROOT / "data/precomputed",
        top_k_dir=_WORKTREE_ROOT / "data/canonical",
        base_oof_dir=tmp_path,
        top_k=2000,
        out_dir=tmp_path,
        device="cpu",
        seed=42,
        n_folds=1,
        deletion_step=0.5,
        check_base=False,
        primitive="occlusion",
        rosmap_bakeoff_json=tmp_path / "absent.json",
        cohort="seaad",
        region="MTG",
        seaad_encoder_chunk=2,
        bracket="raw",
    )
    # The driver reads this at every base call site and stamps it into the artifact
    # provenance, so a fake args namespace must carry it. 1 is the deployed default:
    # one predict per occluded query, reproducing every recorded number exactly.
    base.setdefault("predict_chunk_size", 1)
    base.update(overrides)
    # DERIVED from run_per_gene_faithfulness's parser, which the dict already covers
    # dest for dest. The derivation is here so the next flag added to that CLI reaches
    # this fixture at its deployed default instead of being silently absent.
    return args_for(pg_mod, **base)


def _install_pg_fakes(monkeypatch, *, base_queries, enc_pseudobulk):
    _install_seaad_fakes(pg_mod, monkeypatch)
    monkeypatch.setattr(
        pg_mod, "_load_base_context",
        lambda cfg, args, fold, splits: (
            np.zeros((3, 5), dtype=np.float32), np.zeros(3, dtype=np.float32), [0, 1],
        ),
    )

    def _fake_base(query_pb, *a, **k):
        base_queries.append(np.asarray(query_pb).copy())
        return np.full((np.asarray(query_pb).shape[0], _G), 10.0)

    def _fake_occ_chunked(model, chunk_batches, **k):
        enc_pseudobulk.append(_encoder_inputs(chunk_batches))
        sids = [str(s) for b in chunk_batches for s in b["subject_ids"]]
        return np.full((len(sids), _G), 1.0), sids

    monkeypatch.setattr(pg_mod, "base_per_gene_deltas", _fake_base)
    monkeypatch.setattr(pg_mod, "per_gene_occlusion_deltas_chunked", _fake_occ_chunked)


def test_per_gene_raw_is_untouched_and_calls_no_helper(monkeypatch, tmp_path):
    base_queries: list = []
    enc_pb: list = []
    _install_pg_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    _ban_scale_align(monkeypatch)

    assert pg_mod.main(_pg_args(tmp_path, bracket="raw")) == 0
    assert (tmp_path / "per_gene_importance.json").is_file()
    assert not (tmp_path / "scale_align").exists()
    _assert_raw_reached_encoder(enc_pb[0])
    np.testing.assert_array_equal(enc_pb[0]["pseudobulk"], base_queries[0])
    summary = json.loads((tmp_path / "per_gene_importance.json").read_text())
    assert summary["bracket"] == "raw"
    assert summary["provenance"]["scale_align"] is None


def test_per_gene_scale_align_scales_encoder_keeps_base_raw(monkeypatch, tmp_path):
    base_queries: list = []
    enc_pb: list = []
    _install_pg_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    _stub_rosmap_stats(monkeypatch)

    assert pg_mod.main(_pg_args(tmp_path, bracket="scale-align")) == 0

    out_dir = tmp_path / "scale_align"
    summary = json.loads((out_dir / "per_gene_importance.json").read_text())
    assert summary["bracket"] == "scale-align"
    assert summary["provenance"]["bracket"] == "scale-align"
    assert not (tmp_path / "per_gene_importance.json").exists()

    np.testing.assert_array_equal(base_queries[0], _raw_inputs()["pseudobulk"])
    _assert_scaled_reached_encoder(enc_pb[0])
    assert summary["provenance"]["scale_align"]["n_seaad_donors_for_stats"] == len(_ROSTER)


# --------------------------------------------------------------------------- #
# run_loco_zero_out
# --------------------------------------------------------------------------- #
def _loco_args(tmp_path, **overrides) -> argparse.Namespace:
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        canonical_dir=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        tabpfn_dir=_WORKTREE_ROOT / "data/canonical",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        top_k_dir=_WORKTREE_ROOT / "data/canonical",
        top_k=2000,
        seed=42,
        n_folds=1,
        n_cell_types=_C,
        device="cpu",
        out_dir=tmp_path,
        metadata_path=None,
        precomputed_dir=None,
        cohort="seaad",
        region="MTG",
        seaad_encoder_chunk=2,
        bracket="raw",
    )
    # The driver reads this at every base call site and stamps it into the artifact
    # provenance, so a fake args namespace must carry it. 1 is the deployed default:
    # one predict per occluded query, reproducing every recorded number exactly.
    base.setdefault("predict_chunk_size", 1)
    base.update(overrides)
    # DERIVED from run_loco_zero_out's parser, which the dict already covers dest for
    # dest. The derivation is here so the next flag added to that CLI reaches this
    # fixture at its deployed default instead of being silently absent.
    return args_for(loco_mod, **base)


def _install_loco_fakes(monkeypatch, *, base_queries, enc_pseudobulk):
    _install_seaad_fakes(loco_mod, monkeypatch)
    monkeypatch.setattr(
        loco_mod, "_load_base_context",
        lambda cfg, args, fold, splits: (
            np.zeros((3, 5), dtype=np.float32), np.zeros(3, dtype=np.float32), [0, 1],
        ),
    )
    monkeypatch.setattr(
        loco_mod, "_load_tabpfn_outer_map",
        lambda d, fold: (_ for _ in ()).throw(
            AssertionError("no tabpfn cache on the seaad path")
        ),
    )

    def _fake_base(query_pb, *a, return_unoccluded=False, **k):
        base_queries.append(np.asarray(query_pb).copy())
        n = int(np.asarray(query_pb).shape[0])
        deltas = np.full((n, _C), 0.1)
        return (deltas, np.arange(n, dtype=np.float64)) if return_unoccluded else deltas

    def _fake_res_chunked(model, chunk_batches, **k):
        enc_pseudobulk.append(_encoder_inputs(chunk_batches))
        sids = [str(s) for b in chunk_batches for s in b["subject_ids"]]
        return np.full((len(sids), _C), 0.2), sids

    def _fake_fwd_chunked(model, chunk_batches, **k):
        n = sum(len(b["subject_ids"]) for b in chunk_batches)
        return np.linspace(0.0, 1.0, n)

    monkeypatch.setattr(loco_mod, "base_ct_deltas", _fake_base)
    monkeypatch.setattr(loco_mod, "residual_ct_deltas_chunked", _fake_res_chunked)
    monkeypatch.setattr(
        loco_mod, "deployed_residual_forward_chunked", _fake_fwd_chunked
    )


def test_loco_raw_is_untouched_and_calls_no_helper(monkeypatch, tmp_path):
    base_queries: list = []
    enc_pb: list = []
    _install_loco_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    _ban_scale_align(monkeypatch)

    assert loco_mod.main(_loco_args(tmp_path, bracket="raw")) == 0
    assert (tmp_path / "loco_per_celltype.json").is_file()
    assert not (tmp_path / "scale_align").exists()
    _assert_raw_reached_encoder(enc_pb[0])
    np.testing.assert_array_equal(enc_pb[0]["pseudobulk"], base_queries[0])
    record = json.loads((tmp_path / "loco_per_celltype.json").read_text())
    assert record["provenance"]["bracket"] == "raw"
    assert record["provenance"]["scale_align"] is None


def test_loco_scale_align_scales_encoder_keeps_base_raw(monkeypatch, tmp_path):
    base_queries: list = []
    enc_pb: list = []
    _install_loco_fakes(monkeypatch, base_queries=base_queries, enc_pseudobulk=enc_pb)
    train_calls: list = []
    _stub_rosmap_stats(monkeypatch, train_calls)

    assert loco_mod.main(_loco_args(tmp_path, bracket="scale-align")) == 0

    out_dir = tmp_path / "scale_align"
    record = json.loads((out_dir / "loco_per_celltype.json").read_text())
    assert record["provenance"]["bracket"] == "scale-align"
    assert (out_dir / "loco_per_celltype.csv").is_file()
    assert not (tmp_path / "loco_per_celltype.json").exists()

    np.testing.assert_array_equal(base_queries[0], _raw_inputs()["pseudobulk"])
    _assert_scaled_reached_encoder(enc_pb[0])
    assert train_calls == [["s0"]]
    assert record["provenance"]["scale_align"]["n_rosmap_train_subjects"] == 1
