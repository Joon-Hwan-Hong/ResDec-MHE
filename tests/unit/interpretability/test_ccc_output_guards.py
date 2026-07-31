"""Memory-release, deployed-tree write-guard and provenance tests for the CCC sweep.

Three properties of ``ccc_composite_attribution.py`` that nothing else covers:

  * the device copy the extraction loop builds does NOT survive into the
    per-edge-type ablation, which materialises its OWN device copy of every batch
    (on the SEA-AD path ``val_loader`` is a one-element list, so a surviving loop
    variable is a second full device copy of the same roster).
  * ``main`` refuses a write into ``outputs/canonical/interpretability/<name>`` and
    refuses to clobber its own artifacts, BEFORE it creates the directory.
  * an absent ``data.tabpfn_outer_dir`` stamps a real null into provenance rather
    than the literal string ``"None"``.

GPU-free: the checkpoint load, the attention extractor and the ablation are
lightweight fakes.
"""
from __future__ import annotations

import argparse
import gc
import re
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from scripts.resdec_mhe.interpretability import ccc_composite_attribution as mod
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

_N_EDGE_TYPES = 5


class _TrackedBatch(dict):
    """A dict that supports weak references, standing in for a device-moved batch."""


class _FakeLitModule:
    def __init__(self):
        self.encoder = object()


class _FakeDataModule:
    def __init__(self, batches):
        self._batches = batches

    def val_dataloader(self):
        return list(self._batches)


def _args(**overrides) -> argparse.Namespace:
    """Start from the producer's REAL parser defaults, not a hand-written dict.

    A hand-built namespace silently omits every flag added after it was written, and
    ``main`` then raises ``AttributeError`` on a flag these tests do not care about,
    which reads as a guard failure rather than a stale fixture. Taking the defaults
    from ``build_parser`` means a new flag arrives here already populated.
    """
    args = mod.build_parser().parse_args([])
    args.out_dir = "outputs/tmp"
    for key, value in overrides.items():
        assert hasattr(args, key), (
            f"{key!r} is not a parser argument; the override would create an "
            "attribute the producer never reads"
        )
        setattr(args, key, value)
    return args


def _empty_pair_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["source_ct_idx", "target_ct_idx", "edge_type", "mean_attention", "n_edges"]
    )


def test_device_batch_is_released_before_the_ablation_sweep(monkeypatch):
    """No device-moved batch is alive when per_edge_type_ablation is entered."""
    monkeypatch.chdir(_WORKTREE_ROOT)

    raw_batches = [
        {"subject_ids": ["a", "b"], "ccc_edge_type": torch.zeros(0, dtype=torch.long)},
        {"subject_ids": ["c", "d"], "ccc_edge_type": torch.zeros(0, dtype=torch.long)},
    ]
    dm = _FakeDataModule(raw_batches)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeLitModule(), dm, None),
    )

    moved_refs: list[weakref.ref] = []

    def _tracking_move(batch, device):
        moved = _TrackedBatch(batch)
        moved_refs.append(weakref.ref(moved))
        return moved

    monkeypatch.setattr(mod, "move_batch_to_device", _tracking_move)
    monkeypatch.setattr(
        mod, "extract_hgt_edge_attention",
        lambda encoder, batch, **kwargs: {
            "per_edge_type_attention": np.full(_N_EDGE_TYPES, np.nan, dtype=np.float64),
            "per_edge_type_counts": np.zeros(_N_EDGE_TYPES, dtype=np.int64),
            "per_pair_attention": _empty_pair_df(),
        },
    )

    alive_at_ablation: list[int] = []

    def _fake_ablation(**kwargs):
        gc.collect()
        alive_at_ablation.append(sum(1 for r in moved_refs if r() is not None))
        return {"baseline_r2": 0.0, "baseline_n": 0, "per_edge_type": []}

    monkeypatch.setattr(mod, "per_edge_type_ablation", _fake_ablation)

    mod.analyze_one_fold(_args(), fold=0, device=torch.device("cpu"))

    assert len(moved_refs) == len(raw_batches)
    assert alive_at_ablation == [0]


def test_main_refuses_a_deployed_tree_out_dir_before_mkdir(monkeypatch, tmp_path):
    """A direct child of outputs/canonical/interpretability is refused, uncreated."""
    out_dir = tmp_path / "outputs" / "canonical" / "interpretability" / "ccc"

    def _boom(*a, **k):
        raise AssertionError("analyze_one_fold must not run past the write guard")

    monkeypatch.setattr(mod, "analyze_one_fold", _boom)

    with pytest.raises(ValueError, match="--allow-canonical-overwrite"):
        mod.main(_args(out_dir=str(out_dir)))
    assert not out_dir.exists()


def test_main_lets_the_canonical_flag_through(monkeypatch, tmp_path):
    """--allow-canonical-overwrite reaches the sweep (the guard is opt-outable)."""
    out_dir = tmp_path / "outputs" / "canonical" / "interpretability" / "ccc"
    reached: list[int] = []

    def _stop(*a, **k):
        reached.append(1)
        raise RuntimeError("sweep reached")

    monkeypatch.setattr(mod, "analyze_one_fold", _stop)

    with pytest.raises(RuntimeError, match="sweep reached"):
        mod.main(_args(out_dir=str(out_dir), allow_canonical_overwrite=True))
    assert reached == [1]


@pytest.mark.parametrize("existing", sorted(mod.CCC_OUTPUT_FILENAMES))
def test_main_refuses_to_clobber_its_own_artifacts(monkeypatch, tmp_path, existing):
    """Any one of this producer's own output files in out_dir stops the run."""
    out_dir = tmp_path / "ccc_run"
    out_dir.mkdir()
    (out_dir / existing).write_text("stale")

    def _boom(*a, **k):
        raise AssertionError("analyze_one_fold must not run past the write guard")

    monkeypatch.setattr(mod, "analyze_one_fold", _boom)

    with pytest.raises(FileExistsError, match=existing):
        mod.main(_args(out_dir=str(out_dir)))


def test_main_overwrite_flag_lets_an_existing_artifact_through(monkeypatch, tmp_path):
    out_dir = tmp_path / "ccc_run"
    out_dir.mkdir()
    (out_dir / "ccc_importance.json").write_text("stale")

    def _stop(*a, **k):
        raise RuntimeError("sweep reached")

    monkeypatch.setattr(mod, "analyze_one_fold", _stop)

    with pytest.raises(RuntimeError, match="sweep reached"):
        mod.main(_args(out_dir=str(out_dir), allow_overwrite=True))


def test_absent_tabpfn_outer_dir_stamps_a_null_not_the_string_none():
    cfg = OmegaConf.create({"data": {"metadata_path": "/somewhere"}})
    assert mod._tabpfn_outer_dir(cfg) is None


def test_present_tabpfn_outer_dir_stamps_the_path():
    cfg = OmegaConf.create({"data": {"tabpfn_outer_dir": "/cache/tabpfn"}})
    assert mod._tabpfn_outer_dir(cfg) == "/cache/tabpfn"


def test_output_filenames_cover_every_file_main_writes():
    """The guarded filename list matches the ``out_dir / "..."`` writes in the source."""
    source = Path(mod.__file__).read_text()
    written = set(re.findall(r'out_dir / "([^"]+)"', source))
    assert written
    assert written == set(mod.CCC_OUTPUT_FILENAMES)


def test_parser_exposes_both_overwrite_flags():
    args = mod.build_parser().parse_args([])
    assert args.allow_overwrite is False
    assert args.allow_canonical_overwrite is False
    args = mod.build_parser().parse_args(
        ["--allow-overwrite", "--allow-canonical-overwrite"]
    )
    assert args.allow_overwrite is True
    assert args.allow_canonical_overwrite is True
