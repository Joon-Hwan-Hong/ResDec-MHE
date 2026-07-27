"""Pinning of the validation loader built by the shared per-fold scaffold.

``load_fold_model_and_val_batches`` drains the whole fold into a list under
``collect_val_batches=True``. Built with the configured pinning, that page-locks
every batch of the fold at once and charges one process's locked-memory limit
for all of them, which fails while the GPU itself sits nearly empty. The
materialising path therefore builds the loader unpinned, and the streaming path
passes no override at all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import scripts.resdec_mhe.interpretability._fold_loader as mod
from src.data.datamodule import CognitiveResilienceDataModule


class _RecordingDataModule:
    """Stand-in datamodule recording the kwargs of each ``val_dataloader`` call."""

    def __init__(self, **_kwargs):
        self.val_dataloader_kwargs: list[dict] = []
        self.batch_size = 4

    def setup(self, stage: str | None = None) -> None:
        pass

    def val_dataloader(self, **kwargs):
        self.val_dataloader_kwargs.append(dict(kwargs))
        return [{"x": torch.arange(4.0)}]


class _StubModule:
    def to(self, _device):
        return self

    def eval(self):
        return self

    def float(self):
        return self


@pytest.fixture
def patched_scaffold(monkeypatch):
    """Replace the scaffold's datamodule / splits / checkpoint dependencies."""
    built: list[_RecordingDataModule] = []

    def _make_dm(**kwargs):
        dm = _RecordingDataModule(**kwargs)
        built.append(dm)
        return dm

    monkeypatch.setattr(mod, "CognitiveResilienceDataModule", _make_dm)
    monkeypatch.setattr(mod, "load_splits", lambda _p: {"folds": []})
    monkeypatch.setattr(
        mod.ResDecLightningModule, "load_from_checkpoint",
        staticmethod(lambda *a, **k: _StubModule()),
    )
    return built


def _call(collect: bool):
    cfg = OmegaConf.create({"data": {"fold": 0}})
    return mod.load_fold_model_and_val_batches(
        cfg, "ckpt.ckpt", "splits.json", 0, torch.device("cpu"),
        metadata=pd.DataFrame({"ROSMAP_IndividualID": ["s0"]}),
        precomputed_dir="unused",
        collect_val_batches=collect,
    )


def test_materialising_path_builds_the_val_loader_unpinned(patched_scaffold):
    """Draining the whole fold must not page-lock every batch of it at once."""
    _model, _dm, val_batches = _call(collect=True)

    assert val_batches is not None
    assert patched_scaffold[0].val_dataloader_kwargs == [{"pin_memory": False}]


def test_streaming_path_passes_no_pinning_override(patched_scaffold):
    """The non-materialising path reaches the datamodule with no override at all."""
    _model, _dm, val_batches = _call(collect=False)

    assert val_batches is None
    assert patched_scaffold[0].val_dataloader_kwargs == []


# --------------------------------------------------------------------------- #
# Pinning is a host-allocation attribute: same batches, same order, same bytes.
# --------------------------------------------------------------------------- #

@pytest.fixture
def real_config():
    return OmegaConf.create({
        "data": {
            "cell_type_column": "supercluster_name",
            "subject_column": "ROSMAP_IndividualID",
            "target_column": "cogn_global",
            "pathology_columns": [],
            "cell_sampling": {
                "max_cells_per_type": 100,
                "min_cells_threshold": 10,
                "sampling_strategy": "random",
            },
            "dataloader": {
                "batch_size": 4,
                "num_workers": 0,
                "pin_memory": True,
                "prefetch_factor": None,
            },
        },
        "experiment": {"seed": 42},
    })


@pytest.fixture
def real_metadata():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "ROSMAP_IndividualID": [f"subj_{i}" for i in range(20)],
        "cogn_global": rng.standard_normal(20),
    })


@pytest.fixture
def real_splits():
    subjects = [f"subj_{i}" for i in range(20)]
    return {
        "holdout_test": subjects[:4],
        "train_val_pool": subjects[4:],
        "folds": [{"train": subjects[4:14], "val": subjects[14:]}],
    }


@pytest.fixture
def real_precomputed_dir(tmp_path):
    from src.data.constants import CELL_TYPE_ORDER, REGION_ORDER

    n_cell_types = len(CELL_TYPE_ORDER)
    n_genes = 10
    max_cells = 5
    n_regions = len(REGION_ORDER)
    total_cells = n_cell_types * max_cells

    for i in range(20):
        cell_offsets = torch.arange(n_cell_types + 1, dtype=torch.long) * max_cells
        torch.save({
            "pseudobulk": torch.randn(n_cell_types, n_genes),
            "cell_type_mask": torch.ones(n_cell_types, dtype=torch.bool),
            "cell_counts": torch.full((n_cell_types,), max_cells, dtype=torch.long),
            "region_mask": torch.tensor(
                [True] + [False] * (n_regions - 1), dtype=torch.bool,
            ),
            "cell_data": torch.randn(total_cells, n_genes),
            "cell_offsets": cell_offsets,
            "ccc_edge_index": torch.zeros(2, 0, dtype=torch.long),
            "ccc_edge_type": torch.zeros(0, dtype=torch.long),
            "ccc_edge_attr": torch.zeros(0, 1),
            "cell_type_order": list(CELL_TYPE_ORDER),
            "available_regions": [0],
        }, tmp_path / f"subj_{i}.pt")
    return tmp_path


def test_unpinned_collection_is_tensorwise_identical_to_the_pinned_one(
    real_config, real_metadata, real_splits, real_precomputed_dir,
):
    """The override changes host allocation only, so every collected tensor matches."""
    def _drain(**kwargs):
        dm = CognitiveResilienceDataModule(
            config=real_config, metadata=real_metadata, splits=real_splits,
            fold_idx=0, precomputed_dir=real_precomputed_dir,
        )
        dm.setup(stage="fit")
        loader = dm.val_dataloader(**kwargs)
        assert isinstance(loader, torch.utils.data.DataLoader)
        return loader.pin_memory, list(loader)

    pinned_flag, pinned = _drain()
    unpinned_flag, unpinned = _drain(pin_memory=False)

    assert (pinned_flag, unpinned_flag) == (True, False)

    assert len(pinned) == len(unpinned) > 0
    compared = 0
    for pin_batch, unpin_batch in zip(pinned, unpinned):
        assert set(pin_batch) == set(unpin_batch)
        for key, pin_value in pin_batch.items():
            unpin_value = unpin_batch[key]
            if torch.is_tensor(pin_value):
                assert torch.equal(pin_value, unpin_value), key
                compared += 1
            else:
                assert pin_value == unpin_value, key
    assert compared > 0
