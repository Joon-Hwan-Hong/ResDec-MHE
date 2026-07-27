"""The ablation sweep's reported GPU peak covers the phase it names.

``per_edge_type_ablation`` logs ``torch.cuda.max_memory_allocated`` after caching the
val batches on device. That counter is a process-lifetime high-water mark, so the
number only means "peak while caching" if the peak is reset first. These tests are
CPU-only: ``torch.cuda`` is stubbed, so they assert the call ORDER rather than any
allocation.
"""
from __future__ import annotations

import numpy as np
import torch

from src.analysis import resdec_ccc_importance as mod


class _FakeLitModule:
    def __init__(self, events: list[str]) -> None:
        self._events = events
        self._tabpfn_enabled = False

    def to(self, device):
        return self

    def eval(self):
        return self

    def forward(self, batch):
        self._events.append("forward")
        return {"prediction": torch.tensor([0.1, -0.2, 0.3])}


def _batch() -> dict:
    return {
        "subject_ids": ["a", "b", "c"],
        "cognition": torch.tensor([[0.2], [-0.4], [0.9]]),
        "ccc_edge_type": torch.tensor([0, 1, 0], dtype=torch.long),
        "ccc_edge_index": torch.tensor([[0, 1, 2], [2, 1, 0]], dtype=torch.long),
        "ccc_edge_attr": torch.ones(3, 1),
    }


def _stub_cuda(monkeypatch, events: list[str]) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats",
        lambda *a, **k: events.append("reset"),
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated",
        lambda *a, **k: (events.append("max"), 1.0)[1],
    )


def test_peak_is_reset_before_the_cached_baseline_pass(monkeypatch):
    events: list[str] = []
    _stub_cuda(monkeypatch, events)
    out = mod.per_edge_type_ablation(
        lit_module=_FakeLitModule(events),
        val_dataloader=[_batch()],
        n_edge_types=2,
        device=torch.device("cpu"),
        edge_type_names=["a", "b"],
    )
    assert np.isfinite(out["baseline_r2"])
    assert events[0] == "reset"
    assert events.index("reset") < events.index("forward")
    assert events.index("forward") < events.index("max")


def test_no_cache_path_does_not_reset_the_peak(monkeypatch):
    """The reset belongs to the branch that reports a number; the other reports none."""
    events: list[str] = []
    _stub_cuda(monkeypatch, events)
    mod.per_edge_type_ablation(
        lit_module=_FakeLitModule(events),
        val_dataloader=[_batch()],
        n_edge_types=2,
        device=torch.device("cpu"),
        edge_type_names=["a", "b"],
        cache_on_device=False,
    )
    assert "reset" not in events
    assert "max" not in events
