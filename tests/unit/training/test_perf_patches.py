"""The opt-in training patches compute what the deployed code computes.

- gather_rows: forward bit-identical to ``weight[index]``; gradient equal to the deployed
  IndexBackward gradient up to fp32 summation order.
- patched HGTConvTensor: same forward output bit-for-bit and the same parameter gradients up to fp32
  reassociation, on a real-shaped layer; and the deployed class is restored afterwards.
- the transform refuses a function whose targeted line is gone (the guard fails on its defect).
- patched ThreadedPrefetcher: an early-stopped consumer no longer waits out the join timeout, and the
  batches it yields are the plain loader's batches in the same order.
"""
from __future__ import annotations

import time

import pytest
import torch

from scripts.resdec_mhe.training import perf_patches as pp


@pytest.fixture(autouse=True)
def _restore_patches():
    yield
    pp.restore()


def test_gather_rows_forward_is_the_index_and_gradient_is_the_index_gradient():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(5, 4, 16, 16, generator=g, dtype=torch.float32)
    idx = torch.randint(0, 5, (20000,), generator=g)
    up = torch.randn(20000, 4, 16, 16, generator=g)
    w1 = w.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    y1 = w1[idx]
    y2 = pp.gather_rows(w2, idx)
    assert torch.equal(y1, y2)
    (y1 * up).sum().backward()
    (y2 * up).sum().backward()
    scale = w1.grad.abs().max()
    assert float((w1.grad - w2.grad).abs().max() / scale) < 1e-5
    assert not torch.equal(w1.grad, torch.zeros_like(w1.grad))


def test_gather_rows_is_the_plain_index_without_grad():
    w = torch.randn(5, 3)
    idx = torch.tensor([0, 4, 4, 1])
    with torch.no_grad():
        assert torch.equal(pp.gather_rows(w.requires_grad_(True), idx), w[idx])


def _layer_and_inputs(seed=0):
    from src.models.components.hgt_conv_tensor import HGTConvTensor
    torch.manual_seed(seed)
    layer = HGTConvTensor(64, 64, n_node_types=31, n_edge_types=5, heads=4, edge_dim=1, dropout=0.0)
    g = torch.Generator().manual_seed(seed + 1)
    B, N, E = 3, 31, 6000
    x = torch.randn(B, N, 64, generator=g)
    edge_index = torch.randint(0, B * N, (2, E), generator=g)
    edge_type = torch.randint(0, 5, (E,), generator=g)
    edge_attr = torch.rand(E, 1, generator=g)
    return layer, (x, edge_index, edge_type, edge_attr)


def _forward_backward(layer, inputs):
    layer.zero_grad(set_to_none=True)
    out = layer(*inputs)
    (out * torch.linspace(-1, 1, out.numel()).view_as(out)).sum().backward()
    return out.detach().clone(), {n: p.grad.detach().clone() for n, p in layer.named_parameters()}


def _rel(a, b):
    return float((a - b).abs().max() / a.abs().max().clamp_min(1e-30))


def test_patched_hgt_layer_matches_the_deployed_layer():
    """Forward bit-identical; every gradient within the deployed layer's own rerun spread.

    The deployed backward is not bit-reproducible even on CPU (threaded index_put_ accumulation),
    so the reference for "same gradient" is the deployed layer run twice, not exact equality.
    """
    from src.models.components import hgt_conv_tensor as m
    deployed = m.HGTConvTensor.forward
    layer, inputs = _layer_and_inputs()
    out_ref, g_ref = _forward_backward(layer, inputs)
    _, g_ctrl = _forward_backward(layer, inputs)
    pp.apply(hgt_relation_grad=True, prefetch_shutdown=False)
    assert m.HGTConvTensor.forward is not deployed
    out_new, g_new = _forward_backward(layer, inputs)
    assert torch.equal(out_ref, out_new), "the forward must be unchanged"
    worst_ctrl = max(_rel(g_ref[n], g_ctrl[n]) for n in g_ref)
    for n in g_ref:
        rel = _rel(g_ref[n], g_new[n])
        # fp32 reassociation of a sum over ~10^3 edges per relation: a few ulp relative.
        assert rel < 1e-5, (n, rel, worst_ctrl)
        assert rel <= max(10 * worst_ctrl, 1e-6), (n, rel, worst_ctrl)
    pp.restore()
    assert m.HGTConvTensor.forward is deployed


def test_transform_refuses_when_the_target_line_is_gone():
    def f(self, edge_type):
        return edge_type

    with pytest.raises(RuntimeError, match="expected 1 occurrence"):
        pp._transform(f, pp.HGT_REPLACEMENTS, {})


class _SlowLoader:
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield {"x": torch.full((3,), float(i))}

    def __len__(self):
        return self.n


def _consume_two(pf):
    it = iter(pf)
    got = [next(it)["x"].clone(), next(it)["x"].clone()]
    time.sleep(0.5)  # let the producer fill the queue and block on the sentinel
    t0 = time.time()
    it.close()
    return got, time.time() - t0


def test_patched_prefetcher_does_not_stall_and_yields_the_same_batches():
    from src.data.prefetch import ThreadedPrefetcher
    full = [b["x"] for b in ThreadedPrefetcher(_SlowLoader(3), torch.device("cpu"), prefetch_count=2)]
    assert [float(t[0]) for t in full] == [0.0, 1.0, 2.0]
    _, stall = _consume_two(ThreadedPrefetcher(_SlowLoader(3), torch.device("cpu"), prefetch_count=1))
    assert stall > 9.0, "the deployed prefetcher should exhibit the 10 s stall this patch removes"
    pp.apply(hgt_relation_grad=False, prefetch_shutdown=True)
    full2 = [b["x"] for b in ThreadedPrefetcher(_SlowLoader(3), torch.device("cpu"), prefetch_count=2)]
    assert all(torch.equal(a, b) for a, b in zip(full, full2)) and len(full2) == 3
    got, stall2 = _consume_two(ThreadedPrefetcher(_SlowLoader(3), torch.device("cpu"), prefetch_count=1))
    assert [float(t[0]) for t in got] == [0.0, 1.0]
    assert stall2 < 3.0, stall2
