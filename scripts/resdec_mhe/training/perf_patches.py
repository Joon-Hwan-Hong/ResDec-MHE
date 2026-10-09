"""Opt-in throughput patches for ResDec-MHE training. Nothing imports this unless asked to.

``apply()`` installs two changes, both on the training path only:

1. HGT relation-weight gradient (REASSOCIATING).
   ``HGTConvTensor.forward`` gathers one [heads, d_k, d_k] relation matrix per edge,
   ``self.w_att[edge_type]`` and ``self.w_msg[edge_type]``, twice per layer. The forward copy is
   cheap, but its autograd backward is ``index_put_(accumulate=True)``, whose CUDA kernel sorts the
   indices and has one warp walk each run of equal indices serially. With 5 relation types every
   edge in the batch falls into one of 5 runs, so the reduction over ~10^5-10^6 edges is carried by a
   few dozen warps. Measured in a batch-6 profile it is 72% of all CUDA time in the training step.
   The patch keeps the forward gather (the same ``aten::index`` call, so the forward is unchanged)
   and computes the same gradient, sum over the edges of each type, as a one-hot GEMM in IEEE fp32
   (TF32 disabled for that product). The only numerical difference is the order of the fp32
   additions inside that sum; the original order is itself an implementation detail of the sort.

2. ThreadedPrefetcher shutdown (INERT).
   The producer thread's final sentinel ``q.put(None)`` blocks forever when the consumer stops early
   with the queue full, which Lightning's sanity-check validation does on every fold, so each fold
   waits the full 10 s join timeout and keeps the queued batches alive. The patched producer gives
   up the sentinel once the consumer has aborted. Batches, their order and every RNG draw are
   unchanged: the batches it drops were never going to be consumed.

Both are installed by source transformation of the CURRENT functions, so any later edit to those
functions flows through, and a change that removes the targeted line makes ``apply()`` raise rather
than silently install nothing.
"""
from __future__ import annotations

import inspect
import textwrap

import torch

_APPLIED: dict[str, bool] = {}


class _GatherRowsGemmGrad(torch.autograd.Function):
    """``weight[index]`` forward; backward sums each gathered row's gradient into its source row."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(index)
        ctx.weight_shape = tuple(weight.shape)
        return weight[index]

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (index,) = ctx.saved_tensors
        n_rows = ctx.weight_shape[0]
        flat = grad.reshape(index.numel(), -1)
        if flat.dtype != torch.float32:
            # The deployed IndexBackward accumulates in the gradient's dtype; keep that contract.
            raise TypeError(f"expected an fp32 gradient for the relation weights, got {flat.dtype}")
        onehot = torch.zeros(n_rows, index.numel(), dtype=flat.dtype, device=flat.device)
        onehot.scatter_(0, index.view(1, -1), 1.0)
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.autocast(device_type=flat.device.type, enabled=False):
                out = onehot @ flat
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        return out.view(ctx.weight_shape), None


def gather_rows(weight: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled() or not weight.requires_grad:
        return weight[index]
    return _GatherRowsGemmGrad.apply(weight, index)


def _transform(func, replacements: list[tuple[str, str, int]], extra_globals: dict):
    src = textwrap.dedent(inspect.getsource(func))
    for old, new, expected in replacements:
        n = src.count(old)
        if n != expected:
            raise RuntimeError(
                f"{func.__qualname__}: expected {expected} occurrence(s) of {old!r}, found {n}; "
                "the patched function changed and the patch must be re-derived")
        src = src.replace(old, new)
    glb = dict(func.__globals__)
    glb.update(extra_globals)
    code = compile(src, f"<perf_patches:{func.__qualname__}>", "exec")
    loc: dict = {}
    exec(code, glb, loc)  # noqa: S102 - source of the installed function, transformed above
    return loc[func.__name__]


HGT_REPLACEMENTS = [
    ("self.w_att[edge_type]", "_perf_gather_rows(self.w_att, edge_type)", 1),
    ("self.w_msg[edge_type]", "_perf_gather_rows(self.w_msg, edge_type)", 1),
]

PREFETCH_REPLACEMENTS = [
    # Indentation is that of the dedented ``__iter__`` source (method body at 4, finally at 12).
    ("            q.put(None)  # sentinel\n",
     "            while True:  # sentinel; abandoned once the consumer has stopped\n"
     "                try:\n"
     "                    q.put(None, timeout=1)\n"
     "                    break\n"
     "                except queue.Full:\n"
     "                    if abort.is_set():\n"
     "                        break\n", 1),
]


_ORIGINALS: dict[str, tuple[type, str, object]] = {}


def apply(hgt_relation_grad: bool = True, prefetch_shutdown: bool = True) -> dict[str, bool]:
    if hgt_relation_grad and not _APPLIED.get("hgt_relation_grad"):
        from src.models.components import hgt_conv_tensor as m
        orig = m.HGTConvTensor.forward
        m.HGTConvTensor.forward = _transform(
            orig, HGT_REPLACEMENTS, {"_perf_gather_rows": gather_rows})
        _ORIGINALS["hgt_relation_grad"] = (m.HGTConvTensor, "forward", orig)
        _APPLIED["hgt_relation_grad"] = True
    if prefetch_shutdown and not _APPLIED.get("prefetch_shutdown"):
        from src.data import prefetch as p
        orig = p.ThreadedPrefetcher.__iter__
        p.ThreadedPrefetcher.__iter__ = _transform(orig, PREFETCH_REPLACEMENTS, {})
        _ORIGINALS["prefetch_shutdown"] = (p.ThreadedPrefetcher, "__iter__", orig)
        _APPLIED["prefetch_shutdown"] = True
    return dict(_APPLIED)


def restore() -> None:
    """Put the deployed functions back (tests; a training process never needs this)."""
    for key, (cls, name, orig) in list(_ORIGINALS.items()):
        setattr(cls, name, orig)
        _APPLIED.pop(key, None)
        _ORIGINALS.pop(key, None)
