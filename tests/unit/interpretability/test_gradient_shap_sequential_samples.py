"""Tests for the sequential-sample GradientSHAP path in
``gradient_shap_smoothgrad_attribution.py``.

WHAT THE PATH IS FOR. ``_BatchTilingWrapper._tile_fixed`` passes the CCC edge tensors
through untiled. Those tensors ARE batch-indexed: ``src/data/collate.py:207`` offsets
edge node indices per sample and ``HGTConvTensor`` indexes the flattened ``B*N`` space,
so a Captum-expanded input of K replicas leaves every edge addressing replica 0 and
replicas 1..K-1 receive zero contribution from every HGT convolution.
``GradientShap.attribute`` builds its own ``NoiseTunnel`` internally and calls it with a
hardcoded argument list that omits ``nt_samples_batch_size``
(``captum/attr/_core/gradient_shap.py:264-283``), so the chunking knob SmoothGrad uses to
avoid this is unreachable. The DEFAULT GradientSHAP path reaches it from outside: K calls
at ``n_samples=1``, averaged, which at ``--attribution-batch-size 1`` keeps the expanded
batch at ``B_in == self._B0`` and takes ``_BatchTilingWrapper.forward``'s bypass.
``--gs-batched-samples`` restores the single ``n_samples=K`` call, which is kept runnable
and tested so the batched arm stays reproducible.

WHY THAT IS THE SAME ESTIMATOR, verified against captum 0.8.0 rather than assumed.
``nt_type="smoothgrad"`` sums over ``n_samples`` i.i.d. draws and divides by
``n_samples`` (``noise_tunnel.py:212-276``). Each draw is independent in all three of its
stochastic parts: the input noise (``torch.normal`` over the expanded batch,
``noise_tunnel.py:349-357``), the baseline index under ``draw_baseline_from_distrib=True``
(``np.random.choice`` per expanded row, ``captum/_utils/common.py:400-402``), and the
interpolation coefficient (``np.random.uniform`` per expanded row,
``gradient_shap.py:370-371``). K calls at ``n_samples=1`` therefore average over the SAME
draw distribution, differing only in the ORDER the process-wide streams are consumed in.

THE LINEAR-STAND-IN TRAP. A linear stand-in makes the two paths agree for a reason that
has nothing to do with the defect: its Jacobian is constant, so the interpolation
coefficient cannot move the attribution, and with a single fixed baseline and zero input
noise every replica is identical. That is exactly what makes it a valid EXACT-equivalence
probe and exactly what makes it useless everywhere else. So the linear stand-in appears in
one test only, and :func:`test_the_nonlinear_stand_in_sees_the_defect` is the permanent
control that the stand-in used by the rest of the file DOES respond to the untiled-edge
defect, so a green run here is not green because the model could not tell.

The stand-in reproduces the defect mechanism rather than mocking it: ``_EDGE_COUPLED``
forwards index into the flattened ``[B*C, G]`` node space with edge indices that address
nodes ``0..C-1`` only, which is the collate offset at ``B0 = 1``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from captum.attr import GradientShap, NoiseTunnel

from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as mod,
)
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
from tests.support.driver_args import args_for

_N_CT = 3
_N_GENES = 4
_N_BATCHES = 2
_CPU = torch.device("cpu")


# --------------------------------------------------------------------------- #
# Stand-ins
# --------------------------------------------------------------------------- #
class _StubBase(torch.nn.Module):
    """Stands in for ``_ResDecCompositeWrapper``, wrapped by the REAL tiling wrapper.

    Only the composite wrapper is faked. ``_BatchTilingWrapper`` and both Captum drivers
    stay real, because the property under test is what the tiling does to a
    Captum-expanded batch, which a faked wrapper cannot show.

    ``_EDGE_COUPLED`` adds a message-passing term read off ``ccc_edge_index``, indexing
    the flattened ``[B*C, G]`` node space the way ``HGTConvTensor`` does. The edge indices
    address nodes ``0..C-1``, so under a tiled batch only replica 0 receives messages.
    ``_NONLINEAR`` decides whether the model's Jacobian depends on where it is evaluated.
    """

    _NONLINEAR = True
    _EDGE_COUPLED = True

    def __init__(self, model: object = None):
        super().__init__()
        # linspace weights consume no RNG, so constructing the stand-in cannot itself
        # perturb the process-wide streams whose consumption order is under test.
        self.w = torch.nn.Parameter(
            torch.linspace(-1.0, 1.0, _N_CT * _N_GENES).reshape(_N_CT, _N_GENES),
        )
        self._fixed_kwargs: dict = {}
        self._active_slot_per_row: torch.Tensor | None = None

    def set_fixed_inputs(self, batch: dict) -> None:
        self._fixed_kwargs = {
            "ccc_edge_index": batch["ccc_edge_index"],
            "cell_type_mask": batch["cell_type_mask"],
        }
        self._active_slot_per_row = None

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        b, c, g = pseudobulk.shape
        flat = pseudobulk.reshape(b * c, g)
        if self._EDGE_COUPLED:
            edge_index = self._fixed_kwargs["ccc_edge_index"]
            messages = torch.zeros_like(flat).index_add(
                0, edge_index[1], flat[edge_index[0]],
            )
            flat = flat + messages
        if self._NONLINEAR:
            flat = torch.tanh(flat)
        return (flat.reshape(b, c, g) * self.w).sum(dim=(1, 2))


def _stub_class(*, nonlinear: bool, edge_coupled: bool) -> type[_StubBase]:
    class _Stub(_StubBase):
        _NONLINEAR = nonlinear
        _EDGE_COUPLED = edge_coupled

    return _Stub


def _tiling_wrapper(*, nonlinear: bool, edge_coupled: bool):
    """The REAL ``_BatchTilingWrapper`` around a stand-in composite wrapper.

    The ``cast`` is what the stand-in IS: ``_BatchTilingWrapper.__init__`` annotates its
    argument as ``_ResDecCompositeWrapper`` and reads only the four members declared on
    :class:`_StubBase`.
    """
    stub = _stub_class(nonlinear=nonlinear, edge_coupled=edge_coupled)()
    return mod._BatchTilingWrapper(cast(mod._ResDecCompositeWrapper, stub))


class _FakeDataModule:
    """dm stub whose ``val_dataloader`` builds FRESH batches on every call."""

    def val_dataloader(self):
        return _batches()


def _batch(i: int) -> dict:
    """A single-subject batch with NONZERO pseudobulk and graph-level CCC edges.

    ``_make_gradient_shap_baselines`` scales its gaussians by ``pseudobulk.std()`` and
    substitutes 1e-3 when that is zero, so an all-zero batch would collapse the baseline
    stack. The edge indices address nodes ``0..C-1``, which is what a single-sample
    collate produces and what the untiled pass-through then re-uses for every replica.
    """
    pseudobulk = (
        torch.linspace(0.1, 1.0, _N_CT * _N_GENES).reshape(1, _N_CT, _N_GENES) + i
    )
    return {
        "subject_ids": [f"s{i}"],
        "pseudobulk": pseudobulk,
        "cell_type_mask": torch.ones(1, _N_CT, dtype=torch.bool),
        "ccc_edge_index": torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.int64),
    }


def _batches() -> list[dict]:
    return [_batch(i) for i in range(_N_BATCHES)]


def _args(**overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "n_steps": 2,
        "internal_batch_size": 1,
        "gs_n_samples": 4,
        "gs_n_baselines": 3,
        "gs_stdevs": 0.1,
        "gs_batched_samples": False,
        "sg_n_samples": 2,
        "sg_stdevs": 0.1,
        # 1, not the deployed 0: SmoothGrad runs in the same fold loop and its own
        # tiling would otherwise land in the _tile_fixed call counts below, which are
        # about GradientSHAP alone.
        "sg_nt_batch_size": 1,
        "baseline_seed": 42,
        "metadata_path": None,
        "precomputed_dir": None,
        "attribution_batch_size": 1,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": "none",
    }
    base.update(overrides)
    # DERIVED from the producer's parser. The dests the dict omits, ``out_dir``,
    # ``top_k``, ``ig_npz_path``, ``smoke``, ``smoke_max_min`` and the two overwrite
    # guards, are read inside ``main`` only, and every test here drives
    # ``attribute_one_fold`` directly, so nothing that executes sees them.
    return args_for(mod, **base)


def _install(monkeypatch, *, nonlinear: bool = True, edge_coupled: bool = True) -> None:
    """Fake the checkpoint/model/datamodule load and the composite wrapper only."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (torch.nn.Module(), _FakeDataModule(), None),
    )
    monkeypatch.setattr(
        mod, "_ResDecCompositeWrapper",
        _stub_class(nonlinear=nonlinear, edge_coupled=edge_coupled),
    )


def _spy_on_tile_fixed(monkeypatch) -> list[int]:
    """Record every ``_tile_fixed`` tile factor, leaving the real method in place."""
    seen: list[int] = []
    real = mod._BatchTilingWrapper._tile_fixed

    def _spy(self, tile_factor):
        seen.append(int(tile_factor))
        return real(self, tile_factor)

    monkeypatch.setattr(mod._BatchTilingWrapper, "_tile_fixed", _spy)
    return seen


def _record_gradient_shap_calls(monkeypatch) -> list[dict]:
    """Record each ``GradientShap.attribute`` kwarg set, delegating to the real driver.

    Delegates rather than subclasses: captum declares ``attribute`` through typing
    overloads, and narrowing them in a subclass is an LSP violation the type checker
    reports.
    """
    calls: list[dict] = []

    class _RecordingGradientShap:
        def __init__(self, wrapper):
            self._inner = GradientShap(wrapper)

        def attribute(self, inputs, **kwargs):
            calls.append(dict(kwargs))
            return self._inner.attribute(inputs, **kwargs)

    monkeypatch.setattr(mod, "GradientShap", _RecordingGradientShap)
    return calls


# --------------------------------------------------------------------------- #
# The defect, and that the stand-in can see it
# --------------------------------------------------------------------------- #
def test_the_nonlinear_stand_in_sees_the_defect():
    """A tiled replica loses the edge term that an untiled call keeps.

    The permanent control for every other test that uses this stand-in. It is
    RNG-free and calls ``_BatchTilingWrapper`` directly, so it isolates the tiling from
    the sampling entirely. The non-edge-coupled companion is what makes the reading
    unambiguous: without it, a difference between replicas could come from any other
    kwarg the tiling touches rather than from the untiled edges.
    """
    batch = _batch(0)
    pseudobulk = batch["pseudobulk"]
    tile_factor = 4

    coupled = _tiling_wrapper(nonlinear=True, edge_coupled=True)
    coupled.set_fixed_inputs(batch)
    single = coupled(pseudobulk)
    tiled = coupled(pseudobulk.repeat_interleave(tile_factor, dim=0))
    assert torch.allclose(tiled[0], single[0])
    for k in range(1, tile_factor):
        assert not torch.allclose(tiled[k], single[0]), (
            f"replica {k} matches the untiled call, so this stand-in cannot see the "
            "untiled-edge defect and every test built on it would be vacuous"
        )

    plain = _tiling_wrapper(nonlinear=True, edge_coupled=False)
    plain.set_fixed_inputs(batch)
    plain_single = plain(pseudobulk)
    plain_tiled = plain(pseudobulk.repeat_interleave(tile_factor, dim=0))
    for k in range(tile_factor):
        assert torch.allclose(plain_tiled[k], plain_single[0])


def test_sequential_path_never_reaches_the_batch_tiling(monkeypatch):
    """The fix mechanism: at ``n_samples=1`` the expanded batch is ``B0``, so the
    ``B_in == self._B0`` bypass fires and ``_tile_fixed`` is unreachable."""
    _install(monkeypatch)
    seen = _spy_on_tile_fixed(monkeypatch)
    mod.attribute_one_fold(
        _args(gs_batched_samples=False), fold=0, device=_CPU,
    )
    assert seen == []


def test_batched_path_does_reach_the_batch_tiling(monkeypatch):
    """The defective arm must stay runnable, and must be the one that tiles.

    Without this the test above would pass for a run in which the tiling was simply
    never reached for some unrelated reason.
    """
    _install(monkeypatch)
    seen = _spy_on_tile_fixed(monkeypatch)
    args = _args(gs_batched_samples=True)
    mod.attribute_one_fold(args, fold=0, device=_CPU)
    assert seen, "the batched path must expand the input and tile the fixed kwargs"
    assert set(seen) == {args.gs_n_samples}


# --------------------------------------------------------------------------- #
# Exact equivalence of the two paths, on the ONE stand-in where it is exact
# --------------------------------------------------------------------------- #
def test_sequential_and_batched_agree_exactly_on_a_linear_model(monkeypatch):
    """The decomposition is exact, and the linear stand-in is the only place it shows.

    Three stochastic parts have to be neutralised for the two paths to be comparable
    element by element, since they consume the process-wide streams in a different
    ORDER and so draw different values from the same distributions. A LINEAR model
    pins the interpolation coefficient out (constant Jacobian), ``gs_n_baselines=0``
    leaves a single baseline for ``np.random.choice`` to pick, and ``gs_stdevs=0``
    makes the input noise identically zero. What remains is the estimator's arithmetic,
    which is what this pins.

    Also checked against the closed form, so the equality is not two paths agreeing on
    a degenerate all-zero attribution.

    The stand-in is deliberately NOT edge-coupled here. Under a linear non-coupled model
    the two paths would agree whether or not the defect existed, which is why this test
    carries no weight beyond the arithmetic and why every other test in this file uses
    the nonlinear edge-coupled stand-in instead.
    """
    _install(monkeypatch, nonlinear=False, edge_coupled=False)
    exact = {"gs_n_baselines": 0, "gs_stdevs": 0.0}
    batched = mod.attribute_one_fold(
        _args(gs_batched_samples=True, **exact), fold=0, device=_CPU,
    )
    sequential = mod.attribute_one_fold(
        _args(gs_batched_samples=False, **exact), fold=0, device=_CPU,
    )
    assert np.abs(sequential["gradientshap"]).max() > 0.0
    assert np.array_equal(sequential["gradientshap"], batched["gradientshap"])

    # Closed form: with a zero baseline and no noise, GradientSHAP's
    # ``(input - baseline) * grad`` is ``x * w`` for every draw.
    weights = _stub_class(nonlinear=False, edge_coupled=False)().w.detach().numpy()
    expected = np.concatenate(
        [(b["pseudobulk"].numpy() * weights) for b in _batches()], axis=0,
    )
    assert np.array_equal(sequential["gradientshap"], expected)


# --------------------------------------------------------------------------- #
# The loop runs K times and averages over K
# --------------------------------------------------------------------------- #
def test_the_loop_runs_gs_n_samples_times_and_averages_over_k(monkeypatch):
    """K iterations, and the mean is over K rather than K-1 or K+1.

    The stand-in driver returns a DISTINCT constant per call, so the expected mean is a
    number no off-by-one reproduces: over K=4 calls it is 2.5, against 2.0 for a loop
    that stopped one short and 3.333 for a divide by K-1.
    """
    _install(monkeypatch)
    call_values: list[float] = []

    class _CountingGradientShap:
        def __init__(self, wrapper):
            self.wrapper = wrapper

        def attribute(self, inputs, **kwargs):
            call_values.append(float(len(call_values) + 1))
            return torch.full_like(inputs, call_values[-1])

    monkeypatch.setattr(mod, "GradientShap", _CountingGradientShap)
    args = _args(gs_batched_samples=False)
    out = mod.attribute_one_fold(args, fold=0, device=_CPU)

    k = args.gs_n_samples
    assert len(call_values) == k * _N_BATCHES
    for i in range(_N_BATCHES):
        expected = float(np.mean(call_values[i * k:(i + 1) * k]))
        np.testing.assert_allclose(out["gradientshap"][i], expected, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Everything else about the estimator is unchanged
# --------------------------------------------------------------------------- #
def test_gradient_shap_call_parameters_are_as_declared(monkeypatch):
    """Both paths pass the SAME estimator parameters; only ``n_samples`` differs.

    ``draw_baseline_from_distrib`` is deliberately absent from both: captum hardcodes it
    to True inside ``GradientShap.attribute``, and passing it would be a change to the
    baseline distribution rather than to the sampling schedule.
    """
    _install(monkeypatch)
    args = _args(gs_batched_samples=True)
    batched_calls = _record_gradient_shap_calls(monkeypatch)
    mod.attribute_one_fold(args, fold=0, device=_CPU)
    assert len(batched_calls) == _N_BATCHES
    for call in batched_calls:
        assert set(call) == {"baselines", "n_samples", "stdevs"}
        assert call["n_samples"] == args.gs_n_samples
        assert call["stdevs"] == args.gs_stdevs

    seq_args = _args(gs_batched_samples=False)
    seq_calls = _record_gradient_shap_calls(monkeypatch)
    mod.attribute_one_fold(seq_args, fold=0, device=_CPU)
    assert len(seq_calls) == seq_args.gs_n_samples * _N_BATCHES
    for call in seq_calls:
        assert set(call) == {"baselines", "n_samples", "stdevs"}
        assert call["n_samples"] == 1
        assert call["stdevs"] == seq_args.gs_stdevs

    # One baseline stack per BATCH, re-used across that batch's K calls: the stack is
    # the distribution GradientSHAP samples from, so redrawing it per iteration would
    # change the estimator rather than the schedule.
    k = seq_args.gs_n_samples
    for i, batched in enumerate(batched_calls):
        for call in seq_calls[i * k:(i + 1) * k]:
            assert torch.equal(call["baselines"], batched["baselines"])


def test_the_sequential_path_is_the_default():
    """A bare invocation must run the arm on which every replica sees the CCC graph.

    Also the only pin on the flag's DEST NAME and its SENSE. ``attribute_one_fold``
    reads it through ``getattr(args, "gs_batched_samples", False)``, the convention this
    script uses for every additive flag so that a caller predating one still runs, and
    that fallback would turn a renamed dest into a silent revert to the sequential path
    rather than an error. The opt-in sense is what keeps the untiled-edge arm the one a
    caller has to ask for.
    """
    args = mod.build_parser().parse_args([])
    assert "gs_batched_samples" in vars(args)
    assert args.gs_batched_samples is False
    assert mod.build_parser().parse_args(
        ["--gs-batched-samples"],
    ).gs_batched_samples is True


def test_the_gradientshap_sampling_default_reaches_no_tiling(monkeypatch):
    """The parser default reaches the loop, with SmoothGrad's expansions held at 1.

    The test above pins the parser value; this pins that the value is what
    ``attribute_one_fold`` acts on. A wrong-sense derivation at the call site would
    leave the parser pin green and still run the batched path on every bare invocation.
    Both of SmoothGrad's expansions are passed EXPLICITLY, so this isolates GradientSHAP
    and stays an isolating test if SmoothGrad's own defaults ever move; the
    all-defaults case is
    :func:`test_the_parser_defaults_reach_the_tiling_bypass_end_to_end`.
    """
    _install(monkeypatch)
    seen = _spy_on_tile_fixed(monkeypatch)
    args = mod.build_parser().parse_args([
        "--gs-n-samples", "3", "--sg-n-samples", "2", "--n-steps", "2",
        "--sg-nt-batch-size", "1", "--internal-batch-size", "1",
    ])
    mod.attribute_one_fold(args, fold=0, device=_CPU)
    assert seen == []


# --------------------------------------------------------------------------- #
# SmoothGrad's own expansion
# --------------------------------------------------------------------------- #
def _record_noise_tunnel_calls(monkeypatch) -> list[dict]:
    """Record each ``NoiseTunnel.attribute`` kwarg set, delegating to the real driver.

    Delegates rather than subclasses, for the same reason
    :func:`_record_gradient_shap_calls` does: captum declares ``attribute`` through
    typing overloads and narrowing them in a subclass is an LSP violation.
    """
    calls: list[dict] = []

    class _RecordingNoiseTunnel:
        def __init__(self, ig):
            self._inner = NoiseTunnel(ig)

        def attribute(self, inputs, **kwargs):
            calls.append(dict(kwargs))
            return self._inner.attribute(inputs, **kwargs)

    monkeypatch.setattr(mod, "NoiseTunnel", _RecordingNoiseTunnel)
    return calls


def _budget_args(*extra: str) -> argparse.Namespace:
    """Parsed args with only the BUDGET flags set, so path defaults stay the parser's."""
    return mod.build_parser().parse_args([
        "--gs-n-samples", "2", "--sg-n-samples", "3", "--n-steps", "2", *extra,
    ])


def test_the_untiled_interpolation_chunk_is_the_default():
    """A bare invocation must run one interpolation step per forward.

    Stacking steps tiles the batch, and the untiled CCC edge tensors then address step 0
    alone while every other step gets zero contribution from each HGT convolution. That
    is not a wash against SmoothGrad's own sampling noise: the per-cell-type ranking
    moves further under the tiling than it does under a complete re-draw, so this
    default is a correctness choice rather than a preference.

    ``--n-steps`` is pinned alongside it because the step chunk is
    ``min(max(1, internal_batch_size // n_examples), n_steps)``, so a step count of 1
    would reach the bypass no matter what the interpolation chunk said and would make
    this pin unfalsifiable.
    """
    args = mod.build_parser().parse_args([])
    assert args.internal_batch_size == 1
    assert args.n_steps == 50


def test_the_parser_defaults_reach_the_tiling_bypass_end_to_end(monkeypatch):
    """No sampling-path flag passed, no tiling reached, for EITHER method.

    The joint condition below is a statement about values; this is the statement that
    the values the parser hands out satisfy it once they have travelled through
    ``attribute_one_fold``. Only the budget flags are passed, so every sampling-path
    value here is the parser's own.
    """
    _install(monkeypatch)
    seen = _spy_on_tile_fixed(monkeypatch)
    mod.attribute_one_fold(_budget_args(), fold=0, device=_CPU)
    assert seen == []


def test_a_negative_noise_chunk_is_refused_at_the_parser():
    """A negative chunk otherwise dies inside captum naming neither flag nor value."""
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--sg-nt-batch-size", "-1"])
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--internal-batch-size", "0"])


def test_the_one_copy_per_call_smoothgrad_chunk_is_the_default():
    """A bare invocation must put each noisy copy in its own NoiseTunnel call.

    Under one expanded batch the untiled CCC edge tensors address copy 0 alone and
    every other copy receives zero contribution from each HGT convolution, so the
    method attributes through a graph most of its own noise replicas never saw. 0 stays
    meaningful as captum's ``nt_samples_batch_size=None``, which is that one-batch arm,
    so it remains runnable and reproducible.
    """
    assert mod.build_parser().parse_args([]).sg_nt_batch_size == 1
    assert mod.build_parser().parse_args(
        ["--sg-nt-batch-size", "0"],
    ).sg_nt_batch_size == 0


def test_the_default_chunk_reaches_noise_tunnel_end_to_end(monkeypatch):
    """The parser default is the value NoiseTunnel is actually handed.

    A parser-only pin stays green when the call site's sense is wrong, and the call
    site converts through a sentinel, so the kwarg captum receives is the thing to
    assert. This names SmoothGrad directly rather than inferring it from tiling.
    """
    _install(monkeypatch)
    calls = _record_noise_tunnel_calls(monkeypatch)
    mod.attribute_one_fold(_budget_args(), fold=0, device=_CPU)
    assert len(calls) == _N_BATCHES
    assert all(call["nt_samples_batch_size"] == 1 for call in calls)


def test_the_sentinel_still_reaches_the_one_batch_smoothgrad_path(monkeypatch):
    """``--sg-nt-batch-size 0`` reaches captum as None, keeping that arm runnable.

    The companion that makes the assertion above readable: without it, a passing
    default pin could coexist with a converter that had lost the ability to express
    the one-batch arm at all.
    """
    _install(monkeypatch)
    calls = _record_noise_tunnel_calls(monkeypatch)
    mod.attribute_one_fold(
        _budget_args("--sg-nt-batch-size", "0"), fold=0, device=_CPU,
    )
    assert len(calls) == _N_BATCHES
    assert all(call["nt_samples_batch_size"] is None for call in calls)


@pytest.mark.parametrize(
    ("sg_nt_batch_size", "internal_batch_size", "expected_tile_factors"),
    [(1, 1, set()), (1, 4, {2}), (0, 1, {3}), (0, 4, {3})],
)
def test_the_smoothgrad_bypass_is_a_joint_condition_on_both_expansions(
    monkeypatch, sg_nt_batch_size, internal_batch_size, expected_tile_factors,
):
    """The bypass needs BOTH of SmoothGrad's expansions at 1, and the defaults are both.

    SmoothGrad expands twice, and either expansion alone is enough to tile. Captum runs
    ``min(max(1, internal_batch_size // n_examples), n_steps)`` interpolation steps per
    forward (``captum/attr/_utils/batching.py:58,78``), and the noise chunk IS that
    example count, so chunking the noise alone would let the IG steps stack into the
    forward in its place. Only both at 1 give ``B_in == self._B0``.

    The table is literal rather than derived, so it pins the arithmetic too. At
    ``--sg-n-samples 3`` the noise expansion tiles by 3; at ``--internal-batch-size 4``
    over a single noise copy the step expansion tiles by 2 rather than 4, because this
    file runs ``--n-steps 2`` and the step chunk is capped by the step count.

    The ``(1, 1)`` row is the one the parser defaults select, and every other row is a
    reachable arm rather than a hypothetical: a change that moved either default should
    change this table rather than pass silently against it.
    """
    _install(monkeypatch)
    seen = _spy_on_tile_fixed(monkeypatch)
    # GradientSHAP is left at its sequential default, which takes its own bypass, so
    # every tile factor recorded here is SmoothGrad's.
    args = _budget_args(
        "--sg-nt-batch-size", str(sg_nt_batch_size),
        "--internal-batch-size", str(internal_batch_size),
    )
    mod.attribute_one_fold(args, fold=0, device=_CPU)
    assert set(seen) == expected_tile_factors
