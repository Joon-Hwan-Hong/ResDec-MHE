"""Tests for the per-fold noise seeding in gradient_shap_smoothgrad_attribution.py.

Both attribution methods draw their noise from PROCESS-WIDE generators inside Captum.
``attribute_one_fold`` seeds those once per fold inside ``_forked_noise_rng``. Left
ungoverned they disagree between identical invocations: measured on ROSMAP, per-cell-type
Spearman 0.997 between two 5-fold runs at identical settings, against 1.000 for
SmoothGrad. These tests pin:

  * two calls at the same fold and seed produce IDENTICAL GradientSHAP and SmoothGrad
    attributions, even when the process-wide streams start from different states;
  * different folds, and different seeds, draw DIFFERENT noise (one stream shared by
    every fold would be a worse defect than an ungoverned one);
  * the DEDICATED baseline generator draws from its own ``seed + fold`` stream, pinned
    against an independently seeded recomputation;
  * the SmoothGrad call and its parameters are what the script declares;
  * the process-wide torch CPU, torch CUDA and numpy states are the same after the call
    as before it (``fork_rng`` plus an explicit numpy save/restore);
  * the fork covers the run device ALONE, so a second GPU's generator is untouched.

Most are GPU-free and load no checkpoint: the checkpoint pick, the model load and the
datamodule are monkeypatched. The two Captum drivers and the wrapper are REAL, because
the property under test is what Captum's own sampling does, which a fake attribute()
returning zeros cannot show. The stand-in wrapper is deliberately NONLINEAR: a linear
function's gradient does not depend on the input noise at all, so a linear stand-in
would make every one of these tests pass whether or not the seeding exists.

Two tests are CUDA-gated, because the torch noise is drawn on the INPUT'S device
(``captum/attr/_core/noise_tunnel.py:349-357``): a GPU run seeds the device generator
rather than the CPU one, and neither the device branch nor the second-device scope claim
is reachable from a CPU-only run. Nothing here runs an attribution on a GPU; the gated
tests exercise the seeding plumbing only.
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import pytest
import torch
from captum.attr import GradientShap, NoiseTunnel

from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as mod,
)
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

_N_CT = 3
_N_GENES = 4
_CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _restore_global_rng_streams():
    """Snapshot and restore every global RNG stream this file writes to.

    This file writes to all three deliberately: ``_scramble`` calls ``torch.manual_seed``
    (which reaches every visible CUDA device through ``cuda.manual_seed_all``, the exact
    blunt call the module under test documents at length why it avoids) and the
    seed-range test leaves numpy's global stream seeded.

    Cross-test pollution is ALREADY prevented by the project's own autouse
    ``set_random_seeds`` (``tests/conftest.py:452-466``), which reseeds random, numpy,
    torch CPU and all torch CUDA devices before EVERY test. Measured: adding or removing
    this fixture changes no observable end-of-session state. It is kept as local
    defence-in-depth so this file's isolation is legible where the scrambling happens,
    rather than resting on a conftest fixture three directories away that this file
    neither names nor controls.
    """
    cpu_state = torch.get_rng_state().clone()
    cuda_states = (
        [torch.cuda.get_rng_state(d).clone() for d in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else []
    )
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        for d, state in enumerate(cuda_states):
            torch.cuda.set_rng_state(state, d)
        np.random.set_state(numpy_state)


# --------------------------------------------------------------------------- #
# Stand-ins
# --------------------------------------------------------------------------- #
class _TinyWrapper(torch.nn.Module):
    """Stands in for BOTH ``_ResDecCompositeWrapper`` and ``_BatchTilingWrapper``.

    A REAL ``nn.Module`` so the REAL GradientSHAP / SmoothGrad drivers run against it
    and draw their real noise. ``tanh`` makes the gradient input-dependent, which is
    what lets the noise reach the attributions at all. Weights are ``linspace``, so
    constructing it consumes no RNG and cannot itself perturb the streams under test.
    """

    def __init__(self, wrapped):
        # The script nests the two wrappers, ``_BatchTilingWrapper(_ResDec...(model))``,
        # so this stands in at both levels and is handed a model at one and a wrapper at
        # the other. Neither is used: the stand-in IS the attributed function.
        super().__init__()
        self.wrapped = wrapped
        self.w = torch.nn.Parameter(
            torch.linspace(-1.0, 1.0, _N_CT * _N_GENES).reshape(_N_CT, _N_GENES),
        )
        self.fixed: dict | None = None

    def set_fixed_inputs(self, batch: dict) -> None:
        self.fixed = batch

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        return torch.tanh((pseudobulk * self.w).sum(dim=(1, 2)))


class _FakeDataModule:
    """dm stub whose ``val_dataloader`` builds FRESH batches on every call."""

    def val_dataloader(self):
        return _batches()


def _batch(i: int) -> dict:
    """A single-subject batch with NONZERO pseudobulk.

    ``_make_gradient_shap_baselines`` scales its gaussians by ``pseudobulk.std()`` and
    substitutes 1e-3 when that is zero, so an all-zero batch would collapse the baseline
    stack to near-nothing and hide the very draws these tests pin.
    """
    pb = torch.linspace(0.1, 1.0, _N_CT * _N_GENES).reshape(1, _N_CT, _N_GENES) + i
    return {
        "subject_ids": [f"s{i}"],
        "pseudobulk": pb,
        "metadata": torch.zeros(1, 8),
    }


_N_BATCHES = 2


def _batches() -> list[dict]:
    """Fresh batch objects, and fresh tensors inside them, on every call.

    A single module-level list handed to Captum by identity would rest the isolation of
    every test in this file on a third-party library never mutating an input in place.
    Nothing in captum 0.8.0 is observed to do so (its ``requires_grad_()`` calls land on
    freshly built noised copies, ``noise_tunnel.py:331`` and ``gradient_shap.py:437``),
    but that is a property of a pinned version, not a guarantee, and it is cheaper to
    stop depending on it than to re-verify it at every upgrade.
    """
    return [_batch(i) for i in range(_N_BATCHES)]


def _args(**overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "n_steps": 4,
        "internal_batch_size": 1,
        "gs_n_samples": 4,
        "gs_n_baselines": 3,
        "gs_stdevs": 0.1,
        "sg_n_samples": 4,
        "sg_stdevs": 0.1,
        "sg_nt_batch_size": 0,
        "baseline_seed": 42,
        "metadata_path": None,
        "precomputed_dir": None,
        "attribution_batch_size": 1,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": "none",
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _install(monkeypatch) -> None:
    """Fake only the checkpoint/model/datamodule load. Captum stays real."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (object(), _FakeDataModule(), None),
    )
    monkeypatch.setattr(mod, "_ResDecCompositeWrapper", _TinyWrapper)
    monkeypatch.setattr(mod, "_BatchTilingWrapper", _TinyWrapper)


def _scramble(tag: int) -> None:
    """Put both process-wide streams in an arbitrary, run-dependent state.

    Without this the two "identical" calls would start from the SAME global state and
    agree whether or not the seeding exists, which is precisely how a reproducibility
    test passes vacuously.
    """
    torch.manual_seed(10_000 + tag)
    np.random.seed(20_000 + tag)


def _run(fold: int, scramble: int, **arg_overrides) -> dict:
    _scramble(scramble)
    return mod.attribute_one_fold(_args(**arg_overrides), fold=fold, device=_CPU)


def _cuda_states() -> list[torch.Tensor]:
    """Every visible CUDA device's generator state, or [] with no device."""
    if not torch.cuda.is_available():
        return []
    return [
        torch.cuda.get_rng_state(d).clone() for d in range(torch.cuda.device_count())
    ]


def _numpy_states_equal(a, b) -> bool:
    return (
        a[0] == b[0]
        and np.array_equal(a[1], b[1])
        and a[2:] == b[2:]
    )


# --------------------------------------------------------------------------- #
# Reproducibility of the seeded noise stream
# --------------------------------------------------------------------------- #
def test_unseeded_calls_disagree_so_the_reproducibility_pins_are_not_vacuous(monkeypatch):
    """Control: with ``_forked_noise_rng`` neutered, two identical calls DISAGREE.

    This is the sensitivity check for every reproducibility assertion below. A stand-in
    model or batch that made the attributions constant would satisfy those assertions
    without the seeding existing at all, and this is the only test that would notice.
    """
    _install(monkeypatch)
    monkeypatch.setattr(
        mod, "_forked_noise_rng",
        lambda seed, device: contextlib.nullcontext(),
    )
    a = _run(fold=0, scramble=1)
    b = _run(fold=0, scramble=2)
    assert not np.array_equal(a["gradientshap"], b["gradientshap"])
    assert not np.array_equal(a["smoothgrad"], b["smoothgrad"])


def test_identical_calls_reproduce_both_attributions(monkeypatch):
    """Same fold, same --baseline-seed, different starting global states -> identical."""
    _install(monkeypatch)
    a = _run(fold=0, scramble=1)
    b = _run(fold=0, scramble=2)
    # Non-degenerate: a stand-in that attributed all zeros would satisfy the equality
    # below without saying anything about the seeding.
    assert np.abs(a["gradientshap"]).max() > 0.0
    assert np.abs(a["smoothgrad"]).max() > 0.0
    assert np.array_equal(a["gradientshap"], b["gradientshap"])
    assert np.array_equal(a["smoothgrad"], b["smoothgrad"])


def test_a_different_baseline_seed_draws_different_noise(monkeypatch):
    """--baseline-seed still moves the stream, so the seed is not a no-op constant."""
    _install(monkeypatch)
    a = _run(fold=0, scramble=1)
    b = _run(fold=0, scramble=1, baseline_seed=7)
    assert not np.array_equal(a["smoothgrad"], b["smoothgrad"])
    assert not np.array_equal(a["gradientshap"], b["gradientshap"])


def test_different_folds_draw_different_noise(monkeypatch):
    """Every fold must get its OWN stream.

    SmoothGrad is the isolating assertion: it uses a fixed zero baseline and never
    touches the dedicated baseline generator, so its fold-to-fold difference can only
    come from the per-fold noise seed. GradientSHAP would differ across folds through
    the baseline generator alone, so on its own it would not catch a fold-invariant
    noise seed.
    """
    _install(monkeypatch)
    a = _run(fold=0, scramble=1)
    b = _run(fold=1, scramble=1)
    assert not np.array_equal(a["smoothgrad"], b["smoothgrad"])
    assert not np.array_equal(a["gradientshap"], b["gradientshap"])


def test_noise_seed_is_distinct_from_the_dedicated_baseline_generator_seed():
    """Two torch generators handed the SAME seed emit the SAME sequence.

    So the process-wide noise seed must not be the dedicated baseline generator's
    ``baseline_seed + fold``; if it were, NoiseTunnel's input noise would be a replica
    of the gaussian baselines rather than an independent draw.
    """
    g_a = torch.Generator().manual_seed(42)
    g_b = torch.Generator().manual_seed(42)
    assert torch.equal(torch.randn(6, generator=g_a), torch.randn(6, generator=g_b))

    for fold in range(mod.N_FOLDS):
        assert mod._noise_seed(42, fold) != 42 + fold
    assert len({mod._noise_seed(42, f) for f in range(mod.N_FOLDS)}) == mod.N_FOLDS


def test_noise_seeds_do_not_alias_across_seed_and_fold():
    """No two (baseline_seed, fold) pairs share a stream.

    Under a plain ``baseline_seed + fold`` derivation ``(42, fold=1)`` and ``(43, fold=0)``
    collide, which would silently give two arms of a seed-sensitivity sweep the identical
    noise. Scaling the seed by ``N_FOLDS`` is what separates them, and nothing else in
    this file would notice if that scaling were dropped.
    """
    assert mod._noise_seed(42, 1) != mod._noise_seed(43, 0)
    seeds = [
        mod._noise_seed(s, f)
        for s in range(40, 50)
        for f in range(mod.N_FOLDS)
    ]
    assert len(set(seeds)) == len(seeds)


def test_noise_seed_stays_inside_numpys_legal_seed_range():
    """np.random.seed rejects negatives and anything >= 2**32; torch accepts both."""
    for baseline_seed in (-5, 0, 42, 2**31, 2**40):
        for fold in range(mod.N_FOLDS):
            assert 0 <= mod._noise_seed(baseline_seed, fold) < 2**32
            np.random.seed(mod._noise_seed(baseline_seed, fold))


def test_the_noise_rng_is_seeded_once_per_fold_not_once_per_batch(monkeypatch):
    """A per-batch reseed would hand every batch the same noise."""
    _install(monkeypatch)
    assert _N_BATCHES > 1, "the fold must span >1 batch for this to distinguish"
    seeds: list[int] = []
    real = mod._forked_noise_rng

    def _spy(seed, device):
        seeds.append(seed)
        return real(seed, device)

    monkeypatch.setattr(mod, "_forked_noise_rng", _spy)
    _scramble(8)
    mod.attribute_one_fold(_args(), fold=3, device=_CPU)
    assert seeds == [mod._noise_seed(42, 3)]


# --------------------------------------------------------------------------- #
# The dedicated baseline generator, and SmoothGrad, are untouched
# --------------------------------------------------------------------------- #
def _record_baselines(monkeypatch) -> list[torch.Tensor]:
    """Install a GradientShap that records the baseline stack it is handed.

    Delegates to a REAL ``GradientShap`` rather than subclassing it: captum declares
    ``attribute`` through typing overloads, and narrowing them in a subclass is an LSP
    violation the type checker reports.
    """
    captured: list[torch.Tensor] = []

    class _RecordingGradientShap:
        def __init__(self, wrapper):
            self._inner = GradientShap(wrapper)

        def attribute(self, inputs, **kwargs):
            captured.append(kwargs["baselines"].detach().clone())
            return self._inner.attribute(inputs, **kwargs)

    monkeypatch.setattr(mod, "GradientShap", _RecordingGradientShap)
    return captured


def _expected_baselines(fold: int, args: argparse.Namespace) -> list[torch.Tensor]:
    """The baseline draws a dedicated generator at ``baseline_seed + fold`` produces.

    Seed and generator construction are spelled out here rather than imported, so a
    change to either in the producer shows up as a failure instead of moving both sides.
    """
    rng = torch.Generator(device=_CPU).manual_seed(int(args.baseline_seed) + fold)
    return [
        mod._make_gradient_shap_baselines(
            b["pseudobulk"], n_baselines=int(args.gs_n_baselines),
            stdev_scale=float(args.gs_stdevs), rng=rng,
        )
        for b in _batches()
    ]


def test_dedicated_baseline_generator_owns_the_baseline_draws(monkeypatch):
    """The baseline stack comes from ``Generator(device).manual_seed(seed + fold)``.

    Pinned against an independent recomputation of that draw, so seeding the
    process-wide streams cannot be moving the baselines as well as the noise.
    """
    _install(monkeypatch)
    captured = _record_baselines(monkeypatch)
    args = _args()
    _scramble(3)
    mod.attribute_one_fold(args, fold=2, device=_CPU)

    expected = _expected_baselines(2, args)
    assert len(captured) == len(expected) == _N_BATCHES
    for got, want in zip(captured, expected):
        assert torch.equal(got, want)


def test_baseline_draws_are_fold_dependent_and_global_state_independent(monkeypatch):
    """The baseline generator keeps its own per-fold stream, unmoved by the globals."""
    _install(monkeypatch)
    captured = _record_baselines(monkeypatch)
    _scramble(4)
    mod.attribute_one_fold(_args(), fold=0, device=_CPU)
    _scramble(5)
    mod.attribute_one_fold(_args(), fold=0, device=_CPU)
    _scramble(4)
    mod.attribute_one_fold(_args(), fold=1, device=_CPU)

    n = _N_BATCHES
    fold0_a, fold0_b, fold1 = captured[:n], captured[n:2 * n], captured[2 * n:]
    for got, want in zip(fold0_a, fold0_b):
        assert torch.equal(got, want)
    assert not torch.equal(fold0_a[0], fold1[0])


@pytest.mark.parametrize("sg_nt_batch_size", [0, 4])
def test_smoothgrad_call_parameters_are_as_declared(monkeypatch, sg_nt_batch_size):
    """SmoothGrad is NoiseTunnel(IG) at the declared settings, on a zero baseline.

    Parametrized over both sides of ``int(args.sg_nt_batch_size) or None``: 0 is the
    sentinel that must reach captum as ``None``, and a non-zero value must pass straight
    through. Testing only the sentinel would leave the pass-through arm unexercised.
    """
    _install(monkeypatch)
    calls: list[dict] = []

    class _RecordingNoiseTunnel:
        def __init__(self, ig):
            self._inner = NoiseTunnel(ig)

        def attribute(self, inputs, **kwargs):
            calls.append(dict(kwargs))
            return self._inner.attribute(inputs, **kwargs)

    monkeypatch.setattr(mod, "NoiseTunnel", _RecordingNoiseTunnel)
    args = _args(sg_nt_batch_size=sg_nt_batch_size)
    _scramble(6)
    mod.attribute_one_fold(args, fold=0, device=_CPU)

    expected_nt_batch = sg_nt_batch_size or None
    assert len(calls) == _N_BATCHES
    for call in calls:
        assert call["nt_type"] == "smoothgrad"
        assert call["nt_samples"] == args.sg_n_samples
        assert call["nt_samples_batch_size"] == expected_nt_batch
        assert call["stdevs"] == args.sg_stdevs
        assert call["n_steps"] == args.n_steps
        assert call["internal_batch_size"] == args.internal_batch_size
        assert torch.equal(call["baselines"], torch.zeros_like(call["baselines"]))


# --------------------------------------------------------------------------- #
# Scope: the seeding must not leak
# --------------------------------------------------------------------------- #
def test_seeding_does_not_leak_into_the_process_wide_rng(monkeypatch):
    """Both global streams are the same after the call as before it.

    Seeding a process-wide generator is a side effect on everything downstream in the
    process, including the folds that run after this one.
    """
    _install(monkeypatch)
    _scramble(9)
    torch_before = torch.get_rng_state().clone()
    numpy_before = np.random.get_state()
    # CUDA too, where a device is present: this call runs on CPU, so ANY movement of a
    # device stream is one the contextmanager reset without forking and cannot restore.
    cuda_before = _cuda_states()

    mod.attribute_one_fold(_args(), fold=0, device=_CPU)

    assert torch.equal(torch.get_rng_state(), torch_before)
    assert _numpy_states_equal(np.random.get_state(), numpy_before)
    for got, want in zip(_cuda_states(), cuda_before):
        assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_forked_noise_rng_seeds_and_restores_the_cuda_stream():
    """The DEVICE branch, which no CPU-only test reaches.

    The torch noise is drawn on the input's device
    (``captum/attr/_core/noise_tunnel.py:349-357``), so on the deployed GPU path the
    CUDA generator is the one that has to be seeded and restored, and a CPU run seeds
    the wrong stream entirely. ``main`` builds an INDEX-LESS ``torch.device("cuda")``,
    which is what is passed here: forking and seeding both have to resolve it. No
    attribution runs; this is the seeding plumbing only.
    """
    device = torch.device("cuda")
    torch.cuda.manual_seed(1234)
    ambient = torch.cuda.get_rng_state(device).clone()
    outside = torch.randn(4, device=device)

    torch.cuda.set_rng_state(ambient, device)
    with mod._forked_noise_rng(777, device):
        first = torch.randn(4, device=device)
    with mod._forked_noise_rng(777, device):
        second = torch.randn(4, device=device)

    assert torch.equal(first, second)
    assert not torch.equal(first, outside)
    assert torch.equal(torch.cuda.get_rng_state(device), ambient)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second CUDA device")
def test_forked_noise_rng_leaves_a_second_devices_generator_alone():
    """The run device's generator is seeded; every OTHER device's is untouched.

    This is the load-bearing claim of the whole contextmanager, and the reason it seeds
    ``default_generator`` plus a per-device ``cuda.manual_seed`` instead of the one-line
    ``torch.manual_seed``. That call routes through ``cuda.manual_seed_all``, so it
    reseeds EVERY visible device, while ``fork_rng`` only ever restores the devices it
    was handed. On a two-GPU box that silently resets the second device's stream and
    never puts it back. Nothing else in this file can see that: with a single device
    forked and seeded, the blunt and the scoped versions are indistinguishable.
    """
    torch.cuda.manual_seed_all(4321)
    other = torch.device("cuda", 1)
    other_before = torch.cuda.get_rng_state(other).clone()

    with mod._forked_noise_rng(555, torch.device("cuda", 0)):
        pass

    assert torch.equal(torch.cuda.get_rng_state(other), other_before)


def test_seeding_is_restored_even_when_the_loop_raises(monkeypatch):
    """A failure inside the attribution loop must not leave the streams reseeded."""
    _install(monkeypatch)

    class _Boom:
        def __init__(self, wrapper):
            self.wrapper = wrapper

        def attribute(self, inputs, **kwargs):
            raise RuntimeError("attribution blew up")

    monkeypatch.setattr(mod, "GradientShap", _Boom)
    _scramble(10)
    torch_before = torch.get_rng_state().clone()
    numpy_before = np.random.get_state()

    try:
        mod.attribute_one_fold(_args(), fold=0, device=_CPU)
    except RuntimeError:
        pass
    else:  # pragma: no cover - the stand-in always raises
        raise AssertionError("expected the stand-in GradientShap to raise")

    assert torch.equal(torch.get_rng_state(), torch_before)
    assert _numpy_states_equal(np.random.get_state(), numpy_before)
