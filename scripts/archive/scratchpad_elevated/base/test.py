"""Tests for the per-fold noise seeding in gradient_shap_smoothgrad_attribution.py.

Both attribution methods draw their noise from PROCESS-WIDE generators inside Captum,
which the script used to leave ungoverned, so two identical invocations disagreed
(measured on ROSMAP: per-cell-type Spearman 0.997 between two 5-fold runs at identical
settings, versus 1.000 for SmoothGrad). ``attribute_one_fold`` now seeds those streams
once per fold inside ``_forked_noise_rng``. These tests pin:

  * two calls at the same fold and seed produce IDENTICAL GradientSHAP and SmoothGrad
    attributions, even when the process-wide streams start from different states;
  * different folds draw DIFFERENT noise (seeding every fold alike would be a worse
    defect than the one being fixed);
  * the DEDICATED baseline generator's draws are unchanged, pinned against an
    independently seeded recomputation of the pre-edit behaviour;
  * the SmoothGrad call and its parameters are untouched;
  * the process-wide torch and numpy states are the same before and after the call
    (``fork_rng`` plus an explicit numpy save/restore).

They are GPU-free and load no checkpoint: the checkpoint pick, the model load and the
datamodule are monkeypatched. The two Captum drivers and the wrapper are REAL, because
the property under test is what Captum's own sampling does, which a fake attribute()
returning zeros cannot show. The stand-in wrapper is deliberately NONLINEAR: a linear
function's gradient does not depend on the input noise at all, so a linear stand-in
would make every one of these tests pass whether or not the seeding exists.

CUDA is not exercised here. The torch noise is drawn on the INPUT'S device
(``captum/attr/_core/noise_tunnel.py:349-357``), so a GPU run seeds the device
generator rather than the CPU one; ``_forked_noise_rng`` forks and seeds exactly the
run device, and that branch is unreachable from a CPU-only test.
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

    def __init__(self, inner=None):
        super().__init__()
        self.inner = None  # the script nests the two wrappers; the inner one is unused
        self.w = torch.nn.Parameter(
            torch.linspace(-1.0, 1.0, _N_CT * _N_GENES).reshape(_N_CT, _N_GENES),
        )
        self.fixed: dict | None = None

    def set_fixed_inputs(self, batch: dict) -> None:
        self.fixed = batch

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        return torch.tanh((pseudobulk * self.w).sum(dim=(1, 2)))


class _FakeDataModule:
    def __init__(self, batches):
        self._batches = batches

    def val_dataloader(self):
        return list(self._batches)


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


_BATCHES = [_batch(0), _batch(1)]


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
        lambda *a, **k: (object(), _FakeDataModule(_BATCHES), None),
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


def _numpy_states_equal(a, b) -> bool:
    return (
        a[0] == b[0]
        and np.array_equal(a[1], b[1])
        and a[2:] == b[2:]
    )


# --------------------------------------------------------------------------- #
# The defect this seeding fixes, and that it is fixed
# --------------------------------------------------------------------------- #
def test_the_stand_in_can_see_the_defect_the_seeding_fixes(monkeypatch):
    """Control: with ``_forked_noise_rng`` neutered, two identical calls DISAGREE.

    This is the sensitivity check for every reproducibility assertion below. If the
    stand-in model or the batch made the attributions constant, the tests would pass
    with the seeding deleted, and this one would be the only thing to notice.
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


def test_noise_seed_stays_inside_numpys_legal_seed_range():
    """np.random.seed rejects negatives and anything >= 2**32; torch accepts both."""
    for baseline_seed in (-5, 0, 42, 2**31, 2**40):
        for fold in range(mod.N_FOLDS):
            assert 0 <= mod._noise_seed(baseline_seed, fold) < 2**32
            np.random.seed(mod._noise_seed(baseline_seed, fold))


def test_the_noise_rng_is_seeded_once_per_fold_not_once_per_batch(monkeypatch):
    """A per-batch reseed would hand every batch the same noise."""
    _install(monkeypatch)
    assert len(_BATCHES) > 1, "the fold must span >1 batch for this to distinguish"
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
    """The PRE-EDIT baseline draws, recomputed from a freshly seeded dedicated generator.

    Seed and generator construction are spelled out here rather than imported, so a
    change to either in the producer shows up as a failure instead of moving both sides.
    """
    rng = torch.Generator(device=_CPU).manual_seed(int(args.baseline_seed) + fold)
    return [
        mod._make_gradient_shap_baselines(
            b["pseudobulk"], n_baselines=int(args.gs_n_baselines),
            stdev_scale=float(args.gs_stdevs), rng=rng,
        )
        for b in _BATCHES
    ]


def test_dedicated_baseline_generator_draws_are_unchanged(monkeypatch):
    """The baseline stack still comes from ``Generator(device).manual_seed(seed+fold)``.

    Pinned against an independent recomputation of the pre-edit draw, so seeding the
    process-wide streams cannot be moving the baselines as well as the noise.
    """
    _install(monkeypatch)
    captured = _record_baselines(monkeypatch)
    args = _args()
    _scramble(3)
    mod.attribute_one_fold(args, fold=2, device=_CPU)

    expected = _expected_baselines(2, args)
    assert len(captured) == len(expected) == len(_BATCHES)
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

    n = len(_BATCHES)
    fold0_a, fold0_b, fold1 = captured[:n], captured[n:2 * n], captured[2 * n:]
    for got, want in zip(fold0_a, fold0_b):
        assert torch.equal(got, want)
    assert not torch.equal(fold0_a[0], fold1[0])


def test_smoothgrad_call_parameters_are_unchanged(monkeypatch):
    """SmoothGrad is still NoiseTunnel(IG) at the same settings, on a zero baseline."""
    _install(monkeypatch)
    calls: list[dict] = []

    class _RecordingNoiseTunnel:
        def __init__(self, ig):
            self._inner = NoiseTunnel(ig)

        def attribute(self, inputs, **kwargs):
            calls.append(dict(kwargs))
            return self._inner.attribute(inputs, **kwargs)

    monkeypatch.setattr(mod, "NoiseTunnel", _RecordingNoiseTunnel)
    args = _args()
    _scramble(6)
    mod.attribute_one_fold(args, fold=0, device=_CPU)

    assert len(calls) == len(_BATCHES)
    for call in calls:
        assert call["nt_type"] == "smoothgrad"
        assert call["nt_samples"] == args.sg_n_samples
        assert call["nt_samples_batch_size"] is None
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

    mod.attribute_one_fold(_args(), fold=0, device=_CPU)

    assert torch.equal(torch.get_rng_state(), torch_before)
    assert _numpy_states_equal(np.random.get_state(), numpy_before)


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
