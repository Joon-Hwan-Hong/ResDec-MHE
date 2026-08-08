"""Tests for the noise seeding in gradient_shap_smoothgrad_attribution.py.

Both attribution methods draw their noise from PROCESS-WIDE generators inside Captum.
``attribute_one_fold`` forks those once per fold in ``_forked_noise_rng`` and, inside
that scope, reseeds them per (batch, method) from ``_method_noise_seed``. Left ungoverned
they disagree between identical invocations: measured on ROSMAP, per-cell-type Spearman
0.997 between two 5-fold runs at identical settings, against 1.000 for SmoothGrad. These
tests pin:

  * two calls at the same fold and seed produce IDENTICAL GradientSHAP and SmoothGrad
    attributions, even when the process-wide streams start from different states;
  * a change to GradientSHAP's SAMPLING leaves SmoothGrad bit-identical, so the two
    methods are separable and a SmoothGrad diff is evidence about SmoothGrad;
  * the sub-seeds do not alias over ``(baseline_seed, fold, batch_index, method)``, and
    every (batch, method) pair is reseeded in order from its own counter;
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

RNG isolation between tests is the PROJECT's, not this file's. ``tests/conftest.py:452-466``
has an autouse ``set_random_seeds`` that reseeds random, numpy, torch CPU and every torch
CUDA device before EVERY test, so ``_scramble``'s deliberate ``torch.manual_seed`` (the
blunt call the module under test spends a paragraph explaining why it avoids) and the
seed-range test's leftover numpy seed cannot reach a later test. This file therefore needs
no snapshot-and-restore fixture of its own, and should not grow one: measured, a local
fixture changes no observable end-of-session state, so it would be decoration.
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import pytest
import torch
from captum.attr import GradientShap, NoiseTunnel

from tests.support.driver_args import args_for
from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as mod,
)
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

_N_CT = 3
_N_GENES = 4
_CPU = torch.device("cpu")

# Seeds the aliasing tests sweep. 0 is REQUIRED, not decorative: the packed sub-seed is
# 0 there, so it is the only seed at which a collision with the dedicated baseline
# generator's ``baseline_seed + fold`` is possible and therefore the only one at which
# _NOISE_SEED_OFFSET is load-bearing. A sweep starting at 40 leaves the offset free to
# be deleted with every assertion in this file still green.
_ALIAS_SEEDS = (0, *range(40, 50))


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
        "gs_batched_samples": False,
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
    # DERIVED from the driver's own parser: the dict above is applied as OVERRIDES, so a dest
    # the parser gains later arrives at its REAL default rather than being absent and
    # surfacing as AttributeError inside the producer.
    return args_for(mod, **base)


def _install(monkeypatch) -> None:
    """Fake only the checkpoint/model/datamodule load. Captum stays real."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (torch.nn.Module(), _FakeDataModule(), None),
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
    """Control: with the seeding neutered, two identical calls DISAGREE.

    This is the sensitivity check for every reproducibility assertion below. A stand-in
    model or batch that made the attributions constant would satisfy those assertions
    without the seeding existing at all, and this is the only test that would notice.

    BOTH entry points have to go: the fold-level fork and the per-(batch, method)
    reseed inside it each pin the stream on their own, so neutering either alone would
    leave the calls reproducible and the control vacuous.
    """
    _install(monkeypatch)
    monkeypatch.setattr(
        mod, "_forked_noise_rng",
        lambda seed, device: contextlib.nullcontext(),
    )
    monkeypatch.setattr(mod, "_seed_noise_streams", lambda seed, device: None)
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
    # The range INCLUDES 0. _NOISE_SEED_OFFSET is load-bearing only where the packed
    # value is small enough to collide with the dedicated baseline generator's
    # ``baseline_seed + fold``, which at seed 0 fold 0 is 0, so a range starting at 40
    # leaves the offset free to be deleted with every assertion still green.
    seeds = [
        mod._noise_seed(s, f)
        for s in _ALIAS_SEEDS
        for f in range(mod.N_FOLDS)
    ]
    assert len(set(seeds)) == len(seeds)
    for f in range(mod.N_FOLDS):
        assert mod._noise_seed(0, f) != 0 + f


def test_noise_seed_stays_inside_numpys_legal_seed_range():
    """np.random.seed rejects negatives and anything >= 2**32; torch accepts both."""
    for baseline_seed in (-5, 0, 42, 2**31, 2**40):
        for fold in range(mod.N_FOLDS):
            assert 0 <= mod._noise_seed(baseline_seed, fold) < 2**32
            np.random.seed(mod._noise_seed(baseline_seed, fold))


def test_the_fork_is_entered_once_per_fold(monkeypatch):
    """The fork-and-restore scope spans the whole fold loop, entered exactly once.

    It is the save/restore boundary, so re-entering it per batch would snapshot a
    process-wide state the first entry had already displaced and restore that instead
    of the caller's. The per-batch sub-seeding happens INSIDE this one scope.
    """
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
# Each method owns its own stream
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "gs_change",
    [{"gs_n_samples": 7}, {"gs_batched_samples": True}],
    ids=["n_samples", "batched"],
)
def test_changing_gradientshap_sampling_leaves_smoothgrad_identical(
    monkeypatch, gs_change,
):
    """A GradientSHAP-only change must not move SmoothGrad by one bit.

    On a single stream shared by both methods within a fold, GradientSHAP is attributed
    first and SmoothGrad resumes from wherever it stopped, so how many values
    GradientSHAP consumed becomes an input to SmoothGrad. A SmoothGrad diff would then
    not be evidence about SmoothGrad, and a study sweeping GradientSHAP could not read
    the SmoothGrad arm at all. The two parametrizations move different parts of
    GradientSHAP's consumption: how many noise draws it takes, and the order it takes
    them in. ``gs_n_baselines`` is deliberately NOT among them: it resizes a stack drawn
    from the DEDICATED generator and leaves the count of process-wide draws unchanged,
    so it cannot exercise the coupling and would pass either way.
    """
    _install(monkeypatch)
    base = _run(fold=0, scramble=1)
    other = _run(fold=0, scramble=2, **gs_change)
    # Both non-degeneracy legs matter: the change must actually reach GradientSHAP,
    # and an all-zero SmoothGrad would satisfy the equality saying nothing.
    assert not np.array_equal(base["gradientshap"], other["gradientshap"])
    assert np.abs(base["smoothgrad"]).max() > 0.0
    assert np.array_equal(base["smoothgrad"], other["smoothgrad"])


def test_each_method_and_batch_is_reseeded_from_its_own_counter(monkeypatch):
    """Every (batch, method) pair is reseeded, in order, from a distinct sub-seed.

    Distinctness is the point on both axes. One seed per fold shared by both methods is
    the coupling above; one seed reused across batches would hand every batch the
    identical noise, which is the worse defect a fold-level seed avoids.
    """
    _install(monkeypatch)
    assert _N_BATCHES > 1, "the fold must span >1 batch for this to distinguish"
    seeded: list[int] = []
    real = mod._seed_noise_streams

    def _spy(seed, device):
        seeded.append(seed)
        return real(seed, device)

    monkeypatch.setattr(mod, "_seed_noise_streams", _spy)
    _scramble(11)
    mod.attribute_one_fold(_args(), fold=3, device=_CPU)

    expected = [mod._noise_seed(42, 3)] + [
        mod._method_noise_seed(42, 3, b, method)
        for b in range(_N_BATCHES)
        for method in ("gradientshap", "smoothgrad")
    ]
    assert seeded == expected
    assert len(set(seeded)) == len(seeded)


def test_method_noise_seeds_do_not_alias_over_seed_fold_batch_or_method():
    """No two ``(baseline_seed, fold, batch_index, method)`` tuples share a stream.

    Aliasing on any axis silently couples two things that must vary independently: two
    arms of a seed sweep, two folds, two batches, or the two methods.
    """
    seeds = [
        mod._method_noise_seed(s, f, b, m)
        for s in _ALIAS_SEEDS
        for f in range(mod.N_FOLDS)
        for b in range(64)
        for m in ("gradientshap", "smoothgrad")
    ]
    assert len(set(seeds)) == len(seeds)
    # And off the dedicated baseline generator's own ``baseline_seed + fold``, for the
    # reason _NOISE_SEED_OFFSET exists: two torch generators handed the same seed emit
    # the same sequence, so a collision would make the input noise a replica of the
    # gaussian baselines.
    for s in _ALIAS_SEEDS:
        for f in range(mod.N_FOLDS):
            for b in range(64):
                for m in ("gradientshap", "smoothgrad"):
                    assert mod._method_noise_seed(s, f, b, m) != s + f


def test_method_noise_seed_stays_inside_numpys_legal_seed_range():
    """np.random.seed rejects negatives and anything >= 2**32; torch accepts both."""
    for baseline_seed in (-5, 0, 42, 2**31, 2**40):
        for fold in range(mod.N_FOLDS):
            for batch_index in (0, 1, 999):
                for method in ("gradientshap", "smoothgrad"):
                    seed = mod._method_noise_seed(
                        baseline_seed, fold, batch_index, method,
                    )
                    assert 0 <= seed < 2**32
                    np.random.seed(seed)


def test_a_batch_index_past_the_stride_is_refused():
    """At the stride the packing rolls into the next fold's block of seeds.

    Refused rather than wrapped: an aliased batch would silently reuse another fold's
    noise, which no downstream artifact records.
    """
    last = mod._MAX_BATCHES_PER_FOLD - 1
    assert mod._method_noise_seed(42, 0, last, "smoothgrad") >= 0
    with pytest.raises(ValueError, match="alias"):
        mod._method_noise_seed(42, 0, mod._MAX_BATCHES_PER_FOLD, "gradientshap")
    with pytest.raises(ValueError, match="alias"):
        mod._method_noise_seed(42, 0, -1, "gradientshap")


def test_an_unknown_method_name_is_refused():
    """A typo'd method name must not silently land on another method's stream."""
    with pytest.raises(KeyError):
        mod._method_noise_seed(42, 0, 0, "gradient_shap")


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


def _per_batch_baselines(
    captured: list[torch.Tensor], args: argparse.Namespace,
) -> list[torch.Tensor]:
    """Collapse the per-CALL capture to one stack per BATCH.

    The default sequential path issues ``gs_n_samples`` GradientSHAP calls per batch and
    hands every one of them the SAME stack, because the stack is the distribution the
    estimator samples from and redrawing it per call would change the estimator rather
    than the schedule. That re-use is asserted here rather than assumed, so the collapse
    cannot hide a per-call redraw.
    """
    k = int(args.gs_n_samples)
    assert captured and len(captured) % k == 0, (
        f"{len(captured)} GradientSHAP calls is not a whole number of batches at "
        f"gs_n_samples={k}"
    )
    per_batch = []
    for start in range(0, len(captured), k):
        group = captured[start:start + k]
        for stack in group[1:]:
            assert torch.equal(stack, group[0])
        per_batch.append(group[0])
    return per_batch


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

    got_per_batch = _per_batch_baselines(captured, args)
    expected = _expected_baselines(2, args)
    assert len(got_per_batch) == len(expected) == _N_BATCHES
    for got, want in zip(got_per_batch, expected):
        assert torch.equal(got, want)


def test_baseline_draws_are_fold_dependent_and_global_state_independent(monkeypatch):
    """The baseline generator keeps its own per-fold stream, unmoved by the globals."""
    _install(monkeypatch)
    captured = _record_baselines(monkeypatch)
    args = _args()
    _scramble(4)
    mod.attribute_one_fold(args, fold=0, device=_CPU)
    _scramble(5)
    mod.attribute_one_fold(args, fold=0, device=_CPU)
    _scramble(4)
    mod.attribute_one_fold(args, fold=1, device=_CPU)

    per_batch = _per_batch_baselines(captured, args)
    n = _N_BATCHES
    assert len(per_batch) == 3 * n
    fold0_a, fold0_b, fold1 = per_batch[:n], per_batch[n:2 * n], per_batch[2 * n:]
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
    run_device = torch.device("cuda", 0)
    other = torch.device("cuda", 1)
    run_before = torch.cuda.get_rng_state(run_device).clone()
    other_before = torch.cuda.get_rng_state(other).clone()

    with mod._forked_noise_rng(555, run_device):
        # The run device IS reseeded inside the block. Without this the test would pass
        # for a contextmanager that seeded nothing at all, since the only other assertion
        # is that a device did NOT move.
        assert not torch.equal(torch.cuda.get_rng_state(run_device), run_before)

    assert torch.equal(torch.cuda.get_rng_state(other), other_before)
    # And the run device is put back on exit, which is what makes the scope a fork.
    assert torch.equal(torch.cuda.get_rng_state(run_device), run_before)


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
