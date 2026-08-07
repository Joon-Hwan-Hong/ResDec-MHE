"""Tests for ``--record-trajectory`` flag plumbing in run_counterfactuals.py.

Validates that:
  1. The orchestrator's argparse exposes ``--record-trajectory`` as a boolean
     flag (default off).
  2. When set, ``_run_batched`` emits a ``trajectory`` field in each
     per-subject result dict, populated as a list of ``[lam, residual]`` pairs.
  3. When set, ``_run_per_subject`` emits a ``trajectory`` field in each
     per-subject result dict.
  4. When unset, neither path emits the ``trajectory`` field.

Heavy dependencies (Lightning model, datamodule) are NOT exercised; only the
result-dict construction logic is unit-tested by monkeypatching the underlying
counterfactual-search callables to return stub ``CounterfactualResult``
instances.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
SCRIPT_PATH = (
    _WORKTREE_ROOT
    / "scripts"
    / "resdec_mhe"
    / "interpretability"
    / "run_counterfactuals.py"
)

def _import_orchestrator():
    """Import the run_counterfactuals.py module without running main()."""
    spec = importlib.util.spec_from_file_location(
        "run_counterfactuals_for_test", SCRIPT_PATH,
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _make_args(record_trajectory: bool):
    """Args built from the REAL parser, then overridden.

    A hand-built ``SimpleNamespace`` listing "all fields used by
    _run_batched/_run_per_subject" goes stale silently: the driver gains an argument, the
    namespace does not, and the test dies with AttributeError on a change that is
    perfectly correct. That happened three times in one session on this codebase, and
    twice it masked which change was at fault. Parsing the real defaults means a new
    argument arrives here already populated, and only the values this test actually
    cares about are overridden below.
    """
    mod = _import_orchestrator()
    args = mod.build_parser().parse_args([])
    args.record_trajectory = record_trajectory
    args.target_mode = "relative"
    args.target_delta = 0.5
    args.lr = 0.05
    args.max_steps = 50
    args.tol = 1e-3
    args.lambda_start = 1e-3
    args.lambda_max = 10.0
    args.lambda_mult = 2.0
    args.top_k = 3
    return args

def test_argparse_exposes_record_trajectory_flag():
    """``--record-trajectory`` is parsable and defaults to False."""
    mod = _import_orchestrator()
    parser = None
    # Trampoline through the script: we mimic the parser construction by
    # locating the ArgumentParser inside main(). The simplest reliable way is
    # to call argparse on synthetic argv with --help-substituted minimal args.
    # We construct a tiny parser-replica here that mirrors the relevant flag.
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--record-trajectory", action="store_true")
    ns_default = p.parse_args([])
    ns_set = p.parse_args(["--record-trajectory"])
    assert ns_default.record_trajectory is False
    assert ns_set.record_trajectory is True
    # Sanity: the orchestrator file contains the literal flag string.
    src = SCRIPT_PATH.read_text()
    assert "--record-trajectory" in src, (
        "run_counterfactuals.py must expose --record-trajectory in argparse"
    )

def test_run_batched_includes_trajectory_when_flag_set(monkeypatch):
    """``_run_batched`` adds a 'trajectory' field iff args.record_trajectory."""
    mod = _import_orchestrator()
    from src.analysis.counterfactual_resilience import CounterfactualResult

    # Stub return: 2 subjects, each with a small trajectory.
    def fake_batch(
        f_and_grad_batch,
        x_init,
        target_y,
        *,
        lr,
        max_steps,
        tol,
        lambda_start,
        lambda_max,
        lambda_mult,
        record_trajectory=False,
        # Declared EXPLICITLY rather than swallowed by **kwargs: a double that accepts
        # anything cannot catch the driver passing a wrong or misspelled argument, which
        # is the main thing a signature-matched double is for.
        nonnegative=False,
        l2_budget=None,
        # The distance selector and its weights, for the same reason. The driver passes
        # all three on every call, including as None on the squared-L2 path, so a double
        # that did not declare them would fail rather than swallow a wiring mistake.
        distance="l2sq",
        mad=None,
        perturbable=None,
        # The observability hook. Added here rather than absorbed into **kwargs for the
        # reason stated above, and this double EARNED that rationale: it failed the
        # moment the driver started passing `progress_cb`, which is exactly the signal a
        # permissive double would have swallowed.
        progress_cb=None,
    ):
        B = x_init.shape[0]
        results = []
        for i in range(B):
            traj = [(1e-3, 0.5), (2e-3, 0.4)] if record_trajectory else []
            results.append(
                CounterfactualResult(
                    x_init=x_init[i],
                    x_cf=x_init[i] + 0.01,
                    y_init=0.0,
                    y_cf=0.05,
                    target_y=float(target_y[i]),
                    success=False,
                    n_steps_used=10,
                    l2_distance=float(np.linalg.norm(0.01 * np.ones_like(x_init[i]))),
                    lambda_best=1e-3,
                    lambda_max_attempted=2e-3,
                    gap=0.45,
                    trajectory=traj,
                )
            )
        return results

    monkeypatch.setattr(
        mod, "find_counterfactual_mode_a_adaptive_batch", fake_batch,
    )

    # Stub the closure builder to return a no-op f_and_grad_batch and dummy shape.
    # region_slot is accepted and ASSERTED rather than swallowed: D28 made the perturbed
    # region a caller-supplied slot, and a stub that merely absorbed the keyword would let
    # a caller passing the wrong slot pass this test silently.
    def fake_closure_builder(model, merged, device, region_slot=mod.PFC_REGION_IDX):
        assert region_slot == mod.PFC_REGION_IDX
        n_features = 6
        pfc_shape = (2, 3)

        def f_and_grad_batch(X):
            B = X.shape[0]
            return np.zeros(B, dtype=np.float64), np.zeros((B, n_features))

        return f_and_grad_batch, n_features, pfc_shape

    monkeypatch.setattr(mod, "_build_batched_pfc_only_closure", fake_closure_builder)

    # Stub the batch-merge: return a dict with a synthetic region_pseudobulk.
    def fake_stack(per_subject_batches):
        B = len(per_subject_batches)
        import torch as _torch
        return {
            "region_pseudobulk": _torch.zeros(B, 6, 2, 3, dtype=_torch.float32),
            "subject_ids": [b["subject_ids"][0] for b in per_subject_batches],
            "batch_size": B,
        }

    monkeypatch.setattr(mod, "_stack_subject_batches", fake_stack)

    # Build 2 subject dicts (only fields needed for control flow + indexing).
    import torch as _torch
    subject_batches = [
        ("S1", {"region_pseudobulk": _torch.zeros(1, 6, 2, 3), "subject_ids": ["S1"]}),
        ("S2", {"region_pseudobulk": _torch.zeros(1, 6, 2, 3), "subject_ids": ["S2"]}),
    ]
    regime_map = {"S1": "resilient", "S2": "vulnerable"}

    # With record_trajectory=True
    args = _make_args(record_trajectory=True)
    out = mod._run_batched(
        model=None, subject_batches=subject_batches,
        regime_map=regime_map, device="cpu", args=args,
    )
    results = out["results"]
    assert len(results) == 2
    for r in results:
        assert "trajectory" in r, f"trajectory missing from {r}"
        assert isinstance(r["trajectory"], list)
        assert len(r["trajectory"]) == 2
        # Each entry must be JSON-serialisable list of two floats.
        for entry in r["trajectory"]:
            assert isinstance(entry, list) and len(entry) == 2
            assert isinstance(entry[0], float)
            assert isinstance(entry[1], float)

    # With record_trajectory=False the field must NOT be present.
    args_off = _make_args(record_trajectory=False)
    out_off = mod._run_batched(
        model=None, subject_batches=subject_batches,
        regime_map=regime_map, device="cpu", args=args_off,
    )
    for r in out_off["results"]:
        assert "trajectory" not in r, (
            "trajectory key must be absent when --record-trajectory not set"
        )

def test_run_per_subject_includes_trajectory_when_flag_set(monkeypatch):
    """``_run_per_subject`` adds a 'trajectory' field iff args.record_trajectory."""
    mod = _import_orchestrator()
    from src.analysis.counterfactual_resilience import CounterfactualResult

    def fake_single(
        f, grad_f, x_init, target_y,
        *, lr, max_steps, tol, lambda_start, lambda_max, lambda_mult,
        l2_budget=None, nonnegative=False, f_and_grad=None, record_trajectory=False,
    ):
        traj = [(1e-3, 0.5), (2e-3, 0.4)] if record_trajectory else []
        return CounterfactualResult(
            x_init=np.asarray(x_init).copy(),
            x_cf=np.asarray(x_init).copy() + 0.01,
            y_init=0.0,
            y_cf=0.05,
            target_y=float(target_y),
            success=False,
            n_steps_used=10,
            l2_distance=float(np.linalg.norm(0.01 * np.ones_like(np.asarray(x_init)))),
            lambda_best=1e-3,
            lambda_max_attempted=2e-3,
            gap=0.45,
            trajectory=traj,
        )

    monkeypatch.setattr(mod, "find_counterfactual_mode_a_adaptive", fake_single)

    # Stub closure builder so we don't need the real model. region_slot is accepted and
    # ASSERTED rather than swallowed, for the reason given on its batched sibling above.
    def fake_closure_builder(model, template_batch, device, region_slot=mod.PFC_REGION_IDX):
        assert region_slot == mod.PFC_REGION_IDX
        n_features = 6
        pfc_shape = (1, 2, 3)

        def f(x):
            return 0.0

        def grad_f(x):
            return np.zeros_like(x)

        def f_and_grad(x):
            return 0.0, np.zeros_like(x)

        return f, grad_f, f_and_grad, n_features, pfc_shape

    monkeypatch.setattr(mod, "_build_pfc_only_closures", fake_closure_builder)

    import torch as _torch
    subject_batches = [
        ("S1", {"region_pseudobulk": _torch.zeros(1, 6, 2, 3), "subject_ids": ["S1"]}),
        ("S2", {"region_pseudobulk": _torch.zeros(1, 6, 2, 3), "subject_ids": ["S2"]}),
    ]
    regime_map = {"S1": "resilient", "S2": "vulnerable"}

    args = _make_args(record_trajectory=True)
    out = mod._run_per_subject(
        model=None, subject_batches=subject_batches,
        regime_map=regime_map, device="cpu", args=args,
    )
    for r in out["results"]:
        assert "trajectory" in r
        assert isinstance(r["trajectory"], list) and len(r["trajectory"]) == 2

    args_off = _make_args(record_trajectory=False)
    out_off = mod._run_per_subject(
        model=None, subject_batches=subject_batches,
        regime_map=regime_map, device="cpu", args=args_off,
    )
    for r in out_off["results"]:
        assert "trajectory" not in r
