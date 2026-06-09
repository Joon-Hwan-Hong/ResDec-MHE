"""Tests for src/analysis/cohort_inference/_parallel.py (nested-parallel guard)."""
from __future__ import annotations

from joblib import Parallel, delayed, parallel_backend

from src.analysis.cohort_inference._parallel import (
    is_nested_parallel,
    resolve_inner_n_jobs,
)


def test_not_nested_at_top_level():
    """At module top level (no joblib worker), the guard reports not-nested."""
    assert is_nested_parallel() is False
    assert resolve_inner_n_jobs(8) == 8
    assert resolve_inner_n_jobs(-1) == -1


def _probe_nested(_i):
    """Run inside a joblib worker; report the guard's verdict + resolved jobs."""
    return (is_nested_parallel(), resolve_inner_n_jobs(8))


def test_nested_inside_loky_worker_drops_to_serial():
    """Inside a loky outer pool (mimics with_stability), the guard reports
    nested and downgrades the inner n_jobs to 1 — preventing loky-inside-loky
    oversubscription."""
    with parallel_backend("loky", n_jobs=2):
        results = Parallel()(delayed(_probe_nested)(i) for i in range(2))
    for nested, inner_jobs in results:
        assert nested is True
        assert inner_jobs == 1


def test_nested_inside_threading_worker_drops_to_serial():
    """Threading outer pool also triggers the nesting guard (nesting_level>0)."""
    with parallel_backend("threading", n_jobs=2):
        results = Parallel()(delayed(_probe_nested)(i) for i in range(2))
    for nested, inner_jobs in results:
        assert nested is True
        assert inner_jobs == 1
