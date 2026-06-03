"""Shared joblib-parallel helpers for the Tier-A cohort-inference helpers.

Two concerns live here:

1. **Nested-parallelism guard.** The stability wrapper
   (:func:`src.analysis.cohort_inference.stability.with_stability`) runs an
   OUTER ``joblib.Parallel(backend="loky")`` over subject-bootstrap
   iterations. Each iteration calls a leaf helper
   (``fit_<method>``) whose INNER per-(CT, gene) loop is itself a
   ``joblib.Parallel``. Running a process-based (``loky``) inner pool inside
   a loky worker oversubscribes the box (a full N-process pool per outer
   worker). joblib already auto-downgrades a nested loky backend to
   threading inside a worker, but that silently re-GIL-binds the inner loop
   for the statsmodels-IRLS helpers (quantile_regression / formal_mediation /
   interaction_term_de), so we instead detect nesting and run the inner loop
   SERIALLY (``n_jobs=1``) — the parallelism is already provided by the
   outer bootstrap pool.

   Detection uses ``joblib.parallel.get_active_backend().nesting_level``:
   ``0`` at top level, ``> 0`` inside any joblib worker (verified with
   joblib 1.5.3: an inner call from a loky outer pool reports
   ``ThreadingBackend`` with ``nesting_level == 1``).

2. **Effective n_jobs resolution.** :func:`resolve_inner_n_jobs` returns
   ``1`` when nested (regardless of the caller's requested ``n_jobs``) and
   the caller's requested ``n_jobs`` otherwise.

These helpers are intentionally backend-agnostic: each leaf helper chooses
its OWN backend string (``loky`` for GIL-bound IRLS kernels, ``threading``
for BLAS-releasing kernels — see the per-helper backend audit) and only
asks this module whether it is currently nested.
"""
from __future__ import annotations

from joblib.parallel import get_active_backend

__all__ = ["is_nested_parallel", "resolve_inner_n_jobs"]


def is_nested_parallel() -> bool:
    """Return ``True`` if the current call runs inside a joblib worker.

    Uses ``get_active_backend()[0].nesting_level``: this is ``0`` at the top
    level and ``>= 1`` inside any joblib ``Parallel`` worker (e.g. inside
    ``with_stability``'s outer loky pool). The boolean is the signal a leaf
    helper uses to drop its inner per-cell pool to ``n_jobs=1`` and avoid
    spawning a second process pool per outer worker.
    """
    backend, _ = get_active_backend()
    return getattr(backend, "nesting_level", 0) > 0


def resolve_inner_n_jobs(requested_n_jobs: int) -> int:
    """Resolve the inner per-cell ``n_jobs`` honoring the nesting guard.

    Returns ``1`` when :func:`is_nested_parallel` is ``True`` (the outer
    bootstrap pool already saturates the cores); otherwise returns
    ``requested_n_jobs`` unchanged so the un-nested production path (default
    ``--stability-bootstrap=0`` => no outer pool) parallelizes the per-cell
    loop at full width.
    """
    if is_nested_parallel():
        return 1
    return requested_n_jobs
