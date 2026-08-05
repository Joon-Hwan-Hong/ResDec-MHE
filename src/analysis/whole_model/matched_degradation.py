"""Perturbations calibrated to cost each arm the SAME predictive R2.

The whole-model controls perturb three different things, and the base-vs-residual claim
is a BETWEEN-target contrast, so a control is only admissible for it if the two targets
are degraded comparably:

===================  ===================================  ==================
axis                 what it perturbs                     where it lives
===================  ===================================  ==================
structural floor     the INPUT's joint structure          ``structural_floor``
protocol control     WHICH rows an occlusion touches      ``occlusion``
matched degradation  the MODEL's learned information      here
===================  ===================================  ==================

**The defect this exists for (D213/EXP-100).** The deployed ``random_model_control``
applies two different manipulations under one key: the base arm gets permuted CONTEXT
LABELS while the residual arm gets an UNTRAINED ENCODER. Its headline numbers,
rho(observed, control) = +0.9586 for base against +0.1923 for residual, therefore
compare a LABEL manipulation with a WEIGHT manipulation and cannot license a statement
about one target relative to the other.

**Why this is buildable rather than a structural limit.** The tempting conclusion is that
no manipulation is "the same variable" for both, since the base is a frozen in-context
learner whose parameters ARE its context while the residual is a trained network whose
parameters are weights. That reasoning would convert missing work into a finding. The
common currency is not the MECHANISM of degradation but its AMOUNT: sweep each arm's own
knob, measure the predictive R2 each setting costs, and compare rankings at settings that
cost the same. Whether the two rankings then still differ is the open empirical question.

Nothing here runs a model. Callers supply an ``eval_fn`` that maps a knob setting to a
realised R2, which keeps the calibration logic testable without a GPU.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


def partial_label_shuffle(
    y: NDArray, frac: float, rng: np.random.Generator
) -> NDArray:
    """Permute a random ``frac`` of ``y`` among the SELECTED positions only.

    The base arm's knob. ``frac=0`` returns a copy unchanged and ``frac=1`` is a full
    permutation, which is the deployed control's single operating point, so the deployed
    behaviour is the endpoint of this sweep rather than a separate code path.

    Permuting only the selected subset (rather than permuting everything and blending) is
    what makes the knob monotone in expectation: each selected position is the only place
    label information is destroyed, so the count of disturbed labels rises with ``frac``.

    Raises
    ------
    ValueError
        If ``frac`` is outside ``[0, 1]`` or ``y`` is not 1-D.
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D; got shape {y.shape}")
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"frac must be in [0, 1]; got {frac}")
    out = y.copy()
    n = y.size
    k = int(round(frac * n))
    if k < 2:
        # Fewer than two positions cannot be permuted into a different arrangement.
        return out
    idx = rng.choice(n, size=k, replace=False)
    out[idx] = out[rng.permutation(idx)]
    return out


def weight_noise_scales(lo: float, hi: float, n: int) -> NDArray:
    """``n`` log-spaced noise scales in ``[lo, hi]``, the residual arm's knob grid.

    Log spacing because a weight perturbation's effect on R2 is far more sensitive near
    zero than at large scales, so a linear grid would spend most of its evaluations in
    the regime where the model is already destroyed.

    Raises
    ------
    ValueError
        If ``lo`` is not positive, ``hi`` is not greater than ``lo``, or ``n < 2``.
    """
    if lo <= 0.0:
        raise ValueError(f"lo must be positive for a log grid; got {lo}")
    if hi <= lo:
        raise ValueError(f"hi must exceed lo; got lo={lo}, hi={hi}")
    if n < 2:
        raise ValueError(f"n must be at least 2; got {n}")
    return np.logspace(np.log10(lo), np.log10(hi), n)


def calibrate_to_target_r2(
    eval_fn: Callable[[float], float],
    grid: NDArray,
    target_r2: float,
) -> dict:
    """Pick the grid setting whose realised R2 lands closest to ``target_r2``.

    A grid search rather than a bisection, deliberately. Bisection assumes the
    degradation curve is monotone in the knob; a weight perturbation's R2 is monotone
    only in expectation and can be locally non-monotone at a fixed seed, which would let
    bisection converge on the wrong bracket while reporting success. The grid also yields
    the whole curve, which is what tells a reader whether the matched point sits on a
    plateau or on a cliff, and that changes how much the matched comparison is worth.

    Returns ``{setting, achieved_r2, abs_error, curve}`` where ``curve`` is the list of
    ``(setting, r2)`` pairs actually evaluated. ``abs_error`` is reported rather than
    asserted small: when the two arms cannot reach a common R2 the honest output is a
    matched point WITH its residual mismatch, not a failure.

    Raises
    ------
    ValueError
        If ``grid`` is empty, or every evaluation is non-finite.
    """
    grid = np.asarray(grid, dtype=float).reshape(-1)
    if grid.size == 0:
        raise ValueError("grid must be non-empty")
    curve: list[tuple[float, float]] = []
    for s in grid:
        curve.append((float(s), float(eval_fn(float(s)))))
    vals = np.asarray([r for _, r in curve])
    finite = np.isfinite(vals)
    if not finite.any():
        raise ValueError("every grid evaluation returned a non-finite R2")
    err = np.where(finite, np.abs(vals - float(target_r2)), np.inf)
    best = int(np.argmin(err))
    return {
        "setting": float(curve[best][0]),
        "achieved_r2": float(curve[best][1]),
        "abs_error": float(err[best]),
        "target_r2": float(target_r2),
        "curve": curve,
    }


def common_degradation_targets(
    base_curve: list[tuple[float, float]],
    residual_curve: list[tuple[float, float]],
    n_targets: int = 3,
) -> list[float]:
    """R2 levels REACHABLE BY BOTH arms, so a matched comparison is well posed.

    Takes the overlap of the two arms' realised R2 ranges and returns ``n_targets``
    evenly spaced levels inside it. **Returns an EMPTY list when the ranges do not
    overlap**, which is the case where no matched comparison exists and the caller must
    say so rather than match to the nearest reachable point and present it as matched.

    Raises
    ------
    ValueError
        If either curve is empty or ``n_targets < 1``.
    """
    if not base_curve or not residual_curve:
        raise ValueError("both curves must be non-empty")
    if n_targets < 1:
        raise ValueError(f"n_targets must be at least 1; got {n_targets}")
    b = np.asarray([r for _, r in base_curve], dtype=float)
    r = np.asarray([r for _, r in residual_curve], dtype=float)
    b, r = b[np.isfinite(b)], r[np.isfinite(r)]
    if b.size == 0 or r.size == 0:
        return []
    lo = max(b.min(), r.min())
    hi = min(b.max(), r.max())
    if not lo < hi:
        return []
    return list(np.linspace(lo, hi, n_targets + 2)[1:-1])
