"""Counterfactual explanations for the resilience composite (Wachter et al. 2017).

Given a trained model and a per-subject input ``x``, find the smallest input
perturbation that drives the model's prediction to a target value (typically
the opposite-regime threshold). The perturbation magnitude per feature tells
us which input dimensions the model considers most actionable for that
specific subject.

Implementation follows Wachter, Mittelstadt & Russell (2017), "Counterfactual
Explanations Without Opening the Black Box: Automated Decisions and the GDPR"
in the Mode-A literal form: minimize ``L(x, λ) = ‖x − x_init‖² + λ ·
(f(x) − y_target)²`` via gradient descent, with adaptive λ doubling — start
λ small (distance dominates), run inner GD for ``max_steps``, and if target
not reached double λ and reset ``x ← x_init``; terminate at success or
``λ > λ_max``. Unit-norm gradient clipping keeps the step bounded at high λ.

The model is passed as callables ``f, grad_f`` (and optionally ``f_and_grad``
to amortize one forward per step), so this module has no PyTorch / Lightning
dependency and is unit-testable with a simple linear synthetic model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class CounterfactualResult:
    """Result of a single counterfactual search.

    Fields
    ------
    x_init, x_cf, y_init, y_cf, target_y, success, n_steps_used, l2_distance
        Standard CF outputs.
    lambda_best
        λ value at which the closest (or successful) attempt was found.
    lambda_max_attempted
        Final λ value tried in the adaptive doubling search (may exceed
        ``lambda_best`` when the search continued past the best attempt
        without improvement).
    gap
        ``abs(y_cf - target_y)`` — convenience field so callers don't recompute.
    trajectory
        Optional list of ``(lam, residual_at_end)`` per λ doubling for
        diagnosis. Empty unless ``record_trajectory=True`` was passed to the
        search function.
    lambda_used
        Deprecated alias for ``lambda_best``; preserved for backward
        compatibility with existing JSON consumers.
    mad_l1_distance
        ``sum_j |x_cf_j - x_init_j| / MAD_j``, the distance actually minimised on
        the MAD-weighted L1 path. ``None`` on the squared-L2 path, where
        ``l2_distance`` is the minimised quantity. Both are always emitted so a
        reader can tell which one the search was steering.
    n_features_perturbable
        How many features had a nonzero MAD and were therefore movable. ``None``
        on the squared-L2 path, where every feature is. This is NOT bookkeeping:
        excluding features CHANGES THE FEATURE SPACE the search ran in, so a
        per-cell-type score computed over a reduced set is not comparable to one
        computed over the full set, and an excluded feature is indistinguishable
        from a feature the search declined to move by looking at the delta alone
        (both are exactly 0.0).
    """
    x_init: np.ndarray
    x_cf: np.ndarray
    y_init: float
    y_cf: float
    target_y: float
    success: bool
    n_steps_used: int
    l2_distance: float
    lambda_best: float = 0.0  # λ of the closest/converging attempt
    lambda_max_attempted: float = 0.0  # final λ tried in the adaptive search
    gap: float = 0.0  # |y_cf - target_y|
    trajectory: list = field(default_factory=list)  # list[tuple[float, float]]
    mad_l1_distance: float | None = None  # sum |d_j| / MAD_j; None on the squared-L2 path
    n_features_perturbable: int | None = None  # movable features; None on the squared-L2 path

    @property
    def lambda_used(self) -> float:
        """Deprecated alias: returns ``lambda_best`` for backward compatibility."""
        return self.lambda_best

    def to_dict(self, compact: bool = False, top_k: int = 100) -> dict:
        """Serialise for JSON / disk.

        Args:
            compact: When True, drop the full per-feature ``perturbation``
                vector (which can be ~148K floats for the PFC slice) and
                instead emit ``perturbation_top_k`` containing only the
                top-K entries by absolute magnitude. Reduces the JSON
                payload by 99% for typical ResDec attribution runs.
            top_k: Number of top-magnitude perturbation entries to emit
                when ``compact=True``. Ignored otherwise.
        """
        perturbation = self.x_cf - self.x_init
        out: dict = {
            "y_init": self.y_init,
            "y_cf": self.y_cf,
            "target_y": self.target_y,
            "success": self.success,
            "n_steps_used": self.n_steps_used,
            "l2_distance": self.l2_distance,
            "lambda_best": self.lambda_best,
            "lambda_used": self.lambda_best,  # deprecated alias, retained
            "lambda_max_attempted": self.lambda_max_attempted,
            "gap": self.gap,
            "trajectory": list(self.trajectory),
            # Emitted UNCONDITIONALLY, including as null on the squared-L2 path, so
            # that a missing key and a null key mean different things: missing says
            # the artifact predates the field, null says the run recorded that the
            # field does not apply to it. Omitting when None would collapse those
            # two into one state and make absence unreadable.
            "mad_l1_distance": self.mad_l1_distance,
            "n_features_perturbable": self.n_features_perturbable,
        }
        if compact:
            # Top-K by absolute magnitude.
            abs_mag = np.abs(perturbation)
            order = np.argsort(-abs_mag)[: int(top_k)]
            out["perturbation_top_k"] = [
                {"index": int(i), "delta": float(perturbation[i])}
                for i in order
            ]
        else:
            out["perturbation"] = perturbation.tolist()
        return out


def mad_weights(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature median absolute deviation, and which features are perturbable.

    ``reference`` is ``[N_subjects, n_features]``, the TRAINING subjects' inputs.
    Wachter et al. 2017 weight the L1 distance by each feature's MAD over the
    training set, so a move is priced in units of that feature's own observed
    dispersion.

    Features whose MAD is exactly zero are EXCLUDED (``perturbable`` False) rather
    than floored. A zero-MAD feature has no observed variation, so there is no
    empirical scale in which to price a move of it, and any floor would become a
    free parameter setting how cheap the sparsest genes are. That is the whole
    mechanism under test: the deployed score's abundance confound is localised to
    per-cell-type sparsity, exact-zero fraction +0.8622.
    """
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim != 2:
        raise ValueError(f"reference must be 2D [N, n_features]; got shape {ref.shape}")
    if not np.isfinite(ref).all():
        # A non-finite entry does NOT fail loudly on its own: it propagates through
        # the median to a non-finite MAD, and `nan > 0.0` is False, so the feature
        # is marked non-perturbable and vanishes into the excluded count. That count
        # is the artifact's record of how many features have no admissible unit of
        # distance, and a silently shrunk perturbable set would make it report a data
        # defect as a modelling choice. The two must stay distinguishable.
        n_bad = int((~np.isfinite(ref)).any(axis=0).sum())
        raise ValueError(
            f"reference carries non-finite values in {n_bad} of {ref.shape[1]} "
            "features; they would be excluded as if they had zero MAD and become "
            "indistinguishable from features that genuinely have none"
        )
    med = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - med), axis=0)
    perturbable = mad > 0.0
    if not perturbable.any():
        raise ValueError(
            "every feature has zero MAD, so no feature is perturbable and the "
            "search would return a zero perturbation for every subject"
        )
    return mad, perturbable


def _check_mad_perturbable_consistent(
    mad: np.ndarray, perturbable: np.ndarray
) -> None:
    """Refuse a ``(mad, perturbable)`` pair that ``mad_weights`` could not have made.

    ``perturbable`` True at a zero-MAD feature is the dangerous inconsistency, and it
    fails SILENTLY rather than loudly: ``1.0 / 0.0`` is ``inf``, so that feature's prox
    threshold is infinite and it never moves, while its gradient is still computed and
    still enters the row norm used for clipping. The result is a feature that is frozen
    without being recorded as excluded, so ``n_features_perturbable`` overstates the
    space the search actually ran in, which is exactly what that field exists to pin
    down.

    Measured with this guard disabled, the damage also reaches the artifact: the
    ``inf`` entry meets a zero displacement in the distance sum, ``0.0 * inf`` is
    ``nan``, and BOTH solvers emit ``mad_l1_distance = nan`` under nothing louder than
    a ``RuntimeWarning``. So the run completes and writes a NaN distance rather than
    failing, which is why this is refused at the input instead of checked downstream.

    The reverse direction, ``perturbable`` False at a nonzero-MAD feature, is a
    deliberate narrowing rather than an error, so it is allowed.

    Shared by both solvers so they cannot diverge on what they accept. A validation
    rule with two implementations does not stay one rule.
    """
    bad = perturbable & (mad <= 0.0)
    if bad.any():
        raise ValueError(
            f"perturbable is True at {int(bad.sum())} feature(s) whose mad is <= 0; "
            "their price would be infinite, so they would be frozen by the threshold "
            "while still counted as movable and still contributing gradient"
        )


def soft_threshold_toward(
    x: np.ndarray, x_init: np.ndarray, threshold: np.ndarray
) -> np.ndarray:
    """Shrink ``x`` toward ``x_init`` by ``threshold``, snapping to it when smaller.

    The proximal operator of ``t * sum_j |d_j| / MAD_j`` in ``d = x - x_init``, with
    ``threshold_j = t / MAD_j``. Exact zeros in ``d`` are the POINT: they are what
    makes the counterfactual sparse and what encodes "this feature is not worth
    moving at this price". A subgradient step produces no exact zeros and is not a
    substitute.

    Broadcasts: ``x`` and ``x_init`` are ``[B, n_features]`` in the solver, while
    ``threshold`` may be ``[n_features]`` (one price per feature, shared by the
    batch) or ``[B, n_features]`` (a per-row step size).
    """
    delta = x - x_init
    shrunk = np.sign(delta) * np.maximum(np.abs(delta) - threshold, 0.0)
    return x_init + shrunk


def find_counterfactual_mode_a_adaptive(
    f: Callable[[np.ndarray], float],
    grad_f: Callable[[np.ndarray], np.ndarray],
    x_init: np.ndarray,
    target_y: float,
    *,
    lr: float = 0.05,
    max_steps: int = 500,
    tol: float = 1e-3,
    lambda_start: float = 1e-3,
    lambda_max: float = 1e3,
    lambda_mult: float = 2.0,
    l2_budget: float | None = None,
    nonnegative: bool = False,
    f_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    record_trajectory: bool = False,
) -> CounterfactualResult:
    """Mode-A adaptive-λ counterfactual search (Wachter 2017 preferred variant).

    Loss formulation:

        L(x, λ) = ||x - x_init||_2^2 + λ * (f(x) - target_y)^2

    Note that λ multiplies the *prediction* loss, not the distance. Starting
    with a small λ emphasizes distance (x stays near x_init); if target is
    not reached after ``max_steps`` of gradient descent, λ is doubled and
    the inner loop restarts from ``x_init``. Repeats until target reached or
    ``lambda_max`` exceeded.

    Gradient (d/dx of the Mode-A loss):

        grad L = 2*(x - x_init) + 2 * λ * (f(x) - target_y) * grad_f(x)

    Parameters
    ----------
    f, grad_f
        Model forward and gradient (numpy).
    x_init
        Starting input.
    target_y
        Desired model output.
    lr
        Gradient-descent step size.
    max_steps
        Inner-loop cap per λ value.
    tol
        Convergence tolerance: |f(x) - target_y| <= tol counts as success.
    lambda_start
        Initial λ (small = distance-dominant).
    lambda_max
        Doubling stops once λ exceeds this value.
    lambda_mult
        λ doubling factor (default 2.0 per Wachter).
    l2_budget
        Optional L2 norm cap on the perturbation; projected back if exceeded.
    nonnegative
        If True, project every iterate onto the non-negative orthant, making
        the search a projected gradient descent over the region log1p inputs
        can actually occupy. OFF by default: the literal Mode-A form is
        unconstrained, and the deployed artifacts were produced without it.
        Requires ``x_init >= 0``, since clamping a negative starting point
        would edit the reference the perturbation is measured against.
    f_and_grad
        Optional combined forward+grad callable; reduces 2 evaluations to 1
        per step. ``f_and_grad(x_init)`` is cached and reused across all λ
        doublings (P1.4).
    record_trajectory
        If True, ``result.trajectory`` records ``(λ, residual_at_end_of_inner_loop)``
        for each λ value tried.

    Returns
    -------
    CounterfactualResult
        Best attempt. ``success=True`` iff target was reached for at least one
        λ; ``lambda_best`` records the λ at which the closest/successful
        attempt was found; ``lambda_max_attempted`` is the final λ tried.
    """
    x_init_arr = np.asarray(x_init, dtype=np.float64).copy()
    if l2_budget is not None and l2_budget < 0.0:
        raise ValueError(
            f"l2_budget must be non-negative; got {l2_budget}. A negative budget makes "
            "the projection scale negative, which REFLECTS the perturbation through "
            "x_init instead of shrinking it and silently breaks the non-negativity "
            "projection (measured: worst iterate -0.0354 at l2_budget=-0.05)."
        )
    if nonnegative and x_init_arr.min() < 0.0:
        raise ValueError(
            "nonnegative=True requires a non-negative x_init; got a minimum of "
            f"{x_init_arr.min():.6g}. Clamping the starting point would move the "
            "reference every perturbation is measured against."
        )
    # P1.4: cache (y_init, g_init) from a single evaluation at x_init. Every
    # λ doubling resets x ← x_init, so the (y, g) at that point is invariant.
    if f_and_grad is not None:
        y_init_val, g_init_arr = f_and_grad(x_init_arr)
        y_init = float(y_init_val)
        g_init = np.asarray(g_init_arr, dtype=np.float64)
    else:
        y_init = float(f(x_init_arr))
        g_init = None  # not needed; grad_f(x) recomputed each step
    best_x = x_init_arr.copy()
    best_y = y_init
    best_n_steps = 0
    best_lambda = lambda_start

    trajectory: list[tuple[float, float]] = []
    lam = lambda_start
    lam_attempted = lam
    while True:
        x = x_init_arr.copy()
        y_curr = y_init
        n_steps = 0
        # If f_and_grad is provided we need (y, g) at the CURRENT x, then
        # step; the new (y, g) at new x is computed at the next iteration.
        # P1.4: at the start of every inner loop x == x_init, so reuse the
        # cached g_init instead of calling f_and_grad again.
        if f_and_grad is not None:
            g_at_x = g_init.copy()
        for step in range(max_steps):
            n_steps = step + 1
            residual = y_curr - target_y
            if abs(residual) <= tol:
                break
            if f_and_grad is None:
                g = np.asarray(grad_f(x), dtype=np.float64)
            else:
                g = g_at_x  # already computed at current x
            grad_L = 2.0 * (x - x_init_arr) + 2.0 * lam * residual * g
            # L2 gradient clipping: keeps step size bounded at high λ where
            # raw |grad_L| scales with λ and can cause divergence. Step norm
            # is capped at 1 unit per iteration (actual step = lr * clipped).
            g_norm = float(np.linalg.norm(grad_L))
            if g_norm > 1.0:
                grad_L = grad_L / g_norm
            x = x - lr * grad_L
            if nonnegative:
                # Projected gradient descent: clamp the ITERATE, not the result,
                # so the search never spends its budget where log1p inputs
                # cannot go. Ordered before the budget projection, which then
                # preserves it: with x_init >= 0 and x >= 0, every point on the
                # segment back toward x_init is non-negative too.
                np.clip(x, 0.0, None, out=x)
            if l2_budget is not None:
                delta = x - x_init_arr
                d_norm = float(np.linalg.norm(delta))
                if d_norm > l2_budget:
                    x = x_init_arr + delta * (l2_budget / d_norm)
            if f_and_grad is None:
                y_curr = float(f(x))
            else:
                # ONE forward+backward, get both new y and grad for next iter.
                y_new, g_new = f_and_grad(x)
                y_curr = float(y_new)
                g_at_x = np.asarray(g_new, dtype=np.float64)

        if record_trajectory:
            trajectory.append((float(lam), float(y_curr - target_y)))

        # Track best-so-far by proximity to target
        if abs(y_curr - target_y) < abs(best_y - target_y):
            best_x = x
            best_y = y_curr
            best_n_steps = n_steps
            best_lambda = lam

        if abs(y_curr - target_y) <= tol:
            # Success — return current λ attempt
            gap_val = abs(y_curr - target_y)
            return CounterfactualResult(
                x_init=x_init_arr,
                x_cf=x,
                y_init=y_init,
                y_cf=y_curr,
                target_y=float(target_y),
                success=True,
                n_steps_used=n_steps,
                l2_distance=float(np.linalg.norm(x - x_init_arr)),
                lambda_best=float(lam),
                lambda_max_attempted=float(lam),
                gap=float(gap_val),
                trajectory=trajectory,
            )

        if lam >= lambda_max:
            lam_attempted = lam
            break
        lam = min(lam * lambda_mult, lambda_max)
        lam_attempted = lam

    # Exhausted λ budget without reaching target
    gap_val = abs(best_y - target_y)
    return CounterfactualResult(
        x_init=x_init_arr,
        x_cf=best_x,
        y_init=y_init,
        y_cf=best_y,
        target_y=float(target_y),
        success=False,
        n_steps_used=best_n_steps,
        l2_distance=float(np.linalg.norm(best_x - x_init_arr)),
        lambda_best=float(best_lambda),
        lambda_max_attempted=float(lam_attempted),
        gap=float(gap_val),
        trajectory=trajectory,
    )


def find_counterfactual_mode_a_adaptive_batch(
    f_and_grad_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    x_init: np.ndarray,
    target_y: np.ndarray,
    *,
    lr: float = 0.05,
    max_steps: int = 1000,
    tol: float = 1e-3,
    lambda_start: float = 1e-3,
    lambda_max: float = 1e3,
    lambda_mult: float = 2.0,
    l2_budget: float | None = None,
    distance: str = "l2sq",
    mad: np.ndarray | None = None,
    perturbable: np.ndarray | None = None,
    nonnegative: bool = False,
    record_trajectory: bool = False,
    progress_cb: Callable[[dict[str, float]], None] | None = None,
) -> list[CounterfactualResult]:
    """Batched Wachter Mode-A counterfactual search.

    Per-subject ragged stop: once subject ``i`` hits
    ``|f(x_i) - target_y_i| <= tol``, its ``x_i`` is frozen (excluded from the
    per-subject loss / grad updates of further inner GD iterations and λ
    doublings). Other subjects continue.

    Returns one ``CounterfactualResult`` per subject in the same order as
    ``x_init``.

    Parameters
    ----------
    f_and_grad_batch
        Callable taking ``[B, n_features]`` and returning ``(y: [B], g: [B, n])``.
        Per-subject Jacobian rows ``g[i] = ∂f_i/∂x_i`` evaluated at the current
        ``x[i]``. The orchestrator typically wraps a torch model's batched
        forward+backward.
    x_init
        ``[B, n_features]`` starting inputs.
    target_y
        ``[B]`` target outputs.
    lr, max_steps, tol, lambda_start, lambda_max, lambda_mult, l2_budget, nonnegative
        Same semantics as ``find_counterfactual_mode_a_adaptive``. The projection
        applies to ACTIVE rows only, matching the budget projection, so a row frozen
        at convergence is never edited afterwards.
    distance
        Which distance the objective minimises. ``"l2sq"`` is the squared L2
        ``‖x - x_init‖²`` of the deployed runs and is the default, so every
        counterfactual number already on disk stays reproducible. ``"mad_l1"``
        is Wachter et al. 2017's ``sum_j |x_j - x_init,j| / MAD_j``, which prices
        each feature's move in that feature's own observed dispersion; the inner
        loop then becomes proximal gradient (ISTA) rather than plain gradient
        descent, because the L1 term is not differentiable at zero.
    mad, perturbable
        ``[n_features]`` arrays from :func:`mad_weights`, required when
        ``distance="mad_l1"`` and ignored otherwise. ``perturbable`` is False for
        features whose MAD is zero; those are frozen at ``x_init`` exactly rather
        than priced at a large finite cost.
    record_trajectory
        If True, each per-subject result's ``trajectory`` is populated with
        ``(λ, residual_at_end)`` tuples per λ doubling.
    """
    X_init = np.asarray(x_init, dtype=np.float64).copy()
    if l2_budget is not None and l2_budget < 0.0:
        raise ValueError(
            f"l2_budget must be non-negative; got {l2_budget}. A negative budget makes "
            "the projection scale negative, which REFLECTS the perturbation through "
            "x_init instead of shrinking it and silently breaks the non-negativity "
            "projection (measured: worst iterate -0.0354 at l2_budget=-0.05)."
        )
    if nonnegative and X_init.min() < 0.0:
        raise ValueError(
            "nonnegative=True requires a non-negative x_init; got a minimum of "
            f"{X_init.min():.6g}. Clamping the starting point would move the "
            "reference every perturbation is measured against."
        )
    if X_init.ndim != 2:
        raise ValueError(
            f"x_init must be 2D [B, n_features]; got shape {X_init.shape}"
        )
    target = np.asarray(target_y, dtype=np.float64).reshape(-1)
    B, n_features = X_init.shape
    if target.shape[0] != B:
        raise ValueError(
            f"target_y batch size {target.shape[0]} != x_init batch size {B}"
        )
    if distance not in ("l2sq", "mad_l1"):
        raise ValueError(
            f"unknown distance {distance!r}; expected 'l2sq' (the deployed squared-L2, "
            "which every deployed counterfactual number is measured under) or 'mad_l1' "
            "(Wachter et al. 2017's MAD-weighted L1)"
        )
    if distance == "mad_l1":
        if mad is None or perturbable is None:
            raise ValueError(
                "distance='mad_l1' requires both `mad` and `perturbable` from "
                "`mad_weights`; the MAD is the distance's units and the mask records "
                "which features have any"
            )
        mad = np.asarray(mad, dtype=np.float64)
        perturbable = np.asarray(perturbable, dtype=bool)
        if mad.shape != (n_features,) or perturbable.shape != (n_features,):
            raise ValueError(
                f"mad {mad.shape} and perturbable {perturbable.shape} must both be "
                f"({n_features},) to match x_init's feature axis"
            )
        _check_mad_perturbable_consistent(mad, perturbable)
        # An excluded feature has no admissible unit of distance, so it cannot be
        # PRICED at all: its `inv_mad` entry is 0, which makes the prox step the
        # identity there and keeps a 1/0 out of the array. What actually freezes it is
        # the gradient mask in the inner loop, so the freeze is exact rather than the
        # effect of a large finite price. Mutation-probed: dropping that mask lets the
        # excluded feature absorb the whole displacement.
        inv_mad = np.zeros(n_features, dtype=np.float64)
        inv_mad[perturbable] = 1.0 / mad[perturbable]

    # P1.4: single evaluation at x_init reused across all λ doublings.
    y_init, g_init = f_and_grad_batch(X_init)
    y_init = np.asarray(y_init, dtype=np.float64).reshape(-1)
    g_init = np.asarray(g_init, dtype=np.float64)
    if y_init.shape != (B,):
        raise ValueError(f"f_and_grad_batch returned y of shape {y_init.shape}; expected ({B},)")
    if g_init.shape != (B, n_features):
        raise ValueError(
            f"f_and_grad_batch returned g of shape {g_init.shape}; "
            f"expected ({B}, {n_features})"
        )

    # Per-subject best-so-far state.
    best_x = X_init.copy()
    best_y = y_init.copy()
    best_n_steps = np.zeros(B, dtype=np.int64)
    best_lambda = np.full(B, lambda_start, dtype=np.float64)
    # converged_mask[i]=True ⇒ subject i is frozen (ragged stop).
    converged_mask = np.abs(y_init - target) <= tol
    # If a subject starts already converged, lock its trajectory in.
    final_y = y_init.copy()
    final_x = X_init.copy()
    final_n_steps = np.zeros(B, dtype=np.int64)
    # Per-subject trajectory (list of (lam, residual_at_end_of_inner_loop)).
    trajectories: list[list[tuple[float, float]]] = [[] for _ in range(B)]
    # Per-subject final λ attempted in the adaptive search.
    lam_attempted = np.full(B, lambda_start, dtype=np.float64)

    # Pre-record subjects that began already at-target.
    for i in range(B):
        if converged_mask[i]:
            best_x[i] = X_init[i]
            best_y[i] = y_init[i]
            best_n_steps[i] = 0
            final_y[i] = y_init[i]
            final_x[i] = X_init[i]
            final_n_steps[i] = 0

    lam = lambda_start
    while True:
        # Reset x for non-converged subjects; converged ones keep their final x.
        x = np.where(converged_mask[:, None], final_x, X_init.copy())
        y_curr = np.where(converged_mask, final_y, y_init.copy())
        # Cached g_init is at x_init; for already-converged subjects we don't
        # touch them, so their g is irrelevant. For non-converged it's the
        # gradient at the reset point (= x_init).
        g_at_x = g_init.copy()
        n_steps = np.zeros(B, dtype=np.int64)
        active = ~converged_mask  # subjects to update this λ
        if not active.any():
            # All subjects already converged → done.
            break

        for step in range(max_steps):
            # Update step counter for active subjects.
            n_steps[active] = step + 1
            residual = y_curr - target  # [B]
            # Newly-converged this step?
            newly_done = active & (np.abs(residual) <= tol)
            if newly_done.any():
                # Freeze them: record final state, mark converged, drop from active.
                converged_mask = converged_mask | newly_done
                for i in np.where(newly_done)[0]:
                    final_x[i] = x[i]
                    final_y[i] = y_curr[i]
                    final_n_steps[i] = step + 1
                    # Record the single converging-λ trajectory entry here, since
                    # the end-of-λ recorder only fires for still-active subjects.
                    if record_trajectory:
                        trajectories[i].append(
                            (float(lam), float(y_curr[i] - target[i]))
                        )
                    # best-so-far is at most as far as final.
                    if abs(y_curr[i] - target[i]) < abs(best_y[i] - target[i]):
                        best_x[i] = x[i]
                        best_y[i] = y_curr[i]
                        best_n_steps[i] = step + 1
                        best_lambda[i] = lam
                active = ~converged_mask
                if not active.any():
                    break

            # Compute gradient updates for active subjects.
            # grad_L_i = 2*(x_i - x_init_i) + 2*λ*(y_i - target_i)*g_i
            if distance == "l2sq":
                grad_L = 2.0 * (x - X_init) + 2.0 * lam * residual[:, None] * g_at_x
            else:
                # Proximal gradient: ONLY the smooth term enters the gradient. The L1
                # term is applied by the prox step below, which is what produces exact
                # zeros; folding it in as a subgradient would not.
                grad_L = 2.0 * lam * residual[:, None] * g_at_x
                grad_L = grad_L * perturbable[None, :]
            # Per-subject unit-norm clipping: each row independent.
            row_norms = np.linalg.norm(grad_L, axis=1)  # [B]
            # Avoid division by zero on rows with grad_L == 0 (e.g. frozen).
            safe_norms = np.where(row_norms > 0.0, row_norms, 1.0)
            scale = np.where(row_norms > 1.0, 1.0 / safe_norms, 1.0)
            grad_L = grad_L * scale[:, None]
            # Apply update only to active subjects.
            mask = active[:, None]
            x = np.where(mask, x - lr * grad_L, x)

            if distance == "mad_l1":
                # The effective step was `lr * scale_i`, so the ISTA threshold is that
                # same quantity divided by each feature's MAD. Using bare `lr` would
                # price the shrinkage differently from the step that preceded it.
                #
                # Ordered BEFORE the non-negativity clamp and the budget projection
                # that follow: both of those are projections onto feasible sets, and
                # composing them after the prox is what keeps the feasible set the
                # last word about the iterate.
                thresh = (lr * scale)[:, None] * inv_mad[None, :]
                x = np.where(mask, soft_threshold_toward(x, X_init, thresh), x)

            if nonnegative:
                # Ordered before the budget projection, which preserves the result by
                # rescaling the delta back toward a non-negative X_init.
                #
                # The active mask here is defensive symmetry with that projection, not
                # a load-bearing guard: a frozen row was clamped while it was active
                # and is restored from ``final_x`` at each lambda, so it cannot be
                # negative. Mutation-probed, and dropping the mask changes nothing.
                x = np.where(mask, np.clip(x, 0.0, None), x)

            if l2_budget is not None:
                delta = x - X_init
                d_norms = np.linalg.norm(delta, axis=1)  # [B]
                # Project rows whose perturbation exceeds budget AND active.
                over = (d_norms > l2_budget) & active
                if over.any():
                    proj_scale = np.where(over, l2_budget / np.maximum(d_norms, 1e-30), 1.0)
                    x = X_init + delta * proj_scale[:, None]

            # Re-evaluate model on the (potentially partially-frozen) batch.
            # Frozen rows pass through unchanged in x; their y/g are irrelevant
            # for active updates but we keep them current for clarity.
            y_new, g_new = f_and_grad_batch(x)
            y_curr = np.asarray(y_new, dtype=np.float64).reshape(-1)
            g_at_x = np.asarray(g_new, dtype=np.float64)

        # End of inner loop for this λ.
        # For still-active subjects: record trajectory entry, update best-so-far.
        # Subjects that converged this λ already recorded their final entry in
        # the newly_done block, so recording only the still-active ones here
        # avoids duplicate constant entries on every subsequent λ doubling.
        if record_trajectory:
            for i in range(B):
                if active[i]:
                    trajectories[i].append((float(lam), float(y_curr[i] - target[i])))

        # Best-so-far update for non-converged subjects whose closest attempt
        # at this λ improved on prior λ values.
        for i in np.where(active)[0]:
            if abs(y_curr[i] - target[i]) < abs(best_y[i] - target[i]):
                best_x[i] = x[i]
                best_y[i] = y_curr[i]
                best_n_steps[i] = n_steps[i]
                best_lambda[i] = lam

        # Update lam_attempted for ACTIVE subjects (those still searching).
        for i in np.where(active)[0]:
            lam_attempted[i] = lam

        if progress_cb is not None:
            resid = np.abs(y_curr - target)
            progress_cb(
                {
                    "lam": float(lam),
                    "n_converged": int(converged_mask.sum()),
                    "n_total": int(B),
                    "mean_abs_residual": float(resid.mean()),
                    "max_abs_residual": float(resid.max()),
                }
            )

        # All converged → done.
        if converged_mask.all():
            break

        # λ doubling termination check.
        if lam >= lambda_max:
            break
        lam = min(lam * lambda_mult, lambda_max)

    # Assemble per-subject results.
    results: list[CounterfactualResult] = []
    for i in range(B):
        success_i = bool(converged_mask[i])
        if success_i:
            x_cf_i = final_x[i]
            y_cf_i = float(final_y[i])
            n_used = int(final_n_steps[i])
            lam_best_i = float(best_lambda[i]) if best_lambda[i] > 0 else float(lambda_start)
            # If subject was at-target from the start, lambda_best = lambda_start;
            # set lam_attempted to at least that.
            lam_max_i = float(max(lam_attempted[i], lam_best_i))
        else:
            x_cf_i = best_x[i]
            y_cf_i = float(best_y[i])
            n_used = int(best_n_steps[i])
            lam_best_i = float(best_lambda[i])
            lam_max_i = float(lam_attempted[i])
        gap_i = abs(y_cf_i - float(target[i]))
        results.append(
            CounterfactualResult(
                x_init=X_init[i],
                x_cf=x_cf_i,
                y_init=float(y_init[i]),
                y_cf=y_cf_i,
                target_y=float(target[i]),
                success=success_i,
                n_steps_used=n_used,
                l2_distance=float(np.linalg.norm(x_cf_i - X_init[i])),
                lambda_best=lam_best_i,
                lambda_max_attempted=lam_max_i,
                gap=float(gap_i),
                trajectory=trajectories[i] if record_trajectory else [],
                mad_l1_distance=(
                    float(np.abs(x_cf_i - X_init[i]).dot(inv_mad))
                    if distance == "mad_l1" else None
                ),
                n_features_perturbable=(
                    int(perturbable.sum()) if distance == "mad_l1" else None
                ),
            )
        )
    return results


def find_counterfactual_mode_a_adaptive_batch_torch(
    f_and_grad_batch_torch,
    x_init,
    target_y,
    *,
    device,
    lr: float = 0.05,
    max_steps: int = 1000,
    tol: float = 1e-3,
    lambda_start: float = 1e-3,
    lambda_max: float = 1e3,
    lambda_mult: float = 2.0,
    l2_budget: float | None = None,
    distance: str = "l2sq",
    mad=None,
    perturbable=None,
    nonnegative: bool = False,
    record_trajectory: bool = False,
    progress_cb: Callable[[dict[str, float]], None] | None = None,
) -> list[CounterfactualResult]:
    """On-device (torch) Mode-A batched CF search — same math, GPU-resident fp32.

    Numerically-faithful port of :func:`find_counterfactual_mode_a_adaptive_batch`
    that keeps the optimizer state ``x`` and every per-step update operation
    (residual, gradient assembly ``2*(x-x_init)+2*λ*residual*g``, per-row
    unit-norm gradient clipping, the optional ``l2_budget`` projection, and the
    masked update) as **float32 torch tensors on** ``device``. The float32
    precision matches the fp32 model gradient (the numpy reference's float64
    optimizer arithmetic was applied on top of an fp32 gradient).

    The only host syncs per inner-loop step are the per-subject convergence
    bool ``[B]`` (used for the ragged stop / early break) and, when
    ``record_trajectory=True``, the recorded residuals. The model
    forward/backward and all update arithmetic stay on-device, removing the
    per-step ``from_numpy(...).to(device)`` / ``.detach().cpu().numpy()``
    round-trip the numpy path incurs.

    Update equations, gradient clipping, λ-doubling ladder + caps, per-subject
    freeze-on-tolerance, ``max_steps``, and the termination conditions are
    identical to :func:`find_counterfactual_mode_a_adaptive_batch`. Returned
    fields and per-subject semantics are identical.

    Parameters
    ----------
    f_and_grad_batch_torch
        Callable taking a leaf tensor ``x: [B, n_features]`` (float32, on
        ``device``, ``requires_grad=True``) and returning ``(y: [B], g: [B, n])``
        as detached torch tensors on ``device``. ``g[i]`` is ``∂f_i/∂x_i`` at the
        current ``x[i]``. The orchestrator wraps the model's batched
        forward+backward; the search loop zeros ``x.grad`` before each
        backward (the closure need not).
    x_init
        ``[B, n_features]`` starting inputs (array-like or torch tensor).
    target_y
        ``[B]`` target outputs (array-like or torch tensor).
    device
        torch device the optimizer state lives on (e.g. ``cuda:0``).
    lr, max_steps, tol, lambda_start, lambda_max, lambda_mult, l2_budget,
    nonnegative, record_trajectory
        Same semantics as :func:`find_counterfactual_mode_a_adaptive_batch`.
    distance
        ``'l2sq'`` (default) is the squared-L2 term every deployed counterfactual
        number is measured under. ``'mad_l1'`` is Wachter et al. 2017's
        MAD-weighted L1, ``sum_j |x_j - x_init_j| / MAD_j``, which prices each
        feature's move in its own observed dispersion. The L1 term is
        non-differentiable at zero, so ``'mad_l1'`` makes the inner loop a
        proximal-gradient (ISTA) step: gradient on the smooth ``λ(f-y)²`` term
        alone, then a per-feature soft-threshold of ``x - x_init``.
    mad, perturbable
        Both ``[n_features]``, as returned by :func:`mad_weights`, and both
        required when ``distance='mad_l1'``. Features outside ``perturbable`` have
        no observed dispersion to price a move in, and the masked gradient holds
        them at ``x_init`` exactly, so the search runs in a REDUCED feature space
        and ``result.n_features_perturbable`` records its size. Ignored on the
        squared-L2 path.
    progress_cb
        Optional observability hook, invoked once per λ round (never per step)
        with ``{lam, n_converged, n_total, mean_abs_residual, max_abs_residual}``.
        A full sweep is a single multi-hour call that otherwise emits nothing
        between its start and its end, which makes a working run and a hung one
        indistinguishable without inspecting the process. The λ round is the
        coarsest boundary that still advances on real progress, and the values it
        reports are already resident on the host at that point, so the hook adds
        no device sync. ``None`` leaves the search bit-for-bit unchanged.
    """
    import torch  # lazy: keep module import torch-free for the numpy paths.

    X_init = torch.as_tensor(x_init, dtype=torch.float32, device=device)
    if l2_budget is not None and l2_budget < 0.0:
        raise ValueError(
            f"l2_budget must be non-negative; got {l2_budget}. A negative budget makes "
            "the projection scale negative, which REFLECTS the perturbation through "
            "x_init instead of shrinking it and silently breaks the non-negativity "
            "projection (measured: worst iterate -0.0354 at l2_budget=-0.05)."
        )
    if nonnegative and float(X_init.min()) < 0.0:
        raise ValueError(
            "nonnegative=True requires a non-negative x_init; got a minimum of "
            f"{float(X_init.min()):.6g}. Clamping the starting point would move "
            "the reference every perturbation is measured against."
        )
    if X_init.ndim != 2:
        raise ValueError(
            f"x_init must be 2D [B, n_features]; got shape {tuple(X_init.shape)}"
        )
    target = torch.as_tensor(target_y, dtype=torch.float32, device=device).reshape(-1)
    B, n_features = int(X_init.shape[0]), int(X_init.shape[1])
    if int(target.shape[0]) != B:
        raise ValueError(
            f"target_y batch size {int(target.shape[0])} != x_init batch size {B}"
        )

    if distance not in ("l2sq", "mad_l1"):
        raise ValueError(
            f"unknown distance {distance!r}; expected 'l2sq' (the deployed squared-L2, "
            "which every deployed counterfactual number is measured under) or 'mad_l1' "
            "(Wachter et al. 2017's MAD-weighted L1)"
        )
    inv_mad_t = None
    perturbable_t = None
    n_perturbable = None
    if distance == "mad_l1":
        if mad is None or perturbable is None:
            raise ValueError(
                "distance='mad_l1' requires both `mad` and `perturbable` from "
                "`mad_weights`; the MAD is the distance's units and the mask records "
                "which features have any"
            )
        mad_t = torch.as_tensor(mad, dtype=torch.float32, device=device)
        perturbable_t = torch.as_tensor(perturbable, dtype=torch.bool, device=device)
        if tuple(mad_t.shape) != (n_features,) or tuple(perturbable_t.shape) != (n_features,):
            raise ValueError(
                f"mad {tuple(mad_t.shape)} and perturbable {tuple(perturbable_t.shape)} "
                f"must both be ({n_features},) to match x_init's feature axis"
            )
        # Checked on the HOST arrays, so both solvers apply one rule to one input and
        # cannot drift apart on what they accept.
        _check_mad_perturbable_consistent(
            np.asarray(mad, dtype=np.float64), np.asarray(perturbable, dtype=bool)
        )
        # An excluded feature gets inv_mad 0, hence a prox threshold of 0, hence a
        # prox step that is the IDENTITY on it. The prox therefore freezes NOTHING:
        # the gradient mask below is the sole freeze mechanism, and removing it lets
        # an excluded feature absorb the whole perturbation. Zero is used rather than
        # a large finite price so that a perturbable feature's threshold is never
        # contaminated by an arbitrary constant.
        inv_mad_t = torch.zeros(n_features, dtype=torch.float32, device=device)
        inv_mad_t[perturbable_t] = 1.0 / mad_t[perturbable_t]
        n_perturbable = int(perturbable_t.sum().item())

    # Leaf buffer reused across all forward/backward calls (the closure copies
    # the current x into it and zeroes its grad). Keeping a single leaf avoids
    # reallocating the autograd graph root each step.
    xt_leaf = torch.zeros(B, n_features, dtype=torch.float32, device=device,
                          requires_grad=True)

    def _eval(x_detached):
        """Run the on-device closure at ``x_detached`` -> (y:[B], g:[B,n])."""
        with torch.no_grad():
            xt_leaf.data.copy_(x_detached)
        if xt_leaf.grad is not None:
            xt_leaf.grad = None
        return f_and_grad_batch_torch(xt_leaf)

    # P1.4: single evaluation at x_init reused across all λ doublings.
    y_init, g_init = _eval(X_init)
    y_init = y_init.detach().reshape(-1).to(torch.float32)
    g_init = g_init.detach().to(torch.float32)
    if tuple(y_init.shape) != (B,):
        raise ValueError(
            f"closure returned y of shape {tuple(y_init.shape)}; expected ({B},)"
        )
    if tuple(g_init.shape) != (B, n_features):
        raise ValueError(
            f"closure returned g of shape {tuple(g_init.shape)}; "
            f"expected ({B}, {n_features})"
        )

    # Per-subject best-so-far state (on device).
    best_x = X_init.clone()
    best_y = y_init.clone()
    best_n_steps = np.zeros(B, dtype=np.int64)
    best_lambda = np.full(B, lambda_start, dtype=np.float64)
    # converged_mask[i]=True ⇒ subject i is frozen (ragged stop). Host-side
    # bool: the per-step convergence test is the only allowed per-step sync.
    converged_mask = (torch.abs(y_init - target) <= tol).detach().cpu().numpy()
    final_y = y_init.clone()
    final_x = X_init.clone()
    final_n_steps = np.zeros(B, dtype=np.int64)
    trajectories: list[list[tuple[float, float]]] = [[] for _ in range(B)]
    lam_attempted = np.full(B, lambda_start, dtype=np.float64)

    # Pre-record subjects that began already at-target (final == init).
    for i in range(B):
        if converged_mask[i]:
            final_n_steps[i] = 0

    # Host copy of the targets, taken once, solely so the optional progress hook
    # costs no transfer inside the ladder. Skipped entirely when no hook is set.
    target_host = (
        target.detach().cpu().numpy().reshape(-1) if progress_cb is not None else None
    )

    lam = lambda_start
    while True:
        conv_t = torch.from_numpy(converged_mask).to(device)  # [B] bool
        conv_col = conv_t.unsqueeze(1)
        # Reset x for non-converged subjects; converged ones keep their final x.
        x = torch.where(conv_col, final_x, X_init)
        y_curr = torch.where(conv_t, final_y, y_init)
        g_at_x = g_init.clone()
        n_steps = np.zeros(B, dtype=np.int64)
        active = ~converged_mask  # host bool [B]
        if not active.any():
            break

        for step in range(max_steps):
            n_steps[active] = step + 1
            residual = y_curr - target  # [B] on device
            # Per-subject convergence test (the allowed per-step host sync).
            done_now = (torch.abs(residual) <= tol).detach().cpu().numpy()
            newly_done = active & done_now
            if newly_done.any():
                # Freeze: snapshot final state, mark converged, drop from active.
                x_host = x.detach().cpu().numpy()
                y_host = y_curr.detach().cpu().numpy()
                converged_mask = converged_mask | newly_done
                conv_t = torch.from_numpy(converged_mask).to(device)
                conv_col = conv_t.unsqueeze(1)
                for i in np.where(newly_done)[0]:
                    final_x[i] = x[i]
                    final_y[i] = y_curr[i]
                    final_n_steps[i] = step + 1
                    if record_trajectory:
                        trajectories[i].append(
                            (float(lam), float(y_host[i] - float(target[i].item())))
                        )
                    if abs(y_host[i] - float(target[i].item())) < abs(
                        float(best_y[i].item()) - float(target[i].item())
                    ):
                        best_x[i] = x[i]
                        best_y[i] = y_curr[i]
                        best_n_steps[i] = step + 1
                        best_lambda[i] = lam
                active = ~converged_mask
                if not active.any():
                    break

            if distance == "l2sq":
                # grad_L_i = 2*(x_i - x_init_i) + 2*λ*(y_i - target_i)*g_i
                grad_L = 2.0 * (x - X_init) + 2.0 * lam * residual.unsqueeze(1) * g_at_x
            else:
                # Proximal gradient: ONLY the smooth term enters the gradient. The
                # L1 term is applied by the prox step below, which is what produces
                # exact zeros; folding it in as a subgradient would not.
                grad_L = 2.0 * lam * residual.unsqueeze(1) * g_at_x
                grad_L = grad_L * perturbable_t.unsqueeze(0)
            # Per-subject unit-norm clipping: each row independent.
            row_norms = torch.linalg.norm(grad_L, dim=1)  # [B]
            scale = torch.where(
                row_norms > 1.0, 1.0 / torch.where(row_norms > 0.0, row_norms,
                                                   torch.ones_like(row_norms)),
                torch.ones_like(row_norms),
            )
            grad_L = grad_L * scale.unsqueeze(1)
            # Apply update only to active subjects.
            x = torch.where(conv_col, x, x - lr * grad_L)

            if distance == "mad_l1":
                # The effective step really was ``lr * scale_i``, so the ISTA
                # threshold is that same quantity divided by each feature's MAD;
                # a bare ``lr`` would price the shrinkage differently from the step
                # that preceded it.
                #
                # ORDERING: the prox runs BEFORE the nonnegative clamp and BEFORE the
                # l2_budget projection. Those two are projections onto feasible sets
                # and must have the last word, or the returned point can sit outside
                # the set the caller asked for. The order is not inferable from the
                # code, so it is stated here.
                thresh = (lr * scale).unsqueeze(1) * inv_mad_t.unsqueeze(0)
                d = x - X_init
                shrunk = X_init + torch.sign(d) * torch.clamp(d.abs() - thresh, min=0.0)
                x = torch.where(conv_col, x, shrunk)

            if nonnegative:
                # Mirrors the numpy path, including that the converged-row guard is
                # defensive symmetry rather than load-bearing.
                x = torch.where(conv_col, x, x.clamp(min=0.0))

            if l2_budget is not None:
                delta = x - X_init
                d_norms = torch.linalg.norm(delta, dim=1)  # [B]
                active_t = ~conv_t
                over = (d_norms > l2_budget) & active_t
                if bool(over.any().item()):
                    proj_scale = torch.where(
                        over, l2_budget / torch.clamp(d_norms, min=1e-30),
                        torch.ones_like(d_norms),
                    )
                    x = X_init + delta * proj_scale.unsqueeze(1)

            # Re-evaluate model on the (partially-frozen) batch on-device.
            y_new, g_new = _eval(x)
            y_curr = y_new.detach().reshape(-1).to(torch.float32)
            g_at_x = g_new.detach().to(torch.float32)

        # End of inner loop for this λ.
        if record_trajectory:
            y_host = y_curr.detach().cpu().numpy()
            for i in range(B):
                if active[i]:
                    trajectories[i].append(
                        (float(lam), float(y_host[i] - float(target[i].item())))
                    )

        # Best-so-far update for still-active subjects.
        y_host = y_curr.detach().cpu().numpy()
        for i in np.where(active)[0]:
            if abs(y_host[i] - float(target[i].item())) < abs(
                float(best_y[i].item()) - float(target[i].item())
            ):
                best_x[i] = x[i]
                best_y[i] = y_curr[i]
                best_n_steps[i] = n_steps[i]
                best_lambda[i] = lam
        for i in np.where(active)[0]:
            lam_attempted[i] = lam

        if progress_cb is not None:
            # y_host and converged_mask are already on the host here, and the
            # targets were transferred once before the ladder, so reporting adds
            # no per-round device sync.
            resid = np.abs(y_host - target_host)
            progress_cb(
                {
                    "lam": float(lam),
                    "n_converged": int(converged_mask.sum()),
                    "n_total": int(B),
                    "mean_abs_residual": float(resid.mean()),
                    "max_abs_residual": float(resid.max()),
                }
            )

        if converged_mask.all():
            break
        if lam >= lambda_max:
            break
        lam = min(lam * lambda_mult, lambda_max)

    # Assemble per-subject results (single host transfer at the end).
    X_init_np = X_init.detach().cpu().numpy().astype(np.float64)
    final_x_np = final_x.detach().cpu().numpy().astype(np.float64)
    final_y_np = final_y.detach().cpu().numpy().astype(np.float64)
    best_x_np = best_x.detach().cpu().numpy().astype(np.float64)
    best_y_np = best_y.detach().cpu().numpy().astype(np.float64)
    y_init_np = y_init.detach().cpu().numpy().astype(np.float64)
    target_np = target.detach().cpu().numpy().astype(np.float64)
    inv_mad_np = (
        None if inv_mad_t is None
        else inv_mad_t.detach().cpu().numpy().astype(np.float64)
    )

    results: list[CounterfactualResult] = []
    for i in range(B):
        success_i = bool(converged_mask[i])
        if success_i:
            x_cf_i = final_x_np[i]
            y_cf_i = float(final_y_np[i])
            n_used = int(final_n_steps[i])
            lam_best_i = float(best_lambda[i]) if best_lambda[i] > 0 else float(lambda_start)
            lam_max_i = float(max(lam_attempted[i], lam_best_i))
        else:
            x_cf_i = best_x_np[i]
            y_cf_i = float(best_y_np[i])
            n_used = int(best_n_steps[i])
            lam_best_i = float(best_lambda[i])
            lam_max_i = float(lam_attempted[i])
        gap_i = abs(y_cf_i - float(target_np[i]))
        # The distance the search was actually minimising, in the units it was
        # minimising it in. Left None on the squared-L2 path, where l2_distance is
        # that quantity, so a reader can tell the two runs apart from the artifact.
        mad_l1_i = (
            None if inv_mad_np is None
            else float(np.abs(x_cf_i - X_init_np[i]) @ inv_mad_np)
        )
        results.append(
            CounterfactualResult(
                x_init=X_init_np[i],
                x_cf=x_cf_i,
                y_init=float(y_init_np[i]),
                y_cf=y_cf_i,
                target_y=float(target_np[i]),
                success=success_i,
                n_steps_used=n_used,
                l2_distance=float(np.linalg.norm(x_cf_i - X_init_np[i])),
                lambda_best=lam_best_i,
                lambda_max_attempted=lam_max_i,
                gap=float(gap_i),
                trajectory=trajectories[i] if record_trajectory else [],
                mad_l1_distance=mad_l1_i,
                n_features_perturbable=n_perturbable,
            )
        )
    return results
