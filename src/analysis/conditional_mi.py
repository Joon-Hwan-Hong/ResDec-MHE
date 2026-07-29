"""Conditional mutual information of cell-type expression with resilience, given pathology.

The standard "does cell-type X carry signal beyond pathology Z?" question is:

    I(X; Y | Z)

where Y is the resilience composite (or its residual). We approximate via
the residualization trick, which is exact under linear-Gaussian assumptions
for ``regressor="linear"``; for nonlinear Z→X dependencies, set
``regressor="rf"`` to use a Random Forest residualizer (still
approximate but distribution-free).

Procedure:
  1. Fit Z → X regressor (linear or RF).
  2. Compute residuals X_resid = X − ẑ.
  3. Estimate I(X_resid; Y) via the KSG (Kraskov–Stögbauer–Grassberger)
     estimator from ``sklearn.feature_selection.mutual_info_regression``.

Inputs to ``conditional_mi_per_celltype`` can be EITHER:
  - per-CT scalar (per-subject mean-across-genes for that cell type), or
  - per-CT vector of length n_genes (the full per-CT pseudobulk).

The vector path uses sklearn's multivariate KSG (passes all gene features
into ``mutual_info_regression`` and reports the MAX MI across genes per CT,
since per-feature MI is what KSG actually returns).
"""
from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression


def _build_linear_residualizer(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the OLS hat-matrix factor for ``linear`` residualization.

    For an intercept-fit OLS regression on ``Z`` (matching
    :class:`sklearn.linear_model.LinearRegression` defaults), the residuals of
    a target matrix ``X`` are given by

        X_resid = X - Z_c @ ((Z_c' Z_c)^-1 Z_c' X_c) - mean(X)

    where ``Z_c = Z - mean(Z)``. This factorisation only depends on ``Z`` (and
    the boolean finite-mask the caller supplies), so we compute it once per
    resample and reuse it for every cell type. Algebraically identical to
    sklearn's per-column OLS, and agreeing with it to within floating-point
    reassociation: the two orderings are pinned by an ``np.allclose(rtol=1e-12,
    atol=1e-10)`` tolerance in the unit test suite, not by equality. That
    tolerance is asserted on the residual matrix, which does not by itself
    bound agreement of the downstream KSG estimator, a k-nearest-neighbour
    method whose neighbour sets are discontinuous in the residuals.

    What closes that gap is a property of the estimator rather than of this
    factorisation. ``mutual_info_regression`` standardizes each continuous
    column and then adds seeded Gaussian jitter of relative size ``1e-10``
    before building neighbour sets, drawn from the ``random_state`` the caller
    passes, so the jitter is identical across two runs that differ only in
    residualizer ordering. That jitter is about six orders of magnitude larger
    than the reassociation discrepancy, which sits near one ulp of float64, so
    a neighbour ordering can only flip where two jittered points already lie
    within one ulp of each other. The residual discrepancy is therefore
    immaterial to the estimate rather than formally bounded by it.

    Returns
    -------
    Z_c
        Column-mean-centered Z, ``(n_rows, n_features_z)``.
    pinv_Z_c
        Pseudoinverse of ``Z_c``, ``(n_features_z, n_rows)``.
    """
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    Z_c = Z - Z.mean(axis=0, keepdims=True)
    # pinv handles rank-deficient Z (e.g. constant column or collinear
    # features) by selecting the minimum-norm least-squares solution, the same
    # solution sklearn's lstsq-based fit selects. The two reach it by different
    # routines, an explicit pseudoinverse here against a driver-based lstsq
    # there, which is why they agree to reassociation and not to equality.
    pinv_Z_c = np.linalg.pinv(Z_c)
    return Z_c, pinv_Z_c


def _apply_linear_residualizer(
    X: np.ndarray, Z_c: np.ndarray, pinv_Z_c: np.ndarray,
) -> np.ndarray:
    """Apply the precomputed OLS residualizer to ``X``.

    ``X`` must use the same row-mask as the ``Z`` that produced
    ``(Z_c, pinv_Z_c)``. Returns ``X - mean(X) - Z_c @ pinv(Z_c) @ X_c``,
    which equals the per-column OLS residuals up to floating-point ordering.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    X_mean = X.mean(axis=0, keepdims=True)
    X_c = X - X_mean
    pred_c = Z_c @ (pinv_Z_c @ X_c)
    return X_c - pred_c


def _residualize(
    X: np.ndarray, Z: np.ndarray, regressor: Literal["linear", "rf"], seed: int,
    rf_n_jobs: int = -1,
) -> np.ndarray:
    """Return X minus the regressor's prediction from Z. Per-column independent.

    ``rf_n_jobs`` sets the forest's own thread pool. Every tree draws its seed
    from ``random_state`` before dispatch, so the fitted forest and therefore
    the residuals do not depend on this value.
    """
    if regressor == "linear":
        Z_c, pinv_Z_c = _build_linear_residualizer(Z)
        return _apply_linear_residualizer(X, Z_c, pinv_Z_c)
    if regressor == "rf":
        rf = RandomForestRegressor(
            n_estimators=200, max_depth=None, n_jobs=rf_n_jobs, random_state=seed,
        )
        rf.fit(Z, X)
        return X - rf.predict(Z)
    raise ValueError(f"Unknown regressor: {regressor!r}")


def _cmi_one_ct(
    ct: int,
    arr: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    is_vector_input: bool,
    rng_state: int,
    n_neighbors: int,
    regressor: str,
    min_samples: int,
    aggregation: str,
    cell_type_name: str,
    *,
    shared_mask: np.ndarray | None = None,
    linear_residualizer: tuple[np.ndarray, np.ndarray] | None = None,
    rf_n_jobs: int = -1,
) -> dict:
    """Worker: compute (unconditional, conditional) MI for one cell type.

    Parameters
    ----------
    rf_n_jobs
        Thread pool size for the ``regressor="rf"`` residualizer. Does not
        affect the returned values.
    shared_mask, linear_residualizer
        Optional precomputed factors (F1 hat-matrix optimisation). When
        ``regressor == "linear"`` and the same finite-mask applies to every
        cell type (i.e. NaNs only live on Y or Z, not on X), the orchestrator
        computes ``(Z_c, pinv_Z_c)`` once per resample and passes them in. The
        worker then skips rebuilding that factor per cell type; it does not
        skip a different estimator, because both branches residualize through
        :func:`_apply_linear_residualizer` and neither calls sklearn.

        The two branches differ only in WHERE the factor is built, so on a cell
        type whose mask equals ``shared_mask`` they consume the same ``Z_c``
        and ``pinv_Z_c`` values and the residuals are bit-equal. What is NOT
        bit-equal to a sklearn-based predecessor is the pinv factorisation
        itself, which agrees with it only to reassociation, near one ulp of
        float64; see :func:`_build_linear_residualizer` for that comparison and
        for why it does not disturb the KSG estimate.
    """
    if is_vector_input:
        x_full = arr[:, ct, :].astype(np.float64)
        mask = (
            np.isfinite(x_full).all(axis=1)
            & np.isfinite(Y)
            & np.isfinite(Z).all(axis=1)
        )
    else:
        x_full = arr[:, ct].astype(np.float64).reshape(-1, 1)
        mask = (
            np.isfinite(x_full).all(axis=1)
            & np.isfinite(Y)
            & np.isfinite(Z).all(axis=1)
        )

    if mask.sum() < min_samples:
        return {
            "cell_type": str(cell_type_name),
            "unconditional_mi": float("nan"),
            "conditional_mi_given_pathology": float("nan"),
            "delta": float("nan"),
            "n_used": int(mask.sum()),
            "note": f"insufficient finite samples (n<{min_samples})",
        }

    xs, ys, zs = x_full[mask], Y[mask], Z[mask]
    mi_unc_per_feat = mutual_info_regression(
        xs, ys, n_neighbors=n_neighbors, random_state=rng_state,
    )
    can_share = (
        regressor == "linear"
        and shared_mask is not None
        and linear_residualizer is not None
        and np.array_equal(mask, shared_mask)
    )
    if can_share:
        # ``linear_residualizer`` is non-None here (checked in ``can_share``).
        # Hoist into a local that isn't Optional so unpacking does not need
        # ``# type: ignore[misc]``.
        assert linear_residualizer is not None
        Z_c, pinv_Z_c = linear_residualizer
        x_resid = _apply_linear_residualizer(xs, Z_c, pinv_Z_c)
    else:
        x_resid = _residualize(xs, zs, regressor, seed=rng_state, rf_n_jobs=rf_n_jobs)
    if x_resid.ndim == 1:
        x_resid = x_resid.reshape(-1, 1)
    mi_cond_per_feat = mutual_info_regression(
        x_resid, ys, n_neighbors=n_neighbors, random_state=rng_state,
    )
    if aggregation == "max":
        mi_unc = float(np.max(mi_unc_per_feat))
        mi_cond = float(np.max(mi_cond_per_feat))
    elif aggregation == "mean":
        mi_unc = float(np.mean(mi_unc_per_feat))
        mi_cond = float(np.mean(mi_cond_per_feat))
    elif aggregation == "vector":
        mi_unc = float(np.max(mi_unc_per_feat))
        mi_cond = float(np.max(mi_cond_per_feat))
    else:
        raise ValueError(f"Unknown aggregation: {aggregation!r}")

    entry = {
        "cell_type": str(cell_type_name),
        "unconditional_mi": mi_unc,
        "conditional_mi_given_pathology": mi_cond,
        "delta": mi_unc - mi_cond,
        "n_used": int(mask.sum()),
    }
    if aggregation == "vector":
        entry["per_gene_unconditional_mi"] = mi_unc_per_feat.tolist()
        entry["per_gene_conditional_mi"] = mi_cond_per_feat.tolist()
    return entry


def conditional_mi_per_celltype(
    expression_per_subject: np.ndarray,
    resilience_y: np.ndarray,
    pathology_z: np.ndarray,
    *,
    cell_type_names: Sequence[str] | None = None,
    seed: int = 42,
    n_neighbors: int = 5,
    regressor: Literal["linear", "rf"] = "linear",
    min_samples: int = 30,
    aggregation: Literal["mean", "max", "vector"] = "max",
    n_jobs: int = 1,
) -> dict:
    """Per-cell-type conditional MI: I(CT_expression; Y | pathology Z).

    Parameters
    ----------
    expression_per_subject
        Either ``(n_subjects, n_celltypes)`` (scalar per CT, equivalent to
        ``aggregation="mean"`` already applied) OR ``(n_subjects, n_celltypes,
        n_genes)`` (full per-CT gene vector, recommended for the honest
        "does CT carry signal" claim).
    resilience_y
        Shape ``(n_subjects,)`` — the resilience composite or its residual.
    pathology_z
        Shape ``(n_subjects, n_pathology_features)`` — covariates to condition on.
    cell_type_names
        Optional names; default ``CT_<i>``.
    seed
        RNG seed.
    n_neighbors
        KSG neighborhood (default 5).
    regressor
        ``"linear"`` (default; fast, exact under linear-Gaussian) or ``"rf"``
        (slower; captures nonlinear Z→X). The ``"rf"`` residuals are fit
        in-sample with an unconstrained Random Forest, which overfits Z→X and
        therefore yields a conservative (downward-biased) conditional MI. Use
        ``"linear"`` for reported estimates; treat ``"rf"`` deltas as a lower
        bound on the conditional dependence.
    min_samples
        Minimum finite samples per CT to compute MI; below this returns NaN.
    aggregation
        For 3D ``expression_per_subject``: how to reduce per-CT gene-vector
        MI to a single number per CT.
        - ``"max"``: max MI across genes (best per-CT signal). Default.
        - ``"mean"``: mean MI across genes.
        - ``"vector"``: keep per-gene MI in a separate ``per_gene_mi`` field.

    Returns
    -------
    dict
        ``{
            "per_cell_type": [
                {
                    "cell_type": str,
                    "unconditional_mi": float,
                    "conditional_mi_given_pathology": float,
                    "delta": float,  # how much MI is "explained away" by pathology
                    "n_used": int,
                    ... (per_gene_mi if aggregation="vector")
                },
                ...
            ],
            "config": {...}
        }``
    """
    arr = np.asarray(expression_per_subject)
    is_vector_input = arr.ndim == 3
    if not is_vector_input:
        if arr.ndim != 2:
            raise ValueError(f"expression must be 2D or 3D; got shape {arr.shape}")
    n_subj = arr.shape[0]
    n_ct = arr.shape[1]
    Y = np.asarray(resilience_y, dtype=np.float64).ravel()
    Z = np.asarray(pathology_z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if cell_type_names is None:
        cell_type_names = [f"CT_{i}" for i in range(n_ct)]

    rng_state = int(seed)

    # F1: precompute the linear residualizer once per call. The factor only
    # depends on Z (and the Y/Z finite-mask), so every CT whose own X column
    # has no NaNs reuses it. CTs with X-column NaNs fall back to the per-CT
    # path inside ``_cmi_one_ct`` automatically.
    shared_mask: np.ndarray | None = None
    linear_residualizer: tuple[np.ndarray, np.ndarray] | None = None
    if regressor == "linear":
        shared_mask = np.isfinite(Y) & np.isfinite(Z).all(axis=1)
        if shared_mask.sum() >= 1:
            linear_residualizer = _build_linear_residualizer(Z[shared_mask])

    if n_jobs == 1:
        per_ct = [
            _cmi_one_ct(
                ct, arr, Y, Z, is_vector_input, rng_state, n_neighbors,
                regressor, min_samples, aggregation, cell_type_names[ct],
                shared_mask=shared_mask,
                linear_residualizer=linear_residualizer,
            )
            for ct in range(n_ct)
        ]
    else:
        # F2: process backend. Each cell type is an independent estimate whose
        # cost sits in Python-level KSG bookkeeping that holds the GIL, so a
        # thread pool serialises this work instead of overlapping it. Separate
        # processes are what actually run the cell types concurrently, and
        # joblib memory-maps the pseudobulk array rather than pickling it per
        # task. Each result is a pure function of the inputs and the RNG seed,
        # so the executor does not move any value: this path is bit-identical
        # to the serial one. ``rf_n_jobs=1`` stops the Random-Forest
        # residualizer from opening a host-wide thread pool inside every
        # worker, which exhausts the process thread limit once ``n_jobs``
        # approaches the core count, and which cannot change the seeded forest.
        per_ct = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_cmi_one_ct)(
                ct, arr, Y, Z, is_vector_input, rng_state, n_neighbors,
                regressor, min_samples, aggregation, cell_type_names[ct],
                shared_mask=shared_mask,
                linear_residualizer=linear_residualizer,
                rf_n_jobs=1,
            )
            for ct in range(n_ct)
        )

    return {
        "per_cell_type": per_ct,
        "config": {
            "n_subjects_total": int(n_subj),
            "n_pathology_features": int(Z.shape[1]),
            "n_neighbors": int(n_neighbors),
            "seed": int(seed),
            "regressor": str(regressor),
            "min_samples": int(min_samples),
            "aggregation": str(aggregation),
            "input_was_vector": bool(is_vector_input),
            "n_jobs": int(n_jobs),
        },
    }
