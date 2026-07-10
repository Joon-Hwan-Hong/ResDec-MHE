"""BASE in-context transport arm (Analysis 2, Phase 2).

The base arm is the PRIMARY, cheapest efficacy-transport arm: TabPFN V2_6 with
ROSMAP-train context predicts the SEA-AD query on the aligned top-2000 ROSMAP
features, 5-fold ensemble-averaged, with NO SEA-AD refit. This module holds the
building blocks (the ``feature-set A`` flatten + top-k select, the per-cohort
standardization bracket, and the single-fold transport core); the 5-fold driver
lives in ``scripts/resdec_mhe/resilience_ops/run_base_transport.py``.

Feature alignment (load-bearing): ROSMAP flattens its pseudobulk via
``flatten_pseudobulk = pb.float().flatten()`` (``src/data/tabpfn_input.py``), the
C-order flatten of a ``(31, 4785)`` matrix = index ``ct_idx * 4785 + gene_idx``.
The SEA-AD pseudobulk is already on the exact 4785-gene panel + ``CELL_TYPE_ORDER``
axes (Phase 1 guarantees this), so ``array.reshape(n, 31 * 4785)`` is byte-order
identical to the ROSMAP flatten and ``flat[:, indices]`` selects the SAME
``(cell_type, gene)`` features on both cohorts.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from scripts.resdec_mhe.tabpfn._helpers import build_regressor, predict_with_sigma
from src.data.constants import N_CELL_TYPES

# Feature-set "A" is the flattened pseudobulk on the frozen checkpoint axes:
# 31 Siletti superclusters x 4785 checkpoint genes = 148335 flat features
# (matches src/data/enriched_features.py FEATURE_SET_SIZES["A"]).
_N_GENES = 4785
_N_FLAT = N_CELL_TYPES * _N_GENES
assert _N_FLAT == 148335, "feature-set A width must be 31 * 4785 == 148335"


def flatten_to_feature_set_A(array: np.ndarray) -> np.ndarray:
    """Flatten a SEA-AD pseudobulk tensor onto the ROSMAP feature-set "A" axis.

    ``array`` must have shape ``(n, 31, 4785)`` on the checkpoint cell-type and
    gene axes. The output row ``d`` equals ``array[d].reshape(-1)`` in
    ``(cell_type, gene)`` C-order, byte-identical to the deployed
    ``flatten_pseudobulk`` recipe, so the ROSMAP top-2000 flat indices select the
    same ``(cell_type, gene)`` features on the SEA-AD query.

    Raises
    ------
    ValueError
        If ``array`` is not ``(n, 31, 4785)`` (guards a wrong panel: the flattened
        width must be 148335).
    """
    arr = np.asarray(array)
    if arr.ndim != 3 or arr.shape[1] != N_CELL_TYPES or arr.shape[2] != _N_GENES:
        raise ValueError(
            f"expected SEA-AD pseudobulk of shape (n, {N_CELL_TYPES}, {_N_GENES}); "
            f"got {arr.shape}. Feature-set 'A' is the (cell_type, gene) C-order "
            "flatten and must be on the 31-supercluster / 4785-gene checkpoint axes."
        )
    flat = arr.reshape(arr.shape[0], N_CELL_TYPES * _N_GENES)
    if flat.shape[1] != _N_FLAT:
        raise ValueError(
            f"flattened width {flat.shape[1]} != {_N_FLAT}; feature-set 'A' must "
            "be 31 * 4785 == 148335 columns"
        )
    return flat


def select_top_k(flat: np.ndarray, indices) -> np.ndarray:
    """Select the given top-k flat columns, in the order supplied.

    ``flat`` must be a ``(n, 148335)`` feature-set-"A" matrix; ``indices`` are the
    per-fold ROSMAP top-2000 flat indices
    (``data/canonical/top_2000_features_fold{f}.json["indices"]``). The 148335
    width assertion guards against selecting the wrong-panel columns.
    """
    flat = np.asarray(flat)
    if flat.ndim != 2 or flat.shape[1] != _N_FLAT:
        raise ValueError(
            f"select_top_k expects a (n, {_N_FLAT}) feature-set-A matrix; got "
            f"{flat.shape}"
        )
    return flat[:, np.asarray(indices)]


def standardize_bracket(
    X_ctx: np.ndarray, X_query: np.ndarray, mode: str = "raw"
) -> tuple[np.ndarray, np.ndarray]:
    """Return the (context, query) matrices under the base-arm bracket ``mode``.

    This raw + lightly-standardized bracket is the BASE-ARM bracket only. The
    full stack (Phase 4) uses a different raw + scale-align bracket instead.

    ``mode="raw"``
        Passthrough: the inputs are returned unchanged. This tests both the
        STRUCTURAL and the DISTRIBUTIONAL transfer (the cross-cohort assay-scale
        offset is left in place, so a poor raw result may be a scale artifact
        rather than a structural failure).
    ``mode="light"``
        Per-cohort z-score: ``X_ctx`` is standardized to ITS OWN per-column mean
        and std, and ``X_query`` is standardized to ITS OWN per-column mean and
        std, via two SEPARATE ``StandardScaler`` fits. This isolates the
        STRUCTURAL transfer by removing the cross-cohort assay-scale offset.

    NOT ``apply_zscore_train_only``: that helper fits on the context and applies
    the SAME (context) stats to the query, which would leave the assay-scale
    offset in place, the opposite of what the light bracket must do. No ComBat or
    other aggressive batch correction is applied here.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"raw"`` or ``"light"``.
    """
    if mode == "raw":
        return X_ctx, X_query
    if mode == "light":
        ctx_scaler = StandardScaler()
        query_scaler = StandardScaler()
        return ctx_scaler.fit_transform(X_ctx), query_scaler.fit_transform(X_query)
    raise ValueError(f"unknown standardization mode {mode!r}; expected 'raw' or 'light'")


def transport_one_fold(
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_query: np.ndarray,
    seed: int,
    bracket: str,
    device: str = "cpu",
    regressor_factory=build_regressor,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit TabPFN on the ROSMAP context and transport to the SEA-AD query.

    Applies the requested ``bracket`` (raw or light) to the already-top-k-selected
    context and query, fits the regressor on the (bracketed) context, and predicts
    the (bracketed) query. No SEA-AD label is used: the context is ROSMAP-only.

    ``regressor_factory`` defaults to
    ``scripts.resdec_mhe.tabpfn._helpers.build_regressor`` and is called as
    ``regressor_factory(device=..., seed=..., ignore_pretraining_limits=False,
    model_version="V2_6")``. It is a parameter so unit tests can inject a stub
    regressor with no GPU / real TabPFN; the module-level ``predict_with_sigma``
    is resolved by name so a test can monkeypatch it.

    ``ignore_pretraining_limits`` is fixed to False: the top-2000 feature count is
    inside TabPFN's <= 2000 safe regime. ``model_version`` is fixed to ``"V2_6"``
    (a bare ``TabPFNRegressor()`` loads V3 under tabpfn v8).

    Returns
    -------
    (pred, sigma) : tuple[np.ndarray, np.ndarray]
        Both shape ``(n_query,)``.
    """
    X_ctx_s, X_query_s = standardize_bracket(X_ctx, X_query, mode=bracket)
    reg = regressor_factory(
        device=device,
        seed=seed,
        ignore_pretraining_limits=False,
        model_version="V2_6",
    )
    reg.fit(X_ctx_s, y_ctx)
    mean, sigma = predict_with_sigma(reg, X_query_s)
    return np.asarray(mean), np.asarray(sigma)


__all__ = [
    "flatten_to_feature_set_A",
    "select_top_k",
    "standardize_bracket",
    "transport_one_fold",
]
