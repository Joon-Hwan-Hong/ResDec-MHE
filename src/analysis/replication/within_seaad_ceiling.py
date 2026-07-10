"""Within-SEA-AD predictability ceiling (Analysis 2, Phase 3, Task 3.5).

The fourth BASE-ARM reference (design v3 section 5.4): a SEA-AD-native upper bound on
how predictable SEA-AD cognition is from pseudobulk AT ALL, obtained by running base
TabPFN V2_6 under a WITHIN-SEA-AD k-fold cross-validation (SEA-AD-train context ->
SEA-AD held-out query per fold, pooled out-of-fold). It distinguishes "the ROSMAP
model does not transfer" from "SEA-AD cognition is intrinsically hard to predict from
pseudobulk". No ROSMAP context is loaded, and there is no full-stack analog.

Panel: the caller passes ``top_k_indices``. The driver passes the ROSMAP fold-0
top-2000 flat indices so the ceiling is panel-consistent with the base transport.
Native SEA-AD feature re-selection is a documented alternative (design v3 section
5.4), not run here.

BUILD-ONLY: the TabPFN fits are the heavy step. The core is unit-testable with a
stubbed ``regressor_factory`` (+ a monkeypatched ``base_transport.predict_with_sigma``)
so no GPU is exercised.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from scripts.resdec_mhe.tabpfn._helpers import build_regressor
from src.analysis.replication.base_transport import select_top_k, transport_one_fold
from src.analysis.replication.transport_metrics import HOME_R2_BASE, report_bracket

# A pooled out-of-fold estimate needs enough folds to be stable; the design (Task
# 3.5) requires at least 5.
_MIN_K = 5


def within_seaad_ceiling(
    X_seaad: np.ndarray,
    y_seaad: np.ndarray,
    top_k_indices,
    k: int = 5,
    seed: int = 0,
    home_r2: float = HOME_R2_BASE,
    device: str = "cpu",
    regressor_factory=None,
    n_boot: int = 2000,
    bootstrap_seed: int = 0,
) -> dict:
    """Pooled out-of-fold WITHIN-SEA-AD base-TabPFN predictability ceiling.

    Splits the SEA-AD donors into ``k`` shuffled folds (seeded). Per fold the given
    ``top_k_indices`` columns are selected on BOTH the SEA-AD-train and the SEA-AD
    held-out subsets, base TabPFN V2_6 fits on the SEA-AD-train context (raw bracket,
    the within-cohort scale is consistent so no standardization is needed), and the
    held-out donors are predicted. The out-of-fold predictions are pooled (each donor
    predicted exactly once) and fed to :func:`report_bracket`.

    Parameters
    ----------
    X_seaad : np.ndarray
        SEA-AD flat feature-set-"A" matrix ``(n_donor, 148335)``.
    y_seaad : array-like
        SEA-AD cognition, length ``n_donor``.
    top_k_indices : array-like
        Flat column indices to select (the driver passes the ROSMAP fold-0
        top-2000 for panel-consistency with the base transport).
    k : int
        Number of within-SEA-AD folds (``>= 5``; raises otherwise).
    seed : int
        Seed for the KFold split AND for the per-fold TabPFN.
    home_r2 : float
        Home CV R^2 for the ceiling-fraction inside ``report_bracket``
        (``HOME_R2_BASE`` = the base arm).
    regressor_factory : callable or None
        TabPFN factory; resolves to ``build_regressor`` when None. A stub is injected
        in tests.
    n_boot, bootstrap_seed : int
        Bootstrap settings forwarded to ``report_bracket``.

    Returns
    -------
    dict
        ``{k, n_donors, seed, top_k, panel, metrics, oof_pred}`` where ``metrics`` is
        the ``report_bracket`` OrderedDict on the pooled OOF predictions.
    """
    if k < _MIN_K:
        raise ValueError(
            f"within_seaad_ceiling requires k >= {_MIN_K} folds; got k={k}."
        )
    factory = build_regressor if regressor_factory is None else regressor_factory
    X = np.asarray(X_seaad)
    y = np.asarray(y_seaad, dtype=float)
    n = X.shape[0]

    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.full(n, np.nan)
    covered = np.zeros(n, dtype=int)
    for train_idx, test_idx in kf.split(X):
        X_ctx = select_top_k(X[train_idx], top_k_indices)
        X_query = select_top_k(X[test_idx], top_k_indices)
        pred, _sigma = transport_one_fold(
            X_ctx,
            y[train_idx],
            X_query,
            seed=seed,
            bracket="raw",
            device=device,
            regressor_factory=factory,
        )
        oof[test_idx] = pred
        covered[test_idx] += 1

    # KFold partitions the donors, so each is predicted out-of-fold exactly once;
    # assert it so a broken split fails loud instead of silently dropping a donor.
    if not np.all(covered == 1):
        raise RuntimeError(
            "within-SEA-AD OOF coverage is not exactly-once "
            f"(min={covered.min()}, max={covered.max()}); KFold partition broke."
        )

    metrics = report_bracket(
        oof, y, home_r2=home_r2, n_boot=n_boot, seed=bootstrap_seed
    )
    return {
        "k": k,
        "n_donors": int(n),
        "seed": seed,
        "top_k": int(np.asarray(top_k_indices).size),
        "panel": "rosmap_fold0_top2000 (base-transport panel-consistent)",
        "metrics": metrics,
        "oof_pred": oof,
    }


__all__ = ["within_seaad_ceiling"]
