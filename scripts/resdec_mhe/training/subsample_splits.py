"""Per-fold train-set subsampling for the learning curve.

The single correct mechanism for "train on N subjects per fold": rewrite each
fold's ``train`` list in the splits dict to a seeded size-N subsample, leaving
``val`` and the cohort-level keys untouched. Every downstream consumer reads its
fold's train list from this same dict, so subsampling here propagates to all of
them at once:

  - XGBoost top-K feature selection (compute_top_k_features.py)
  - TabPFN OOF + outer caches (compute_oof.py / compute_outer.py via the
    cogn_residual builders)
  - RF cache (build_rf_cache_cogn_residual.py)
  - per-fold OLS residual fit (compute_residual_target.py)
  - the model DataModule (src/data/splits.get_fold_subjects)

After the fix every cache is therefore legitimately N-dependent (the OLS fit,
the selected features, and the base predictions are all trained on the
subsampled train set), so the old "build the caches once and reuse across N"
shortcut is invalid and must not be reintroduced.

This replaces an earlier metadata-NaN approach that (1) built a drop mask that
was always empty because every subject is a validation subject in some fold, and
(2) could not have worked anyway: PrecomputedDataset raises on a NaN target
rather than dropping the subject.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np


def subsample_splits(splits: dict, N: int, seed: int) -> dict:
    """Return a copy of ``splits`` with each fold's train list subsampled to N.

    For each fold, take the first ``min(N, len(train))`` ids of a single seeded
    ``np.random.permutation`` of that fold's own train list. The fold's ``val``
    list and all cohort-level keys (``holdout_test``, ``train_val_pool``,
    ``metadata``, ...) are copied verbatim.

    A permutation (not ``rng.choice(..., replace=False)``) is required so the
    learning curve NESTS: ``permutation`` draws a single fixed ordering whose
    first n is, by construction, a subset of its first m for any n <= m, so for
    a fixed seed N=100 ⊂ N=200 ⊂ ... ⊂ |train|. ``rng.choice`` with replace=False
    does NOT nest (its first n draws depend on n), which would make consecutive
    curve points differ by an arbitrary churn of subjects rather than a clean
    monotonic addition. The RNG is reseeded per fold from ``seed`` so each fold's
    ordering is independent and reproducible.
    """
    folds = splits.get("folds", splits.get("splits"))
    if folds is None:
        raise ValueError("splits dict has neither 'folds' nor 'splits' key")

    out = copy.deepcopy(splits)
    out_folds = out.get("folds", out.get("splits"))
    for fi, fold in enumerate(folds):
        train_ids = [str(s) for s in fold["train"]]
        n_eff = min(N, len(train_ids))
        # Reseed per fold so each fold's permutation is independent yet stable;
        # the prefix property gives nesting across N for the same seed.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(np.asarray(train_ids, dtype=object))
        keep_set = set(perm[:n_eff].tolist())
        # Preserve the original train ordering for the kept subjects so the
        # selection is a stable, order-preserving subset (downstream stacking is
        # order-insensitive, but a deterministic order keeps cache provenance
        # reproducible).
        out_folds[fi]["train"] = [s for s in train_ids if s in keep_set]
    return out


def write_subsampled_splits(
    N: int,
    seed: int,
    base_splits_path: Path,
    out_splits_path: Path,
) -> dict:
    """Read the base splits, subsample each fold's train to N, write the result.

    Returns the subsampled splits dict (also written to ``out_splits_path``).
    """
    base = json.loads(Path(base_splits_path).read_text())
    sub = subsample_splits(base, N=N, seed=seed)
    out_splits_path = Path(out_splits_path)
    out_splits_path.parent.mkdir(parents=True, exist_ok=True)
    out_splits_path.write_text(json.dumps(sub, indent=2))
    return sub
