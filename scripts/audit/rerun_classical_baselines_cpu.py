#!/usr/bin/env python
"""Re-run the fifteen classical reference configurations on CPU, on a given split file.

The reference producer is ``scripts/analysis/run_baselines.py --cv-tune`` (pipeline stage 7a).
This driver imports that module and reuses its feature extraction (``load_all_features``,
``build_feature_matrix``) and metrics (``compute_metrics``) unchanged, and mirrors its
``run_fold`` line for line. The PLS path, the XGBoost path for more than 50,000 features and the
ElasticNet PCA reduction already ran on CPU in the reference and are reproduced as written.

What the reference ran on GPU, and the CPU estimator used here:

- StandardScaler (cuML) -> sklearn StandardScaler, same population scaling.
- Ridge (cuML, solver "eig" at <= 500 features, "svd" above) -> sklearn Ridge, solver
  "cholesky" / "svd"; the penalised least-squares solution is unique, so only float error differs.
- ElasticNet (cuML, coordinate descent, max_iter 1000, tol 1e-3, cyclic) -> sklearn ElasticNet with
  the same max_iter, tol and selection; convex objective with the same parameterisation.
- RandomForestRegressor (cuML: 128 quantile bins per feature, max_features 1.0, bootstrap) ->
  sklearn RandomForestRegressor with max_features 1.0 and bootstrap; sklearn evaluates every
  threshold instead of 128 bins, so this is the one estimator whose split search differs.
- XGBoost at <= 50,000 features (the C set; the reference used device "cuda") -> device "cpu",
  same tree_method "hist".

The inner search is sklearn ``GridSearchCV`` in both (cuML's ``GridSearchCV`` is sklearn's class),
with the same grids, cv=5 and an R2 scorer. The fidelity of these substitutions is measured, not
assumed: ``--splits-path`` pointed at the reconstructed 464-donor split reproduces the stored
stage-7a rows, and the comparison is written beside the results.

The GPU is hidden (CUDA_VISIBLE_DEVICES is emptied before any import) so no CUDA context is made.
Per-donor held-out predictions are saved, which the reference did not do.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import run_baselines as rb  # noqa: E402  (sets OMP/BLAS thread defaults to 1, as in the reference)

from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import ElasticNet, Ridge  # noqa: E402
from sklearn.metrics import make_scorer, r2_score  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
import xgboost as xgb  # noqa: E402

logger = logging.getLogger("rerun_classical_cpu")

PCA_DIM_THRESHOLD = 1000   # reference run_fold constant
PCA_N_COMPONENTS = 100     # reference run_fold constant
XGB_GPU_FEATURE_LIMIT = 50000  # reference: device "cuda" at or below this many features


def _grid(name: str, n_features: int, rf_n_jobs: int):
    """The reference ``_get_param_grid`` grids, with CPU estimators."""
    if name == "Ridge":
        solver = "svd" if n_features > 500 else "cholesky"
        return Ridge(solver=solver), {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    if name == "ElasticNet":
        return (ElasticNet(max_iter=1000, tol=1e-3, selection="cyclic"),
                {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]})
    if name == "RandomForest":
        return (RandomForestRegressor(random_state=42, max_features=1.0, bootstrap=True,
                                      n_jobs=rf_n_jobs),
                {"n_estimators": [100, 200], "max_depth": [8, 16]})
    raise ValueError(name)


_MATRIX_CACHE: dict = {}


def feature_matrix(data, feature_set):
    """``run_baselines.build_feature_matrix``, built once per feature set per process."""
    key = (id(data), feature_set)
    if key not in _MATRIX_CACHE:
        _MATRIX_CACHE[key] = rb.build_feature_matrix(data, feature_set)
    return _MATRIX_CACHE[key]


def run_fold_cpu(model_name, feature_set, fold_idx, data, train_ids, val_ids, rf_n_jobs,
                 grid_n_jobs=1):
    """Mirror of ``run_baselines.run_fold(..., cv_tune=True)`` on CPU.

    ``grid_n_jobs`` only distributes the grid's (candidate, inner fold) fits over processes; each
    fit is the same deterministic computation with one BLAS/OpenMP thread, so results do not
    depend on it. Returns timings of each stage alongside the row.
    """
    tm = {}
    t = time.perf_counter()
    sid_to_idx = {sid: i for i, sid in enumerate(data["subject_ids"])}
    train_idx = [sid_to_idx[s] for s in train_ids if s in sid_to_idx]
    val_idx = [sid_to_idx[s] for s in val_ids if s in sid_to_idx]
    if len(train_idx) != len(train_ids) or len(val_idx) != len(val_ids):
        raise RuntimeError(f"fold {fold_idx}: donors missing from the feature table")

    X_all = feature_matrix(data, feature_set)
    y_all = data["target"]
    X_train_np = X_all[train_idx].astype(np.float32)
    X_val_np = X_all[val_idx].astype(np.float32)
    y_train_np = y_all[train_idx].astype(np.float32)
    y_val_np = y_all[val_idx].astype(np.float32)
    tm["slice"] = time.perf_counter() - t; t = time.perf_counter()

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_np).astype(np.float32)
    X_val_s = scaler.transform(X_val_np).astype(np.float32)

    if model_name == "ElasticNet" and X_train_s.shape[1] > PCA_DIM_THRESHOLD:
        # Reference: sklearn PCA on the UNSCALED train matrix, then re-scale.
        pca = PCA(n_components=PCA_N_COMPONENTS, random_state=42)
        X_tr_r = pca.fit_transform(X_train_np)
        X_va_r = pca.transform(X_val_np)
        scaler2 = StandardScaler()
        X_train_s = scaler2.fit_transform(X_tr_r.astype(np.float32)).astype(np.float32)
        X_val_s = scaler2.transform(X_va_r.astype(np.float32)).astype(np.float32)

    tm["scale_pca"] = time.perf_counter() - t; t = time.perf_counter()
    n_feat = X_train_s.shape[1]
    if model_name == "PLS":
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_train_np)
        X_va = sc.transform(X_val_np)
        n_max = min(20, X_tr.shape[0], X_tr.shape[1])
        gs = GridSearchCV(PLSRegression(), {"n_components": list(range(2, n_max + 1, 2))},
                          cv=5, scoring="r2", refit=True, n_jobs=grid_n_jobs)
        gs.fit(X_tr, y_train_np)
        y_pred = gs.predict(X_va).ravel()
    elif model_name == "XGBoost":
        est = xgb.XGBRegressor(tree_method="hist", device="cpu", objective="reg:squarederror",
                               verbosity=0, random_state=42)
        gs = GridSearchCV(est, {"max_depth": [3, 6], "learning_rate": [0.05, 0.1],
                                "n_estimators": [100, 200]}, cv=5, scoring="r2", refit=True,
                          n_jobs=grid_n_jobs)
        gs.fit(X_train_np, y_train_np)
        y_pred = gs.predict(X_val_np)
    else:
        est, grid = _grid(model_name, n_feat, rf_n_jobs)
        gs = GridSearchCV(est, grid, cv=5, scoring=make_scorer(r2_score), refit=True,
                          n_jobs=grid_n_jobs)
        gs.fit(X_train_s, y_train_np)
        y_pred = gs.predict(X_val_s)

    tm["grid_and_refit_and_predict"] = time.perf_counter() - t
    tm["inner_fit_seconds_summed"] = float(np.sum(gs.cv_results_["mean_fit_time"]) * 5)
    tm["refit"] = float(gs.refit_time_)
    t = time.perf_counter()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    metrics = rb.compute_metrics(y_val_np, y_pred)
    row = {"model": model_name, "feature_set": feature_set, "fold": fold_idx, **metrics,
           "best_params": str(gs.best_params_)}
    tm["score"] = time.perf_counter() - t
    row["timing"] = json.dumps({k: round(v, 3) for k, v in tm.items()})
    pred = {"subject_ids": np.array([data["subject_ids"][i] for i in val_idx]),
            "y_true": y_val_np, "y_pred": y_pred}
    return row, pred


def load_features(splits, cache: Path, precomputed: Path, metadata_csv: Path) -> dict:
    pool = splits["train_val_pool"]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        data = {k: z[k] for k in ("C", "A", "E", "target")}
        data["subject_ids"] = [str(s) for s in z["subject_ids"]]
        missing = set(pool) - set(data["subject_ids"])
        if missing:
            raise RuntimeError(f"feature cache lacks {len(missing)} pool donors")
        return data
    meta = pd.read_csv(metadata_csv)
    data = rb.load_all_features(precomputed, pool, meta, "ROSMAP_IndividualID")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, C=data["C"], A=data["A"], E=data["E"], target=data["target"],
             subject_ids=np.array(data["subject_ids"]))
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits-path", type=Path, required=True)
    ap.add_argument("--feature-cache", type=Path, required=True,
                    help="npz of the reference feature extraction over the split's pool")
    ap.add_argument("--precomputed-dir", type=Path, default=ROOT / "data/precomputed")
    ap.add_argument("--metadata-csv", type=Path, default=ROOT / "data/metadata_ROSMAP/metadata.csv")
    ap.add_argument("--models", nargs="+", default=rb.MODEL_NAMES, choices=rb.MODEL_NAMES)
    ap.add_argument("--feature-sets", nargs="+", default=rb.FEATURE_SETS, choices=rb.FEATURE_SETS)
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--rf-n-jobs", type=int, default=1,
                    help="sklearn forest workers; tree seeds are drawn before dispatch, so results "
                         "do not depend on this")
    ap.add_argument("--grid-n-jobs", type=int, default=1,
                    help="processes for the inner grid's fits; each fit is unchanged")
    ap.add_argument("--output", type=Path, required=True, help="per-fold CSV, reference columns")
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--load-only", action="store_true", help="build the feature cache and exit")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    splits = json.loads(a.splits_path.read_text())
    logger.info("splits %s: pool %d, %d folds", a.splits_path, len(splits["train_val_pool"]),
                len(splits["folds"]))
    data = load_features(splits, a.feature_cache, a.precomputed_dir, a.metadata_csv)
    logger.info("features: C %s A %s E %s, donors %d", data["C"].shape, data["A"].shape,
                data["E"].shape, len(data["subject_ids"]))
    if a.load_only:
        return 0

    folds = a.folds if a.folds is not None else list(range(len(splits["folds"])))
    a.pred_dir.mkdir(parents=True, exist_ok=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in a.models:
        for fs in a.feature_sets:
            for k in folds:
                f = splits["folds"][k]
                t0 = time.time()
                row, pred = run_fold_cpu(m, fs, k, data, f["train"], f["val"], a.rf_n_jobs,
                                         a.grid_n_jobs)
                rows.append(row)
                np.savez(a.pred_dir / f"{m}_{fs}_fold{k}.npz", **pred)
                pd.DataFrame(rows).to_csv(a.output, index=False)  # incremental
                logger.info("%s / %s / fold %d (train %d, val %d): R2 %.4f  %s  (%.1fs)", m, fs, k,
                            len(f["train"]), len(f["val"]), row["r2"], row["best_params"],
                            time.time() - t0)
    logger.info("wrote %d rows to %s", len(rows), a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
