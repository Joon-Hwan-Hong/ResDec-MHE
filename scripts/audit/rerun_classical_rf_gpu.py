#!/usr/bin/env python
"""Run the reference cuML RandomForest classical configurations on a given split file.

Calls ``scripts/analysis/run_baselines.run_fold(..., cv_tune=True)`` unchanged (cuML scaler and
forest, cuML GridSearchCV grid n_estimators {100, 200} x max_depth {8, 16}, cv=5), reading the
feature extraction from the npz written by ``rerun_classical_baselines_cpu.py --load-only``.
Rows are written incrementally in the reference CSV columns.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
import run_baselines as rb  # noqa: E402

logger = logging.getLogger("rerun_classical_rf_gpu")


def load_features(splits, cache: Path) -> dict:
    import numpy as np

    z = np.load(cache, allow_pickle=False)
    data = {k: z[k] for k in ("C", "A", "E", "target")}
    data["subject_ids"] = [str(s) for s in z["subject_ids"]]
    missing = set(splits["train_val_pool"]) - set(data["subject_ids"])
    if missing:
        raise RuntimeError(f"feature cache lacks {len(missing)} pool donors")
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits-path", type=Path, required=True)
    ap.add_argument("--feature-cache", type=Path, required=True)
    ap.add_argument("--feature-sets", nargs="+", default=rb.FEATURE_SETS, choices=rb.FEATURE_SETS)
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    splits = json.loads(a.splits_path.read_text())
    data = load_features(splits, a.feature_cache)
    folds = a.folds if a.folds is not None else list(range(len(splits["folds"])))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for fs in a.feature_sets:
        for k in folds:
            f = splits["folds"][k]
            t0 = time.time()
            row = rb.run_fold("RandomForest", fs, k, data, f["train"], f["val"], cv_tune=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(a.output, index=False)
            logger.info("RandomForest / %s / fold %d (train %d, val %d): R2 %.4f  %s  (%.1fs)", fs,
                        k, len(f["train"]), len(f["val"]), row["r2"], row.get("best_params"),
                        time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
