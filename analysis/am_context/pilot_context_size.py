"""What shrinking the TabPFN context costs, measured on the base this arm modifies.

WHY THIS RUNS BEFORE k IS CHOSEN. A retrieval context of size k changes two things at once: which
donors are in the context, and how many. The random-k control separates them, but only if k sits
somewhere sensible to begin with. Picking a round number would put the retrieval arm at a deficit
nothing in the design accounts for, so the deficit is measured first.

THE CHEAP FORM OF THE SAME CURVE. A per-query random context costs one TabPFN forward pass per
query donor. One SHARED random context per fold costs one pass for the whole fold, about 40 s
against about 14 min, and estimates the same expectation: the per-query random arm's score is an
average over random contexts of size k, and this is that average taken over seeds instead of over
donors. Several seeds per k give the spread.

Writes `outputs/canonical/am_context_size_curve.json`.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    build_regressor,
    filter_usable_subjects,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

resolve_tabpfn_cache_dir(default="/host/milan/tank/Joon/__external_programs/tabpfn")
import torch  # noqa: E402

torch.set_num_threads(16)

K_GRID = [50, 100, 150, 200, 275, 350]
SEEDS = [42, 21, 67]

splits = load_splits(str(ROOT / "outputs/splits.json"))
all_ids = all_subject_ids(splits)
features = load_features_by_set(
    ROOT / "data/precomputed", ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids, "A",
)
targets = load_targets(ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids)

t_start = time.time()
rows = []
for f in range(5):
    train_ids, *_ = filter_usable_subjects(splits["folds"][f]["train"], features, targets)
    val_ids, *_ = filter_usable_subjects(splits["folds"][f]["val"], features, targets)
    Xtr_full = np.stack([features[s] for s in train_ids]).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_filename(ROOT / "data/canonical", 2000, f, "A"), Xtr_full.shape[1], "A",
    )
    Xtr = Xtr_full[:, top_k]
    Xva = np.stack([features[s] for s in val_ids])[:, top_k].astype(np.float32)
    ytr = np.array([targets[s] for s in train_ids], dtype=np.float32)
    yva = np.array([targets[s] for s in val_ids], dtype=np.float32)
    n_tr = len(train_ids)

    for k in K_GRID + [n_tr]:
        for seed in (SEEDS if k < n_tr else [42]):
            sel = (np.arange(n_tr) if k >= n_tr
                   else np.random.default_rng(1000 * f + seed).choice(n_tr, k, replace=False))
            reg = build_regressor(
                device="cpu", seed=42, ignore_pretraining_limits=True, model_version="V2_6",
            )
            reg.fit(Xtr[sel], ytr[sel])
            mean, _ = predict_with_sigma(reg, Xva)
            rows.append({
                "fold": f, "k": int(len(sel)), "context_seed": seed,
                "n_train": n_tr, "n_val": len(val_ids),
                "r2": round(float(r2_score(yva, mean)), 4),
                "spearman": round(float(stats.spearmanr(mean, yva).statistic), 4),
            })
            print(f"fold {f} k={len(sel):4d} seed {seed}: R2 {rows[-1]['r2']:+.4f} "
                  f"rho {rows[-1]['spearman']:+.4f}", flush=True)

by_k = {}
for r in rows:
    by_k.setdefault(r["k"] if r["k"] < 400 else "full", []).append(r)
summary = {}
for k, rs in by_k.items():
    per_fold = {}
    for r in rs:
        per_fold.setdefault(r["fold"], []).append(r["r2"])
    fold_means = [float(np.mean(v)) for v in per_fold.values()]
    summary[str(k)] = {
        "n_draws": len(rs),
        "mean_r2": round(float(np.mean(fold_means)), 4),
        "sd_across_folds": round(float(np.std(fold_means)), 4),
        "per_fold_mean_r2": [round(v, 4) for v in fold_means],
    }

out = ROOT / "outputs/canonical/am_context_size_curve.json"
out.write_text(json.dumps({
    "what": "the deployed tissue-only TabPFN base scored with a randomly subsampled context of "
            "size k, one shared context per fold and seed, over 5 folds",
    "why": "a retrieval context of size k pays whatever a context of size k costs; this measures "
           "that cost so the retrieval arm's k is chosen against it rather than rounded",
    "k_grid": K_GRID, "context_seeds": SEEDS,
    "summary_by_k": summary, "rows": rows,
    "elapsed_min": round((time.time() - t_start) / 60, 2),
}, indent=1) + "\n")
print(f"\n[WROTE] {out}")
for k in sorted(summary, key=lambda s: (s == "full", s)):
    s = summary[k]
    print(f"  k={k:>5s}  mean R2 {s['mean_r2']:+.4f}  sd across folds {s['sd_across_folds']:.4f}")
