"""Split the per-query cost into fit and predict, and measure the thread scaling.

If the cost sits in `fit`, a context set that repeats can be fitted once and queried many times,
and the uncovered donors (who all share the full default context) collapse into one call. If it
sits in `predict`, nothing batches and the run is priced at one call per covered donor.

Usage: ./py analysis/am_context/pilot_split.py [n_threads] [device]
"""
import sys
import time
from pathlib import Path

import numpy as np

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

if len(sys.argv) > 1:
    torch.set_num_threads(int(sys.argv[1]))
NT = torch.get_num_threads()
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cpu"

splits = load_splits(str(ROOT / "outputs/splits.json"))
all_ids = all_subject_ids(splits)
features = load_features_by_set(
    ROOT / "data/precomputed", ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids, "A",
)
targets = load_targets(ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids)

f = 0
train_ids, *_ = filter_usable_subjects(splits["folds"][f]["train"], features, targets)
val_ids, *_ = filter_usable_subjects(splits["folds"][f]["val"], features, targets)
Xtr_full = np.stack([features[s] for s in train_ids]).astype(np.float32)
top_k = load_validated_top_k(
    top_k_filename(ROOT / "data/canonical", 2000, f, "A"), Xtr_full.shape[1], "A",
)
Xtr = Xtr_full[:, top_k]
Xva = np.stack([features[s] for s in val_ids])[:, top_k].astype(np.float32)
ytr = np.array([targets[s] for s in train_ids], dtype=np.float32)

rng = np.random.default_rng(0)
for K in (100, 200):
    tf = tp = 0.0
    reps = 3
    for q in range(reps):
        sel = rng.choice(len(train_ids), K, replace=False)
        r = build_regressor(
            device=DEVICE, seed=42, ignore_pretraining_limits=True, model_version="V2_6",
        )
        t0 = time.time()
        r.fit(Xtr[sel], ytr[sel])
        t1 = time.time()
        predict_with_sigma(r, Xva[q:q + 1])
        t2 = time.time()
        tf += t1 - t0
        tp += t2 - t1
    print(f"{DEVICE} threads {NT} k={K}: fit {tf / reps:.2f}s  predict(1 query) {tp / reps:.2f}s")

sel = rng.choice(len(train_ids), 200, replace=False)
r = build_regressor(device=DEVICE, seed=42, ignore_pretraining_limits=True, model_version="V2_6")
r.fit(Xtr[sel], ytr[sel])
t0 = time.time()
predict_with_sigma(r, Xva)
print(f"{DEVICE} threads {NT} k=200: predict({len(val_ids)} queries) {time.time() - t0:.2f}s")
