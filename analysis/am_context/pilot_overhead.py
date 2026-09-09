"""Where the per-query cost goes, and whether it can be paid once instead of once per donor.

The first pilot measured 8.32 / 10.49 / 13.34 s per query donor at k = 60 / 100 / 150, which is a
fixed cost of about 5 s plus 0.056 s per context row. Five seconds x 70 covered donors x 5 folds x
4 arms is most of the run, so this asks what the 5 s is: a fresh `TabPFNRegressor` per query, or the
forward pass itself. It also measures the thread scaling, because the parallel plan across arms
depends on whether 16 threads costs much against 32.

Usage: ./py analysis/am_context/pilot_overhead.py [n_threads]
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
print("torch threads", torch.get_num_threads())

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

K = 100
rng = np.random.default_rng(0)

t0 = time.time()
fresh = []
for q in range(4):
    sel = rng.choice(len(train_ids), K, replace=False)
    r = build_regressor(device="cpu", seed=42, ignore_pretraining_limits=True, model_version="V2_6")
    r.fit(Xtr[sel], ytr[sel])
    fresh.append(float(predict_with_sigma(r, Xva[q:q + 1])[0][0]))
t_fresh = (time.time() - t0) / 4

rng = np.random.default_rng(0)
reg = build_regressor(device="cpu", seed=42, ignore_pretraining_limits=True, model_version="V2_6")
sel0 = rng.choice(len(train_ids), K, replace=False)
reg.fit(Xtr[sel0], ytr[sel0])
predict_with_sigma(reg, Xva[0:1])
rng = np.random.default_rng(0)
t0 = time.time()
reused = []
for q in range(4):
    sel = rng.choice(len(train_ids), K, replace=False)
    reg.fit(Xtr[sel], ytr[sel])
    reused.append(float(predict_with_sigma(reg, Xva[q:q + 1])[0][0]))
t_reused = (time.time() - t0) / 4

print(f"[FRESH  regressor per query] {t_fresh:.2f}s per donor")
print(f"[REUSED regressor          ] {t_reused:.2f}s per donor")
print("[SAME ANSWER] max|diff|", float(np.max(np.abs(np.array(fresh) - np.array(reused)))))
per_fold = t_reused * 70 + 40.0
print(f"reused -> {per_fold / 60:.1f} min per fold -> {per_fold * 5 / 60:.1f} min per arm")
