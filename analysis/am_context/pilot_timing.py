"""Price the retrieval-context run: full-context against per-query-context TabPFN on CPU.

Three questions, all of which have to be answered before the arm is worth building:
1. what one full-context tissue-only fold costs here and now, on this host;
2. what one per-query context of size k costs, so the five-fold arm can be priced;
3. whether the deployed base at `data/canonical` is the same estimator as a tissue-only
   recompute, since it is the reference every retrieval contrast is read against;
4. whether TabPFN's prediction for a query row depends on which other query rows share the
   forward pass, which decides whether the uncovered donors can be batched into one call.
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
    outer_output_filename,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

resolve_tabpfn_cache_dir(default="/host/milan/tank/Joon/__external_programs/tabpfn")
import torch  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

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
yva = np.array([targets[s] for s in val_ids], dtype=np.float32)
print("shapes", Xtr.shape, Xva.shape)

t0 = time.time()
reg = build_regressor(device="cpu", seed=42, ignore_pretraining_limits=True, model_version="V2_6")
reg.fit(Xtr, ytr)
mean_full, sigma_full = predict_with_sigma(reg, Xva)
t_full = time.time() - t0
print(f"[FULL] tissue-only {Xtr.shape[0]}ctx x {Xva.shape[0]}qry: {t_full:.1f}s")

d = np.load(outer_output_filename(ROOT / "data/canonical", f, "A"), allow_pickle=True)
pos = {str(s): i for i, s in enumerate(d["val_subject_ids"])}
take = np.array([pos[s] for s in val_ids])
dep = np.asarray(d["y_tabpfn"])[take]
print(
    "[DEPLOYED vs RECOMPUTE] max|diff|", round(float(np.max(np.abs(dep - mean_full))), 6),
    "pearson", round(float(np.corrcoef(dep, mean_full)[0, 1]), 6),
    "R2 deployed", round(float(r2_score(yva, dep)), 4),
    "R2 recompute", round(float(r2_score(yva, mean_full)), 4),
)

for k in (60, 100, 150):
    t0 = time.time()
    for q in range(3):
        sel = np.arange(k)
        r = build_regressor(
            device="cpu", seed=42, ignore_pretraining_limits=True, model_version="V2_6",
        )
        r.fit(Xtr[sel], ytr[sel])
        predict_with_sigma(r, Xva[q:q + 1])
    t_q = (time.time() - t0) / 3
    per_fold = t_q * 70 + t_full
    print(
        f"[PERQ] k={k}: {t_q:.2f}s per covered query donor -> "
        f"{per_fold / 60:.1f} min per fold (70 covered + one full call for the rest) -> "
        f"{per_fold * 5 / 60:.1f} min per arm over 5 folds"
    )

reg2 = build_regressor(
    device="cpu", seed=42, ignore_pretraining_limits=True, model_version="V2_6",
)
reg2.fit(Xtr, ytr)
m_sub, _ = predict_with_sigma(reg2, Xva[:5])
print(
    "[QUERY-BATCH INDEPENDENCE] max|diff| over the first 5 donors, subset call against the "
    "full call:", float(np.max(np.abs(m_sub - mean_full[:5]))),
)
