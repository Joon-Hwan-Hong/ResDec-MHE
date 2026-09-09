"""Every retrieval diagnostic that costs no forward pass, for all four keys and all five folds.

WHY BEFORE THE RUN AND NOT AFTER IT. Two things can make the whole arm unreadable and both are
visible without fitting anything. A control that returns the arm's own neighbours is an identity
permutation dressed as a control, and the Jaccard overlap says so. A key that selects training
donors whose outcomes look nothing like the query donor's cannot help whatever TabPFN then does
with them, and the correlation between the retrieved context's mean target and the query donor's
own target says that. Both are pure numpy over a 346-by-412 distance matrix.

Reuses the producer's own `build_retrieval`, so a change to the selection changes this too.

Usage: ./py analysis/am_context/preflight_retrieval.py K
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (  # noqa: E402
    RETRIEVAL_KEYS,
    assert_signature_is_train_standardised,
    build_retrieval,
    load_serum_signature,
    platform_mask,
    serum_block,
    tissue_key,
)
from scripts.resdec_mhe.tabpfn._helpers import filter_usable_subjects, top_k_filename  # noqa: E402
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 150
SIG = (Path(sys.argv[2]) if len(sys.argv) > 2
       else ROOT / "outputs/canonical/multiassay_signature_per_fold.npz")
TAG = sys.argv[3] if len(sys.argv) > 3 else ""

splits = load_splits(str(ROOT / "outputs/splits.json"))
all_ids = all_subject_ids(splits)
features = load_features_by_set(
    ROOT / "data/precomputed", ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids, "A",
)
targets = load_targets(ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids)
serum = load_serum_signature(SIG)

rows = []
for f in range(5):
    train_ids, *_ = filter_usable_subjects(splits["folds"][f]["train"], features, targets)
    val_ids, *_ = filter_usable_subjects(splits["folds"][f]["val"], features, targets)
    Xtr_full = np.stack([features[s] for s in train_ids]).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_filename(ROOT / "data/canonical", 2000, f, "A"), Xtr_full.shape[1], "A",
    )
    X_train = Xtr_full[:, top_k]
    X_val = np.stack([features[s] for s in val_ids])[:, top_k].astype(np.float32)
    y_train = np.array([targets[s] for s in train_ids], dtype=np.float32)
    y_val = np.array([targets[s] for s in val_ids], dtype=np.float32)
    train_block, train_has = serum_block(train_ids, serum, f)
    val_block, val_has = serum_block(val_ids, serum, f)
    train_cov, val_cov = platform_mask(train_ids, serum, f), platform_mask(val_ids, serum, f)
    std = assert_signature_is_train_standardised(train_block, train_cov, serum)
    if f == 0:
        print("signature standardisation over this fold's covered TRAINING donors:")
        for name, v in std.items():
            print(f"   {name:<10s} n {v['n_train_covered']:3d}  max|mean| {v['max_abs_mean']:.2e}  "
                  f"max|sd-1| {v['max_abs_sd_minus_one']:.2e}")

    for key in RETRIEVAL_KEYS[1:]:
        args = Namespace(retrieval_key=key, context_k=K, seed=42)
        out = build_retrieval(
            args=args, fold_idx=f, train_ids=train_ids, val_ids=val_ids,
            train_block=train_block, val_block=val_block,
            train_has=train_has, val_has=val_has, train_cov=train_cov, val_cov=val_cov,
            X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val, serum=serum,
        )
        d = out["diagnostics"]
        rows.append({"fold": f, **{k: v for k, v in d.items() if k != "context_target"},
                     "context_target": d["context_target"]})
        ct = d["context_target"]
        print(
            f"fold {f} {key:<22s} retrieved {d['n_query_retrieved']:3d}/{len(val_ids)}  "
            f"calls {d['n_query_retrieved'] + (1 if d['n_query_full_context'] else 0):3d}  "
            f"Jaccard {d['mean_jaccard_vs_antemortem_context']:.4f} "
            f"(indep {d['expected_jaccard_if_independent']:.4f})  "
            f"ctx-mean-y vs query-y rho {ct['spearman_context_mean_y_vs_query_y']:+.4f}  "
            f"var ratio {ct['context_target_variance_ratio']:.4f}  "
            f"sd-of-means vs random {ct['sd_of_context_means_ratio']:.4f}",
            flush=True,
        )
        sp = d.get("key_column_spread")
        if sp and f == 0:
            m = sp["_summary"]
            print(f"       held-out/training column sd: min {m['min_ratio']} median "
                  f"{m['median_ratio']} max {m['max_ratio']}, {m['n_columns_below_0p5']} of "
                  f"{m['n_columns']} columns below 0.5, {m['n_columns_above_2']} above 2")

print("\nfold-mean over the five folds")
for key in RETRIEVAL_KEYS[1:]:
    sel = [r for r in rows if r["retrieval_key"] == key]
    jac = float(np.mean([r["mean_jaccard_vs_antemortem_context"] for r in sel]))
    rho = float(np.mean(
        [r["context_target"]["spearman_context_mean_y_vs_query_y"] for r in sel]
    ))
    pos = sum(r["context_target"]["spearman_context_mean_y_vs_query_y"] < 0 for r in sel)
    var = float(np.mean([r["context_target"]["context_target_variance_ratio"] for r in sel]))
    sdr = float(np.mean([r["context_target"]["sd_of_context_means_ratio"] for r in sel]))
    print(f"  {key:<22s} Jaccard {jac:+.4f}   ctx-mean-y vs query-y rho {rho:+.4f} "
          f"({pos}/5 folds negative)   outcome var ratio {var:.4f}   "
          f"sd-of-context-means vs random {sdr:.4f}")

out_path = ROOT / f"outputs/canonical/am_context_preflight_k{K}{TAG}.json"
out_path.write_text(json.dumps({
    "what": "the retrieval diagnostics that need no TabPFN forward pass, for every key and fold",
    "context_k": K,
    "signature_npz": str(SIG),
    "jaccard_meaning": "mean overlap between this key's contexts and the ante-mortem key's, over "
                       "the donors both retrieve for; a control landing at the independent value "
                       "is retrieving something else, one landing at 1.0 is not a control",
    "context_target_meaning": "Spearman between the retrieved context's mean target and the query "
                              "donor's own target, over the donors the arm retrieves for; a key "
                              "that carries nothing about the outcome sits at zero here",
    "rows": rows,
}, indent=1, default=float) + "\n")
print(f"\n[WROTE] {out_path}")
