"""Prove the tie-break change left every rung-1 context exactly as it was.

THE CLAIM AND THE RIGHT INSTRUMENT FOR IT. The change replaces a position tie-break with a seeded
random one inside `nearest_indices`. The tie-exposure measurement found zero of 71,276 context slots
decided by a tie at k=206, so the change should be inert on this data. That is a claim about a
computed VALUE after a rule change that reorders nothing not already tied, so the bar is equality on
the value, and the value is the CONTEXT SET rather than any downstream prediction: comparing R2
would need another 25 GPU jobs to say less.

Both rules are run in ONE process over ONE set of inputs, so no reading is differenced across two
points in time.

Writes `outputs/canonical/am_context_tiebreak_inert_k206.json`.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (  # noqa: E402
    antemortem_key,
    load_serum_signature,
    nearest_indices,
    serum_block,
    tissue_key,
)
from scripts.resdec_mhe.tabpfn._helpers import filter_usable_subjects, top_k_filename  # noqa: E402
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

K, SEED = 206, 42
splits = load_splits(str(ROOT / "outputs/splits.json"))
all_ids = all_subject_ids(splits)
features = load_features_by_set(
    ROOT / "data/precomputed", ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids, "A",
)
targets = load_targets(ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids)
serum = load_serum_signature(ROOT / "outputs/canonical/multiassay_signature_per_fold.npz")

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
    train_block, _ = serum_block(train_ids, serum, f)
    val_block, val_has = serum_block(val_ids, serum, f)
    for name, (ctx, qry) in {
        "antemortem": (antemortem_key(train_block), antemortem_key(val_block)),
        "tissue": tissue_key(X_train, X_val),
    }.items():
        n_same = n_checked = 0
        for j, donor in enumerate(val_ids):
            if not val_has[j]:
                continue
            by_position = nearest_indices(qry[j], ctx, K)
            by_seeded = nearest_indices(
                qry[j], ctx, K, f"retrieval|fold{f}|{donor}", SEED,
            )
            n_checked += 1
            n_same += int(np.array_equal(by_position, by_seeded))
        rows.append({
            "fold": f, "key": name, "contexts_checked": n_checked,
            "contexts_identical_under_both_rules": n_same,
        })
        print(f"fold {f} {name:<12s} {n_same}/{n_checked} contexts identical under both tie-break "
              f"rules", flush=True)

total, same = sum(r["contexts_checked"] for r in rows), sum(
    r["contexts_identical_under_both_rules"] for r in rows)
out = ROOT / "outputs/canonical/am_context_tiebreak_inert_k206.json"
out.write_text(json.dumps({
    "what": "whether replacing the position tie-break with a seeded random one changes any rung-1 "
            "retrieved context at k=206",
    "instrument": "equality on the context SET, which is the value the rule change could move; "
                  "both rules run in one process over one set of inputs",
    "contexts_checked": total, "contexts_identical_under_both_rules": same,
    "inert": bool(total == same), "rows": rows,
}, indent=1) + "\n")
print(f"\n{same}/{total} identical -> inert = {total == same}")
print(f"[WROTE] {out}")
