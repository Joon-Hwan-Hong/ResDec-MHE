"""How much of rung 1's retrieval was decided by a tie-break rather than by the key.

WHY THIS RUNS. `nearest_indices` breaks distance ties by donor position, which is deterministic and
reproducible but is not a property of the key. A unit test on a degenerate all-zero key exposed how
far that can go: with the outcome ordered by donor index, an information-free key scored a
training-side sorting rho of -0.6491 purely from the tie-break. The shipped rung-1 arms use keys
with a large exactly-tied group by construction, because every training donor carrying no assay has
the same key, all components filled at the training mean and every missingness bit set.

So the question is not whether ties exist, it is whether any context's MEMBERSHIP was decided by
one. A donor sitting strictly inside the k nearest was chosen by the key. A donor at exactly the
k-th distance, with others sharing that distance, was chosen by its index.

Writes `outputs/canonical/am_context_tie_exposure_k206.json`.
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
    serum_block,
    tissue_key,
)
from scripts.resdec_mhe.tabpfn._helpers import filter_usable_subjects, top_k_filename  # noqa: E402
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

K = 206
SIG = (Path(sys.argv[1]) if len(sys.argv) > 1
       else ROOT / "outputs/canonical/multiassay_signature_per_fold.npz")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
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
    X_train, X_val = Xtr_full[:, top_k], np.stack(
        [features[s] for s in val_ids])[:, top_k].astype(np.float32)
    train_block, train_has = serum_block(train_ids, serum, f)
    val_block, val_has = serum_block(val_ids, serum, f)

    keys = {
        "antemortem": (antemortem_key(train_block), antemortem_key(val_block)),
        "tissue": tissue_key(X_train, X_val),
    }
    identical = 0
    ctx_am = antemortem_key(train_block)
    _, counts = np.unique(np.round(ctx_am, 12), axis=0, return_counts=True)
    identical = int(counts.max())

    for name, (ctx, qry) in keys.items():
        contested = 0
        for j in range(len(val_ids)):
            if not val_has[j]:
                continue
            d = np.linalg.norm(ctx - qry[j][None, :], axis=1)
            cut = np.sort(d)[K - 1]
            n_at_cut = int((d == cut).sum())
            n_below = int((d < cut).sum())
            if n_at_cut > 1 and n_below < K:
                contested += K - n_below
        rows.append({
            "fold": f, "key": name, "n_query_retrieved": int(val_has.sum()),
            "context_slots_decided_by_a_tie_break": contested,
            "context_slots_total": int(val_has.sum()) * K,
            "largest_group_of_identical_context_keys": identical,
            "n_train": len(train_ids),
        })
        print(f"fold {f} {name:<12s} slots decided by a tie-break "
              f"{contested:6d} of {int(val_has.sum()) * K:6d}   "
              f"largest identical-key group in the pool {identical}", flush=True)

out = ROOT / f"outputs/canonical/am_context_tie_exposure_k206{TAG}.json"
out.write_text(json.dumps({
    "what": "how many of rung 1's retrieved context slots were decided by a distance tie rather "
            "than by the key, at k=206 over 5 folds",
    "why": "nearest_indices breaks ties by donor position, which is reproducible but is not a "
           "property of the key; a degenerate key can therefore sort donors by index order alone",
    "context_k": K, "signature_npz": str(SIG), "rows": rows,
    "total_slots_decided_by_a_tie_break": sum(r["context_slots_decided_by_a_tie_break"] for r in rows),
    "total_slots": sum(r["context_slots_total"] for r in rows),
}, indent=1) + "\n")
print(f"\n[WROTE] {out}")
