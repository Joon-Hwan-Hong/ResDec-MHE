"""Is the matched control's symmetric spread a signal property, or is it the noise I add?

THE CONFOUND IN MY OWN EVIDENCE. I reported the matched control at 0.77 to 1.22 and read it as its
construction keeping the two sides on one scale. The construction is in fact the SAME as the blood
key's `refit` mode, inner out-of-fold for training donors and a refit on all training donors for
held-out ones, so that attribution was wrong. But the measured ratio is also not clean evidence of
anything: `degrade_to_target_rho` adds noise of the SAME sd to both sides, at 5 to 8 times the key's
own sd, which drives any ratio toward 1 mechanically whatever the ridge did.

So this measures the ratio BEFORE degradation, which is the quantity that actually tests whether a
well-predicting first stage keeps its held-out spread under this shared construction.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (  # noqa: E402
    supervised_tissue_columns,
)
from scripts.resdec_mhe.tabpfn._helpers import filter_usable_subjects, top_k_filename  # noqa: E402
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

splits = load_splits(str(ROOT / "outputs/splits.json"))
all_ids = all_subject_ids(splits)
features = load_features_by_set(
    ROOT / "data/precomputed", ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids, "A",
)
targets = load_targets(ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids)

print("matched control's RAW tissue-ridge columns, before any degradation")
print(f"{'fold':>5}{'held-out/training sd per column':>44}{'r(train col, y)':>18}")
for f in range(5):
    tr_ids, *_ = filter_usable_subjects(splits["folds"][f]["train"], features, targets)
    va_ids, *_ = filter_usable_subjects(splits["folds"][f]["val"], features, targets)
    Xtr_full = np.stack([features[s] for s in tr_ids]).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_filename(ROOT / "data/canonical", 2000, f, "A"), Xtr_full.shape[1], "A")
    X_tr, X_va = Xtr_full[:, top_k], np.stack(
        [features[s] for s in va_ids])[:, top_k].astype(np.float32)
    y_tr = np.array([targets[s] for s in tr_ids], dtype=np.float32)
    y_va = np.array([targets[s] for s in va_ids], dtype=np.float32)
    raw_tr, raw_va = supervised_tissue_columns(X_tr, X_va, y_tr, n_columns=5, seed=42)
    ratios = np.std(raw_va, axis=0) / np.std(raw_tr, axis=0)
    corr = [float(np.corrcoef(raw_tr[:, c], y_tr)[0, 1]) for c in range(5)]
    print(f"{f:>5}   " + " ".join(f"{v:6.3f}" for v in ratios)
          + "      " + " ".join(f"{v:+.3f}" for v in corr))
