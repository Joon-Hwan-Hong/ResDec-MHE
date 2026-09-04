"""What the DEPLOYED residual target actually removes, per fold.

WHY. The manuscript says the resilience target's coefficient vector was "fitted on all 516 donors
at once, so the target is never refitted inside a fold", and that "fitting removed 0.3581 of the
variance". Neither is true of the deployed cache.
`scripts/resdec_mhe/cogn_residual/compute_residual_target.py` loops over folds and refits on each
fold's training donors, and the cache holds five files, `residual_target_fold0.npz` through
`fold4`, each carrying its own coefficient vector. The code is STRICTER than the sentence: the
manuscript gives away a leakage guard the pipeline actually has.

0.3581 comes from `scripts/audit/verify_target_construction_claims.py`, which does one in-sample
fit on all 516, consistent with the sentence and not with the cache. This records what the five
deployed targets remove, so the corrected sentence has an artifact behind it.

METHOD. For each fold, take the stored residual and the cohort's `cogn_global`, joined on
ROSMAP_IndividualID, and report 1 - var(residual)/var(outcome) over the 516 donors the fold's fit
was applied to. That is the same quantity 0.3581 was meant to be, computed on the target that
shipped.

RUN: .venv/bin/python scripts/audit/residual_target_variance_removed.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/cogn_residual/residual_target_variance_removed.json"


def main() -> None:
    md = pd.read_csv(META)
    for col in ("ROSMAP_IndividualID", "cogn_global"):
        if col not in md.columns:
            raise RuntimeError(f"{META} has no {col} column")
    y = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")["cogn_global"]

    per_fold = {}
    for f in range(5):
        z = np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)
        ids, resid = z["subject_ids"], z["target"]
        outcome = y.reindex(pd.Index(ids)).to_numpy(dtype=float)
        keep = np.isfinite(outcome) & np.isfinite(resid)
        if keep.sum() != 516:
            raise RuntimeError(f"fold {f} joined {keep.sum()} donors, not 516")
        per_fold[f"fold{f}"] = {
            "n": int(keep.sum()),
            "variance_removed": round(float(1.0 - np.var(resid[keep]) / np.var(outcome[keep])), 6),
            "beta_gpath": round(float(z["beta_gpath"]), 6),
        }

    vals = [v["variance_removed"] for v in per_fold.values()]
    payload = {
        "estimand": "The fraction of variance in the ROSMAP global cognitive composite that the "
                    "deployed per-fold resilience target removes, one figure per fold.",
        "cache": str(CACHE.relative_to(ROOT)),
        "refitted_per_fold": True,
        "per_fold": per_fold,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "mean": round(float(np.mean(vals)), 4),
        "superseded_single_fit_value": 0.3581,
        "note": "0.3581 is a single in-sample fit on all 516 donors, from "
                "verify_target_construction_claims.py. It matches the manuscript's former claim "
                "that the target is fitted once and not refitted inside a fold, which the cache "
                "contradicts: five folds, five distinct coefficient vectors.",
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    for k, v in per_fold.items():
        print(f"  {k}: n {v['n']}  removed {v['variance_removed']:.4f}  "
              f"beta_gpath {v['beta_gpath']:+.4f}")
    print(f"  min {payload['min']}  max {payload['max']}  mean {payload['mean']}  "
          f"against the manuscript's 0.3581")


if __name__ == "__main__":
    main()
