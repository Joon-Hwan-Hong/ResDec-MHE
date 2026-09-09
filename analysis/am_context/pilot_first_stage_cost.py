"""Time one fold of one platform's first-stage ridge, so the rung-2 build is priced and not guessed.

WHY A PROXY AND WHAT IT IS A PROXY FOR. The stacked producer that would have to be re-run lives as
an uncommitted change on another worktree's branch and writes into a shared artifact directory, so
it cannot be run from here without overwriting a result that is already on record. What CAN be timed
here, reading the same inputs and writing nothing, is the object the re-run is made of: one ridge
with its alpha search over one platform's full analyte panel on one fold's training carriers, which
is what `blood_assay_fusion.prepared` plus `serum_heldout_corrected.fitpred` do. Five platforms by
five folds by two stages is then arithmetic over a measured unit rather than an estimate.

Both helpers are imported out of producers that carry a `__main__` guard, checked before importing,
so nothing runs on import.

Usage: ./py analysis/am_context/pilot_first_stage_cost.py
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import fitpred, load  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

splits = load_splits(str(ROOT / "outputs/splits.json"))
rng = np.random.default_rng(0)

for assay in ("metabolon", "baker", "leiden"):
    t0 = time.time()
    frame, feat, dolog = load(assay)
    t_load = time.time() - t0
    have = set(frame.index.astype(str))
    fold = splits["folds"][0]
    tr = [d for d in fold["train"] if d in have]
    te = [d for d in fold["val"] if d in have]
    t0 = time.time()
    Ltr, Lte, _ = prepared(frame, feat, dolog, tr, te)
    t_prep = time.time() - t0
    y = rng.normal(size=len(tr))
    t0 = time.time()
    fitpred(Ltr, y, Lte)
    t_fit = time.time() - t0
    print(
        f"{assay:<10s} carriers train {len(tr):3d} heldout {len(te):3d}  analytes {Ltr.shape[1]:5d}  "
        f"load {t_load:6.2f}s  prepare {t_prep:5.2f}s  ridge+alpha search {t_fit:5.2f}s"
    )
