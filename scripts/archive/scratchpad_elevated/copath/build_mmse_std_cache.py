"""Build a SCALE-ONLY variant of the MMSE residual cache.

D468/D469 left one question open: is the MMSE arm's unusual floor behaviour caused by its
unstandardised target? The config records the target sd as 7.2024 against T1's 0.9345, a 7.7x
scale on an unchanged MSE loss, so the effective gradient scale is about 59x.

This isolates that single variable. It does NOT re-residualise: it reads each fold's existing
cache and divides the target by the sd computed on that fold's TRAIN subjects only. Everything
else (design, coefficients, subject order, fold assignment) is copied through byte-for-byte.
So the standardised arm differs from the shipped arm in EXACTLY one respect, which is what a
controlled comparison requires and what re-running the residualiser would not guarantee.

Train-fold sd, not whole-cohort sd, because the scale is part of the fit.
"""
from __future__ import annotations
import json, shutil
from pathlib import Path
import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SRC = ROOT / "outputs/canonical/cogn_residual/panel_cts_mmse30_lv/cache"
DST = ROOT / "outputs/canonical/cogn_residual/panel_cts_mmse30_lv_std/cache"
DST.mkdir(parents=True, exist_ok=True)
splits = json.loads((ROOT / "outputs/splits.json").read_text())

report = {}
for f in range(5):
    z = np.load(SRC / f"residual_target_fold{f}.npz", allow_pickle=True)
    ids = [str(s) for s in z["subject_ids"]]
    y = z["target"].astype(float)
    train = set(map(str, splits["folds"][f]["train"]))
    m = np.array([i in train for i in ids])
    sd = float(y[m].std(ddof=1))
    assert sd > 0 and np.isfinite(sd), f"fold {f}: degenerate train sd {sd}"
    out = {k: z[k] for k in z.files}
    out["target"] = (y / sd).astype(np.float32)
    np.savez(DST / f"residual_target_fold{f}.npz", **out)
    report[f"fold{f}"] = {"train_sd": sd, "n_train": int(m.sum()),
                          "new_sd_all": float((y / sd).std(ddof=1))}
    print(f"fold{f}: train sd {sd:.4f} (n={int(m.sum())}) -> whole-cohort sd now "
          f"{report[f'fold{f}']['new_sd_all']:.4f}")

if (SRC / "summary.json").is_file():
    shutil.copy(SRC / "summary.json", DST / "summary.json")
(DST / "STANDARDISATION.json").write_text(json.dumps({
    "derived_from": str(SRC),
    "operation": "target divided by the per-fold TRAIN-subject sd; design, coefficients, "
                 "subject order and fold assignment copied unchanged",
    "why": "isolates the target-scale variable for the D468/D469 floor question",
    "per_fold": report}, indent=2) + "\n")
print(f"\nwrote {DST}")
