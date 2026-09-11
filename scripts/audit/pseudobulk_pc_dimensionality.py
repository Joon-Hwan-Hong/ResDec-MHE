"""How many pseudobulk components does it take to reach the model's R2?

WHY THIS DECIDES SOMETHING. The model explains about 42 percent of out-of-fold variance in a cognitive
residual while no single cell type carries an equal share of the signal. Two readings of that survive:
a coordinated tissue-wide program, or a low-dimensional global state axis that the per-cell-type view
simply cannot localise because the signal is not localised in the first place.

**If a handful of global principal components reach the model's R2, the model is reading a tissue-state
axis**, and every per-cell-type result in the project - transport, the LOCO ordering, the LAMP5-LHX6 and
Chandelier contribution - has to be re-read as structure within that axis rather than as independent
cell-type biology. If it takes many components, the signal is genuinely high-dimensional and the
per-cell-type framing stands.

THE ESTIMATOR IS HELD FIXED SO THE CURVE MEANS SOMETHING. Ridge with its penalty chosen on inner folds,
applied identically at every k. Varying the estimator with k would confound "how many components carry
the signal" with "which model suits this width", and the question is the first one. The SAME estimator's
R2 on the full untransformed feature set is reported as the reference point, so the curve is read against
what this estimator achieves with everything rather than against the deep model's number, which a ridge
has no reason to match.

PCA IS FIT ON TRAINING DONORS ONLY, per fold, and the held-out fold is projected. Fitting the
decomposition on all 516 would let the scored donors shape the axes they are then scored along, which is
the same leak the nested epoch work removed and would inflate every k.

THE COMPARISON THAT MATTERS is not "does ridge beat the deep model". It is the SHAPE of R2 against k. A
curve that saturates by k of about 5 says low-dimensional. One that climbs steadily to the full-feature
reference says the opposite.
"""

from __future__ import annotations

import json
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
NESTED = ROOT / "outputs/audit_nested_v2/seed42"
SPLITS = ROOT / "outputs/splits.json"
OUT = ROOT / "outputs/canonical/interpretability/pseudobulk_pc_dimensionality.json"

KS = (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120)
ALPHAS = np.logspace(-2, 6, 24)


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main() -> int:
    splits = json.loads(SPLITS.read_text())
    ids, targ, pred = [], [], []
    for k in range(5):
        z = np.load(NESTED / f"fold{k}/val_predictions_best.npz", allow_pickle=True)
        ids.extend([str(s) for s in z["subject_ids"]])
        targ.extend([float(v) for v in z["targets"]])
        pred.extend([float(v) for v in z["predictions"]])
    targ, pred = np.array(targ), np.array(pred)
    model_r2 = r2(targ, pred)
    print(f"nested out-of-fold: {len(ids)} donors, deep-model R2 = {model_r2:+.4f}", flush=True)

    X, keep = [], []
    for sid in ids:
        f = ROOT / f"data/precomputed/{sid}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        X.append(d["pseudobulk"].numpy().ravel())
        keep.append(sid)
    X = np.asarray(X, dtype=np.float32)
    pos = {s: i for i, s in enumerate(keep)}
    y = np.array([targ[ids.index(s)] for s in keep], float)
    print(f"pseudobulk matrix: {X.shape}, {X.nbytes/1e6:.0f} MB", flush=True)

    folds = []
    for k in range(5):
        tr = [pos[s] for s in map(str, splits["folds"][k]["train"]) if s in pos]
        te = [pos[s] for s in map(str, splits["folds"][k]["val"]) if s in pos]
        if tr and te:
            folds.append((np.array(tr), np.array(te)))
    print(f"folds usable: {len(folds)}", flush=True)

    # reference: the SAME estimator on the full feature set, fold-wise
    oof_full = np.full(len(keep), np.nan)
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        m = RidgeCV(alphas=ALPHAS).fit((X[tr] - mu) / sd, y[tr])
        oof_full[te] = m.predict((X[te] - mu) / sd)
    ref = r2(y[np.isfinite(oof_full)], oof_full[np.isfinite(oof_full)])
    print(f"\nreference: same ridge on ALL {X.shape[1]} features, out-of-fold R2 = {ref:+.4f}",
          flush=True)

    print(f"\n{'k components':>13}{'out-of-fold R2':>17}{'% of full-feature ref':>24}"
          f"{'% of deep model':>18}")
    curve = {}
    for k in KS:
        if k >= min(len(tr) for tr, _ in folds):
            continue
        oof = np.full(len(keep), np.nan)
        for tr, te in folds:
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1.0
            Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            p = PCA(n_components=k, random_state=0).fit(Ztr)   # TRAIN donors only
            m = RidgeCV(alphas=ALPHAS).fit(p.transform(Ztr), y[tr])
            oof[te] = m.predict(p.transform(Zte))
        ok = np.isfinite(oof)
        v = r2(y[ok], oof[ok])
        curve[k] = v
        print(f"{k:>13}{v:>+17.4f}{(v/ref*100 if ref>0 else float('nan')):>23.1f}%"
              f"{(v/model_r2*100 if model_r2>0 else float('nan')):>17.1f}%")

    best_k = max(curve, key=curve.get) if curve else None
    reach90 = next((k for k in sorted(curve) if ref > 0 and curve[k] >= 0.9 * ref), None)
    print(f"\n  best k = {best_k} at R2 {curve.get(best_k, float('nan')):+.4f}")
    if reach90 is not None:
        print(f"  {reach90} components already reach 90% of what this estimator gets from all "
              f"{X.shape[1]} features")
        print("  -> LOW-DIMENSIONAL: the predictive signal lives in a few global axes, and every")
        print("     per-cell-type result must be re-read as structure within them.")
    else:
        print(f"  no k in {list(curve)} reaches 90% of the full-feature reference")
        print("  -> HIGH-DIMENSIONAL: the signal is not carried by a few global axes, which supports")
        print("     the per-cell-type framing.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_donors": len(keep), "n_features": int(X.shape[1]), "n_folds": len(folds),
        "deep_model_r2": model_r2, "full_feature_ridge_r2": ref,
        "curve": {str(k): v for k, v in curve.items()},
        "best_k": best_k, "k_reaching_90pct_of_reference": reach90,
        "method": ("PCA fit on TRAINING donors per fold and the held-out fold projected; one fixed "
                   "estimator (RidgeCV) at every k so the curve isolates dimensionality rather than "
                   "model choice; the same estimator on the full feature set is the reference."),
        "reading": ("The question is the SHAPE of R2 against k, not whether ridge beats the deep "
                    "model. Saturation at small k means a low-dimensional tissue-state axis; a steady "
                    "climb to the reference means the signal is genuinely high-dimensional."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
