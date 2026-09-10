"""Re-score the stacked blood arm under all three heldout constructions, one process, one input.

Adversarial check: does the scored arm's fold-wise +0.1841 / z +3.17 depend on `stacked_design`'s
default `heldout="refit"`, whose held-out columns carry a different spread than the training columns
the second stage was fitted on? Also scores the two informative platforms alone, to see whether the
three collapsing columns are carrying the result or merely riding along.
"""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
import scripts.connection.modalities.build_blood_defined_resilience_score as M
from scripts.connection.modalities.serum_heldout_corrected import fitpred, SEED, N_NULL
from src.data.splits import load_splits

splits = load_splits(str(M.SPLITS))
cohort = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
sig = M.load_signature(M.SIGNATURE)
plats = M.load_platforms()
srow = {d: i for i, d in enumerate(sig["ids"])}
ids = [d for d in cohort if sig["has_any"][0][srow[d]]]
pos = {d: i for i, d in enumerate(ids)}
n = len(ids)
y, design, n_fit = M._fixed_resilience_target(ids)
print(f"n={n}, target sd {y.std():.4f}, fitted on {n_fit}", flush=True)


def score_arm(heldout, drop=None):
    score = np.full(n, np.nan)
    folds = []
    ratios = []
    for f, fold in enumerate(splits["folds"]):
        tr = [d for d in fold["train"] if d in pos]
        te = [d for d in fold["val"] if d in pos]
        Ltr, Lte, _d, _r = M.stacked_design(plats, tr, te, y[[pos[d] for d in tr]], heldout)
        P = len(M.PLATFORMS)
        for j, name in enumerate(M.PLATFORMS):
            a, b = float(Ltr[:, j].std()), float(Lte[:, j].std())
            if a > 0:
                ratios.append((f, name, round(b / a, 3)))
        if drop is not None:
            keep = [j for j in range(P) if M.PLATFORMS[j] not in drop]
            cols = keep + [P + j for j in keep]
            Ltr, Lte = Ltr[:, cols], Lte[:, cols]
        ytr = y[[pos[d] for d in tr]]
        pred, _a = fitpred(Ltr, ytr, Lte)
        idx = np.array([pos[d] for d in te])
        score[idx] = pred - ytr.mean()
        folds.append(idx)
    r_pooled = float(stats.pearsonr(y, score)[0])
    r_fold, per = M._fold_wise_r(score, y, folds)
    rng = np.random.default_rng(SEED)
    null = np.array([float(stats.pearsonr(rng.permutation(y), score)[0]) for _ in range(N_NULL)])
    z = float((r_pooled - null.mean()) / null.std(ddof=1))
    return {"heldout": heldout, "drop": sorted(drop) if drop else None,
            "pooled_r": round(r_pooled, 4), "fold_wise_r": round(r_fold, 4),
            "per_fold": per, "z": round(z, 2),
            "col_ratio_range": [min(r[2] for r in ratios), max(r[2] for r in ratios)]}


res = []
for h in ("refit", "inner-single", "inner-mean"):
    t = time.time()
    r = score_arm(h)
    r["seconds"] = round(time.time() - t, 1)
    print(json.dumps(r), flush=True)
    res.append(r)
noise = {"leiden", "somascan", "monocyte"}
for h in ("refit", "inner-single"):
    t = time.time()
    r = score_arm(h, noise)
    r["seconds"] = round(time.time() - t, 1)
    print(json.dumps(r), flush=True)
    res.append(r)
json.dump(res, open(Path(__file__).with_name("refit_vs_inner_single_scored_arm.json"), "w"), indent=1)
