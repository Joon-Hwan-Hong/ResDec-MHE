"""Is the model's USE of a cell type technical, or does it carry the outcome?

WHY THIS IS THE SHARPER TEST. The abundance test asked whether a cell type's per-donor FRACTION is
predictable from technical covariates. That rules out one pathway. But LOCO occludes the EXPRESSION row,
so the quantity that actually matters is what the model DOES with that row: the per-donor change in
prediction when the row is removed,

    delta_i = prediction_i(all rows) - prediction_i(row c zeroed)

**That vector is the model's use of cell type c, donor by donor.** If it is predictable from technical
covariates and unrelated to the outcome, the cell type's LOCO importance is a data-quality axis. If it
tracks the target, the model is using the row for something the outcome cares about.

NO GPU IS NEEDED. The per-donor predictions for the canonical arm and all 31 occlusions were stored by
`loco_rank_stability.py`, so this is a read plus two regressions.

THE TECHNICAL BLOCK EXCLUDES COMPOSITION FRACTIONS, matching the abundance test, because including them
would let a cell type's own fraction predict its own delta and the result would be circular.

COMPARATORS AGAIN, for the same reason as before: every delta is somewhat technical, since total nuclei
and batch shape the whole matrix. Splatter is read against the distribution over all present cell types,
not against zero.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
PRED = ROOT / "outputs/canonical/interpretability/loco_rank_stability_predictions.npz"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
BATCH_CACHE = ROOT / "outputs/canonical/interpretability/_snrna_library_batch.csv"
OUT = ROOT / "outputs/canonical/interpretability/loco_delta_vs_nuisance.json"
SEED = 0
ALPHAS = np.logspace(-2, 6, 24)


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def cv_r2(X, y, rng, n_perm=60):
    cv = KFold(5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    for tr, te in cv.split(X):
        oof[te] = RidgeCV(alphas=ALPHAS).fit(X[tr], y[tr]).predict(X[te])
    obs = r2(y, oof)
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        o = np.full(len(yp), np.nan)
        for tr, te in cv.split(X):
            o[te] = RidgeCV(alphas=ALPHAS).fit(X[tr], yp[tr]).predict(X[te])
        null.append(r2(yp, o))
    return obs, float(np.percentile(null, 95))


def main() -> int:
    rng = np.random.default_rng(SEED)
    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]

    z = np.load(PRED, allow_pickle=True)
    folds = {int(k): z[k].item() for k in z.files}
    sids = [s for f in sorted(folds) for s in folds[f]["sids"]]
    y = np.concatenate([folds[f]["y"] for f in sorted(folds)])
    canon = np.concatenate([folds[f]["canon"] for f in sorted(folds)])
    n_ct = next(iter(folds.values()))["occ"].shape[0]
    occ = np.concatenate([folds[f]["occ"] for f in sorted(folds)], axis=1)   # [n_ct, n_donors]
    print(f"loaded {len(sids)} donor predictions x {n_ct} occlusion arms", flush=True)

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    pmi = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")["pmi"]
    bt = pd.read_csv(BATCH_CACHE).set_index("individualID") if BATCH_CACHE.exists() else None

    tech, keep_i = [], []
    for i, sid in enumerate(sids):
        f = ROOT / f"data/precomputed/{sid}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        cc = d["cell_counts"].numpy().astype(float)
        tot = cc.sum()
        if tot <= 0:
            continue
        tech.append([tot, np.log1p(tot), float(d["pseudobulk"].numpy().sum())])
        keep_i.append(i)
    T = np.asarray(tech)
    ks = [sids[i] for i in keep_i]
    pv = pd.to_numeric(pd.Series([pmi.get(s, np.nan) for s in ks]), errors="coerce")
    T = np.column_stack([T, pv.fillna(pv.median()).to_numpy(float).reshape(-1, 1)])
    if bt is not None:
        modal = pd.Series([bt["libraryBatch"].get(s, None) for s in ks])
        nbat = pd.to_numeric(pd.Series([bt["n_batches"].get(s, np.nan) for s in ks]), errors="coerce")
        dm = pd.get_dummies(modal.fillna("__missing__"), prefix="batch", dtype=float)
        cols = [c for c in dm.columns if dm[c].sum() >= 5]
        T = np.column_stack([T, nbat.fillna(nbat.median()).to_numpy(float).reshape(-1, 1),
                             dm[cols].to_numpy(float) if cols else np.zeros((len(ks), 0))])
    T = (T - T.mean(0)) / np.where(T.std(0) == 0, 1.0, T.std(0))
    ki = np.array(keep_i)
    y_k, canon_k = y[ki], canon[ki]
    print(f"technical block: {T.shape[1]} columns over {T.shape[0]} donors "
          f"(composition fractions EXCLUDED)", flush=True)

    rows = {}
    print(f"\n{'cell type':<40}{'CV R2 tech':>12}{'perm95':>9}{'rho vs target':>15}{'|delta| mean':>14}")
    for c in present:
        delta = canon_k - occ[c][ki]
        if delta.std() == 0:
            continue
        obs, p95 = cv_r2(T, delta, rng)
        rt = stats.spearmanr(delta, y_k)
        rows[names[c]] = {"index": c, "cv_r2_from_technical": obs, "perm_95th": p95,
                          "exceeds_perm95": bool(obs > p95),
                          "spearman_vs_target": float(rt.statistic), "p_target": float(rt.pvalue),
                          "mean_abs_delta": float(np.abs(delta).mean())}
        print(f"{names[c][:39]:<40}{obs:>+12.4f}{p95:>+9.4f}{rt.statistic:>+15.4f}"
              f"{np.abs(delta).mean():>14.5f}")

    order = sorted(rows, key=lambda k: -rows[k]["cv_r2_from_technical"])
    vals = np.array([rows[k]["cv_r2_from_technical"] for k in rows])
    sp = rows.get("Splatter")
    rank = order.index("Splatter") + 1 if "Splatter" in order else None
    print(f"\n  technical predictability of the model's USE, median {np.median(vals):+.4f}, "
          f"max {vals.max():+.4f} ({order[0]})")
    if sp:
        print(f"  Splatter ranks {rank} of {len(rows)}: CV R2 {sp['cv_r2_from_technical']:+.4f} "
              f"(permuted 95th {sp['perm_95th']:+.4f})")
        print(f"  Splatter delta vs TARGET: rho {sp['spearman_vs_target']:+.4f} "
              f"(p {sp['p_target']:.4g})")

    sig = [k for k in rows if rows[k]["p_target"] < 0.05]
    verdict = (
        f"Splatter's delta is {'PARTLY TECHNICAL' if sp and sp['exceeds_perm95'] else 'NOT technical'} "
        f"(CV R2 {sp['cv_r2_from_technical']:+.4f} vs permuted 95th {sp['perm_95th']:+.4f}), ranking "
        f"{rank} of {len(rows)}. Its delta {'DOES' if sp and sp['p_target'] < 0.05 else 'does NOT'} "
        f"track the target (rho {sp['spearman_vs_target']:+.4f}, p {sp['p_target']:.3g}). "
        f"{len(sig)} of {len(rows)} present cell types have a delta that tracks the target at p<0.05."
    ) if sp else "Splatter not present in the roster."
    print(f"\n  VERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "n_donors": int(T.shape[0]), "n_technical_columns": int(T.shape[1]),
        "per_cell_type": rows, "ranked_by_technical_predictability": order,
        "splatter_rank": rank, "verdict": verdict,
        "estimand": ("delta_i = prediction with all rows minus prediction with cell type c's row "
                     "zeroed. This is the model's USE of that row, per donor, which is what LOCO "
                     "aggregates. The abundance test could not reach it."),
        "bounds": ("Predictions come from fold models held fixed, so donor-level variation is the only "
                   "source moving here. Technical predictability alone does not condemn a cell type; "
                   "the comparator distribution and the target relationship together do."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
