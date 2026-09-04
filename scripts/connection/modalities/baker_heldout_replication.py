"""A LEAKAGE-FREE held-out test of the serum-lipidome resilience lead, on 155 donors never seen.

THE LEAD. Of four ante-mortem blood assays, only the Baker BLOOD450 serum lipidome cleared its
permuted null on the cognitive-resilience residual: r +0.1114, z +2.76, p 0.0100 (2 of 200 draws),
with its gpath positive control also firing (z +3.44). It survived demographic adjustment: after
residualising every lipid on age, sex, education and APOE e4 WITHIN each training fold, r +0.0961,
z +2.38, p 0.0299, while demographics alone carried nothing (r -0.1794, z -1.02, p 0.871).

IT IS STILL ONLY A LEAD. The effect is small, its mean-per-fold R2 never clears (p about 0.29), and
0.0100 does not survive Bonferroni over the six tests in the modality sweep. Cross-validation
inside 214 donors cannot settle that. An independent sample can.

WHY THIS IS A REAL HELD-OUT SET, not a resampling. Baker covers 369 donors, of whom 214 are in the
516-donor model cohort and **155 are NOT**. Those 155 have never entered this project: not the
folds, not the residualisation fits, not the model, not the lead. All 155 carry complete cognition,
gpath, braaksc, ceradsc, age, sex and education, and 147 carry every co-pathology axis.

THE TARGET IS THE PROJECT'S ESTIMAND, not my reconstruction of it. It is rebuilt with the project's
own `binarize_axes` / `missingness_indicators` / `fit_pathology_residual` / `apply_residual` under
exactly the flags recorded in the head comment of `configs/resdec_mhe/cogn_residual/copath_all.yaml`:

    --axes gpath cvda_4gp2 caa_4gp arteriol_scler tdp_st4 ci_num2_gct ci_num2_mct
    --binarize-axes dlbdx hspath_typ --missing-policy nan
    --missingness-indicators --missing-fill 0.0

FIDELITY GATE, and the run aborts if it fails. Before any held-out number is computed, the script
refits on fold 0's TRAIN ids over the 516 and compares to the CACHED `residual_target_fold0.npz`.
Agreement must be essentially exact. If my rebuild does not reproduce the cached target, then any
held-out target it produces is a different quantity and the test would be meaningless.

THE TEST. Ridge over the 808 lipids, alpha by inner 5-fold CV on the 214 training donors alone,
scaling fitted on those 214 alone, then a SINGLE prediction of the 155 held-out donors. Scored by
Pearson r and R2 against a 200-draw permuted null in which the held-out target is shuffled and the
whole thing re-scored. No fold structure is involved on the test side, so the leave-one-fold-out
centring artifact that depressed the earlier nulls to about -0.09 does not arise here and the null
should sit near zero. That is itself a check on the null.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = Path(__file__).resolve().parent / "baker_heldout_replication.json"

AXES = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4", "ci_num2_gct", "ci_num2_mct"]
BINARIZE = ["dlbdx", "hspath_typ"]
ALPHAS = np.logspace(-1, 6, 29)
N_NULL = 200
SEED = 42


def build_design(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    d = binarize_axes(df, BINARIZE, missing="nan")
    axes = list(AXES) + [f"{a}_bin" for a in BINARIZE]
    d, names = missingness_indicators(d, axes, fill=0.0, return_names=True)
    return d, axes + names


def ridge_fit_predict(Xtr, ytr, Xte, seed=SEED):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd
    ymu = ytr.mean()
    inner = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(Xtr_s))
    best_a, best = ALPHAS[0], np.inf
    for a in ALPHAS:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=a).fit(Xtr_s[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(Xtr_s[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if s < best:
            best, best_a = s, a
    m = Ridge(alpha=best_a).fit(Xtr_s, ytr - ymu)
    return m.predict(Xte_s) + ymu, float(best_a)


def main() -> None:
    rng = np.random.default_rng(SEED)
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID")

    # ---- FIDELITY GATE: rebuild the cached fold-0 target and compare -------------------------
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    z0 = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    coh_ids = [str(s) for s in z0["subject_ids"]]
    cached = np.asarray(z0["target"], dtype=float)
    df_coh = md[md["ROSMAP_IndividualID"].isin(coh_ids)].set_index("ROSMAP_IndividualID")
    df_coh = df_coh.loc[coh_ids].reset_index()
    d_coh, design = build_design(df_coh)
    train_ids = {str(s) for s in splits["folds"][0]["train"]}
    fit0 = fit_pathology_residual(
        d_coh[d_coh["ROSMAP_IndividualID"].isin(train_ids)], target="cogn_global", axes=design)
    rebuilt = apply_residual(d_coh, target="cogn_global", fit=fit0)
    ok = np.isfinite(cached) & np.isfinite(rebuilt)
    dev = float(np.nanmax(np.abs(cached[ok] - rebuilt[ok])))
    rr = float(stats.pearsonr(cached[ok], rebuilt[ok])[0])
    print(f"FIDELITY GATE: rebuilt fold-0 target vs cached -> max|dev| {dev:.3e}, r {rr:.8f}, "
          f"n {int(ok.sum())}", flush=True)
    print(f"   design ({len(design)} cols): {design}", flush=True)
    if not (dev < 1e-4 and rr > 0.9999):
        raise SystemExit("FIDELITY GATE FAILED: the rebuild is not the cached estimand. "
                         "Any held-out target from it would be a different quantity. Stopping.")

    # ---- Baker donors, split into the 214 seen and the 155 never seen -------------------------
    bk = pd.read_csv(B / "serum_lipidomics_baker/"
                         "DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",
                     low_memory=False)
    bk["ROSMAP_IndividualID"] = bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bk = bk[bk["ROSMAP_IndividualID"].notna()].drop_duplicates("ROSMAP_IndividualID", keep="first")
    lipids = [c for c in bk.select_dtypes(include=[np.number]).columns]
    coh_set = set(coh_ids)
    inside = [d for d in bk["ROSMAP_IndividualID"] if d in coh_set]
    outside = [d for d in bk["ROSMAP_IndividualID"] if d not in coh_set]
    print(f"\nBaker: {len(bk)} donors -> {len(inside)} in the 516, {len(outside)} HELD OUT",
          flush=True)

    # target for BOTH, fit on the 214 training donors only
    keep_ids = inside + outside
    df_all = md[md["ROSMAP_IndividualID"].isin(keep_ids)].set_index("ROSMAP_IndividualID")
    have = [d for d in keep_ids if d in df_all.index]
    df_all = df_all.loc[have].reset_index()
    d_all, design_all = build_design(df_all)
    if design_all != design:
        print(f"   NOTE: design differs on this frame: {design_all}", flush=True)
    fit_tr = fit_pathology_residual(
        d_all[d_all["ROSMAP_IndividualID"].isin(set(inside))], target="cogn_global",
        axes=design_all)
    tgt_all = apply_residual(d_all, target="cogn_global", fit=fit_tr)
    tmap = dict(zip(d_all["ROSMAP_IndividualID"].astype(str), tgt_all))

    bk = bk.set_index(bk["ROSMAP_IndividualID"].astype(str))
    def block(ids):
        ids = [i for i in ids if i in tmap and np.isfinite(tmap[i])]
        X = bk.loc[ids, lipids].to_numpy(float)
        return ids, X, np.array([tmap[i] for i in ids], dtype=float)

    tr_ids, Xtr, ytr = block(inside)
    te_ids, Xte, yte = block(outside)
    good = np.isfinite(Xtr).all(0) & np.isfinite(Xte).all(0) & (Xtr.std(0) > 0)
    Xtr, Xte = Xtr[:, good], Xte[:, good]
    print(f"   train {len(tr_ids)} x {Xtr.shape[1]} lipids | HELD-OUT TEST {len(te_ids)}",
          flush=True)
    print(f"   target sd: train {ytr.std(ddof=1):.4f}  held-out {yte.std(ddof=1):.4f}", flush=True)

    pred, alpha = ridge_fit_predict(Xtr, ytr, Xte)
    r = float(stats.pearsonr(yte, pred)[0])
    rho = float(stats.spearmanr(yte, pred)[0])
    r2 = 1.0 - float(((yte - pred) ** 2).sum()) / float(((yte - yte.mean()) ** 2).sum())
    print(f"\nHELD-OUT (alpha {alpha:.4g}): r {r:+.4f}  rho {rho:+.4f}  R2 {r2:+.4f}  "
          f"n {len(te_ids)}", flush=True)

    nulls_r, nulls_r2 = [], []
    for _ in range(N_NULL):
        yp = rng.permutation(yte)
        nulls_r.append(float(stats.pearsonr(yp, pred)[0]))
        nulls_r2.append(1.0 - float(((yp - pred) ** 2).sum()) / float(((yp - yp.mean()) ** 2).sum()))
    nr, n2 = np.asarray(nulls_r), np.asarray(nulls_r2)
    rec = {
        "n_train": len(tr_ids), "n_heldout": len(te_ids), "n_lipids": int(Xtr.shape[1]),
        "alpha": alpha,
        "fidelity_gate": {"max_abs_dev_vs_cached_fold0": dev, "pearson_vs_cached_fold0": rr},
        "heldout_r": round(r, 4), "heldout_spearman": round(rho, 4), "heldout_r2": round(r2, 4),
        "null_r_mean": round(float(nr.mean()), 4), "null_r_sd": round(float(nr.std(ddof=1)), 4),
        "r_z": round(float((r - nr.mean()) / nr.std(ddof=1)), 3),
        "r_n_null_ge": int((nr >= r).sum()),
        "r_p": round((int((nr >= r).sum()) + 1) / (N_NULL + 1), 4),
        "null_r2_mean": round(float(n2.mean()), 4),
        "r2_z": round(float((r2 - n2.mean()) / n2.std(ddof=1)), 3),
        "r2_p": round((int((n2 >= r2).sum()) + 1) / (N_NULL + 1), 4),
    }
    print(f"   null r {rec['null_r_mean']:+.4f} +/- {rec['null_r_sd']:.4f} | z {rec['r_z']:+.2f} | "
          f"{rec['r_n_null_ge']}/{N_NULL} | p {rec['r_p']:.4f}", flush=True)
    print(f"   null R2 {rec['null_r2_mean']:+.4f} | z {rec['r2_z']:+.2f} | p {rec['r2_p']:.4f}",
          flush=True)
    OUT.write_text(json.dumps(rec, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
