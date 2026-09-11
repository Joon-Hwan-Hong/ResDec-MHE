"""Does an ANTE-MORTEM plasma proteome carry the resilience signal the post-mortem brain model finds?

THE QUESTION, and why it is the programme's question rather than one more modality. Every
molecular layer this project has used is post-mortem brain, so the headline reads "post-mortem
snRNA-seq predicts ante-mortem cognition" and no clinician can act on it. Plasma is drawn from a
living subject. If 7,289 plasma analytes measured a median 2.53 years before death recover any of
the resilience signal the brain model recovers, the finding becomes a measurement a patient could
actually receive.

THE DONORS, and the selection is NOT neutral. 173 of the 516 model donors appear in the Oh et al.
Nature Medicine 2025 SomaScan v4.1 release. **They are a biased draw on the estimand**: resilience
target d -0.50 against the other 343, p < 1e-5, reproduced on all five folds, with cogdx d +0.41
and braaksc d +0.33. Oh et al. enriched for impairment (MCI 65, AD 49, AD+ 8, against NCI 49).
Every number this script prints is therefore a number about a sicker, less resilient subgroup, and
it is printed beside its n for that reason. This is a property of the sample, not a defect to be
corrected away, and it must travel with any quotation of these results.

THE ARMS, all scored OUT-OF-FOLD on the SAME 173 donors and the SAME five project folds, so they
are directly comparable to each other:

    A  plasma proteome            7,289 analytes, ridge, alpha by inner CV on train only
    B  cogn_global at draw        ONE feature, the free clinical benchmark. A 7k proteomic panel
                                  that cannot beat a cognitive test administered at the same visit
                                  has not earned its cost.
    C  demographics               age at draw, sex, education, APOE e4 count, draw-to-death years
    D  plasma + demographics
    E  the BRAIN model itself     its own stored out-of-fold predictions, restricted to these 173

ONE ASYMMETRY THAT IS REAL AND IS NOT CORRECTED HERE. Arm E's model was trained on ~412 donors per
fold; arms A-D train on the ~138 of the 173 that fall in each training split. So E is advantaged by
training size, not only by substrate. Equalising it would mean retraining the brain model on 173
donors, which is a GPU job and a separate experiment. The asymmetry is stated rather than hidden,
and it means a plasma arm that merely approaches E is doing better than the raw numbers suggest.

THE NULL. Raw R2 is not the quantity of interest: with p >> n, a pipeline can score above zero for
structural reasons. The target is permuted within the 173 and the WHOLE pipeline is re-run,
including alpha selection, for `N_NULL` draws. The reported claim is the gap over that null.

ANALYTE FILTERING. SomaScan panels carry non-human and non-protein control sequences
(hybridisation controls, spuriomers). Only `Organism == Human` and `Type == Protein` are kept, and
the count dropped is printed rather than assumed to be zero.

TARGET. The resilience target is residualised PER FOLD, so a donor's target differs slightly
between folds. Each donor is scored with the target from the fold in which that donor is in VAL,
which is exactly how the brain model's own out-of-fold predictions were scored.
"""

from __future__ import annotations

import json
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SOMA = Path("/host/milan/tank/Joon/__datasets/ROSMAP/plasma_proteomics_somascan")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
PRED = ROOT / "outputs/canonical/cogn_residual/copath_all/p5_seed42"
META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
OUT = Path(__file__).resolve().parent / "plasma_resilience_arm.json"

ALPHAS = np.logspace(-1, 6, 29)
N_NULL = 200
SEED = 42


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def ridge_oof(X: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
              rng_seed: int = SEED) -> np.ndarray:
    """Out-of-fold predictions. Scaling and alpha are fitted on the TRAIN split only."""
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        Xtr, Xva, ytr = X[tr], X[va], y[tr]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        Xtr_s, Xva_s = (Xtr - mu) / sd, (Xva - mu) / sd
        ymu = ytr.mean()
        # Inner CV over alpha, on the training split alone.
        inner = list(KFold(n_splits=5, shuffle=True, random_state=rng_seed).split(Xtr_s))
        best_a, best_sse = ALPHAS[0], np.inf
        for a in ALPHAS:
            sse = 0.0
            for itr, iva in inner:
                m = Ridge(alpha=a).fit(Xtr_s[itr], ytr[itr] - ytr[itr].mean())
                sse += float(((m.predict(Xtr_s[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
            if sse < best_sse:
                best_sse, best_a = sse, a
        m = Ridge(alpha=best_a).fit(Xtr_s, ytr - ymu)
        oof[va] = m.predict(Xva_s) + ymu
    return oof


def score(y: np.ndarray, p: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "n": int(ok.sum()),
        "r2": round(1.0 - ss_res / ss_tot, 4),
        "pearson_r": round(float(stats.pearsonr(y, p)[0]), 4),
        "spearman_rho": round(float(stats.spearmanr(y, p)[0]), 4),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)

    # ---- cohort, folds, and the OUT-OF-FOLD target -------------------------------------------
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz",
                                    allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof_target = np.full(len(ids0), np.nan)
    fold_of = np.full(len(ids0), -1, dtype=int)
    for f, spec in enumerate(splits["folds"]):
        tgt = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz",
                                 allow_pickle=True)["target"], dtype=float)
        for s in spec["val"]:
            i = pos[str(s)]
            oof_target[i] = tgt[i]
            fold_of[i] = f
    assert np.isfinite(oof_target).all(), "some donor is in no validation split"
    print(f"cohort {len(ids0)} donors, out-of-fold target assembled from 5 per-fold residuals",
          flush=True)

    # ---- plasma ------------------------------------------------------------------------------
    smeta = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",
                        low_memory=False)
    pmeta = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_protein_metadata.csv",
                        low_memory=False)
    mat = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",
                      low_memory=False)
    print(f"plasma matrix {mat.shape[0]} samples x {mat.shape[1] - 1} analytes", flush=True)

    keep_seq = set(
        pmeta.loc[(pmeta["Organism"].astype(str) == "Human")
                  & (pmeta["Type"].astype(str) == "Protein"), "SeqId"].astype(str)
    )
    analytes = [c for c in mat.columns if c != "projid_visit" and c in keep_seq]
    dropped = (mat.shape[1] - 1) - len(analytes)
    print(f"analytes kept (Human & Protein): {len(analytes)} | dropped as control/non-human: "
          f"{dropped}", flush=True)

    smeta["projid"] = smeta["projid"].astype(str)
    m = mat.merge(smeta[["projid_visit", "projid", "cogn_global", "age_at_visit", "msex",
                         "educ", "apoe_genotype", "age_death"]],
                  on="projid_visit", how="inner")
    m = m[m["projid"].isin(pos)].copy()
    # One row per donor: none of the in-cohort donors has a second visit (measured), but assert it
    # rather than trust it, because a silent duplicate would leak a donor across train and val.
    assert m["projid"].is_unique, "a cohort donor has more than one plasma visit; de-duplicate first"
    print(f"donors with plasma AND in the model cohort: {len(m)}", flush=True)

    idx = np.array([pos[p] for p in m["projid"]])
    y = oof_target[idx]
    fold_sub = fold_of[idx]

    X_plasma = m[analytes].to_numpy(dtype=float)
    n_nan = int(np.isnan(X_plasma).sum())
    if n_nan:
        col_mu = np.nanmean(X_plasma, axis=0)
        bad = np.where(np.isnan(X_plasma))
        X_plasma[bad] = np.take(col_mu, bad[1])
    print(f"plasma design {X_plasma.shape} | NaN cells imputed at the column mean: {n_nan}",
          flush=True)

    e4 = m["apoe_genotype"].map(lambda g: str(int(g)).count("4") if np.isfinite(num(g)) else np.nan)
    demo = np.column_stack([
        m["age_at_visit"].map(num).to_numpy(float),
        m["msex"].map(num).to_numpy(float),
        m["educ"].map(num).to_numpy(float),
        e4.to_numpy(float),
        (m["age_death"].map(num) - m["age_at_visit"].map(num)).to_numpy(float),
    ])
    for j in range(demo.shape[1]):
        col = demo[:, j]
        col[~np.isfinite(col)] = np.nanmean(col)
    cogn = m["cogn_global"].map(num).to_numpy(float).reshape(-1, 1)
    cogn[~np.isfinite(cogn)] = np.nanmean(cogn)

    # Folds restricted to the 173, preserving the project's own partition.
    folds = []
    for f in range(5):
        va = np.flatnonzero(fold_sub == f)
        tr = np.flatnonzero(fold_sub != f)
        folds.append((tr, va))
        print(f"  fold{f}: train {len(tr):3d}  val {len(va):3d}", flush=True)

    report: dict = {
        "n_donors": int(len(m)),
        "n_analytes_used": len(analytes),
        "n_analytes_dropped_control": int(dropped),
        "selection_bias_vs_rest_of_cohort": {
            "note": "the 173 are LESS resilient than the other 343; d -0.50, p < 1e-5, all 5 folds",
        },
        "arms": {},
    }

    # ---- arms --------------------------------------------------------------------------------
    for name, X in (("A_plasma", X_plasma),
                    ("B_cogn_global_at_draw", cogn),
                    ("C_demographics", demo),
                    ("D_plasma_plus_demographics", np.hstack([X_plasma, demo]))):
        p = ridge_oof(X, y, folds)
        report["arms"][name] = score(y, p) | {"n_features": int(X.shape[1])}
        a = report["arms"][name]
        print(f"{name:28s} feats {a['n_features']:5d}  R2 {a['r2']:+.4f}  "
              f"r {a['pearson_r']:+.4f}  rho {a['spearman_rho']:+.4f}  n {a['n']}", flush=True)

    # ---- arm E: the brain model's own out-of-fold predictions on the same donors --------------
    brain = {}
    for f in range(5):
        z = np.load(PRED / f"fold{f}" / "val_predictions_final.npz", allow_pickle=True)
        for s, pr in zip(z["subject_ids"], z["predictions"]):
            brain[str(s)] = float(pr)
    pb = np.array([brain.get(p, np.nan) for p in m["projid"]])
    report["arms"]["E_brain_model_oof"] = score(y, pb) | {
        "n_features": "the full snRNA model",
        "caveat": "trained on ~412 donors per fold against arms A-D's ~138; not a like-for-like "
                  "training size",
    }
    a = report["arms"]["E_brain_model_oof"]
    print(f"{'E_brain_model_oof':28s} feats     -  R2 {a['r2']:+.4f}  r {a['pearson_r']:+.4f}  "
          f"rho {a['spearman_rho']:+.4f}  n {a['n']}", flush=True)

    # For reference, the SAME brain model over the whole 516, so the subgroup effect is visible.
    pb_all = np.array([brain.get(s, np.nan) for s in ids0])
    report["brain_model_on_all_516"] = score(oof_target, pb_all)
    b = report["brain_model_on_all_516"]
    print(f"\n(reference) brain model over ALL {b['n']} donors: R2 {b['r2']:+.4f}  "
          f"r {b['pearson_r']:+.4f}", flush=True)

    # ---- permuted null for the plasma arm ----------------------------------------------------
    print(f"\npermuted-target null for arm A, {N_NULL} draws, full pipeline per draw", flush=True)
    obs = report["arms"]["A_plasma"]["r2"]
    null = []
    for k in range(N_NULL):
        yp = rng.permutation(y)
        null.append(score(yp, ridge_oof(X_plasma, yp, folds))["r2"])
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{N_NULL} draws, running null mean {np.mean(null):+.4f}", flush=True)
    null = np.asarray(null, dtype=float)
    ge = int((null >= obs).sum())
    report["null_arm_A"] = {
        "n_draws": N_NULL,
        "observed_r2": obs,
        "null_mean": round(float(null.mean()), 4),
        "null_sd": round(float(null.std(ddof=1)), 4),
        "n_null_ge_observed": ge,
        "p_empirical": round((ge + 1) / (N_NULL + 1), 4),
        "z": round(float((obs - null.mean()) / null.std(ddof=1)), 3),
    }
    n_ = report["null_arm_A"]
    print(f"\nARM A vs its null: observed R2 {obs:+.4f} | null {n_['null_mean']:+.4f} "
          f"+/- {n_['null_sd']:.4f} | z {n_['z']:+.2f} | {ge}/{N_NULL} draws reach it | "
          f"p {n_['p_empirical']:.4f}", flush=True)

    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
