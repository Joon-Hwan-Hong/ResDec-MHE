"""A POSITIVE CONTROL for the plasma arm: null distributions on the CORRELATION, not just R2.

WHY THIS EXISTS, and the ordering is stated plainly because it matters. The pre-specified primary
readout was mean-of-per-fold R2, chosen so the plasma arm is directly comparable to the brain
model's canonical +0.16846. On that readout plasma reached:

    resilience residual   -0.1311  vs null -0.0537 +/- 0.0378   z -2.05   p 0.955
    cognition at death    -0.0670  vs null -0.0557 +/- 0.0344   z -0.33   p 0.702

i.e. nothing. But the same predictions carry Pearson r of +0.3205 against gpath and +0.1331
against cognition, and r +0.32 at n = 173 is not nothing. R2 and r answer DIFFERENT questions: R2
punishes per-fold calibration on about 35 donors per fold, r asks only whether an association
exists. This script was written AFTER seeing the R2 nulls, so the correlation readout is
SECONDARY and is labelled as such; it is not promoted to primary because it happened to be larger.

WHAT IT IS FOR. If plasma provably tracks PATHOLOGY but provably fails on the RESILIENCE RESIDUAL,
the negative resilience result is a statement about where the signal lives, not a power failure.
Without a positive control, "plasma finds nothing" and "this pipeline finds nothing at n = 173"
are indistinguishable, and reporting the first when the second is true would be exactly the error
of converting an unrun check into a conclusion.

Each of the three targets gets a null on BOTH statistics from the SAME permuted draws, so the two
readouts are not two experiments but two views of one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SOMA = Path("/host/milan/tank/Joon/__datasets/ROSMAP/plasma_proteomics_somascan")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = Path(__file__).resolve().parent / "plasma_correlation_null.json"

ALPHAS = np.logspace(-1, 6, 29)
N_NULL = 200
SEED = 42
N_JOBS = 8


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def ridge_oof(X, y, folds, rng_seed=SEED):
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        Xtr, Xva, ytr = X[tr], X[va], y[tr]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        Xtr_s, Xva_s = (Xtr - mu) / sd, (Xva - mu) / sd
        ymu = ytr.mean()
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


def stats_of(y, p, folds) -> tuple[float, float]:
    ok = np.isfinite(y) & np.isfinite(p)
    r = float(stats.pearsonr(y[ok], p[ok])[0])
    per = []
    for _, va in folds:
        m = va[np.isfinite(y[va]) & np.isfinite(p[va])]
        if len(m) < 3:
            continue
        yy, pp = y[m], p[m]
        per.append(1.0 - float(((yy - pp) ** 2).sum()) / float(((yy - yy.mean()) ** 2).sum()))
    return r, float(np.mean(per))


def _draw(X, yp, folds):
    return stats_of(yp, ridge_oof(X, yp, folds), folds)


def main() -> None:
    rng = np.random.default_rng(SEED)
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
            oof_target[pos[str(s)]] = tgt[pos[str(s)]]
            fold_of[pos[str(s)]] = f

    smeta = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv", low_memory=False)
    pmeta = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_protein_metadata.csv", low_memory=False)
    mat = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",
                      low_memory=False)
    keep = set(pmeta.loc[(pmeta["Organism"].astype(str) == "Human")
                         & (pmeta["Type"].astype(str) == "Protein"), "SeqId"].astype(str))
    analytes = [c for c in mat.columns if c != "projid_visit" and c in keep]
    smeta["projid"] = smeta["projid"].astype(str)
    m = mat.merge(smeta[["projid_visit", "projid"]], on="projid_visit", how="inner")
    m = m[m["projid"].isin(pos)].copy()
    assert m["projid"].is_unique
    idx = np.array([pos[p] for p in m["projid"]])
    fold_sub = fold_of[idx]
    X = m[analytes].to_numpy(dtype=float)

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")

    TARGETS = {
        "T_resid_resilience": oof_target[idx],
        "T_cogn_global_at_death": np.array([num(md.at[p, "cogn_global"]) if p in md.index else np.nan
                                            for p in m["projid"]]),
        "T_gpath_pathology": np.array([num(md.at[p, "gpath"]) if p in md.index else np.nan
                                       for p in m["projid"]]),
        "T_braaksc": np.array([num(md.at[p, "braaksc"]) if p in md.index else np.nan
                               for p in m["projid"]]),
    }
    folds = [(np.flatnonzero(fold_sub != f), np.flatnonzero(fold_sub == f)) for f in range(5)]
    print(f"{len(m)} donors x {len(analytes)} analytes, 5 project folds", flush=True)

    report: dict = {"n_donors": int(len(m)), "n_analytes": len(analytes), "n_null": N_NULL,
                    "primary_readout": "mean_of_per_fold_r2",
                    "secondary_readout": "pearson_r, added AFTER the R2 nulls were seen",
                    "targets": {}}

    for tname, yraw in TARGETS.items():
        y = yraw.copy()
        ok = np.isfinite(y)
        y[~ok] = np.nanmean(y)
        r_obs, r2_obs = stats_of(yraw, np.where(ok, ridge_oof(X, y, folds), np.nan), folds)
        perms = [rng.permutation(y) for _ in range(N_NULL)]
        res = Parallel(n_jobs=N_JOBS)(delayed(_draw)(X, yp, folds) for yp in perms)
        nr = np.array([a for a, _ in res])
        n2 = np.array([b for _, b in res])
        rec = {
            "n_finite": int(ok.sum()),
            "pearson_r_observed": round(r_obs, 4),
            "pearson_r_null_mean": round(float(nr.mean()), 4),
            "pearson_r_null_sd": round(float(nr.std(ddof=1)), 4),
            "pearson_r_z": round(float((r_obs - nr.mean()) / nr.std(ddof=1)), 3),
            "pearson_r_n_null_ge": int((nr >= r_obs).sum()),
            "pearson_r_p": round((int((nr >= r_obs).sum()) + 1) / (N_NULL + 1), 4),
            "r2_meanfold_observed": round(r2_obs, 4),
            "r2_meanfold_null_mean": round(float(n2.mean()), 4),
            "r2_meanfold_null_sd": round(float(n2.std(ddof=1)), 4),
            "r2_meanfold_z": round(float((r2_obs - n2.mean()) / n2.std(ddof=1)), 3),
            "r2_meanfold_p": round((int((n2 >= r2_obs).sum()) + 1) / (N_NULL + 1), 4),
        }
        report["targets"][tname] = rec
        print(f"\n{tname}  (n {rec['n_finite']})", flush=True)
        print(f"   r   observed {rec['pearson_r_observed']:+.4f} | null "
              f"{rec['pearson_r_null_mean']:+.4f} +/- {rec['pearson_r_null_sd']:.4f} | "
              f"z {rec['pearson_r_z']:+.2f} | p {rec['pearson_r_p']:.4f}", flush=True)
        print(f"   R2  observed {rec['r2_meanfold_observed']:+.4f} | null "
              f"{rec['r2_meanfold_null_mean']:+.4f} +/- {rec['r2_meanfold_null_sd']:.4f} | "
              f"z {rec['r2_meanfold_z']:+.2f} | p {rec['r2_meanfold_p']:.4f}", flush=True)

    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
