"""Does the plasma result hold across the blood compartment, or was it a fact about SomaScan?

EXP-148 found that the ante-mortem plasma proteome tracks AD pathology (Pearson r +0.3205 against a
permuted null of -0.104 +/- 0.100, z +4.24) and cognition at death (z +2.89), but FAILS the
cognitive-resilience residual (r -0.2961, z -2.09, below its own null). One platform on one
molecular layer cannot distinguish two very different readings of that:

    (a) THE BLOOD COMPARTMENT carries disease burden but not the resilience residual, or
    (b) SOMASCAN APTAMER PROTEOMICS specifically does not reach it.

This runs the identical pipeline on three more ante-mortem serum assays, all already on disk, all
from different labs on different chemistry, and two of them with MORE donors than the plasma arm:

    Metabolon HD4 serum metabolome   1,778 metabolites   253 cohort donors
    Leiden Serum450 oxylipins          141 oxylipins     252
    Baker BLOOD450 lipidome            808 lipids        214

If all three reproduce the plasma pattern, reading (a) stands and it is a claim about blood. If any
one reaches the resilience residual, that is a larger result than the plasma arm was ever going to
be, and on a bigger n.

WHAT IS HELD IDENTICAL TO EXP-148, so this is a replication and not a new experiment: ridge over all
features, alpha by inner 5-fold CV on the training split alone, scaling fitted on train alone,
scored out-of-fold on the project's OWN five folds, primary readout mean-of-per-fold R2 with Pearson
r beside it, 200 permuted draws per target re-running the whole pipeline including alpha selection.

TWO TARGETS ONLY, and both were fixed before running: the resilience residual is the estimand, and
gpath is the POSITIVE CONTROL. Without the control, "no signal" and "no power" are the same
observation. Reporting only the estimand would convert an unrun check into a conclusion.

THE SERUM TRIO IS NESTED (253 contains 252 contains 214): one serum draw measured three ways, NOT
three independent samples. So three agreeing results here are three MEASUREMENTS of one sample, not
three replications in the statistical sense, and the agreement bounds the platform question rather
than the sampling question. That is exactly the distinction the plasma arm (a different draw,
overlapping the trio by only 99) is needed for.

REPEAT VISITS. Leiden carries 19 duplicate individualID rows. One row per donor is kept, the FIRST
occurrence, and the number dropped is printed. A silent duplicate would put the same donor in both
train and validation.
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
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = Path(__file__).resolve().parent / "serum_resilience_arms.json"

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


def stats_of(y, p, folds):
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


def load_serum() -> dict[str, pd.DataFrame]:
    """Each returns a frame indexed by individualID with numeric feature columns only."""
    out = {}

    ld = pd.read_csv(B / "serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",
                     low_memory=False)
    dropped = int(ld["individualID"].duplicated().sum())
    ld = ld.drop_duplicates("individualID", keep="first")
    feat = [c for c in ld.select_dtypes(include=[np.number]).columns if c not in ("visit", "Batch")]
    out["leiden_oxylipins"] = (ld.set_index(ld["individualID"].astype(str))[feat], dropped)

    mb = pd.read_csv(B / "serum_metabolomics_metabolon/"
                         "SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",
                     low_memory=False)
    bs = pd.read_csv(B / "serum_metabolomics_metabolon/"
                         "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    mb["individualID"] = mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    unmapped = int(mb["individualID"].isna().sum())
    mb = mb[mb["individualID"].notna()]
    dropped_mb = int(mb["individualID"].duplicated().sum()) + unmapped
    mb = mb.drop_duplicates("individualID", keep="first")
    feat = [c for c in mb.select_dtypes(include=[np.number]).columns]
    out["metabolon_metabolome"] = (mb.set_index(mb["individualID"].astype(str))[feat], dropped_mb)

    bk = pd.read_csv(B / "serum_lipidomics_baker/"
                         "DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",
                     low_memory=False)
    bk["individualID"] = bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bk = bk[bk["individualID"].notna()]
    dropped_bk = int(bk["individualID"].duplicated().sum())
    bk = bk.drop_duplicates("individualID", keep="first")
    feat = [c for c in bk.select_dtypes(include=[np.number]).columns]
    out["baker_lipidome"] = (bk.set_index(bk["individualID"].astype(str))[feat], dropped_bk)
    return out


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

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")

    report: dict = {"n_null": N_NULL, "modalities": {}}
    for name, (frame, dropped) in load_serum().items():
        donors = [d for d in frame.index if d in pos]
        sub = frame.loc[donors]
        X = sub.to_numpy(dtype=float)
        n_nan = int(np.isnan(X).sum())
        if n_nan:
            cm = np.nanmean(X, axis=0)
            bad = np.where(np.isnan(X))
            X[bad] = np.take(cm, bad[1])
        # a feature that is entirely NaN becomes entirely NaN-mean; drop those outright
        keep = np.isfinite(X).all(axis=0) & (X.std(axis=0) > 0)
        X = X[:, keep]
        idx = np.array([pos[d] for d in donors])
        fs = fold_of[idx]
        folds = [(np.flatnonzero(fs != f), np.flatnonzero(fs == f)) for f in range(5)]
        print(f"\n=== {name}: {len(donors)} cohort donors x {X.shape[1]} features "
              f"(dropped {int((~keep).sum())} constant/all-NaN, imputed {n_nan} cells, "
              f"{dropped} duplicate/unmapped rows) ===", flush=True)
        print("   fold sizes: " + " ".join(f"{len(v)}" for _, v in folds), flush=True)

        targets = {
            "T_resid_resilience": oof_target[idx],
            "T_gpath_pathology": np.array([num(md.at[d, "gpath"]) if d in md.index else np.nan
                                           for d in donors]),
        }
        rec = {"n_donors": len(donors), "n_features": int(X.shape[1]),
               "n_rows_dropped": dropped, "n_cells_imputed": n_nan, "targets": {}}
        for tname, yraw in targets.items():
            y = yraw.copy()
            ok = np.isfinite(y)
            y[~ok] = np.nanmean(y)
            r_obs, r2_obs = stats_of(yraw, np.where(ok, ridge_oof(X, y, folds), np.nan), folds)
            perms = [rng.permutation(y) for _ in range(N_NULL)]
            res = Parallel(n_jobs=N_JOBS)(delayed(_draw)(X, yp, folds) for yp in perms)
            nr = np.array([a for a, _ in res])
            n2 = np.array([b for _, b in res])
            rec["targets"][tname] = {
                "n_finite": int(ok.sum()),
                "r_observed": round(r_obs, 4),
                "r_null_mean": round(float(nr.mean()), 4),
                "r_null_sd": round(float(nr.std(ddof=1)), 4),
                "r_z": round(float((r_obs - nr.mean()) / nr.std(ddof=1)), 3),
                "r_p": round((int((nr >= r_obs).sum()) + 1) / (N_NULL + 1), 4),
                "r2_observed": round(r2_obs, 4),
                "r2_null_mean": round(float(n2.mean()), 4),
                "r2_z": round(float((r2_obs - n2.mean()) / n2.std(ddof=1)), 3),
                "r2_p": round((int((n2 >= r2_obs).sum()) + 1) / (N_NULL + 1), 4),
            }
            t = rec["targets"][tname]
            print(f"   {tname:22s} r {t['r_observed']:+.4f} vs null {t['r_null_mean']:+.4f}"
                  f"+/-{t['r_null_sd']:.4f}  z {t['r_z']:+.2f}  p {t['r_p']:.4f}   |   "
                  f"R2 {t['r2_observed']:+.4f} z {t['r2_z']:+.2f} p {t['r2_p']:.4f}", flush=True)
        report["modalities"][name] = rec

    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
