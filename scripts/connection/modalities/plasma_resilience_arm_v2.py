"""Plasma proteome vs the resilience residual, CORRECTED, and with the raw outcomes beside it.

THREE CORRECTIONS TO MY OWN FIRST PASS (`plasma_resilience_arm.py`), all of them instrument
errors rather than results:

1. **The comparator file was wrong, and it is a mistake this project has already retracted once.**
   I scored the brain model from `p5_seed42/fold*/val_predictions_final.npz`. That is the
   final-epoch ENCODER output. The canonical stacked composite is `val_predictions_best.npz`,
   verified here by matching `best_vs_tabpfn_summary.json`'s stored `ours` R2 to five decimals on
   all five folds (0.21715 / 0.18651 / 0.21427 / 0.11889 / 0.10545). The same confusion produced
   the retracted "+0.0757" for T2 when the correct composite figure was +0.1804.

2. **The reduction was wrong, so my number was not comparable to the project's.** The canonical
   R2 for this arm, +0.16846, is the MEAN OF PER-FOLD R2. Pooling all donors into one R2 is a
   different estimand and is systematically lower here, because each fold's predictions are
   centred on that fold's own training mean. Both are now reported for every arm.

3. **A negative R2 is not evidence of failure in this scoring.** copath_all's own 20-permutation
   null has mean R2 **-0.2256** (sd 0.0540). Under no signal this scoring returns about -0.23, not
   0, because leave-one-fold-out centring makes each fold's prediction a decreasing function of
   that fold's own mean. So an arm at -0.05 may sit far ABOVE its null. Only the permuted null
   settles it, which is why every arm here gets one.

THE TRIANGULATION, and this is the part that makes a null result informative rather than empty.
The resilience target is cognition residualised on pathology. A plasma panel could fail on it for
two very different reasons: it carries nothing, or it carries the DISEASE rather than the
RESILIENCE. Those are distinguished by putting the raw outcomes beside the residual:

    T_resid   the out-of-fold resilience residual        the programme's estimand
    T_cogn    raw cogn_global near death                 does plasma track cognition at all
    T_gpath   gpath, global AD pathology burden          does plasma track the pathology

If plasma predicts T_cogn and T_gpath but not T_resid, the reading is that plasma tracks how sick
the person was, which is real and clinically ordinary, and does NOT reach the resilience axis.
That is a finding about where the signal lives, not an absence. Deciding in advance what each
outcome would MEAN is what keeps this from being narrative-fitting after the fact.

THE 173 REMAIN A BIASED DRAW: resilience target d -0.50 against the other 343, p < 1e-5 on all
five folds, because Oh et al. enriched for impairment. Every number below is a number about a
sicker, less resilient subgroup and is printed beside its n.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# BLAS THREADS ARE PINNED TO 1 BEFORE numpy IS IMPORTED, and this is an engineering fix with a
# measured cause. The first run of this analysis reached 4884% CPU across 128 threads on a
# 64-core box: thousands of tiny ridge fits, each spawning a full BLAS pool, thrashing rather
# than computing, while the permutation chain sharing this box dropped to ~55% per trainer.
# Parallelism now lives at the DRAW level (independent work, 8 processes) instead of inside each
# 141x7289 solve, which is both faster and bounded.
# This changes the ORDER of floating-point reductions, not the estimator. It is a reassociation
# at the 1e-15 level, and observed and null are computed under the identical setting, so the
# comparison between them is unaffected.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

N_JOBS = 8

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SOMA = Path("/host/milan/tank/Joon/__datasets/ROSMAP/plasma_proteomics_somascan")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
PRED = ROOT / "outputs/canonical/cogn_residual/copath_all/p5_seed42"
OUT = Path(__file__).resolve().parent / "plasma_resilience_arm_v2.json"

ALPHAS = np.logspace(-1, 6, 29)
N_NULL = 200
SEED = 42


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


def _null_draw(X, yp, folds):
    """One permuted draw, scored with the SAME reduction and the SAME pipeline as the observed."""
    return score_both(yp, ridge_oof(X, yp, folds), folds)["r2_mean_per_fold"]


def score_both(y, p, folds):
    """Pooled R2 AND the project's own mean-of-per-fold R2. They are different estimands."""
    ok = np.isfinite(y) & np.isfinite(p)
    yv, pv = y[ok], p[ok]
    pooled = 1.0 - float(((yv - pv) ** 2).sum()) / float(((yv - yv.mean()) ** 2).sum())
    per = []
    for _, va in folds:
        m = va[np.isfinite(y[va]) & np.isfinite(p[va])]
        if len(m) < 3:
            continue
        yy, pp = y[m], p[m]
        per.append(1.0 - float(((yy - pp) ** 2).sum()) / float(((yy - yy.mean()) ** 2).sum()))
    return {
        "n": int(ok.sum()),
        "r2_pooled": round(pooled, 4),
        "r2_mean_per_fold": round(float(np.mean(per)), 4),
        "r2_per_fold": [round(v, 4) for v in per],
        "pearson_r": round(float(stats.pearsonr(yv, pv)[0]), 4),
        "spearman_rho": round(float(stats.spearmanr(yv, pv)[0]), 4),
    }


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
            i = pos[str(s)]
            oof_target[i] = tgt[i]
            fold_of[i] = f
    assert np.isfinite(oof_target).all()

    smeta = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv", low_memory=False)
    pmeta = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_protein_metadata.csv", low_memory=False)
    mat = pd.read_csv(SOMA / "OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",
                      low_memory=False)
    keep_seq = set(pmeta.loc[(pmeta["Organism"].astype(str) == "Human")
                             & (pmeta["Type"].astype(str) == "Protein"), "SeqId"].astype(str))
    analytes = [c for c in mat.columns if c != "projid_visit" and c in keep_seq]
    smeta["projid"] = smeta["projid"].astype(str)
    m = mat.merge(smeta[["projid_visit", "projid", "cogn_global", "age_at_visit", "msex",
                         "educ", "apoe_genotype", "age_death"]], on="projid_visit", how="inner")
    m = m[m["projid"].isin(pos)].copy()
    assert m["projid"].is_unique
    idx = np.array([pos[p] for p in m["projid"]])
    fold_sub = fold_of[idx]
    print(f"{len(m)} donors, {len(analytes)} analytes", flush=True)

    X_plasma = m[analytes].to_numpy(dtype=float)
    e4 = m["apoe_genotype"].map(lambda g: str(int(g)).count("4") if np.isfinite(num(g)) else np.nan)
    demo = np.column_stack([
        m["age_at_visit"].map(num).to_numpy(float), m["msex"].map(num).to_numpy(float),
        m["educ"].map(num).to_numpy(float), e4.to_numpy(float),
        (m["age_death"].map(num) - m["age_at_visit"].map(num)).to_numpy(float)])
    for j in range(demo.shape[1]):
        c = demo[:, j]
        c[~np.isfinite(c)] = np.nanmean(c)
    cogn_draw = m["cogn_global"].map(num).to_numpy(float).reshape(-1, 1)
    cogn_draw[~np.isfinite(cogn_draw)] = np.nanmean(cogn_draw)

    # raw outcomes near death, joined on ROSMAP_IndividualID
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    raw_cogn = np.array([num(md.at[p, "cogn_global"]) if p in md.index else np.nan
                         for p in m["projid"]])
    raw_gpath = np.array([num(md.at[p, "gpath"]) if p in md.index else np.nan
                          for p in m["projid"]])
    print(f"raw cogn_global near death available for {int(np.isfinite(raw_cogn).sum())}; "
          f"gpath for {int(np.isfinite(raw_gpath).sum())}", flush=True)

    folds = [(np.flatnonzero(fold_sub != f), np.flatnonzero(fold_sub == f)) for f in range(5)]

    TARGETS = {
        "T_resid_resilience": oof_target[idx],
        "T_cogn_global_at_death": raw_cogn,
        "T_gpath_pathology": raw_gpath,
    }
    FEATURES = {
        "plasma_7289": X_plasma,
        "cogn_at_draw_1": cogn_draw,
        "demographics_5": demo,
    }

    report: dict = {"n_donors": int(len(m)), "n_analytes": len(analytes),
                    "canonical_brain_composite_mean_r2": 0.16846,
                    "canonical_brain_null_mean_r2": -0.22556,
                    "arms": {}, "nulls": {}}

    for tname, yraw in TARGETS.items():
        ok = np.isfinite(yraw)
        if ok.sum() < 50:
            print(f"skip {tname}: only {ok.sum()} finite", flush=True)
            continue
        y = yraw.copy()
        y[~ok] = np.nanmean(y)  # impute-at-use so folds stay intact; scoring masks non-finite
        print(f"\n=== target {tname}  (finite {int(ok.sum())}/{len(y)}) ===", flush=True)
        for fname, X in FEATURES.items():
            p = ridge_oof(X, y, folds)
            p[~ok] = np.nan
            s = score_both(yraw, p, folds)
            report["arms"][f"{tname}|{fname}"] = s
            print(f"  {fname:16s} R2_pooled {s['r2_pooled']:+.4f}  "
                  f"R2_meanfold {s['r2_mean_per_fold']:+.4f}  r {s['pearson_r']:+.4f}  "
                  f"rho {s['spearman_rho']:+.4f}  n {s['n']}", flush=True)

    # corrected arm E: the CANONICAL STACKED COMPOSITE
    comp = {}
    for f in range(5):
        z = np.load(PRED / f"fold{f}" / "val_predictions_best.npz", allow_pickle=True)
        for s, pr in zip(z["subject_ids"], z["predictions"]):
            comp[str(s)] = float(pr)
    pc = np.array([comp.get(p, np.nan) for p in m["projid"]])
    s = score_both(oof_target[idx], pc, folds)
    report["arms"]["T_resid_resilience|brain_composite_on_these_173"] = s
    print(f"\nbrain COMPOSITE restricted to these {s['n']}: R2_pooled {s['r2_pooled']:+.4f}  "
          f"R2_meanfold {s['r2_mean_per_fold']:+.4f}  r {s['pearson_r']:+.4f}", flush=True)

    pc_all = np.array([comp.get(sid, np.nan) for sid in ids0])
    folds_all = [(np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f)) for f in range(5)]
    s_all = score_both(oof_target, pc_all, folds_all)
    report["arms"]["T_resid_resilience|brain_composite_all_516"] = s_all
    print(f"brain COMPOSITE over all {s_all['n']}: R2_pooled {s_all['r2_pooled']:+.4f}  "
          f"R2_meanfold {s_all['r2_mean_per_fold']:+.4f}  (canonical says +0.16846)", flush=True)

    # permuted nulls for the PLASMA arm on every target
    for tname, yraw in TARGETS.items():
        ok = np.isfinite(yraw)
        if ok.sum() < 50:
            continue
        y = yraw.copy()
        y[~ok] = np.nanmean(y)
        obs = report["arms"][f"{tname}|plasma_7289"]["r2_mean_per_fold"]
        print(f"\nnull for plasma on {tname}, {N_NULL} draws, {N_JOBS} workers", flush=True)
        # Permutations are drawn UP FRONT from one seeded generator, so the null is reproducible
        # and does not depend on how the workers happen to be scheduled.
        perms = [rng.permutation(y) for _ in range(N_NULL)]
        null = np.asarray(Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(_null_draw)(X_plasma, yp, folds) for yp in perms))
        ge = int((null >= obs).sum())
        report["nulls"][tname] = {
            "reduction": "mean_of_per_fold_r2", "n_draws": N_NULL, "observed": obs,
            "null_mean": round(float(null.mean()), 4), "null_sd": round(float(null.std(ddof=1)), 4),
            "n_null_ge_observed": ge, "p_empirical": round((ge + 1) / (N_NULL + 1), 4),
            "z": round(float((obs - null.mean()) / null.std(ddof=1)), 3)}
        n_ = report["nulls"][tname]
        print(f"  observed {obs:+.4f} | null {n_['null_mean']:+.4f} +/- {n_['null_sd']:.4f} | "
              f"z {n_['z']:+.2f} | {ge}/{N_NULL} | p {n_['p_empirical']:.4f}", flush=True)

    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
