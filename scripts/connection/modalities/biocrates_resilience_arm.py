"""The Biocrates p180 serum arm, which has never been run.

WHY IT HAS NOT BEEN RUN, and it is not a data problem. Biocrates p180 covers 560 ROSMAP donors and
overlaps the 516-donor snRNA cohort on 26. Every earlier look at this platform was made through
that intersection, where nothing at all is resolvable: at 26 donors the smallest detectable
correlation is 0.53. But the resilience residual reads `metadata.csv` alone and needs no snRNA, so
the intersection was never required. **162 of the 560 carry cognition and all three primary
pathology axes**, and at that n a design resolves 0.22, which is the size of the effects the other
serum arms report.

THE INVENTORY NUMBER AND THIS ONE DIFFER, and this one governs. EXP-323 counted 181 eligible from
`ROSMAP_biospecimen_metadata.csv`, which lists 579 Biocrates individuals by `individualID`. The
data file itself carries 560 donors keyed by `projid`, of which 162 are eligible. An arm can only
use what the data file holds.

FILE SHAPE, because it is not the usual one. Both tables are latin-1 (the micromolar unit string),
their real column names sit on the SECOND physical line, and every analyte is followed by its own
` Status` column carrying the Biocrates quality flag. FIA holds 142 analytes and UPLC 42, joined
here on `projid`.

BELOW DETECTION IS A FLAG HERE, not a zero. `< LOD` and `<LowestCS` mark a reading below the
measurable range and `ISTD Out of Range` a failed internal standard; all three are set to missing so
the project's standing convention applies, replacing them with half the smallest positive value the
feature takes among that fold's TRAINING donors. `>HighestCS` is a real high reading and is kept.

SCORING IS WITHIN FOLD, never pooled, and the producer asserts it. The target is a residual refit
inside each fold, so the folds carry different offsets; on the monocyte cohort a prediction that was
nothing but each fold's training mean scored a pooled r of -0.2403 and read as a discovery.

POSITIVE CONTROLS. Sex and age from the metabolome itself, in the same donors and folds. A serum
metabolome carries both, so a pipeline that recovers neither is broken and its null would mean
nothing.

RUN: .venv/bin/python -u scripts/connection/modalities/biocrates_resilience_arm.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import pathology_design  # noqa: E402
from scripts.connection.monocyte.run_resilience_arm_pooled import (  # noqa: E402
    alpha_ops, apply_op, assert_no_information_scores_zero, fold_scored_r, pick_alpha,
)

BIO = Path("/host/milan/tank/Joon/__datasets/ROSMAP/serum_metabolomics_biocrates_p180")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/modalities_snapshot/biocrates_resilience_arm.json"

ALPHAS = np.logspace(-1, 6, 29)
BELOW_DETECTION = {"< LOD", "<LowestCS", "ISTD Out of Range"}
MIN_DETECT, MIN_SD = 0.50, 0.10
N_PERM, SEED, K = 1000, 42, 5


def read_panel(name: str) -> pd.DataFrame:
    """One p180 table, analytes only, indexed by projid, with flagged readings set to missing."""
    d = pd.read_csv(BIO / name, header=1, low_memory=False, encoding="latin-1")
    d = d[d["projid"].notna()].copy()
    d["ID"] = d["projid"].astype("int64").astype(str)
    rest = list(d.columns[13:])
    vals = [c for c in rest if not c.endswith(" Status") and c != "ID"]
    for c in vals:
        st = f"{c} Status"
        if st in d.columns:
            d.loc[d[st].astype(str).isin(BELOW_DETECTION), c] = np.nan
    out = d[["ID"] + vals].apply(pd.to_numeric, errors="coerce").assign(ID=d["ID"].values)
    return out.drop_duplicates("ID").set_index("ID")


def prep_fold(raw_tr: np.ndarray, raw_te: np.ndarray):
    """Half-min fill, log, detection and variance filter, standardisation: all fit on TRAIN rows."""
    detect = np.array([np.mean(np.isfinite(raw_tr[:, j]) & (raw_tr[:, j] > 0))
                       for j in range(raw_tr.shape[1])])
    halfmin = np.empty(raw_tr.shape[1])
    for j in range(raw_tr.shape[1]):
        g = raw_tr[:, j][np.isfinite(raw_tr[:, j]) & (raw_tr[:, j] > 0)]
        halfmin[j] = (g.min() / 2.0) if g.size else 1.0

    def fill(X):
        X = X.copy()
        for j in range(X.shape[1]):
            bad = (~np.isfinite(X[:, j])) | (X[:, j] <= 0)
            if bad.any():
                X[bad, j] = halfmin[j]
        return np.log(X)

    tr, te = fill(raw_tr), fill(raw_te)
    keep = (detect >= MIN_DETECT) & (tr.std(0) >= MIN_SD)
    tr, te = tr[:, keep], te[:, keep]
    mu, sd = tr.mean(0), tr.std(0)
    sd[sd == 0] = 1.0
    return (tr - mu) / sd, (te - mu) / sd, int(keep.sum())


def main() -> None:
    fia = read_panel("4688 FIA p180 Data.csv")
    upl = read_panel("4688 UPLC p180 Data.csv")
    panel = fia.join(upl, how="inner", rsuffix="_uplc")
    print(f"Biocrates p180: {panel.shape[0]} donors, {panel.shape[1]} analytes "
          f"(FIA {fia.shape[1]}, UPLC {upl.shape[1]})")

    md = pd.read_csv(META, low_memory=False).drop_duplicates("projid")
    md["ID"] = md["projid"].astype("int64").astype(str)
    md = md.set_index("ID")
    common = [i for i in panel.index if i in md.index]
    d = md.loc[common]
    P, pnames = pathology_design(d)
    cog = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy(float)
    sex = pd.to_numeric(d["msex"], errors="coerce").to_numpy(float)
    age = pd.to_numeric(d["age_death"], errors="coerce").to_numpy(float)
    # THE DEPLOYED CRITERION, copied from build_sample_manifest.has_target: cognition AND gpath.
    # `pathology_design` mean-fills a missing secondary axis and adds an indicator, so
    # `np.isfinite(P)` is true even for a donor with NO pathology at all and is not a filter.
    # Without gpath the "residual" is cognition minus a prediction from the cohort mean, which is
    # not a resilience residual. Measured: the unfiltered set is 318 donors and this one is smaller.
    gpath = pd.to_numeric(d["gpath"], errors="coerce").to_numpy(float)
    ok = (np.isfinite(cog) & np.isfinite(gpath) & np.isfinite(sex) & np.isfinite(age)
          & np.isfinite(P).all(axis=1))
    ids = [c for c, k in zip(common, ok) if k]
    P, cog, sex, age = P[ok], cog[ok], sex[ok], age[ok]
    RAW = panel.loc[ids].to_numpy(float)
    n = len(ids)
    print(f"  donors with the panel AND a computable residual: {n}")

    splits = list(KFold(K, shuffle=True, random_state=SEED).split(RAW))
    y = np.empty(n)
    fold_r2 = []
    for tr, te in splits:
        ols = LinearRegression().fit(P[tr], cog[tr])
        y[te] = cog[te] - ols.predict(P[te])
        fold_r2.append(float(ols.score(P[tr], cog[tr])))
    no_info_pooled = assert_no_information_scores_zero(y, splits)
    print(f"  scoring guard: a constant-per-fold predictor scores 0 fold-wise and "
          f"{no_info_pooled:+.4f} POOLED")

    prepped = [prep_fold(RAW[tr], RAW[te]) for tr, te in splits]
    n_feat = prepped[0][2]
    ops = [alpha_ops(p[0], p[1], ALPHAS) for p in prepped]
    print(f"  analytes surviving the in-fold filter: {n_feat}; pathology explains "
          f"{np.mean(fold_r2):.4f} of TRAIN cognition variance on average")

    results = {}
    a_resid = None
    for tname, vec in {"resilience_residual": y, "sex_POSITIVE_CONTROL": sex,
                       "age_POSITIVE_CONTROL": age}.items():
        a_idx = pick_alpha(prepped[0][0], vec[splits[0][0]], SEED)
        pred = np.empty(n)
        for (tr, te), Hs in zip(splits, ops):
            pred[te] = apply_op(Hs[a_idx], vec[tr])
        r, per_fold = fold_scored_r(pred, vec, splits)
        if tname == "resilience_residual":
            a_resid = a_idx
        results[tname] = {"r_fold_aggregated": round(r, 4), "per_fold_r": per_fold,
                          "alpha": float(ALPHAS[a_idx])}
        print(f"  {tname:26s} r {r:+.4f}   per fold {per_fold}")

    rng = np.random.default_rng(SEED)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        yp = y[rng.permutation(n)]
        pred = np.empty(n)
        for (tr, te), Hs in zip(splits, ops):
            pred[te] = apply_op(Hs[a_resid], yp[tr])
        null[i] = fold_scored_r(pred, yp, splits)[0]
    obs = results["resilience_residual"]["r_fold_aggregated"]
    p_perm = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERM + 1))
    det = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)))
    print(f"\n  permutation null |r| {np.abs(null).mean():.4f} +/- {np.abs(null).std():.4f}, "
          f"two-sided p {p_perm:.5f} (floor {1/(N_PERM+1):.5f})")
    print(f"  detectable |r| at n={n}: {det:.4f}   observed {abs(obs):.4f} is "
          f"{'ABOVE' if abs(obs) > det else 'BELOW'} it")

    OUT.write_text(json.dumps({
        "arm": "Biocrates p180 serum, FIA plus UPLC, against the resilience residual",
        "why_it_had_never_run": "every earlier look went through the 26-donor intersection with the "
                                "snRNA cohort, where nothing below r 0.53 is resolvable. The "
                                "residual needs no snRNA.",
        "n_donors": n, "n_analytes_input": int(panel.shape[1]),
        "n_analytes_after_in_fold_filter": n_feat,
        "donors_on_the_platform": int(panel.shape[0]),
        "inventory_note": "EXP-323 counted 181 eligible from ROSMAP_biospecimen_metadata.csv, which "
                          "lists 579 individuals by individualID. The data file carries 560 donors "
                          "by projid, of which this many are eligible. The data file governs.",
        "below_detection": sorted(BELOW_DETECTION),
        "mean_train_pathology_r2_on_cognition": round(float(np.mean(fold_r2)), 4),
        "scoring": "Pearson r WITHIN each fold, aggregated by Fisher z; a constant-per-fold "
                   f"predictor scores {no_info_pooled:+.4f} pooled and 0 fold-wise",
        "arms": results,
        "permutation_null": {"n_perm": N_PERM,
                             "mean_abs_r": round(float(np.abs(null).mean()), 4),
                             "sd_abs_r": round(float(np.abs(null).std()), 4),
                             "two_sided_p": round(p_perm, 5)},
        "detectable_r_80pct": round(det, 4),
        "other_serum_arms_for_comparison": {"metabolome": 0.3897, "lipidome": 0.2393,
                                            "oxylipins": 0.1916, "plasma_proteome": 0.1242},
    }, indent=2) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
