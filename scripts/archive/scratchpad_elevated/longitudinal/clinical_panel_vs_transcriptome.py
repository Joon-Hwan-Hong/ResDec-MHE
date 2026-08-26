"""Does a routine ante-mortem clinical panel explain resilience, and does the transcriptome add to it?

This is the sharpest form of the project's own framing question. If cheap, routinely-collected blood
chemistry measured while the subject was ALIVE explains as much of the resilience residual as a
post-mortem single-nucleus transcriptome, the transcriptome's clinical case is weak. If it explains
little and the transcriptome explains more, the case is concrete and quantified. Either answer is worth
having, and nobody has run it: task #475 recorded the panel as present on disk and untouched.

SOURCE. `__datasets/ROSMAP/metadata/from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv`,
32,142 visit-rows over 3,771 subjects, of which all 516 of ours are present with a median of 7 visits.
The blood panel covers about 348 of our 516, so EVERY comparison here is computed on that subset and the
transcriptome arm is re-scored on the SAME subset. Comparing a clinical R2 at n=348 against a published
transcriptome R2 at n=516 would be comparing two cohorts.

DESIGN CHOICES, stated because they are choices:

1. **Per-subject lab value = MEAN across that subject's visits**, not the last visit. A single draw
   carries assay noise; the mean estimates the subject's typical level, which is the construct a
   clinician would reason about. `--last-visit` recomputes everything on the last available draw as a
   sensitivity arm, because "what could have been measured at the final visit" is the other defensible
   reading and the two should be reported together.
2. **Folds and targets are the model's own.** The residual target is per-fold (residualisation is fitted
   on train), so fold k's target file scores fold k's validation subjects. The clinical arm is fitted on
   fold k's TRAIN subjects and predicts fold k's VAL subjects, giving genuinely out-of-fold predictions
   on the same partition the transcriptome was scored on.
3. **Ridge, not a forest.** This project already measured that a RandomForest returns a NEGATIVE
   out-of-fold R2 on a comparable small-n weak-feature design, where it measures its own overfitting. At
   n≈348 with ~30 features that is worse, not better.
4. **Missing labs are carried by indicator-plus-fill, not by dropping donors.** The fill constant is
   arithmetically inert once its indicator is in the design; only the indicator's coefficient absorbs
   the offset. Fill values and scaling come from the TRAIN fold only.

Reports R2 for the clinical arm, the transcriptome arm, and a fold-honest linear stack of the two, plus
the correlation between the two prediction vectors (if they are highly correlated they are finding the
same thing; if not, they are complementary).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LONG = (
    ROOT.parent / "__datasets/ROSMAP/metadata/from_proj_molecular_determinants"
    / "dataset_810_long_10-30-2023.csv"
)
CLINICAL = (
    ROOT.parent / "__datasets/ROSMAP/metadata/from_proj_molecular_determinants"
    / "ROSMAP_clinical.csv"
)

LABS = [
    "glucose", "chlstrl", "hdlchlstrl", "ldlchlstrl", "tga", "crn", "bun",
    "gfr_mdrs", "hemoglbn", "hemacrit", "wbc", "rbc", "platelet", "tsh",
    "na", "k", "ca", "cl", "co2",
]
# hba1c is deliberately EXCLUDED from the primary panel: 195 of 516 against ~348 for the
# rest, so including it would cut the analysis cohort by nearly half to gain one feature.
# --with-hba1c puts it back.
MEDS = [
    "statin_rx", "antihyp_rx", "ad_rx", "diabetes_rx", "park_rx",
    "anticonvulsant_rx", "antidepressant_tricyclic_rx",
]


def r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form ridge with an UNPENALIZED intercept (centre, solve, recover)."""
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xc.T @ yc)
    return np.concatenate([[ym - xm @ w], w])


def ridge_pred(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return coef[0] + X @ coef[1:]


def build_design(
    df: pd.DataFrame, ids: list[str], cols: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Indicator-plus-fill design. Fill is a placeholder; train-fold values replace it."""
    blocks, names = [], []
    for c in cols:
        v = df.loc[ids, c].to_numpy(dtype=float)
        miss = ~np.isfinite(v)
        blocks.append(v)
        names.append(c)
        if miss.any():
            blocks.append(miss.astype(float))
            names.append(f"{c}__missing")
    return np.column_stack(blocks), names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="copath_all",
                    help="residual-target variant under outputs/canonical/cogn_residual/")
    ap.add_argument("--last-visit", action="store_true",
                    help="use each subject's LAST available draw instead of the visit mean")
    ap.add_argument("--with-hba1c", action="store_true")
    ap.add_argument("--lam", type=float, default=10.0)
    args = ap.parse_args()

    labs = LABS + (["hba1c"] if args.with_hba1c else [])

    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ours = sorted(set(map(str, splits["holdout_test"])) | set(map(str, splits["train_val_pool"])))

    cl = pd.read_csv(CLINICAL, low_memory=False).dropna(subset=["projid", "individualID"])
    ind2proj = {r.individualID: int(r.projid) for r in cl.itertuples()}
    proj2ind = {v: k for k, v in ind2proj.items()}
    our_proj = {ind2proj[i] for i in ours if i in ind2proj}

    lg = pd.read_csv(LONG, low_memory=False)
    lg = lg[lg.projid.isin(our_proj)]

    agg = "last" if args.last_visit else "mean"
    feat_cols = [c for c in labs + MEDS if c in lg.columns]
    if args.last_visit:
        tab = (lg.sort_values(["projid", "fu_year"]).groupby("projid")[feat_cols]
               .apply(lambda g: g.ffill().iloc[-1]))
    else:
        tab = lg.groupby("projid")[feat_cols].mean()
    tab.index = [proj2ind[p] for p in tab.index]
    tab = tab.reindex(ours)

    covered = tab[[c for c in labs if c in tab.columns]].notna().any(axis=1)
    subset = [i for i in ours if covered.get(i, False)]
    print(f"aggregation={agg}  panel features={len(feat_cols)}  "
          f"subjects with >=1 lab: {len(subset)} of {len(ours)}")

    X_all, names = build_design(tab, subset, feat_cols)
    pos = {s: k for k, s in enumerate(subset)}

    cache = ROOT / "outputs/canonical/cogn_residual" / args.variant / "cache"
    p5 = ROOT / "outputs/canonical/cogn_residual" / args.variant / "p5_seed42"

    rows = []
    for fold in range(5):
        z = np.load(cache / f"residual_target_fold{fold}.npz", allow_pickle=True)
        tgt = dict(zip([str(s) for s in z["subject_ids"]], z["target"].astype(float)))

        vp = np.load(p5 / f"fold{fold}" / "val_predictions_best.npz", allow_pickle=True)
        val_ids = [str(s) for s in vp["subject_ids"]]
        deep = dict(zip(val_ids, vp["predictions"].astype(float)))

        val = [s for s in val_ids if s in pos]
        train = [s for s in subset if s not in set(val_ids)]
        if not val or len(train) < 30:
            continue

        itr = [pos[s] for s in train]
        iva = [pos[s] for s in val]
        Xtr_raw, Xva_raw = X_all[itr], X_all[iva]

        # Fill and scale from the TRAIN fold only.
        med = np.nanmedian(np.where(np.isfinite(Xtr_raw), Xtr_raw, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isfinite(Xtr_raw), Xtr_raw, med)
        Xva = np.where(np.isfinite(Xva_raw), Xva_raw, med)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd

        ytr = np.array([tgt[s] for s in train])
        yva = np.array([tgt[s] for s in val])
        coef = ridge_fit(Xtr, ytr, args.lam)
        for s, pc, yv in zip(val, ridge_pred(Xva, coef), yva):
            rows.append({"fold": fold, "subject": s, "y": yv,
                         "clinical": float(pc), "deep": deep[s]})

    d = pd.DataFrame(rows)
    y = d["y"].to_numpy()
    print(f"\nscored subjects (union of folds): {len(d)}   variant={args.variant}")
    print(f"  clinical panel  OOF R2 = {r2(y, d['clinical'].to_numpy()):+.4f}")
    print(f"  transcriptome   OOF R2 = {r2(y, d['deep'].to_numpy()):+.4f}   (same subjects, same folds)")

    # Fold-honest linear stack: weights fitted on the OTHER folds' predictions.
    stack = np.empty(len(d))
    for fold in sorted(d.fold.unique()):
        te = d.fold == fold
        tr = ~te
        A = np.column_stack([d.loc[tr, "clinical"], d.loc[tr, "deep"]])
        c = ridge_fit(A, d.loc[tr, "y"].to_numpy(), 1e-6)
        stack[te.to_numpy()] = ridge_pred(
            np.column_stack([d.loc[te, "clinical"], d.loc[te, "deep"]]), c
        )
    print(f"  stack of the two OOF R2 = {r2(y, stack):+.4f}")
    print(f"\n  corr(clinical, transcriptome predictions) = "
          f"{np.corrcoef(d['clinical'], d['deep'])[0,1]:+.4f}")

    out = ROOT / ".scratchpad/longitudinal" / f"clinical_vs_transcriptome_{args.variant}_{agg}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "variant": args.variant, "aggregation": agg, "lam": args.lam,
        "n_scored": int(len(d)), "n_subset_with_labs": len(subset), "n_cohort": len(ours),
        "features": names,
        "r2_clinical": r2(y, d["clinical"].to_numpy()),
        "r2_transcriptome": r2(y, d["deep"].to_numpy()),
        "r2_stack": r2(y, stack),
        "corr_predictions": float(np.corrcoef(d["clinical"], d["deep"])[0, 1]),
    }, indent=2) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
