"""What does post-mortem tissue add over EVERYTHING measurable in a living patient?

This is the project's own framing question in its sharpest form, and no existing arm answers it.
Two partial baselines exist and neither is ante-mortem-only:

  * `run_clinical_baseline.py` uses APOE-e4, age, sex, education AND `braaksc`. Braak stage is
    autopsy data, so that baseline cannot be obtained in life. It also targets raw `cogn_global`
    rather than the resilience residual.
  * EXP-135 uses blood chemistry and medications only, so it omits genetics and demographics.

Blocks, all scored on the SAME donors and the SAME folds:

  A  demographics + genetics : APOE-e4 dosage, age, sex, education        (ante-mortem)
  B  routine clinical        : 19 blood labs + 7 medication flags          (ante-mortem)
  C  transcriptome           : the deployed model's out-of-fold prediction (POST-MORTEM)

Reported: A, B, A+B, C, and A+B+C. The number that answers the question is C against A+B.

ONE HONEST WRINKLE about block A. `age_death` is age at death. A clinician seeing a living
patient knows their age but not that it will be their age at death. It is the standard ROSMAP
covariate and is kept, but "measurable in life" is a slight stretch for this one column, and the
A-block result should be read as a mild UPPER bound on what demographics could contribute.

APOE has one NaN in the 516; imputed to the train-fold mean, matching the shipped baseline.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DS = ROOT.parent / "__datasets/ROSMAP/metadata/from_proj_molecular_determinants"
LABS = ["glucose","chlstrl","hdlchlstrl","ldlchlstrl","tga","crn","bun","gfr_mdrs","hemoglbn",
        "hemacrit","wbc","rbc","platelet","tsh","na","k","ca","cl","co2"]
MEDS = ["statin_rx","antihyp_rx","ad_rx","diabetes_rx","park_rx","anticonvulsant_rx",
        "antidepressant_tricyclic_rx"]
LAM = 10.0


def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2)) / float(np.sum((y - y.mean()) ** 2))


def ridge_fit(X, y, lam):
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    return np.concatenate([[ym - xm @ w], w])


def ridge_pred(X, c):
    return c[0] + X @ c[1:]


def apoe_e4(g):
    """e4 dosage from the two-digit genotype: 34 -> 1, 44 -> 2, 33 -> 0."""
    if pd.isna(g):
        return np.nan
    s = str(int(float(g)))
    return float(s.count("4"))


def main(variant="gpath_only"):
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ours = sorted(set(map(str, splits["holdout_test"])) | set(map(str, splits["train_val_pool"])))

    # ---- block A: demographics + genetics, complete on all 516 -------------
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md = md[md.ROSMAP_IndividualID.astype(str).isin(ours)].copy()
    md["_id"] = md.ROSMAP_IndividualID.astype(str)
    md = md.drop_duplicates("_id").set_index("_id")
    A = pd.DataFrame({
        "apoe_e4": md["apoe_genotype"].map(apoe_e4),
        "age_death": pd.to_numeric(md["age_death"], errors="coerce"),
        "msex": pd.to_numeric(md["msex"], errors="coerce"),
        "educ": pd.to_numeric(md["educ"], errors="coerce"),
    }).reindex(ours)

    # ---- block B: routine clinical, from the longitudinal file --------------
    cl = pd.read_csv(DS / "ROSMAP_clinical.csv", low_memory=False).dropna(subset=["projid", "individualID"])
    i2p = {r.individualID: int(r.projid) for r in cl.itertuples()}
    p2i = {v: k for k, v in i2p.items()}
    lg = pd.read_csv(DS / "dataset_810_long_10-30-2023.csv", low_memory=False)
    lg = lg[lg.projid.isin({i2p[i] for i in ours if i in i2p})]
    cols = [c for c in LABS + MEDS if c in lg.columns]
    B = lg.groupby("projid")[cols].mean()
    B.index = [p2i[p] for p in B.index]
    B = B.reindex(ours)
    has_lab = B[[c for c in LABS if c in B.columns]].notna().any(axis=1)

    blocks = {"A_demo_genetic": A, "B_clinical": B}
    cache = ROOT / "outputs/canonical/cogn_residual" / variant / "cache"
    p5 = ROOT / "outputs/canonical/cogn_residual" / variant / "p5_seed42"

    def run(cols_by_block, subset):
        """Out-of-fold ridge on the named blocks, restricted to `subset` donors."""
        pos = {s: i for i, s in enumerate(subset)}
        X = np.column_stack([blocks[b][c].to_numpy(float)
                             for b, cs in cols_by_block.items() for c in cs])
        X = X[[ours.index(s) for s in subset]]
        rows = []
        for fold in range(5):
            z = np.load(cache / f"residual_target_fold{fold}.npz", allow_pickle=True)
            tgt = dict(zip([str(s) for s in z["subject_ids"]], z["target"].astype(float)))
            vp = np.load(p5 / f"fold{fold}" / "val_predictions_best.npz", allow_pickle=True)
            vids = [str(s) for s in vp["subject_ids"]]
            deep = dict(zip(vids, vp["predictions"].astype(float)))
            val = [s for s in vids if s in pos]
            tr = [s for s in subset if s not in set(vids)]
            if not val or len(tr) < 30:
                continue
            itr, iva = [pos[s] for s in tr], [pos[s] for s in val]
            med = np.nanmedian(X[itr], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(X[itr]), X[itr], med)
            Xva = np.where(np.isfinite(X[iva]), X[iva], med)
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
            c = ridge_fit(Xtr, np.array([tgt[s] for s in tr]), LAM)
            for s, pr in zip(val, ridge_pred(Xva, c)):
                rows.append({"s": s, "fold": fold, "y": tgt[s], "clin": float(pr), "deep": deep[s]})
        return pd.DataFrame(rows)

    Acols = {"A_demo_genetic": list(A.columns)}
    Bcols = {"B_clinical": [c for c in cols]}
    ABcols = {"A_demo_genetic": list(A.columns), "B_clinical": [c for c in cols]}

    print(f"variant = {variant}\n")
    for label, spec, subset in [
        ("A demographics+genetics", Acols, ours),
        ("A demographics+genetics", Acols, [s for s in ours if has_lab.get(s, False)]),
        ("B routine clinical", Bcols, [s for s in ours if has_lab.get(s, False)]),
        ("A+B FULL ANTE-MORTEM", ABcols, [s for s in ours if has_lab.get(s, False)]),
    ]:
        d = run(spec, subset)
        y = d["y"].to_numpy()
        stack = np.empty(len(d))
        for f in sorted(d.fold.unique()):
            te = (d.fold == f).to_numpy(); tr = ~te
            M = np.column_stack([d.loc[tr, "clin"], d.loc[tr, "deep"]])
            c = ridge_fit(M, d.loc[tr, "y"].to_numpy(), 1e-6)
            stack[te] = ridge_pred(np.column_stack([d.loc[te, "clin"], d.loc[te, "deep"]]), c)
        print(f"{label:<26} n={len(d):>4}  clinical R2 {r2(y, d['clin'].to_numpy()):+.4f}   "
              f"transcriptome {r2(y, d['deep'].to_numpy()):+.4f}   both {r2(y, stack):+.4f}   "
              f"corr {np.corrcoef(d['clin'], d['deep'])[0,1]:+.3f}")


if __name__ == "__main__":
    import sys
    for v in (sys.argv[1:] or ["gpath_only", "copath_all"]):
        main(v); print()
