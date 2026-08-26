"""Which measurable-in-life variables explain what the transcriptome MISSES?

EXP-135 and D472 establish that blood chemistry and the transcriptome are complementary: their
out-of-fold predictions correlate only +0.26 to +0.34, and stacking beats either. That says
complementarity exists; it does not say WHICH variables carry it, and that is the part a clinician
could act on.

Method. Take the deployed model's out-of-fold prediction, form the residual y - deep, and
correlate each clinical variable with THAT. A variable correlating with the transcriptome's error
explains something the tissue does not. Spearman, so a single outlying lab value cannot
manufacture a hit.

Reported beside every correlation: n, the raw correlation with the target, and a
Benjamini-Hochberg q across the whole panel. A panel of 26 variables will produce nominal hits by
chance and the point is which survive.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DS = ROOT.parent / "__datasets/ROSMAP/metadata/from_proj_molecular_determinants"
LABS = ["glucose","chlstrl","hdlchlstrl","ldlchlstrl","tga","crn","bun","gfr_mdrs","hemoglbn",
        "hemacrit","wbc","rbc","platelet","tsh","na","k","ca","cl","co2"]
MEDS = ["statin_rx","antihyp_rx","ad_rx","diabetes_rx","park_rx","anticonvulsant_rx",
        "antidepressant_tricyclic_rx"]


def bh(p, alpha=0.10):
    p = np.asarray(p); o = np.argsort(p); s = p[o]
    t = alpha * np.arange(1, len(p) + 1) / len(p)
    hit = np.nonzero(s <= t)[0]
    k = hit[-1] + 1 if hit.size else 0
    q = np.empty(len(p)); q[o] = np.minimum.accumulate((s * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    keep = np.zeros(len(p), bool); keep[o[:k]] = True
    return q, keep


def main(variant="gpath_only"):
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ours = sorted(set(map(str, splits["holdout_test"])) | set(map(str, splits["train_val_pool"])))
    cl = pd.read_csv(DS / "ROSMAP_clinical.csv", low_memory=False).dropna(subset=["projid", "individualID"])
    i2p = {r.individualID: int(r.projid) for r in cl.itertuples()}
    p2i = {v: k for k, v in i2p.items()}
    lg = pd.read_csv(DS / "dataset_810_long_10-30-2023.csv", low_memory=False)
    lg = lg[lg.projid.isin({i2p[i] for i in ours if i in i2p})]
    cols = [c for c in LABS + MEDS if c in lg.columns]
    tab = lg.groupby("projid")[cols].mean()
    tab.index = [p2i[p] for p in tab.index]

    cache = ROOT / "outputs/canonical/cogn_residual" / variant / "cache"
    p5 = ROOT / "outputs/canonical/cogn_residual" / variant / "p5_seed42"
    rows = []
    for fold in range(5):
        z = np.load(cache / f"residual_target_fold{fold}.npz", allow_pickle=True)
        tgt = dict(zip([str(s) for s in z["subject_ids"]], z["target"].astype(float)))
        vp = np.load(p5 / f"fold{fold}" / "val_predictions_best.npz", allow_pickle=True)
        for s, pr in zip([str(x) for x in vp["subject_ids"]], vp["predictions"].astype(float)):
            rows.append({"s": s, "y": tgt[s], "deep": float(pr)})
    d = pd.DataFrame(rows).set_index("s")
    d["resid"] = d["y"] - d["deep"]
    d = d.join(tab, how="left")

    out = []
    for c in cols:
        m = d[c].notna()
        if m.sum() < 100:
            continue
        r_res, p_res = spearmanr(d.loc[m, c], d.loc[m, "resid"])
        r_raw, _ = spearmanr(d.loc[m, c], d.loc[m, "y"])
        out.append((c, int(m.sum()), r_raw, r_res, p_res))
    q, keep = bh([o[4] for o in out])
    print(f"variant = {variant}   (n donors with the variable in brackets)\n")
    print(f"{'variable':<26}{'n':>5}{'rho vs target':>15}{'rho vs MISSED':>15}{'p':>9}{'q(BH)':>8}  survives")
    for (c, n, rr, rs, pp), qq, k in sorted(zip(out, q, keep), key=lambda t: t[0][4]):
        print(f"{c:<26}{n:>5}{rr:>+15.3f}{rs:>+15.3f}{pp:>9.4f}{qq:>8.3f}  {'YES' if k else ''}")


if __name__ == "__main__":
    import sys
    for v in (sys.argv[1:] or ["gpath_only"]):
        main(v); print()
