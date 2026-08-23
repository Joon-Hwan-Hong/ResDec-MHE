"""Is Splatter's per-donor abundance a DATA-QUALITY axis rather than a biological one?

WHY THIS GATES A BIOLOGICAL CLAIM. Splatter leads the reproducible LOCO ordering (P(strict lead) 0.604),
and in ROSMAP's own annotation 86 percent of its joined cells are inhibitory neurons. But in the Siletti
taxonomy Splatter is the RESIDUAL BIN: cells that did not cluster cleanly, spread over 2,873 subclusters
with none holding 3 percent. A residual bin's per-donor abundance is exactly the kind of quantity that
can track technical quality, because a donor whose cells classify poorly contributes more of them. If
Splatter's fraction is predictable from technical covariates, its LOCO importance may be a QC axis
wearing a cell-type label.

THE BLOCK HERE EXCLUDES COMPOSITION, and that is the whole point. The nuisance block used elsewhere in
this project contains all 31 composition fractions, so regressing a composition fraction on it would be
circular. This block is TECHNICAL ONLY: total nuclei, log1p(total nuclei), total library size, post
mortem interval, the number of distinct snRNA library batches a donor spans, and indicators for batches
with at least five donors.

COMPARATORS ARE REQUIRED, NOT OPTIONAL. "Splatter's fraction is predictable at CV R2 = x" means nothing
alone: every composition fraction is somewhat technical, because total nuclei and batch shape all of
them. The question is whether Splatter is UNUSUALLY technical. So the same regression runs for every
present cell type and Splatter is read against that distribution, with the other two members of the
reproducible top-3 and the most abundant types called out by name.

AND A SECOND, MORE DIRECT READING. If Splatter's importance were a QC artifact, its fraction should
carry the outcome: donors with more Splatter would look different on the target. Spearman against both
the TARGET and the model's PREDICTION separates those, exactly as the nuisance analysis did, because
nuisance predicting the prediction and nuisance predicting the target are different findings.
"""

from __future__ import annotations

import glob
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
NESTED = ROOT / "outputs/audit_nested_v2/seed42"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
BATCH_CACHE = ROOT / "outputs/canonical/interpretability/_snrna_library_batch.csv"
STAB = ROOT / "outputs/canonical/interpretability/loco_rank_stability.json"
OUT = ROOT / "outputs/canonical/interpretability/splatter_fraction_vs_nuisance.json"
SEED = 0
ALPHAS = np.logspace(-2, 6, 24)


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def cv_r2(X, y, rng, n_perm: int = 200):
    """Cross-validated R2 plus the 95th percentile of a label-permuted null."""
    cv = KFold(5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    for tr, te in cv.split(X):
        m = RidgeCV(alphas=ALPHAS).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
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

    ids, targ, pred = [], [], []
    for k in range(5):
        z = np.load(NESTED / f"fold{k}/val_predictions_best.npz", allow_pickle=True)
        ids += [str(s) for s in z["subject_ids"]]
        targ += [float(v) for v in z["targets"]]
        pred += [float(v) for v in z["predictions"]]
    targ, pred = np.array(targ), np.array(pred)

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    pmi = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")["pmi"]
    bt = pd.read_csv(BATCH_CACHE).set_index("individualID") if BATCH_CACHE.exists() else None

    tech, fracs, keep = [], [], []
    for sid in ids:
        f = ROOT / f"data/precomputed/{sid}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        cc = d["cell_counts"].numpy().astype(float)
        tot = cc.sum()
        if tot <= 0:
            continue
        tech.append([tot, np.log1p(tot), float(d["pseudobulk"].numpy().sum())])
        fracs.append(cc / tot)
        keep.append(sid)
    T = np.asarray(tech)
    F = np.asarray(fracs)
    idx = {s: i for i, s in enumerate(ids)}
    sel = [idx[s] for s in keep]
    y_t, y_p = targ[sel], pred[sel]

    pv = pd.to_numeric(pd.Series([pmi.get(s, np.nan) for s in keep]), errors="coerce")
    pv = pv.fillna(pv.median()).to_numpy(float).reshape(-1, 1)
    T = np.column_stack([T, pv])
    if bt is not None:
        modal = pd.Series([bt["libraryBatch"].get(s, None) for s in keep])
        nbat = pd.to_numeric(pd.Series([bt["n_batches"].get(s, np.nan) for s in keep]), errors="coerce")
        dm = pd.get_dummies(modal.fillna("__missing__"), prefix="batch", dtype=float)
        cols = [c for c in dm.columns if dm[c].sum() >= 5]
        T = np.column_stack([T, nbat.fillna(nbat.median()).to_numpy(float).reshape(-1, 1),
                             dm[cols].to_numpy(float) if cols else np.zeros((len(keep), 0))])
    T = (T - T.mean(0)) / np.where(T.std(0) == 0, 1.0, T.std(0))
    print(f"technical block: {T.shape[1]} columns over {T.shape[0]} donors "
          f"(NO composition fractions, by construction)", flush=True)

    # every present cell type, so Splatter is read against a distribution rather than in isolation
    rows = {}
    print(f"\n{'cell type':<40}{'CV R2':>9}{'perm95':>9}{'rho vs target':>15}{'rho vs pred':>13}")
    for c in present:
        f = F[:, c]
        if f.std() == 0:
            continue
        obs, p95 = cv_r2(T, f, rng, n_perm=60)
        rt = stats.spearmanr(f, y_t)
        rp = stats.spearmanr(f, y_p)
        rows[names[c]] = {"index": c, "cv_r2_from_technical": obs, "perm_95th": p95,
                          "exceeds_perm95": bool(obs > p95),
                          "spearman_vs_target": float(rt.statistic), "p_target": float(rt.pvalue),
                          "spearman_vs_prediction": float(rp.statistic), "p_pred": float(rp.pvalue),
                          "mean_fraction": float(f.mean())}
        print(f"{names[c][:39]:<40}{obs:>+9.4f}{p95:>+9.4f}{rt.statistic:>+15.4f}"
              f"{rp.statistic:>+13.4f}")

    order = sorted(rows, key=lambda k: -rows[k]["cv_r2_from_technical"])
    sp = rows.get("Splatter")
    rank = order.index("Splatter") + 1 if "Splatter" in order else None
    vals = np.array([rows[k]["cv_r2_from_technical"] for k in rows])
    print(f"\n  Splatter's technical predictability ranks {rank} of {len(rows)} present cell types "
          f"(higher rank = MORE technical).")
    print(f"  distribution across cell types: median {np.median(vals):+.4f}, "
          f"max {vals.max():+.4f} ({order[0]})")
    if sp:
        print(f"  Splatter: CV R2 {sp['cv_r2_from_technical']:+.4f} against a permuted 95th of "
              f"{sp['perm_95th']:+.4f}")
        print(f"  Splatter fraction vs TARGET rho {sp['spearman_vs_target']:+.4f} "
              f"(p {sp['p_target']:.4g}); vs PREDICTION rho {sp['spearman_vs_prediction']:+.4f} "
              f"(p {sp['p_pred']:.4g})")

    top3 = ["Splatter", "Fibroblast", "LAMP5-LHX6 and Chandelier"]
    verdict_bits = []
    if sp and sp["cv_r2_from_technical"] > sp["perm_95th"]:
        verdict_bits.append(
            f"Splatter's fraction IS partly predictable from technical covariates "
            f"(CV R2 {sp['cv_r2_from_technical']:+.4f} > permuted 95th {sp['perm_95th']:+.4f})")
    else:
        verdict_bits.append("Splatter's fraction is NOT predictable from technical covariates above "
                            "its permuted null")
    if rank is not None:
        verdict_bits.append(
            f"and it ranks {rank} of {len(rows)} on that predictability, so it is "
            + ("UNUSUALLY technical" if rank <= 3 else "NOT unusually technical relative to the "
               "other present cell types"))
    if sp and sp["p_target"] > 0.05:
        verdict_bits.append(
            f"Its fraction does NOT track the TARGET (rho {sp['spearman_vs_target']:+.4f}, "
            f"p {sp['p_target']:.3g}), which a QC-driven artifact would have to do to matter")
    verdict = ". ".join(verdict_bits) + "."
    print(f"\n  VERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "n_donors": int(T.shape[0]), "n_technical_columns": int(T.shape[1]),
        "per_cell_type": rows, "ranked_by_technical_predictability": order,
        "splatter_rank": rank, "verdict": verdict,
        "top3_of_reproducible_loco": {k: rows.get(k) for k in top3},
        "design": ("Technical block EXCLUDES composition fractions, because the target of the "
                   "regression IS a composition fraction and the standard nuisance block contains "
                   "all 31 of them. Every present cell type is run so Splatter is read against a "
                   "distribution, not in isolation: all composition fractions are somewhat technical "
                   "since total nuclei and batch shape them."),
        "bounds": ("Predictability from technical covariates does not by itself make a cell type's "
                   "importance an artifact; it makes it a candidate. The stronger evidence against a "
                   "QC reading is that the LOCO ordering is not reproduced by its abundance-preserving "
                   "control (+0.41) and is not depth-driven."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
