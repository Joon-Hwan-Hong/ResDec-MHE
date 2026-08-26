"""Does RNA quality explain the target, the model's output, or its use of the sparse cell types?

WHY. The 92-column nuisance block that cleared the model of tracking tissue quality (D633) has no RNA
integrity column, because the only RIN on disk belongs to the BULK polyA assay keyed on specimenID, not
to these single-nucleus libraries. That is a real hole and a reviewer will name it.

**THE STANDARD SINGLE-NUCLEUS PROXY IS COMPUTABLE FROM WHAT WE ALREADY HAVE.** Mitochondrial transcript
fraction is the canonical per-sample quality axis in single-cell work: ambient RNA, stressed or dying
cells and poor dissociation all raise it. The deployed panel carries 12 MT- genes. Ribosomal share is
carried alongside as a second, partly independent quality axis, though the panel holds only 4 RPL/RPS
genes so it is weak by construction and is reported with that count attached.

THE SCALE MATTERS AND IS HANDLED. `pseudobulk` is log1p(CP10k), so summing it does not give a fraction.
Values are expm1'd back to a CP10k-like scale before the share is taken.

THREE QUESTIONS, in the order that decides whether the hole matters:
  1. Does quality reach the TARGET? If not, it cannot be earning the model's R2, which is the same
     logic the original nuisance analysis used.
  2. Does it reach the model's OUTPUT?
  3. Does adding it to the technical block change the verdict on the sparse cell types, whose per-donor
     response is the interpretability headline?

NO GPU. Predictions are cached; the pseudobulk is on disk.
"""

from __future__ import annotations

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
PRED = ROOT / "outputs/canonical/interpretability/loco_rank_stability_predictions.npz"
NESTED = ROOT / "outputs/audit_nested_v2/seed42"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
BATCH_CACHE = ROOT / "outputs/canonical/interpretability/_snrna_library_batch.csv"
OUT = ROOT / "outputs/canonical/interpretability/rna_quality_nuisance.json"
SEED = 0
ALPHAS = np.logspace(-2, 6, 24)
FOCUS = ("Splatter", "Vascular", "Miscellaneous", "LAMP5-LHX6 and Chandelier", "Fibroblast")


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def cv_r2(X, y, rng, n_perm=60):
    cv = KFold(5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    for tr, te in cv.split(X):
        oof[te] = RidgeCV(alphas=ALPHAS).fit(X[tr], y[tr]).predict(X[te])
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
    genes = [str(g) for g in np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True)]
    mt = np.array([i for i, g in enumerate(genes) if g.startswith("MT-")])
    rb = np.array([i for i, g in enumerate(genes) if g.startswith(("RPL", "RPS"))])
    print(f"panel {len(genes)} genes: {len(mt)} mitochondrial, {len(rb)} ribosomal", flush=True)

    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    index = {v: k for k, v in names.items()}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]

    z = np.load(PRED, allow_pickle=True)
    folds = {int(k): z[k].item() for k in z.files}
    sids = [s for f in sorted(folds) for s in folds[f]["sids"]]
    y = np.concatenate([folds[f]["y"] for f in sorted(folds)])
    canon = np.concatenate([folds[f]["canon"] for f in sorted(folds)])
    occ = np.concatenate([folds[f]["occ"] for f in sorted(folds)], axis=1)

    ids, pred = [], []
    for k in range(5):
        p = np.load(NESTED / f"fold{k}/val_predictions_best.npz", allow_pickle=True)
        ids += [str(s) for s in p["subject_ids"]]
        pred += [float(v) for v in p["predictions"]]
    pmap = dict(zip(ids, pred))

    rows, keep = [], []
    for i, sid in enumerate(sids):
        f = ROOT / f"data/precomputed/{sid}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        # back to a CP10k-like scale: pseudobulk is log1p(CP10k), so a sum of logs is not a share
        lin = np.expm1(d["pseudobulk"].numpy().astype(np.float64))
        lin[lin < 0] = 0.0
        cc = d["cell_counts"].numpy().astype(float)
        tot_expr = lin.sum()
        if tot_expr <= 0 or cc.sum() <= 0:
            continue
        rows.append({
            "sid": sid, "i": i,
            "mito_frac": float(lin[:, mt].sum() / tot_expr) if mt.size else np.nan,
            "ribo_frac": float(lin[:, rb].sum() / tot_expr) if rb.size else np.nan,
            "total_cells": float(cc.sum()), "total_expr": float(tot_expr)})
        keep.append(i)
    df = pd.DataFrame(rows)
    ki = np.array(keep)
    print(f"per-donor quality computed for {len(df)} donors", flush=True)
    print(f"  mito fraction: median {df.mito_frac.median():.4f}, "
          f"IQR [{df.mito_frac.quantile(.25):.4f}, {df.mito_frac.quantile(.75):.4f}], "
          f"max {df.mito_frac.max():.4f}")
    print(f"  ribo fraction: median {df.ribo_frac.median():.5f} (only {len(rb)} genes, weak by "
          f"construction)\n")

    out: dict = {"n_donors": int(len(df)), "n_mito_genes": int(mt.size),
                 "n_ribo_genes": int(rb.size),
                 "mito_frac_quartiles": [float(df.mito_frac.quantile(q)) for q in (.25, .5, .75)]}

    # ---- Q1 and Q2: does quality reach the target, or the model's output? ----
    tgt = y[ki]
    mdl = np.array([pmap.get(s, np.nan) for s in df.sid])
    ok = np.isfinite(mdl)
    print("=== does RNA quality reach the target or the model's output? ===")
    q12 = {}
    for nm, v in (("mito_frac", df.mito_frac.to_numpy()), ("ribo_frac", df.ribo_frac.to_numpy())):
        a = stats.spearmanr(v, tgt)
        b = stats.spearmanr(v[ok], mdl[ok])
        q12[nm] = {"vs_target": {"rho": float(a.statistic), "p": float(a.pvalue), "n": int(len(tgt))},
                   "vs_prediction": {"rho": float(b.statistic), "p": float(b.pvalue),
                                     "n": int(ok.sum())}}
        print(f"  {nm:<11} vs TARGET rho {a.statistic:+.4f} (p {a.pvalue:.4g})   "
              f"vs PREDICTION rho {b.statistic:+.4f} (p {b.pvalue:.4g})")
    det = 0.123
    print(f"  detectable |rho| at n={len(tgt)}, 80% power: about {det:.3f}\n")
    out["quality_vs_target_and_prediction"] = q12

    # ---- Q3: does adding quality to the technical block change the sparse-cell-type verdict? ----
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    pmi = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")["pmi"]
    bt = pd.read_csv(BATCH_CACHE).set_index("individualID") if BATCH_CACHE.exists() else None

    base = [df.total_cells.to_numpy(), np.log1p(df.total_cells.to_numpy()), df.total_expr.to_numpy()]
    T = np.column_stack(base)
    pv = pd.to_numeric(pd.Series([pmi.get(s, np.nan) for s in df.sid]), errors="coerce")
    T = np.column_stack([T, pv.fillna(pv.median()).to_numpy(float).reshape(-1, 1)])
    if bt is not None:
        modal = pd.Series([bt["libraryBatch"].get(s, None) for s in df.sid])
        nbat = pd.to_numeric(pd.Series([bt["n_batches"].get(s, np.nan) for s in df.sid]),
                             errors="coerce")
        dm = pd.get_dummies(modal.fillna("__missing__"), prefix="batch", dtype=float)
        cols = [c for c in dm.columns if dm[c].sum() >= 5]
        T = np.column_stack([T, nbat.fillna(nbat.median()).to_numpy(float).reshape(-1, 1),
                             dm[cols].to_numpy(float) if cols else np.zeros((len(df), 0))])

    def std(M):
        return (M - M.mean(0)) / np.where(M.std(0) == 0, 1.0, M.std(0))

    T_base = std(T)
    T_qual = std(np.column_stack([T, df.mito_frac.to_numpy(), df.ribo_frac.to_numpy()]))
    print(f"technical block: {T_base.shape[1]} columns; with quality added: {T_qual.shape[1]}\n")

    # ---- the load-bearing one: does adding quality overturn D633's block-level verdict? ----
    #
    # D633 cleared the model with TARGET ~ nuisance at CV R2 -0.0013 (below its permutation 95th) and
    # PREDICTION ~ nuisance at +0.0696. Neither block contained a quality column. A single mito column
    # reaching the target at rho -0.14 does not by itself overturn that, because the block already
    # holds 61 correlated columns; the question is whether the BLOCK's explanatory power moves.
    print("=== BLOCK LEVEL: does adding quality change what nuisance explains? ===")
    blk = {}
    for nm, vec, mask in (("target", tgt, np.ones(len(tgt), bool)),
                          ("prediction", mdl, ok)):
        a, pa = cv_r2(T_base[mask], vec[mask], rng)
        b, pb = cv_r2(T_qual[mask], vec[mask], rng)
        blk[nm] = {"cv_r2_technical": a, "perm_95th_technical": pa,
                   "cv_r2_technical_plus_quality": b, "perm_95th_with_quality": pb,
                   "exceeds_perm95_base": bool(a > pa), "exceeds_perm95_with_quality": bool(b > pb),
                   "delta": b - a, "n": int(mask.sum())}
        print(f"  {nm:<11} ~ technical      CV R2 {a:>+8.4f}  (perm95 {pa:+.4f})")
        print(f"  {nm:<11} ~ technical+qual CV R2 {b:>+8.4f}  (perm95 {pb:+.4f})   "
              f"change {b - a:+.4f}")
    out["block_level_with_quality"] = blk
    print()

    print("=== the model's USE of each sparse row, against technical WITHOUT and WITH quality ===")
    print(f"{'cell type':<30}{'CV R2 base':>12}{'CV R2 +qual':>13}{'perm95':>9}{'rho vs mito':>13}")
    q3 = {}
    for ct in FOCUS:
        c = index[ct]
        delta = (canon - occ[c])[ki]
        if delta.std() == 0:
            continue
        a, p95 = cv_r2(T_base, delta, rng)
        b, _ = cv_r2(T_qual, delta, rng)
        rm = stats.spearmanr(np.abs(delta), df.mito_frac.to_numpy())
        q3[ct] = {"cv_r2_technical": a, "cv_r2_technical_plus_quality": b, "perm_95th": p95,
                  "exceeds_perm95_with_quality": bool(b > p95),
                  "spearman_absdelta_vs_mito": float(rm.statistic), "p": float(rm.pvalue)}
        print(f"{ct[:29]:<30}{a:>+12.4f}{b:>+13.4f}{p95:>+9.4f}{rm.statistic:>+13.4f}")
    out["delta_vs_technical_with_quality"] = q3

    # and the abundance side, same question
    print(f"\n=== per-donor FRACTION of each sparse type vs mito ===")
    q4 = {}
    for ct in FOCUS:
        c = index[ct]
        fr = np.array([torch.load(ROOT / f"data/precomputed/{s}.pt", map_location="cpu",
                                  weights_only=False)["cell_counts"].numpy()[c] for s in df.sid],
                      dtype=float) / df.total_cells.to_numpy()
        rm = stats.spearmanr(fr, df.mito_frac.to_numpy())
        q4[ct] = {"spearman_fraction_vs_mito": float(rm.statistic), "p": float(rm.pvalue)}
        print(f"  {ct:<30} rho {rm.statistic:+.4f} (p {rm.pvalue:.4g})")
    out["fraction_vs_mito"] = q4

    out["bounds"] = (
        "Mitochondrial fraction is a PROXY for RNA quality, not RIN. It is the standard single-nucleus "
        "quality axis but it also carries real biology, since neurons are mitochondria-rich, so a "
        "correlation with a neuronal cell type's abundance is not by itself evidence of a quality "
        "artifact. The ribosomal share rests on only 4 RPL/RPS genes in this panel and is weak by "
        "construction. Both are computed from the 4,785-gene deployed panel, not the full "
        "transcriptome, so they are panel-relative shares.")
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
