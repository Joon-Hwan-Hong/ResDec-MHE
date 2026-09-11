"""Does a cell type's EXPRESSION ROW carry technical signal, as distinct from the model's use of it?

WHY THIS IS A DIFFERENT QUESTION FROM THE ONE ALREADY ANSWERED. D672 and `rna_quality_nuisance.py`
established that the model's USE of the sparse rows is not technical: Splatter's per-donor occlusion
delta against the technical block sits at CV R2 -0.0030, below its own permutation 95th. And
`rna_quality_nuisance.json` shows Splatter's per-donor cell FRACTION does track mitochondrial fraction
(Spearman +0.1671, p 1.4e-4). Neither of those is the row. **This asks whether the 4,785-gene pseudobulk
profile itself is predictable from library size, post-mortem interval, batch and RNA quality.**

**IT IS MEANINGLESS FOR ONE CELL TYPE ALONE, so every present cell type is run.** A sparse row is built
from fewer cells and is therefore noisier by construction, and noise is more technical-looking, so a
number for Splatter without the other fifteen beside it cannot be read. The reportable object is the
TABLE plus the correlation between what technical explains and how abundant the cell type is.

TWO ESTIMANDS, because a row is not a scalar and picking one silently would be criterion-shopping:
  * **pc1**: CV R2 of the technical block predicting the row's leading principal component, the single
    dominant axis of between-donor variation in that cell type's profile.
  * **top-k subspace**: the variance-weighted mean of that CV R2 over the leading K components, which
    describes the row rather than its loudest axis.
Both carry a permutation null built by shuffling the donor labels of the target, matching the null used
throughout the nuisance work.

**BOUNDS THIS CANNOT ESCAPE.** The technical block holds no RIN for these libraries (there is none on
disk for single-nucleus), so mitochondrial and ribosomal share stand in for quality and both carry real
biology: neurons are mitochondria-rich. A neuronal row tracking mito share is therefore not by itself an
artifact. And PCA is fitted on all donors before the cross-validated fit, so the subspace is chosen with
the scored donors visible; that inflates both the observed value and its permutation null equally, which
is why the null is computed inside the same subspace rather than assumed to be zero.

NO GPU. Reads the pseudobulk tensors and the cached metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
BATCH_CACHE = ROOT / "outputs/canonical/interpretability/_snrna_library_batch.csv"
OUT = ROOT / "outputs/canonical/interpretability/celltype_row_vs_technical.json"
SEED = 0
ALPHAS = np.logspace(-2, 6, 24)


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def cv_r2(X, y, rng, n_perm) -> tuple[float, float]:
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


def _std(M):
    return (M - M.mean(0)) / np.where(M.std(0) == 0, 1.0, M.std(0))


def build_biology(sids):
    """Age, sex and education: donor attributes carrying no library or batch information.

    THE DISCRIMINATOR. A row with a median of 2 cells per donor could be unpredictable by the technical
    block because it is clean, or because it is sampling noise that nothing predicts. Those readings
    differ on whether a BIOLOGICAL block reaches it.
    """
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")
    cols = []
    for name in ("age_death", "msex", "educ"):
        if name not in md.columns:
            continue
        v = pd.to_numeric(pd.Series([md[name].get(s, np.nan) for s in sids]), errors="coerce")
        cols.append(v.fillna(v.median()).to_numpy(float))
    if not cols:
        raise SystemExit("no biology columns found in metadata; the discriminator cannot be built.")
    return _std(np.column_stack(cols)), len(cols)


def build_technical(sids, total_cells, total_expr, mito, ribo):
    """The same block `rna_quality_nuisance.py` uses, with quality included."""
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    pmi = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")["pmi"]

    T = np.column_stack([total_cells, np.log1p(total_cells), total_expr])
    pv = pd.to_numeric(pd.Series([pmi.get(s, np.nan) for s in sids]), errors="coerce")
    T = np.column_stack([T, pv.fillna(pv.median()).to_numpy(float).reshape(-1, 1)])
    if BATCH_CACHE.exists():
        bt = pd.read_csv(BATCH_CACHE).set_index("individualID")
        modal = pd.Series([bt["libraryBatch"].get(s, None) for s in sids])
        nbat = pd.to_numeric(pd.Series([bt["n_batches"].get(s, np.nan) for s in sids]),
                             errors="coerce")
        dm = pd.get_dummies(modal.fillna("__missing__"), prefix="batch", dtype=float)
        cols = [c for c in dm.columns if dm[c].sum() >= 5]
        T = np.column_stack([T, nbat.fillna(nbat.median()).to_numpy(float).reshape(-1, 1),
                             dm[cols].to_numpy(float) if cols else np.zeros((len(sids), 0))])
    T = np.column_stack([T, mito, ribo])
    return _std(T)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-components", type=int, default=10,
                    help="leading PCs of each cell type's row to score (default: 10)")
    ap.add_argument("--n-perm", type=int, default=40,
                    help="permutations per component for the null (default: 40)")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    genes = [str(g) for g in np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True)]
    mt = np.array([i for i, g in enumerate(genes) if g.startswith("MT-")])
    rb = np.array([i for i, g in enumerate(genes) if g.startswith(("RPL", "RPS"))])

    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    med = {int(e["cell_type_index"]): float(e["median_cells"]) for e in cov}
    present = sorted(int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1)

    files = sorted(ROOT.glob("data/precomputed/*.pt"))
    files = [f for f in files if not f.name.startswith("gene_names")]
    print(f"panel {len(genes)} genes ({len(mt)} MT-, {len(rb)} RPL/RPS); "
          f"{len(present)} present cell types; {len(files)} donor tensors", flush=True)

    sids, rows, tc, te, mi, ri = [], [], [], [], [], []
    for n, f in enumerate(files):
        d = torch.load(f, map_location="cpu", weights_only=False)
        pb = d["pseudobulk"].numpy().astype(np.float32)
        lin = np.expm1(pb.astype(np.float64))
        lin[lin < 0] = 0.0
        tot = lin.sum()
        cc = d["cell_counts"].numpy().astype(float)
        if tot <= 0 or cc.sum() <= 0:
            continue
        sids.append(f.stem)
        rows.append(pb[present, :])
        tc.append(cc.sum()); te.append(tot)
        mi.append(lin[:, mt].sum() / tot if mt.size else np.nan)
        ri.append(lin[:, rb].sum() / tot if rb.size else np.nan)
        if (n + 1) % 100 == 0:
            print(f"  loaded {n+1}/{len(files)}", flush=True)
    X = np.stack(rows)                               # [n_donors, n_present, n_genes]
    print(f"loaded {X.shape[0]} donors, rows {X.shape[1]} x {X.shape[2]}", flush=True)

    T = build_technical(sids, np.array(tc), np.array(te), np.array(mi), np.array(ri))
    Bio, n_bio = build_biology(sids)
    print(f"technical block: {T.shape[1]} columns (library size, log size, total expression, "
          f"PMI, batch dummies, n_batches, mito share, ribo share)")
    print(f"biology block:   {n_bio} columns (age at death, sex, education)\n", flush=True)

    print(f"{'cell type':<36}{'med cells':>10}{'tech pc1':>10}{'perm95':>9}{'tech topk':>11}"
          f"{'bio pc1':>9}{'perm95':>9}{'var(pc1)':>10}")
    per_ct = {}
    for j, c in enumerate(present):
        M = X[:, j, :].astype(np.float64)
        M = M - M.mean(0)
        k = min(args.n_components, M.shape[0] - 1, M.shape[1])
        pca = PCA(n_components=k, random_state=SEED).fit(M)
        S = pca.transform(M)
        w = pca.explained_variance_ratio_
        obs, p95, bio, bio95 = [], [], [], []
        for comp in range(k):
            a, b = cv_r2(T, S[:, comp], rng, args.n_perm)
            obs.append(a); p95.append(b)
            bo, bn = cv_r2(Bio, S[:, comp], rng, args.n_perm)
            bio.append(bo); bio95.append(bn)
        obs, p95 = np.array(obs), np.array(p95)
        bio, bio95 = np.array(bio), np.array(bio95)
        wsum = w.sum()
        top = float((obs * w).sum() / wsum)
        topn = float((p95 * w).sum() / wsum)
        per_ct[names[c]] = {
            "cell_type_index": c, "median_cells": med[c],
            "pc1_cv_r2": float(obs[0]), "pc1_perm_95th": float(p95[0]),
            "pc1_exceeds_perm95": bool(obs[0] > p95[0]),
            "topk_var_weighted_cv_r2": top, "topk_var_weighted_perm_95th": topn,
            "topk_exceeds_perm95": bool(top > topn),
            "n_components": int(k), "pc1_variance_ratio": float(w[0]),
            "variance_captured_by_topk": float(wsum),
            "per_component_cv_r2": [float(v) for v in obs],
            "per_component_perm_95th": [float(v) for v in p95],
            "biology_pc1_cv_r2": float(bio[0]), "biology_pc1_perm_95th": float(bio95[0]),
            "biology_pc1_exceeds_perm95": bool(bio[0] > bio95[0]),
            "biology_topk_var_weighted_cv_r2": float((bio * w).sum() / wsum),
        }
        print(f"{names[c][:35]:<36}{med[c]:>10.0f}{obs[0]:>+10.4f}{p95[0]:>+9.4f}"
              f"{top:>+11.4f}{bio[0]:>+9.4f}{bio95[0]:>+9.4f}{w[0]:>10.3f}", flush=True)

    ks = list(per_ct)
    mc = np.array([per_ct[k]["median_cells"] for k in ks])
    v1 = np.array([per_ct[k]["pc1_cv_r2"] for k in ks])
    vt = np.array([per_ct[k]["topk_var_weighted_cv_r2"] for k in ks])
    a, b = stats.spearmanr(mc, v1), stats.spearmanr(mc, vt)
    print(f"\nabundance control, n={len(ks)} cell types:")
    print(f"  median cells vs pc1  CV R2   rho {a.statistic:+.4f} (p {a.pvalue:.4g})")
    print(f"  median cells vs top-k CV R2  rho {b.statistic:+.4f} (p {b.pvalue:.4g})")

    order1 = sorted(ks, key=lambda k: -per_ct[k]["pc1_cv_r2"])
    ordert = sorted(ks, key=lambda k: -per_ct[k]["topk_var_weighted_cv_r2"])
    sp = "Splatter"
    if sp in per_ct:
        print(f"\n  {sp}: pc1 rank {order1.index(sp)+1}/{len(ks)}, "
              f"top-k rank {ordert.index(sp)+1}/{len(ks)}")
    nb = sum(per_ct[k]["biology_pc1_exceeds_perm95"] for k in ks)
    print(f"  cell types whose PC1 the BIOLOGY block reaches: {nb}/{len(ks)}")
    if sp in per_ct:
        e = per_ct[sp]
        print(f"  {sp}: technical pc1 {e['pc1_cv_r2']:+.4f} (perm95 {e['pc1_perm_95th']:+.4f}), "
              f"biology pc1 {e['biology_pc1_cv_r2']:+.4f} "
              f"(perm95 {e['biology_pc1_perm_95th']:+.4f})")
    n_ex1 = sum(per_ct[k]["pc1_exceeds_perm95"] for k in ks)
    n_ext = sum(per_ct[k]["topk_exceeds_perm95"] for k in ks)
    print(f"  exceeding their permutation 95th: pc1 {n_ex1}/{len(ks)}, top-k {n_ext}/{len(ks)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_donors": int(X.shape[0]), "n_genes": int(X.shape[2]),
        "n_present_cell_types": len(present), "n_technical_columns": int(T.shape[1]),
        "n_components": args.n_components, "n_perm": args.n_perm,
        "per_cell_type": per_ct,
        "abundance_control": {
            "median_cells_vs_pc1": {"rho": float(a.statistic), "p": float(a.pvalue)},
            "median_cells_vs_topk": {"rho": float(b.statistic), "p": float(b.pvalue)},
            "n_cell_types": len(ks)},
        "splatter_rank": {"pc1": order1.index(sp) + 1 if sp in per_ct else None,
                          "topk": ordert.index(sp) + 1 if sp in per_ct else None,
                          "of": len(ks)},
        "n_exceeding_perm95": {"pc1": int(n_ex1), "topk": int(n_ext),
                               "biology_pc1": int(nb), "of": len(ks)},
        "estimand": ("Cross-validated R2 of a ridge predicting each cell type's own pseudobulk-row "
                     "principal components from the technical block (library size, log size, total "
                     "expression, PMI, batch dummies, n_batches, mitochondrial share, ribosomal "
                     "share). Reported for PC1 and as a variance-weighted mean over the leading K."),
        "bounds": ("There is no RIN for these single-nucleus libraries, so mitochondrial and "
                   "ribosomal share stand in for quality and both carry real biology; a neuronal row "
                   "tracking mito share is not by itself an artifact. A sparse row is built from "
                   "fewer cells and is noisier by construction, which is why the abundance control "
                   "and the full 16-row table are the reportable object rather than any single value. "
                   "PCA is fitted on all donors before the cross-validated fit, so the subspace sees "
                   "the scored donors; the permutation null is computed inside the same subspace so "
                   "both sides carry that inflation equally."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
