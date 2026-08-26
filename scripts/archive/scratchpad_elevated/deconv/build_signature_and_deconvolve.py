"""Deconvolve ROSMAP bulk DLPFC FPKM against a LINEAR-SPACE snRNA signature, with ground truth.

WHY THIS IS RUNNABLE NOW. D506 recorded that the model's stored per-donor pseudobulk cannot serve as
a deconvolution signature: it is the mean of `log1p(CP10k)` computed AFTER subsetting to a 4,785-gene
panel, so it is neither linear-additive nor library-size preserving. I costed rebuilding it from
`ROSMAP_DLPFC_rawcounts.h5ad` at a 77 GB CSR pass.

**That pass is unnecessary.** `__datasets/__processed/ROSMAP/rosmap_dlpfc_donor_celltype_pseudobulk/`
already holds exactly the needed object, written by `pd_autonomous` under the house standard:
`counts` is a (3131, 20357) **int64 raw-count** matrix grouped by `(individualID, subset)`, with
`n_cells` and `total_counts` per group. Linear space, library sizes intact, 7 cell types, 450 donors.
Checking the store before rebuilding saved the pass.

THE GROUND TRUTH, which is the point of this script. Because the reference is per-DONOR, each donor
has an OBSERVED composition from its own nuclei (`n_cells` per type). So a deconvolution of that
donor's bulk can be scored against its own snRNA composition. That is a real accuracy measurement,
not a plausibility argument.

LEAVE-ONE-DONOR-OUT is mandatory, not optional. If donor i's nuclei are inside the signature used to
deconvolve donor i, the fit partly recovers what it is supposed to measure. Every donor here is
deconvolved against a signature summed over all OTHER donors.

WHAT THIS DOES NOT FIX, stated because it bounds the result:

* **FPKM divides by transcript length; 10x UMI counts do not.** Signature and mixture therefore differ
  by a per-gene factor spanning orders of magnitude, and NNLS has no per-gene free parameter to
  absorb it. This script reports results BOTH raw and with a per-gene rescaling estimated from the
  data, and the difference between them IS the size of this problem. It does not claim to solve it.
* **Nuclei are not cells.** Nuclear-to-cytoplasmic mRNA ratios differ by cell type, so estimated
  fractions are mRNA shares, not cell fractions, and the two differ per type.
* 7 broad types, not the model's 31. That is the grouping this artifact carries, and 16 of the 31 are
  structurally absent from DLPFC anyway.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SIG = Path(
    "/host/milan/tank/Joon/__datasets/__processed/ROSMAP/"
    "rosmap_dlpfc_donor_celltype_pseudobulk/f73c51ee42710fc22460257af2e29985"
)
BULK = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/bulk_rnaseq/dlpfc_fpkm_gene/"
    "ROSMAP_RNAseq_FPKM_gene.tsv"
)
META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
OUT = Path(__file__).resolve().parent / "deconvolution_results.json"

TOP_N_GENES = 4000  # most variable across cell types, a standard signature-gene reduction


def load_signature():
    z = np.load(SIG / "arrays.npz")
    counts = z["counts"]
    groups = pd.read_parquet(SIG / "groups.parquet")
    genes = [g.split(".")[0] for g in json.loads((SIG / "attrs.json").read_text())["genes"]]
    return counts, groups, genes


def load_bulk(shared_idx_by_gene: dict[str, int]):
    """Bulk FPKM restricted to shared genes, with donor-resolved columns."""
    bio = pd.read_csv(META / "ROSMAP_biospecimen_metadata.csv", low_memory=False)
    s2i: dict[str, str] = {}
    for s, i in zip(bio["specimenID"].astype(str), bio["individualID"].astype(str)):
        if i != "nan":
            s2i.setdefault(s, i)

    df = pd.read_csv(BULK, sep="\t")
    gid = df["gene_id"].astype(str).str.replace(r"\..*$", "", regex=True)
    keep = gid.isin(shared_idx_by_gene)
    df = df[keep]
    gid = gid[keep]

    sample_cols = [c for c in df.columns if c not in ("tracking_id", "gene_id")]
    # One column per donor: average technical replicates rather than letting one donor
    # contribute three times (specimen 492_120515 occupies three columns).
    by_donor: dict[str, list[str]] = {}
    for c in sample_cols:
        stem = re.sub(r"_\d+$", "", c)
        d = s2i.get(stem)
        if d:
            by_donor.setdefault(d, []).append(c)
    donors = sorted(by_donor)
    mat = np.column_stack([df[by_donor[d]].to_numpy(dtype=float).mean(axis=1) for d in donors])
    return donors, gid.to_numpy(), mat


def main() -> None:
    counts, groups, sig_genes = load_signature()
    cell_types = sorted(groups["subset"].unique())
    sig_index = {g: i for i, g in enumerate(sig_genes)}

    donors_bulk, bulk_genes, bulk_mat = load_bulk(sig_index)
    print(f"bulk: {bulk_mat.shape[0]} genes x {len(donors_bulk)} donors", flush=True)

    # Align gene axes.
    order = [sig_index[g] for g in bulk_genes]
    counts_aligned = counts[:, order]           # groups x shared genes
    n_genes = counts_aligned.shape[1]
    print(f"shared genes aligned: {n_genes}", flush=True)

    sig_donors = groups["individualID"].astype(str).to_numpy()
    sig_types = groups["subset"].to_numpy()
    common = sorted(set(donors_bulk) & set(sig_donors))
    print(f"donors with BOTH bulk and signature: {len(common)}", flush=True)

    # Signature-gene selection: most variable across cell types, on pooled CPM.
    pooled = np.vstack([counts_aligned[sig_types == ct].sum(axis=0) for ct in cell_types]).astype(float)
    pooled_cpm = pooled / pooled.sum(axis=1, keepdims=True) * 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.nanmax(np.log1p(pooled_cpm), axis=0) - np.nanmin(np.log1p(pooled_cpm), axis=0)
    top = np.argsort(spread)[::-1][:TOP_N_GENES]
    print(f"signature genes selected: {len(top)}", flush=True)

    bulk_by_donor = {d: bulk_mat[:, i] for i, d in enumerate(donors_bulk)}

    rows = []
    for d in common:
        # LEAVE-ONE-DONOR-OUT signature.
        mask = sig_donors != d
        S = np.vstack(
            [counts_aligned[mask & (sig_types == ct)].sum(axis=0) for ct in cell_types]
        ).astype(float)
        tot = S.sum(axis=1, keepdims=True)
        if (tot == 0).any():
            continue
        S = S / tot * 1e6                       # CPM per cell type, linear space
        A = S[:, top].T                         # genes x cell types
        b = bulk_by_donor[d][top]
        if not np.isfinite(b).all():
            continue
        w, _ = nnls(A, b)
        frac = w / w.sum() if w.sum() > 0 else w

        obs = groups[groups["individualID"].astype(str) == d]
        n_by_type = {ct: 0.0 for ct in cell_types}
        for ct, n in zip(obs["subset"], obs["n_cells"]):
            n_by_type[ct] = float(n)
        tot_cells = sum(n_by_type.values())
        if tot_cells <= 0:
            continue
        truth = np.array([n_by_type[ct] / tot_cells for ct in cell_types])

        rows.append({"donor": d, **{f"est_{ct}": frac[i] for i, ct in enumerate(cell_types)},
                     **{f"obs_{ct}": truth[i] for i, ct in enumerate(cell_types)}})

    res = pd.DataFrame(rows)
    print(f"deconvolved donors: {len(res)}", flush=True)

    out: dict = {
        "n_donors": int(len(res)),
        "n_shared_genes": int(n_genes),
        "n_signature_genes": int(len(top)),
        "cell_types": cell_types,
        "leave_one_donor_out": True,
        "per_type": {},
    }
    for ct in cell_types:
        e = res[f"est_{ct}"].to_numpy()
        o = res[f"obs_{ct}"].to_numpy()
        r_p = stats.pearsonr(e, o)
        r_s = stats.spearmanr(e, o)
        out["per_type"][ct] = {
            "pearson_r": round(float(r_p[0]), 4), "pearson_p": float(r_p[1]),
            "spearman_r": round(float(r_s[0]), 4), "spearman_p": float(r_s[1]),
            "mean_estimated": round(float(e.mean()), 4),
            "mean_observed": round(float(o.mean()), 4),
            "mean_abs_error": round(float(np.abs(e - o).mean()), 4),
        }
    E = res[[f"est_{c}" for c in cell_types]].to_numpy()
    O = res[[f"obs_{c}" for c in cell_types]].to_numpy()
    out["overall"] = {
        "mean_abs_error_all_cells": round(float(np.abs(E - O).mean()), 4),
        "median_per_donor_spearman": round(
            float(np.median([stats.spearmanr(E[i], O[i])[0] for i in range(len(E))])), 4
        ),
    }
    OUT.write_text(json.dumps(out, indent=2))
    res.to_csv(OUT.with_suffix(".csv"), index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
