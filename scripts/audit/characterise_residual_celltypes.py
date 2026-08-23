"""What ARE the Splatter and Miscellaneous cells, biologically?

WHY THIS IS NEEDED FOR A MANUSCRIPT. Two of the labels in the reproducible LOCO ordering are ABC/Siletti
bookkeeping categories, not biological names. "The model relies on Miscellaneous" is not a sentence that
can appear in a paper. Three independent readings are assembled here, and they are independent in the
sense that matters: one is another consortium's annotation of the same cells, one is the taxonomy's own
finer level, and one is expression, which owes nothing to either label system.

  1. **ROSMAP's `state`**, the finest level of the source annotation, joined on cell barcode. `class`
     and `subset` already showed Splatter is 86 percent Inhibitory and Miscellaneous is CUX2+ plus
     microglia; `state` says WHICH inhibitory and WHICH excitatory.
  2. **ABC subcluster composition**, which shows whether a label is one thing or a bag of things.
  3. **MARKER ENRICHMENT from the deployed expression matrix**: for each label, the genes whose mean
     pseudobulk is most elevated against the average across the other 30 cell types. This is the only
     reading that does not inherit a label from anybody, so it is the one that can contradict the other
     two.

COVERAGE IS UNEVEN AND BOUNDS READING 1. Only the DLPFC component of the merged object retains ROSMAP's
annotation (1,649,672 of 3,913,067 cells), and Splatter joins only 912 of its 18,627 cells. Readings 2
and 3 use all cells and do not carry that limit.
"""

from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
MERGED = ROOT / "data/snRNAseq/adata_ROSMAP_merged.h5ad"
SOURCE = Path("/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC.h5ad")
OUT = ROOT / "outputs/canonical/interpretability/residual_celltype_characterisation.json"
TARGETS = ("Splatter", "Miscellaneous", "Fibroblast", "LAMP5-LHX6 and Chandelier")
TOPK = 15


def cat(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        codes = g["codes"][:]
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
        return np.array(cats, dtype=object)[codes]
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)


def main() -> int:
    out: dict = {"targets": list(TARGETS), "readings": {}}

    m = h5py.File(MERGED, "r")
    sup, sub, midx = cat(m, "supercluster_name"), cat(m, "subcluster_name"), cat(m, "_index")
    s = h5py.File(SOURCE, "r")
    sidx, sstate, ssub = cat(s, "_index"), cat(s, "state"), cat(s, "subset")
    lut_state = dict(zip(sidx, sstate))
    lut_sub = dict(zip(sidx, ssub))
    hit = np.array([b in lut_state for b in midx])
    print(f"merged {len(sup):,} cells; ROSMAP annotation joins {hit.sum():,} ({100*hit.mean():.1f}%)")

    for t in TARGETS:
        sel = sup == t
        j = sel & hit
        rec: dict = {"n_cells_merged": int(sel.sum()),
                     "n_cells_joined": int(j.sum()),
                     "join_coverage": float(j.sum() / sel.sum()) if sel.sum() else 0.0}
        subs = collections.Counter(sub[sel])
        rec["n_abc_subclusters"] = len(subs)
        rec["largest_abc_subcluster_share"] = float(subs.most_common(1)[0][1] / sel.sum()) if sel.sum() else 0.0
        rec["top_abc_subclusters"] = [{"name": k, "n": int(v), "share": float(v / sel.sum())}
                                      for k, v in subs.most_common(6)]
        if j.sum():
            st = collections.Counter(lut_state[b] for b in midx[j])
            rec["rosmap_state"] = [{"state": k, "n": int(v), "share": float(v / j.sum())}
                                   for k, v in st.most_common(10)]
            sb = collections.Counter(lut_sub[b] for b in midx[j])
            rec["rosmap_subset"] = [{"subset": k, "n": int(v), "share": float(v / j.sum())}
                                    for k, v in sb.most_common(5)]
        out["readings"][t] = rec
        print(f"\n=== {t}: {sel.sum():,} cells, {j.sum():,} joined "
              f"({100*rec['join_coverage']:.1f}%), {len(subs)} ABC subclusters, "
              f"largest {100*rec['largest_abc_subcluster_share']:.1f}% ===")
        if j.sum():
            print("  ROSMAP state (finest level):")
            for e in rec["rosmap_state"][:8]:
                print(f"    {e['n']:>7,}  {100*e['share']:5.1f}%   {e['state']}")

    # READING 3: marker enrichment from the deployed matrix, owing nothing to either label system.
    genes = [str(g) for g in np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True)]
    one = torch.load(sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))[0],
                     map_location="cpu", weights_only=False)
    cts = [str(c) for c in one["cell_type_order"]]
    X = np.stack([torch.load(f, map_location="cpu", weights_only=False)["pseudobulk"].numpy()
                  for f in sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))])
    M = X.mean(0)                                   # [n_ct, n_genes]
    print(f"\nexpression matrix for markers: {M.shape}")
    for t in TARGETS:
        if t not in cts:
            continue
        k = cts.index(t)
        others = np.delete(M, k, axis=0).mean(0)
        # enrichment against the average of the other cell types, on the log1p(CP10k) scale the
        # pseudobulk already uses, so this is a difference of logs rather than a ratio of counts
        d = M[k] - others
        top = np.argsort(-d)[:TOPK]
        out["readings"][t]["marker_enrichment"] = [
            {"gene": genes[i], "delta_log_expression": float(d[i]),
             "mean_in_type": float(M[k][i]), "mean_in_others": float(others[i])} for i in top]
        print(f"\n=== {t}: genes most enriched vs the mean of the other 30 cell types ===")
        print("   " + ", ".join(genes[i] for i in top))

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
