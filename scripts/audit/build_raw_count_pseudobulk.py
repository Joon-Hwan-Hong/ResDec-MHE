"""Build the raw-count pseudobulk DESeq2 needs, which the deployed cache does not contain.

WHY. The Methods says the differential-expression comparison ran "by DESeq2 through pydeseq2 on
counts". It did not. `outputs/canonical/interpretability/de_resilient_vs_vulnerable_deseq2/
provenance.json` records `input_scale = log1p`, and `src/analysis/de_resilience.py:245` rounds
whatever it is handed to integers before pydeseq2 sees it. So the negative-binomial model was fitted
on rounded log-normalised values, whose support is roughly {0..6}. The reported null from that arm,
a smallest adjusted p of 0.2150 over 71,733 fitted tests, cannot be read as evidence that no single
gene separates the groups, because the input could not carry that evidence.

`--input-scale counts` does not fix it. That flag only selects the log2 fold-change formula; the
matrix always comes from `load_pseudobulk_matrix`, which reads the deployed `pseudobulk` field, and
that field is mean(log1p(CP10k)).

WHAT THIS BUILDS. The standard pseudobulk for DESeq2: the SUM of raw integer counts per donor and
cell type, over the same 4,785-gene panel, so DESeq2's own size-factor normalisation has real
library sizes to work with.

WHERE THE COUNTS COME FROM, and this is why the rebuild is cheap rather than a re-derivation.
`src/data/preprocessing.py:501` subsets to the final panel, `:515` stores `adata.raw = adata.copy()`
BEFORE normalising, and `:517-518` then normalises and logs. So `raw/X` inside
`adata_ROSMAP_preprocessed.h5ad` is already the raw counts over exactly the deployed panel.
Verified before writing this: 2,991,183,681 nonzeros, float32, integer-valued, min 1 max 154, over
4,785 genes, with `obs/ROSMAP_IndividualID` and `obs/supercluster_name` both categorical over
3,913,067 nuclei.

OUTPUT SHAPE MATCHES THE DEPLOYED CACHE ON PURPOSE. Per-donor `.pt` files carrying `pseudobulk`
(31, 4785) int64 counts, `cell_type_mask` and `cell_counts`, so the existing DE runner can be
pointed at this directory with `--precomputed-dir` and every other decision it makes, the residual
quartile split included, stays exactly as it was. Only the matrix changes.

THE CELL-TYPE AXIS IS REMAPPED, NOT ASSUMED. `supercluster_name`'s 31 categories are in the h5ad's
own alphabetical order, which is not `CELL_TYPE_ORDER`. Writing rows in the file's order would
silently transpose every cell type. The mapping is built by name and asserted to cover all 31.

RUN: .venv/bin/python scripts/audit/build_raw_count_pseudobulk.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

H5 = ROOT / "data/snRNAseq/adata_ROSMAP_preprocessed.h5ad"
OUT = ROOT / "data/precomputed_rawcounts"
PANEL = ROOT / "data/precomputed/gene_names.npy"
# bincount, not np.add.at: verified on a 247M-nonzero slice at 0.5 s against add.at's minutes,
# and checked exact against a direct per-nucleus accumulation for one donor and cell type.
ROWS_PER_CHUNK = 300_000


def _cats(g) -> list[str]:
    return [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n_ct, t0 = len(CELL_TYPE_ORDER), time.time()

    with h5py.File(H5, "r") as f:
        donors = _cats(f["obs/ROSMAP_IndividualID"])
        donor_codes = f["obs/ROSMAP_IndividualID/codes"][:]
        ct_names = _cats(f["obs/supercluster_name"])
        ct_codes_raw = f["obs/supercluster_name/codes"][:]

        missing = [c for c in ct_names if c not in CELL_TYPE_ORDER]
        if missing:
            raise RuntimeError(f"supercluster names absent from CELL_TYPE_ORDER: {missing}")
        remap = np.array([CELL_TYPE_ORDER.index(c) for c in ct_names], dtype=np.int64)
        ct_codes = remap[ct_codes_raw]

        n_genes = f["raw/var/_index"].shape[0]
        panel = list(np.load(PANEL, allow_pickle=True))
        if n_genes != len(panel):
            raise RuntimeError(f"raw h5ad has {n_genes} genes, the panel has {len(panel)}")

        n_donor = len(donors)
        # float64 holds exact integers to 2**53; the largest cell here is far below that.
        sums = np.zeros(n_donor * n_ct * n_genes, dtype=np.float64)
        counts = np.zeros((n_donor, n_ct), dtype=np.int64)
        np.add.at(counts, (donor_codes.astype(np.int64), ct_codes), 1)

        X = f["raw/X"]
        indptr, data, indices = X["indptr"], X["data"], X["indices"]
        n_rows = indptr.shape[0] - 1
        print(f"  streaming {n_rows:,} nuclei over {n_genes:,} genes into "
              f"({n_donor}, {n_ct}, {n_genes}) int64", flush=True)

        for start in range(0, n_rows, ROWS_PER_CHUNK):
            stop = min(start + ROWS_PER_CHUNK, n_rows)
            lo, hi = int(indptr[start]), int(indptr[stop])
            if hi == lo:
                continue
            d = data[lo:hi]
            j = indices[lo:hi]
            ptr = indptr[start:stop + 1] - lo
            row_of = np.repeat(np.arange(start, stop), np.diff(ptr))
            flat = (donor_codes[row_of].astype(np.int64) * n_ct + ct_codes[row_of]) * n_genes + j
            sums += np.bincount(flat, weights=np.rint(d), minlength=sums.size)
            if (start // ROWS_PER_CHUNK) % 20 == 0:
                el = time.time() - t0
                print(f"    {stop:,}/{n_rows:,} nuclei  {el/60:.1f} min elapsed", flush=True)

    sums = sums.reshape(n_donor, n_ct, n_genes)
    if not np.allclose(sums, np.rint(sums)):
        raise RuntimeError("accumulated values are not integral; the source was not raw counts")
    sums = sums.astype(np.int64)

    written = 0
    for i, sid in enumerate(donors):
        if sid == "NA" or counts[i].sum() == 0:
            continue
        torch.save({
            "pseudobulk": torch.from_numpy(sums[i]).to(torch.int64),
            "cell_type_mask": torch.from_numpy(counts[i] > 0),
            "cell_counts": torch.from_numpy(counts[i]),
            "cell_type_order": list(CELL_TYPE_ORDER),
        }, OUT / f"{sid}.pt")
        written += 1

    manifest = {
        "estimand": "Sum of raw integer counts per donor and cell type over the deployed "
                    "4,785-gene panel, the input DESeq2's negative-binomial model requires.",
        "source": str(H5.relative_to(ROOT)),
        "source_field": "raw/X, stored by preprocessing.py:515 before normalisation and after the "
                        "panel subset at :501",
        "n_donors_written": written,
        "n_cell_types": n_ct,
        "n_genes": n_genes,
        "n_nuclei": int(n_rows),
        "total_counts": int(sums.sum()),
        "cell_type_axis": "CELL_TYPE_ORDER, remapped by name from the h5ad's alphabetical "
                          "supercluster categories",
        "why": "the deployed cache holds mean(log1p(CP10k)); the DESeq2 arm was fitted on that "
               "rounded to integers, which its provenance records as input_scale=log1p",
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    np.save(OUT / "gene_names.npy", np.array(panel, dtype=object), allow_pickle=True)
    print(f"[WROTE] {written} donors to {OUT.relative_to(ROOT)}")
    print(f"  total counts {sums.sum():,}   nuclei {n_rows:,}   "
          f"{manifest['elapsed_min']} min")


if __name__ == "__main__":
    main()
