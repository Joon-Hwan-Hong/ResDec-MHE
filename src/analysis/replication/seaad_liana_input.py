"""SEA-AD LIANA input builder (whole-model Task 0.4).

Builds the per-region AnnData that ``scripts/data/run_liana.py`` consumes to
compute per-donor cell-cell communication edges on SEA-AD, faithfully mirroring
the deployed ROSMAP ``merge_adata.py`` recipe (verified from code, merge_adata.py
lines 229-232)::

    adata.raw = adata.copy()          # RAW COUNTS -> what LIANA reads (use_raw=True)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)                # .X = log1p(CP10k); structural parity only

So the returned AnnData has:

  * ``.raw.X``    = the region's RAW UMI counts (``layers['UMIs']``), the matrix
    ``li.mt.rank_aggregate(..., use_raw=True)`` reads. This is the LIANA-relevant
    fidelity point.
  * ``.X``        = ``log1p(CP10k)`` of those counts. LIANA does NOT read ``.X``;
    it is normalized only so the object is structurally identical to the ROSMAP
    LIANA input.
  * ``var_names`` = gene SYMBOLS (the h5ad var index). CellChatDB matches symbols.
  * ``obs`` indexed by cell_id (the h5ad ``exp_component_name`` index), carrying
    the Phase-0 re-annotation ``supercluster_name`` + ``donor_id`` joined by
    cell_id (order-independent, verified: the annotation parquet's ``cell_id`` is
    exactly ``obs/exp_component_name`` per ``reannotate_seaad.py``).

The ``li.mt.rank_aggregate`` PARAMETERS (CellChatDB / ``expr_prop=0.1`` /
``min_cells=10`` / ``n_perms=100`` / ``seed=42`` / ``use_raw=True`` /
``groupby=supercluster_name``) live in ``run_liana.py`` and are NOT touched here;
this module only prepares the input, so the SEA-AD CCC recipe is byte-identical to
the ROSMAP one.

Gene set: subset to the ROSMAP 4785-gene panel (= HVG(n_top=4000, seurat_v3) UNION
CellChatDB, i.e. the deployed model panel ``data/precomputed/gene_names.npy``).
ROSMAP's LIANA ran on this exact panel (verified: ``adata_ROSMAP_preprocessed.h5ad``
var index == ``gene_names.npy``, gene symbols, and all 4785 are present in every
SEA-AD region), and LIANA's aggregate ranking (``magnitude_rank``) is NOT
gene-set-invariant -- empirically it shifts with the gene set -- so matching the
ROSMAP panel is a FAITHFULNESS requirement, not a convenience. (An earlier
full-36601-gene build both deviated from ROSMAP and OOM'd on the big regions when
LIANA densified the expression matrix.)

Memory: the raw UMIs are read straight from ``layers['UMIs']`` via h5py (the
normalized source ``X`` is never loaded, which would double the peak on the big
regions), cast to float32 during the read (raw counts are exact integers in
float32). The full 36601-gene CSR is read transiently, then immediately subset to
the 4785-gene panel, so the PERSISTED AnnData plus its ``.raw`` copy are
panel-width; the largest region, DFC (~1.36M cells), keeps its transient read
peak but hands a ~7.7x-narrower object to LIANA (which is where the earlier
full-width build OOM'd when LIANA densified per cell-type group). Run one region
per invocation on a large-RAM host.

BUILD-ONLY: the real per-region LIANA run is heavy (multi-hour) and is launched
separately by ``scripts/resdec_mhe/whole_model/run_liana_10region.sh``.
"""
from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
    DEFAULT_PANEL,
    REGION_INPUTS,
    TARGET_SUM,
    _read_index,
    resolve_panel_columns,
)

logger = logging.getLogger("seaad_liana_input")


def _read_umis_and_axes(h5ad_path: Path):
    """Read ``layers['UMIs']`` (raw counts) + obs/var indices via h5py.

    Returns ``(counts_csr, cell_ids, var_names)`` where ``counts_csr`` is a float32
    CSR ``[n_obs, n_var]`` of the raw UMI counts. The normalized source ``X`` is
    never read (loading it would double the peak on the big regions). The float32
    cast happens during the h5py read (``Dataset.astype``) so no float64 copy of
    the ~7.7e9-nnz DFC data array is ever materialized; column indices keep their
    stored integer dtype (scipy requires int64 once nnz exceeds 2**31).
    """
    h5ad_path = Path(h5ad_path)
    with h5py.File(h5ad_path, "r") as fin:
        if "layers/UMIs" not in fin:
            raise ValueError(
                f"{h5ad_path} has no layers/UMIs (raw counts expected there)"
            )
        grp = fin["layers/UMIs"]
        enc = grp.attrs.get("encoding-type")
        enc = enc.decode("utf-8") if isinstance(enc, bytes) else enc
        if enc != "csr_matrix":
            raise ValueError(
                f"layers/UMIs encoding-type={enc!r}; expected a CSR (csr_matrix) layout"
            )
        cell_ids = _read_index(fin["obs"])
        var_names = _read_index(fin["var"])
        n_obs, n_var = len(cell_ids), len(var_names)
        shape_attr = grp.attrs.get("shape")
        if shape_attr is not None:
            s_obs, s_var = (int(v) for v in shape_attr)
            if (s_obs, s_var) != (n_obs, n_var):
                raise ValueError(
                    f"layers/UMIs shape {(s_obs, s_var)} != index-derived "
                    f"{(n_obs, n_var)}"
                )
        data = grp["data"].astype("float32")[:]  # cast during read (no f64 copy)
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
    counts = sp.csr_matrix((data, indices, indptr), shape=(n_obs, n_var))
    return counts, cell_ids, var_names


def build_seaad_liana_adata(
    region: str,
    h5ad_path: str | Path | None = None,
    parquet_path: str | Path | None = None,
    panel_path: str | Path = DEFAULT_PANEL,
) -> ad.AnnData:
    """Construct the per-region SEA-AD LIANA input AnnData (see module docstring).

    Parameters
    ----------
    region
        SEA-AD region key (one of ``REGION_INPUTS``: DFC MTG MEC AnG FI HIP ITG LEC
        STG V1C).
    h5ad_path, parquet_path
        Optional overrides for the region source h5ad and the Phase-0
        re-annotation parquet. Default to the region's entries in
        :data:`REGION_INPUTS`.
    panel_path
        Path to the ROSMAP 4785-gene panel (``.npy`` of gene symbols). Defaults to
        :data:`DEFAULT_PANEL`. The built AnnData is subset (both ``.X`` and ``.raw``)
        to this panel, in panel order, so the SEA-AD LIANA input matches the exact
        gene set ROSMAP's LIANA ran on. Injectable so tests can pass a small panel.

    Returns
    -------
    anndata.AnnData
        ``.raw.X`` = raw UMI counts (float32), ``.X`` = log1p(CP10k), ``var_names``
        = the 4785 panel gene symbols in panel order, ``obs`` indexed by cell_id
        with ``supercluster_name`` + ``donor_id``.

    Raises
    ------
    ValueError
        If ``region`` is unknown, the panel has duplicate symbols, ANY panel gene is
        absent from the region var index (the SEA-AD LIANA input must run on the full
        ROSMAP panel), the parquet has a non-unique ``cell_id``, or ANY h5ad cell_id
        is absent from the annotation parquet (strict join guard: a LIANA input may
        not contain unlabeled cells).
    """
    spec = REGION_INPUTS.get(region)
    if spec is None:
        raise ValueError(
            f"unknown region {region!r}; expected one of {list(REGION_INPUTS)}"
        )
    h5ad_path = Path(h5ad_path) if h5ad_path is not None else spec["h5ad"]
    parquet_path = Path(parquet_path) if parquet_path is not None else spec["parquet"]

    counts, cell_ids, var_names = _read_umis_and_axes(h5ad_path)

    # Subset to the ROSMAP 4785-gene panel BEFORE building the AnnData, so both .raw
    # (the raw UMIs LIANA reads via use_raw=True) and .X land on the panel. ROSMAP's
    # LIANA ran on this exact panel; matching it is a faithfulness requirement (the
    # aggregate magnitude_rank is gene-set-dependent) and shrinks the working set
    # ~7x (36601 -> 4785 genes). Reuses the pseudobulk builder's panel->var mapping.
    # All 4785 panel genes are present in every SEA-AD region (verified), so a
    # missing panel gene is a hard error rather than a silent drop.
    panel = [str(g) for g in np.load(panel_path, allow_pickle=True)]
    # The panel must be unique: resolve_panel_columns maps each panel POSITION to a
    # var column, so a duplicated panel symbol would silently emit that gene's column
    # twice and hand LIANA a non-unique var index. The deployed gene_names.npy is a
    # set-union (unique by construction), but panel_path is injectable, so validate.
    if len(set(panel)) != len(panel):
        dups = sorted(g for g, c in Counter(panel).items() if c > 1)
        raise ValueError(
            f"panel {panel_path} has {len(dups)} duplicate gene symbol(s) "
            f"(e.g. {dups[:5]}); the ROSMAP panel must be unique so each panel "
            f"position maps to a distinct gene column"
        )
    present_var_cols, present_out_positions, missing_genes, _ = resolve_panel_columns(
        [str(g) for g in var_names], panel
    )
    if len(missing_genes):
        raise ValueError(
            f"{region}: {len(missing_genes)}/{len(panel)} ROSMAP 4785-panel genes are "
            f"absent from the region var index; the SEA-AD LIANA input must run on the "
            f"ROSMAP panel; first missing: {list(missing_genes[:5])}"
        )
    col_for_panel = np.empty(len(panel), dtype=np.int64)
    col_for_panel[present_out_positions] = present_var_cols
    counts = sp.csr_matrix(counts)[:, col_for_panel]  # raw UMIs on the panel, panel order
    var_names = panel                                 # 4785 gene symbols, panel order

    ann = pd.read_parquet(
        parquet_path, columns=["cell_id", "donor_id", "supercluster_name"]
    )
    ann["cell_id"] = ann["cell_id"].astype(str)
    if not ann["cell_id"].is_unique:
        raise ValueError(f"{parquet_path} has non-unique cell_id")
    ann = ann.set_index("cell_id")

    obs_index = pd.Index([str(c) for c in cell_ids], name="cell_id")
    # Strict cell_id join guard: every h5ad cell MUST have an annotation row, since
    # LIANA groups every cell by supercluster_name. Mirrors the pseudobulk builder's
    # join guard but strict -- any unjoined cell_id raises instead of being skipped.
    missing = ~obs_index.isin(ann.index)
    n_missing = int(missing.sum())
    if n_missing:
        examples = obs_index[missing][:5].tolist()
        raise ValueError(
            f"{region}: {n_missing}/{len(obs_index)} h5ad cells have no annotation "
            f"row (cell_id join failed; e.g. {examples}); refusing to build a LIANA "
            "input with unlabeled cells"
        )
    per_row = ann.reindex(obs_index)

    obs = pd.DataFrame(
        {
            "supercluster_name": per_row["supercluster_name"].to_numpy(),
            "donor_id": per_row["donor_id"].to_numpy(),
        },
        index=obs_index,
    )
    var = pd.DataFrame(index=pd.Index([str(g) for g in var_names], name="index"))

    adata = ad.AnnData(X=counts, obs=obs, var=var)

    # EXACTLY merge_adata.py lines 229-232: stash raw counts in .raw, then
    # normalize_total(1e4) + log1p on .X for structural parity. LIANA reads .raw
    # (use_raw=True), so the .X normalization does not affect the CCC result; it is
    # applied only to reproduce the ROSMAP LIANA input object exactly.
    adata.raw = adata.copy()
    sc.pp.normalize_total(adata, target_sum=float(TARGET_SUM))
    sc.pp.log1p(adata)
    return adata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=list(REGION_INPUTS), required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to write the LIANA-input .h5ad (consumed by run_liana.py --adata).",
    )
    parser.add_argument(
        "--h5ad",
        type=Path,
        default=None,
        help="Override the region source h5ad (default from REGION_INPUTS).",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Override the Phase-0 re-annotation parquet (default from REGION_INPUTS).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args()
    adata = build_seaad_liana_adata(
        args.region, h5ad_path=args.h5ad, parquet_path=args.parquet
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.out)
    logger.info(
        "%s: wrote LIANA input (%d cells x %d genes) -> %s",
        args.region,
        adata.n_obs,
        adata.n_vars,
        args.out,
    )
    print(f"SEA-AD LIANA input built: {args.region} -> {args.out}")
    return 0


__all__ = ["build_seaad_liana_adata"]


if __name__ == "__main__":
    raise SystemExit(main())
