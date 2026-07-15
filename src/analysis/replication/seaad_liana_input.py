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

Gene set: the FULL measured gene symbol index is kept (no HVG/panel subset). Under
``use_raw=True`` + ``resource=CellChatDB`` the rank_aggregate output depends only
on the CellChatDB ligand/receptor genes' raw counts, so non-ligand/receptor genes
do not change the result; keeping the full index is the literal, no-selection
input.

Memory: the raw UMIs are read straight from ``layers['UMIs']`` via h5py (the
normalized source ``X`` is never loaded, which would double the peak on the big
regions), cast to float32 during the read (raw counts are exact integers in
float32). The largest region, DFC, is ~1.36M cells x 36601 genes (~7.7e9 nnz), so
the float32-data CSR plus the ``.raw`` copy is the memory peak. Run one region per
invocation on a large-RAM host.

BUILD-ONLY: the real per-region LIANA run is heavy (multi-hour) and is launched
separately by ``scripts/resdec_mhe/whole_model/run_liana_10region.sh``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
    REGION_INPUTS,
    TARGET_SUM,
    _read_index,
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

    Returns
    -------
    anndata.AnnData
        ``.raw.X`` = raw UMI counts (float32), ``.X`` = log1p(CP10k), ``var_names``
        = gene symbols, ``obs`` indexed by cell_id with ``supercluster_name`` +
        ``donor_id``.

    Raises
    ------
    ValueError
        If ``region`` is unknown, the parquet has a non-unique ``cell_id``, or ANY
        h5ad cell_id is absent from the annotation parquet (strict join guard: a
        LIANA input may not contain unlabeled cells).
    """
    spec = REGION_INPUTS.get(region)
    if spec is None:
        raise ValueError(
            f"unknown region {region!r}; expected one of {list(REGION_INPUTS)}"
        )
    h5ad_path = Path(h5ad_path) if h5ad_path is not None else spec["h5ad"]
    parquet_path = Path(parquet_path) if parquet_path is not None else spec["parquet"]

    counts, cell_ids, var_names = _read_umis_and_axes(h5ad_path)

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
