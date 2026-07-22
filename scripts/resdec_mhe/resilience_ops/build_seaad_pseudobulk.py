"""Task 3.1: build the SHARED per-(donor, cell-type) pseudobulk substrate for SEA-AD.

Phase 3 of the SEA-AD external-validation program. Both downstream analyses (the
model-free moderation replication and the model-dependent efficacy transport)
ride this one substrate, so it must reproduce the deployed ROSMAP pseudobulk
recipe exactly (matching to float32 precision): the frozen deep encoder was
trained on ROSMAP-scale inputs and the moderation estimand is only comparable
across cohorts when the aggregation is identical.

The deployed ROSMAP recipe, reproduced here exactly (verified from code):

1. ``src/data/preprocessing.py`` STEP 5 (line ~501) SUBSETS the AnnData to the
   fixed gene panel FIRST (``adata = adata[:, final_mask].copy()``).
2. STEP 6 (lines ~517-518) THEN runs ``sc.pp.normalize_total(target_sum=1e4)``
   followed by ``sc.pp.log1p`` on the already-subsetted data. The critical
   fidelity point: the CP10k per-cell denominator is the SUM OVER THE PANEL
   GENES, not over all measured genes.
3. ``src/data/datasets.py::_compute_pseudobulk`` (line ~554) takes a plain MEAN
   OVER CELLS of the already-normalized-and-log1p'd values (i.e.
   ``mean(log1p(CP10k))``, NOT ``log1p(mean(...))``). An absent cell type yields
   an all-zeros row. ``precompute_features.py`` does not re-normalize.

So the faithful SEA-AD recipe, per region, per donor, per Siletti-31 cell type:
subset raw UMI counts to the 4785-gene panel (in panel order) -> normalize each
cell to a panel-sum of 1e4 -> log1p -> mean over that donor's cells of that cell
type.

Memory: the DFC region is ~1.36M cells, so the raw UMIs CSR is never
materialized. It is streamed in row-chunks (default 100_000 cells). Because
``normalize_total`` is a per-cell operation (each cell scaled by its own
panel-sum) and ``log1p`` is per-element, chunking is exact: per-(donor, cell
type) float64 ``sum`` and ``count`` accumulators are updated per chunk and the
mean ``sum / count`` is formed once at the end. The accumulators for ~84 donors
x 31 cell types x 4785 genes x 8 bytes are ~100 MB.

Missing panel genes (defensive; 0 observed for DFC/MTG/MEC): a panel gene absent
from the SEA-AD var index is EXCLUDED from the per-cell denominator (you can only
sum genes you measured) and its output column is NaN in present-cell-type rows,
never substituted with zero. Absent cell types stay all-zeros rows per the
deployed schema.

BUILD-ONLY: one region per invocation via ``--region``; run on real data
separately.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES, REGION_ORDER

logger = logging.getLogger("build_seaad_pseudobulk")

_ROOT = Path(__file__).resolve().parents[3]

# Deployed ROSMAP pseudobulk normalization target (sc.pp.normalize_total).
TARGET_SUM: float = 1e4

# Default 4785-gene panel (authoritative). data/precomputed_4796/ is stale.
DEFAULT_PANEL = _ROOT / "data" / "precomputed" / "gene_names.npy"

# Default annotation + output roots (Phase 2 parquet in / Phase 3 substrate out).
DEFAULT_ANNOTATION_ROOT = _ROOT / "outputs" / "replication" / "seaad" / "annotation"
DEFAULT_OUT_ROOT = _ROOT / "outputs" / "replication" / "seaad" / "pseudobulk"

# Region -> {h5ad, parquet, region_slot}. The h5ad carries raw UMI counts in
# layers['UMIs']; X is normalized and must NOT be used. region_slot is the
# REGION_ORDER index the region maps to (NOT load-bearing for the pseudobulk math
# computed here). DFC->PFC(0), MTG->MTC(2), MEC->EC(3); AnG->AG(1), ITG/STG->MTC(2),
# LEC->EC(3), HIP->HC(4). V1C + FI are pure OOD (no model slot; whole-model interp
# design 2026-07-14 section 7) -> _OOD_REGION_SLOT, an out-of-range sentinel that
# errors loudly if ever mis-indexed (unlike -1's silent wrap to TH). This field IS
# read and used for routing by src/analysis/whole_model/batch_provider.py (D28,
# docs/handoffs/whole-model-goal-decisions.md); it is written here, consumed there.
_OOD_REGION_SLOT: int = len(REGION_ORDER)  # =6, one past the 6 real slots (0-5)
REGION_INPUTS: dict[str, dict] = {
    "DFC": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/PFC/"
            "SEAAD_DFC_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "DFC" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("PFC"),
    },
    "MTG": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/MTG/"
            "SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "MTG" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("MTC"),
    },
    "MEC": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/MEC/"
            "SEAAD_MEC_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "MEC" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("EC"),
    },
    "AnG": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/AnG/"
            "SEAAD_AnG_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "AnG" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("AG"),
    },
    "FI": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/FI/"
            "SEAAD_FI_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "FI" / "per_nucleus_annotation.parquet",
        "region_slot": _OOD_REGION_SLOT,  # OOD: no model slot
    },
    "HIP": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/HIP/"
            "SEAAD_HIP_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "HIP" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("HC"),
    },
    "ITG": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/ITG/"
            "SEAAD_ITG_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "ITG" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("MTC"),
    },
    "LEC": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/LEC/"
            "SEAAD_LEC_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "LEC" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("EC"),
    },
    "STG": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/STG/"
            "SEAAD_STG_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "STG" / "per_nucleus_annotation.parquet",
        "region_slot": REGION_ORDER.index("MTC"),
    },
    "V1C": {
        "h5ad": Path(
            "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/V1C/"
            "SEAAD_V1C_RNAseq_final-nuclei.2026-06-22.h5ad"
        ),
        "parquet": DEFAULT_ANNOTATION_ROOT / "V1C" / "per_nucleus_annotation.parquet",
        "region_slot": _OOD_REGION_SLOT,  # OOD: no model slot
    },
}


def _decode_str_array(values) -> list[str]:
    """Decode an h5py string-array (bytes or str objects) to Python ``str``."""
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


# ── Core recipe (pure, unit-testable in isolation from h5py I/O) ──────────────


def normalize_present_chunk(counts_present, target_sum: float = TARGET_SUM):
    """Per-cell ``normalize_total(target_sum)`` + ``log1p`` on a panel-subsetted
    raw-count chunk (the deployed ``preprocessing.py`` STEP 6, reproduced to
    float32 precision in float64).

    ``counts_present`` is ``[n_cells, n_present]`` raw counts already restricted
    to the present panel genes in panel order (scipy sparse or dense). Each cell
    is scaled to a panel-sum of ``target_sum`` then ``log1p``'d; a cell with a
    panel-sum of 0 stays all-zero, matching scanpy. Returns a float64 CSR.

    Shared by :class:`PseudobulkAccumulator` (which then means the rows per
    (donor, cell type)) and the cell_data sampler
    (``build_seaad_cell_tensors``, which keeps individual sampled rows), so both
    features are on ONE normalization.
    """
    X = sp.csr_matrix(counts_present).astype(np.float64, copy=True)
    # Per-cell panel-sum -> per-cell scale factor (0 for panel-sum-0 cells, which
    # keeps their row all-zero exactly like scanpy).
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sums)
    nz = row_sums > 0
    inv[nz] = float(target_sum) / row_sums[nz]
    if X.nnz:
        # In-place per-row scaling of the CSR stored values, then log1p on the
        # stored values only (log1p(0)=0 keeps implicit zeros correct).
        X.data *= np.repeat(inv, np.diff(X.indptr))
        X.data = np.log1p(X.data)
    return X


class PseudobulkAccumulator:
    """Streaming accumulator for ``mean(log1p(CP10k))`` per (donor, cell type).

    Operates in "present-panel" space: the input chunks are already subsetted to
    the panel genes present in the region's var index, in panel order (dimension
    ``n_present``). Missing panel genes are handled at output assembly, not here.

    Per chunk, each cell is normalized to a panel-sum of ``target_sum`` (cells
    with a panel-sum of 0 stay all-zero, matching scanpy), log1p'd, then its row
    is scatter-added into the float64 ``sum`` of its (donor, cell type) group and
    the group ``count`` is incremented. ``finalize`` returns the per-(donor, cell
    type) mean ``sum / count`` (zeros where count is 0). All arithmetic is in
    float64; scanpy performs normalize+log1p in float32, so the two agree to
    float32 precision (< 1e-6 absolute for CP10k-scale values).
    """

    def __init__(
        self,
        n_present: int,
        *,
        n_cell_types: int = N_CELL_TYPES,
        target_sum: float = TARGET_SUM,
    ) -> None:
        self.n_present = int(n_present)
        self.n_cell_types = int(n_cell_types)
        self.target_sum = float(target_sum)
        # donor -> float64 [n_cell_types, n_present] running sum of cell rows.
        self._sum: dict[str, np.ndarray] = {}
        # donor -> int64 [n_cell_types] running cell count.
        self._count: dict[str, np.ndarray] = {}

    def _ensure_donor(self, donor: str) -> None:
        if donor not in self._sum:
            self._sum[donor] = np.zeros(
                (self.n_cell_types, self.n_present), dtype=np.float64
            )
            self._count[donor] = np.zeros(self.n_cell_types, dtype=np.int64)

    def update(self, counts_present, donor_of_cell, ct_of_cell) -> None:
        """Add one chunk of already-panel-subsetted raw counts.

        Args:
            counts_present: [n_cells, n_present] raw counts (scipy sparse or
                dense), columns already restricted to present panel genes in
                panel order.
            donor_of_cell: length-``n_cells`` array of donor id strings.
            ct_of_cell: length-``n_cells`` int array of cell-type indices into
                ``CELL_TYPE_ORDER``; ``-1`` marks a cell to skip (unknown cell
                type or missing donor), which is neither summed nor counted.
        """
        X = sp.csr_matrix(counts_present)
        if X.shape[1] != self.n_present:
            raise ValueError(
                f"counts_present has {X.shape[1]} columns, expected "
                f"n_present={self.n_present}"
            )
        n_cells = X.shape[0]
        donor_of_cell = np.asarray(donor_of_cell, dtype=object)
        ct_of_cell = np.asarray(ct_of_cell, dtype=np.int64)
        if len(donor_of_cell) != n_cells or len(ct_of_cell) != n_cells:
            raise ValueError("donor_of_cell / ct_of_cell length != n_cells")

        # Per-cell normalize_total(target_sum) + log1p (shared with the cell_data
        # sampler so the two SEA-AD features are on ONE normalization).
        X = normalize_present_chunk(X, self.target_sum)

        # Keep only cells with a real (donor, cell type): skip -1 cell types
        # (unknown/unmapped supercluster) and cells whose donor id is missing
        # (NaN from a failed join). donor_id is contractually a string; pd.isna
        # flags the NaN case directly.
        keep = (ct_of_cell >= 0) & ~pd.isna(donor_of_cell)
        if not keep.any():
            return

        rows_kept = np.nonzero(keep)[0]
        donor_kept = donor_of_cell[rows_kept]
        ct_kept = ct_of_cell[rows_kept]

        # Group cells by (donor, cell type) via a sparse indicator matrix and one
        # matmul (G @ X gives per-group summed rows). Groups are local to this
        # chunk; results are scattered into the persistent per-donor accumulators.
        local_donors, donor_inv = np.unique(donor_kept, return_inverse=True)
        group = donor_inv * self.n_cell_types + ct_kept
        n_groups = len(local_donors) * self.n_cell_types
        indicator = sp.csr_matrix(
            (np.ones(len(rows_kept), dtype=np.float64), (group, rows_kept)),
            shape=(n_groups, n_cells),
        )
        group_sums = (indicator @ X).tocsr()
        group_counts = np.asarray(indicator.sum(axis=1)).ravel().astype(np.int64)

        for gi in range(n_groups):
            c = int(group_counts[gi])
            if c == 0:
                continue
            donor = str(local_donors[gi // self.n_cell_types])
            ct_idx = gi % self.n_cell_types
            self._ensure_donor(donor)
            self._sum[donor][ct_idx] += np.asarray(group_sums.getrow(gi).todense()).ravel()
            self._count[donor][ct_idx] += c

    def finalize(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return ``(pseudobulk_present, counts)`` in present-panel space.

        ``pseudobulk_present[donor]`` is float64 [n_cell_types, n_present] holding
        ``sum / count`` where count>0 and 0 elsewhere; ``counts[donor]`` is int64
        [n_cell_types].
        """
        pseudobulk: dict[str, np.ndarray] = {}
        counts: dict[str, np.ndarray] = {}
        for donor, s in self._sum.items():
            cnt = self._count[donor]
            pb = np.zeros_like(s)
            present = cnt > 0
            pb[present] = s[present] / cnt[present, None]
            pseudobulk[donor] = pb
            counts[donor] = cnt.copy()
        return pseudobulk, counts


def compute_pseudobulk_core(
    counts_present,
    donor_of_cell,
    ct_of_cell,
    n_present: int,
    *,
    n_cell_types: int = N_CELL_TYPES,
    target_sum: float = TARGET_SUM,
    chunk_size: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run the accumulator over ``counts_present`` (one or more chunks).

    Convenience wrapper that reproduces ``sc.pp.normalize_total(target_sum) ->
    sc.pp.log1p -> per-(donor, cell type) mean`` on an already-panel-subsetted
    counts matrix. ``chunk_size=None`` processes the whole matrix in one call;
    any smaller value proves streaming is exact. Returns the same
    ``(pseudobulk_present, counts)`` as ``PseudobulkAccumulator.finalize``.
    """
    counts_present = sp.csr_matrix(counts_present)
    n_cells = counts_present.shape[0]
    donor_of_cell = np.asarray(donor_of_cell, dtype=object)
    ct_of_cell = np.asarray(ct_of_cell, dtype=np.int64)
    acc = PseudobulkAccumulator(
        n_present, n_cell_types=n_cell_types, target_sum=target_sum
    )
    step = n_cells if chunk_size is None else int(chunk_size)
    step = max(step, 1)
    for start in range(0, n_cells, step):
        stop = min(n_cells, start + step)
        acc.update(
            counts_present[start:stop],
            donor_of_cell[start:stop],
            ct_of_cell[start:stop],
        )
    return acc.finalize()


def assemble_full_output(
    pseudobulk_present: dict[str, np.ndarray],
    counts: dict[str, np.ndarray],
    present_out_positions: np.ndarray,
    missing_out_positions: np.ndarray,
    n_panel: int,
    *,
    n_cell_types: int = N_CELL_TYPES,
) -> dict[str, dict[str, np.ndarray]]:
    """Scatter present-panel means into the full [n_cell_types, n_panel] panel.

    Present-cell-type rows (count>0) get their present-panel means at
    ``present_out_positions`` and NaN at ``missing_out_positions`` (a missing
    panel gene was never measured, so it is not zero). Absent-cell-type rows
    (count==0) stay all-zeros per the deployed ``_compute_pseudobulk`` schema.
    Returns ``{donor: {"pseudobulk": f32 [K, n_panel], "cell_type_mask": bool
    [K], "cell_counts": int64 [K]}}``.
    """
    out: dict[str, dict[str, np.ndarray]] = {}
    for donor, pb_present in pseudobulk_present.items():
        cnt = counts[donor]
        full = np.zeros((n_cell_types, n_panel), dtype=np.float64)
        for ct in range(n_cell_types):
            if cnt[ct] > 0:
                full[ct, present_out_positions] = pb_present[ct]
                if missing_out_positions.size:
                    full[ct, missing_out_positions] = np.nan
        out[donor] = {
            "pseudobulk": full.astype(np.float32),
            "cell_type_mask": cnt > 0,
            "cell_counts": cnt.astype(np.int64),
        }
    return out


def resolve_panel_columns(
    var_names, panel
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Map the fixed gene panel onto a region's var index.

    Returns ``(present_var_cols, present_out_positions, missing_genes,
    missing_out_positions)``:
      - ``present_var_cols``: var-index column positions of present panel genes,
        in panel order (used to subset each UMIs chunk).
      - ``present_out_positions``: the corresponding output-column indices in
        ``[0, n_panel)``.
      - ``missing_genes``: panel genes absent from the var index (expected empty).
      - ``missing_out_positions``: their output-column indices.
    A panel gene absent from the region is excluded from the per-cell denominator
    (it is never in ``present_var_cols``) and NaN in the output.
    """
    var_pos: dict[str, int] = {}
    for i, g in enumerate(var_names):
        # First occurrence wins (var symbols are expected unique).
        if g not in var_pos:
            var_pos[g] = i
    present_var_cols: list[int] = []
    present_out_positions: list[int] = []
    missing_genes: list[str] = []
    missing_out_positions: list[int] = []
    for out_i, gene in enumerate(panel):
        j = var_pos.get(str(gene))
        if j is None:
            missing_genes.append(str(gene))
            missing_out_positions.append(out_i)
        else:
            present_var_cols.append(j)
            present_out_positions.append(out_i)
    return (
        np.array(present_var_cols, dtype=np.int64),
        np.array(present_out_positions, dtype=np.int64),
        missing_genes,
        np.array(missing_out_positions, dtype=np.int64),
    )


def map_cell_type_indices(ct_names) -> tuple[np.ndarray, dict[str, int]]:
    """Map Siletti-31 supercluster names to ``CELL_TYPE_ORDER`` indices.

    Names not in ``CELL_TYPE_ORDER`` (should be none) map to ``-1`` (skipped
    downstream). Returns ``(ct_idx int array, unknown_value_counts)`` where the
    second element counts each unmapped name for logging.
    """
    lookup = {name: i for i, name in enumerate(CELL_TYPE_ORDER)}
    ct_names = np.asarray(ct_names, dtype=object)
    ct_idx = np.full(len(ct_names), -1, dtype=np.int64)
    unknown: dict[str, int] = {}
    for i, name in enumerate(ct_names):
        if isinstance(name, str) and name in lookup:
            ct_idx[i] = lookup[name]
        else:
            key = name if isinstance(name, str) else "<missing>"
            unknown[key] = unknown.get(key, 0) + 1
    return ct_idx, unknown


# ── h5py streaming driver ─────────────────────────────────────────────────────


def _read_index(h5group: h5py.Group) -> list[str]:
    """Read an anndata obs/var group's index dataset (via its ``_index`` attr)."""
    idx_name = h5group.attrs["_index"]
    if isinstance(idx_name, bytes):
        idx_name = idx_name.decode("utf-8")
    return _decode_str_array(h5group[idx_name][:])


def _iter_umi_chunks(fin: h5py.File, chunk_size: int, n_obs: int, n_var: int):
    """Yield ``(start, stop, csr_chunk)`` over ``layers/UMIs`` in row-chunks.

    Reconstructs each row-block CSR from HDF5 slices of ``indptr``/``data``/
    ``indices`` without ever loading the full matrix. ``csr_chunk`` is
    [stop-start, n_var] raw counts.
    """
    grp = fin["layers/UMIs"]
    enc = grp.attrs.get("encoding-type")
    enc = enc.decode("utf-8") if isinstance(enc, bytes) else enc
    if enc != "csr_matrix":
        raise ValueError(
            f"layers/UMIs encoding-type={enc!r}; row-chunk streaming requires "
            "a CSR (row-major) layout"
        )
    indptr_ds = grp["indptr"]
    data_ds = grp["data"]
    indices_ds = grp["indices"]
    for start in range(0, n_obs, chunk_size):
        stop = min(n_obs, start + chunk_size)
        indptr_chunk = indptr_ds[start : stop + 1].astype(np.int64)
        d0 = int(indptr_chunk[0])
        d1 = int(indptr_chunk[-1])
        data_chunk = data_ds[d0:d1]
        indices_chunk = indices_ds[d0:d1]
        local_indptr = indptr_chunk - d0
        chunk = sp.csr_matrix(
            (data_chunk, indices_chunk, local_indptr),
            shape=(stop - start, n_var),
        )
        yield start, stop, chunk


def build_region(
    region: str,
    *,
    chunk_size: int = 100_000,
    out_dir: Path | None = None,
    h5ad_path: Path | None = None,
    parquet_path: Path | None = None,
    panel_path: Path = DEFAULT_PANEL,
    region_slot: int | None = None,
    write_gene_names: bool = True,
) -> Path:
    """Stream one region's UMIs to per-donor pseudobulk ``.pt`` files + manifest.

    Joins the Phase-2 re-annotation parquet (cell_id -> donor + supercluster) to
    the h5ad obs index by cell_id (order-independent), subsets each streamed
    chunk to the present panel genes, applies the ROSMAP recipe via
    ``PseudobulkAccumulator``, then writes ``<out_dir>/<REGION>/<donor>.pt`` for
    every donor plus a ``manifest.json`` and (once) ``<out_dir>/gene_names.npy``.
    Returns the region output directory.
    """
    spec = REGION_INPUTS.get(region)
    if spec is None:
        raise ValueError(f"unknown region {region!r}; expected one of {list(REGION_INPUTS)}")
    h5ad_path = Path(h5ad_path) if h5ad_path is not None else spec["h5ad"]
    parquet_path = Path(parquet_path) if parquet_path is not None else spec["parquet"]
    region_slot = spec["region_slot"] if region_slot is None else int(region_slot)
    out_root = Path(out_dir) if out_dir is not None else DEFAULT_OUT_ROOT
    region_dir = out_root / region
    region_dir.mkdir(parents=True, exist_ok=True)

    panel = np.load(panel_path, allow_pickle=True)
    panel = [str(g) for g in panel]
    n_panel = len(panel)

    ann = pd.read_parquet(parquet_path, columns=["cell_id", "donor_id", "supercluster_name"])
    ann["cell_id"] = ann["cell_id"].astype(str)
    if not ann["cell_id"].is_unique:
        raise ValueError(f"{parquet_path} has non-unique cell_id")
    ann = ann.set_index("cell_id")

    with h5py.File(h5ad_path, "r") as fin:
        if "layers/UMIs" not in fin:
            raise ValueError(f"{h5ad_path} has no layers/UMIs (raw counts expected there)")
        obs_cell_ids = _read_index(fin["obs"])
        var_names = _read_index(fin["var"])
        n_obs, n_var = len(obs_cell_ids), len(var_names)
        # Cross-check against the stored sparse shape when present (anndata always
        # writes it); a mismatch means a malformed layer.
        shape_attr = fin["layers/UMIs"].attrs.get("shape")
        if shape_attr is not None:
            s_obs, s_var = (int(v) for v in shape_attr)
            if (s_obs, s_var) != (n_obs, n_var):
                raise ValueError(
                    f"layers/UMIs shape {(s_obs, s_var)} != index-derived "
                    f"{(n_obs, n_var)}"
                )

        # Panel -> var column mapping (present + missing genes).
        present_var_cols, present_out_positions, missing_genes, missing_out_positions = (
            resolve_panel_columns(var_names, panel)
        )
        n_present = len(present_var_cols)
        if missing_genes:
            logger.warning(
                "%s: %d panel genes absent from var index (excluded from CP10k "
                "denominator, output column NaN): %s",
                region,
                len(missing_genes),
                missing_genes[:10],
            )

        # Join annotation onto obs order (order-independent, by cell_id).
        per_row = ann.reindex(obs_cell_ids)
        n_unjoined = int(per_row["donor_id"].isna().sum())
        if n_unjoined:
            logger.warning(
                "%s: %d/%d h5ad cells have no annotation row (skipped)",
                region,
                n_unjoined,
                n_obs,
            )
        if n_unjoined > 0.5 * n_obs:
            raise ValueError(
                f"{region}: {n_unjoined}/{n_obs} cells have no annotation row "
                "(cell_id vs obs-index mismatch?); refusing to build from a "
                "near-empty join"
            )
        donor_of_cell = per_row["donor_id"].to_numpy()  # object; NaN where unjoined
        ct_of_cell, unknown_ct = map_cell_type_indices(per_row["supercluster_name"].to_numpy())
        if unknown_ct:
            logger.warning(
                "%s: %d cells carry a supercluster not in CELL_TYPE_ORDER "
                "(skipped): %s",
                region,
                sum(unknown_ct.values()),
                unknown_ct,
            )

        acc = PseudobulkAccumulator(n_present)
        n_cells_streamed = 0
        for start, stop, chunk in _iter_umi_chunks(fin, chunk_size, n_obs, n_var):
            # Subset columns to present panel genes in panel order, then free the
            # full-width chunk before normalize/log1p on the small subset.
            chunk_present = chunk[:, present_var_cols]
            del chunk
            acc.update(
                chunk_present,
                donor_of_cell[start:stop],
                ct_of_cell[start:stop],
            )
            n_cells_streamed = stop
            logger.info("%s: streamed %d/%d cells", region, n_cells_streamed, n_obs)

    pseudobulk_present, counts = acc.finalize()
    assembled = assemble_full_output(
        pseudobulk_present,
        counts,
        present_out_positions,
        missing_out_positions,
        n_panel,
    )

    # Region-level per-cell-type total counts (across donors) for the manifest.
    per_ct_total = np.zeros(N_CELL_TYPES, dtype=np.int64)
    for cnt in counts.values():
        per_ct_total += cnt

    donors_sorted = sorted(assembled)
    if not donors_sorted:
        raise ValueError(f"{region}: no donors produced (all cells skipped?)")
    for donor in donors_sorted:
        rec = assembled[donor]
        payload = {
            "pseudobulk": torch.from_numpy(rec["pseudobulk"]),  # float32 [K, n_panel]
            "cell_type_mask": torch.from_numpy(rec["cell_type_mask"]),  # bool [K]
            "cell_counts": torch.from_numpy(rec["cell_counts"]),  # int64 [K]
            "cell_type_order": list(CELL_TYPE_ORDER),
            "donor_id": str(donor),
            "region": region,
            "region_slot": int(region_slot),
            "n_cells_total": int(rec["cell_counts"].sum()),
            "n_genes_missing": len(missing_genes),
        }
        torch.save(payload, region_dir / f"{donor}.pt")

    if write_gene_names:
        np.save(out_root / "gene_names.npy", np.array(panel, dtype=object))

    manifest = {
        "task": "Task3.1_build_seaad_pseudobulk",
        "phase": "SEA-AD external validation, Phase 3 (shared pseudobulk substrate)",
        "date": datetime.date.today().isoformat(),
        "region": region,
        "region_slot": int(region_slot),
        "recipe": {
            "target_sum": TARGET_SUM,
            "log1p": True,
            "aggregation": "mean_of_log1p_cp10k_over_cells",
            "subset_first": True,
            "denominator": "panel_genes",
            "taxonomy": "Siletti-31",
            "chunk_size": int(chunk_size),
            "note": (
                "faithful reproduction of the deployed ROSMAP recipe (matches "
                "to float32 precision): subset to panel FIRST "
                "(preprocessing.py STEP5), then normalize_total(1e4)+log1p "
                "(STEP6) so the CP10k denominator is the panel-gene sum, then "
                "per-(donor, cell type) mean over cells (datasets.py "
                "_compute_pseudobulk); absent cell type -> all-zeros row"
            ),
        },
        "paths": {
            "source_h5ad": str(h5ad_path),
            "annotation_parquet": str(parquet_path),
            "panel": str(panel_path),
            "output_dir": str(region_dir),
        },
        "n_panel_genes": int(n_panel),
        "n_present_genes": int(n_present),
        "n_donors": len(donors_sorted),
        "n_cells_total": int(per_ct_total.sum()),
        "n_cells_unjoined": int(n_unjoined),
        "missing_panel_genes": missing_genes,
        "unknown_cell_types": unknown_ct,
        "per_cell_type_total_counts": {
            CELL_TYPE_ORDER[i]: int(per_ct_total[i]) for i in range(N_CELL_TYPES)
        },
    }
    (region_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    logger.info(
        "%s: wrote %d donor .pt files + manifest to %s",
        region,
        len(donors_sorted),
        region_dir,
    )
    return region_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=list(REGION_INPUTS), required=True)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--h5ad",
        type=Path,
        default=None,
        help="Override the region source h5ad (defaults from REGION_INPUTS).",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Override the Phase-2 re-annotation parquet (defaults from REGION_INPUTS).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args()
    region_dir = build_region(
        args.region,
        chunk_size=args.chunk_size,
        out_dir=args.out_dir,
        h5ad_path=args.h5ad,
        parquet_path=args.parquet,
        panel_path=args.panel,
    )
    print(f"Task 3.1 pseudobulk build complete: SEA-AD {args.region} -> {region_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
