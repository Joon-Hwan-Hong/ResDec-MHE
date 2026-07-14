"""Task 4.1: build the SEA-AD per-donor ``cell_data`` + ``cell_offsets`` tensors.

Phase 4 of the SEA-AD external-validation program, the full-stack (EXPLORATORY)
efficacy-transport arm. The frozen ROSMAP-trained ResDec-MHE deep encoder scores
each donor from cell-level tensors in the deployed flat layout: ``cell_data
[total_cells, 4785]`` (individual normalized cell rows, concatenated in cell-type
order) and ``cell_offsets [32]`` (cumulative row boundaries, ``n_cell_types +
1``). This driver streams one region's raw UMIs, REUSES the committed Phase-3.1
normalization + streaming (``build_seaad_pseudobulk``), groups the normalized
cells by (donor, cell type), and calls the pure sampler
:func:`src.analysis.replication.seaad_cell_tensors.build_cell_data`.

Fidelity (verified from code): the deep encoder trains on ``datasets.py``'s
``cell_data``, which is the SAMPLED rows of the already-normalized ``adata.X``
(``_get_cell_level_data``, line 722) on the SAME panel-subset-then-
``normalize_total(1e4)``+``log1p`` scale as the pseudobulk mean
(``_compute_pseudobulk``, line 554). So the only differences from the Phase-3.1
pseudobulk build are: (a) keep individual cell rows instead of the per-cell-type
mean, and (b) apply the ``CellSampler`` rule (``max_cells_per_type=1000,
min_cells_threshold=50, strategy="random"``) via ``build_cell_data``. The
normalization itself is imported, never re-derived.

Sampling seed: a FRESH ``np.random.default_rng(42)`` per donor (order-independent
across donors). Exact sampled barcodes need not match the ROSMAP loader (whose
shared ``rng`` is loader-visitation-order dependent); only the sampling RULE is
reproduced.

Memory: unlike the pseudobulk accumulator (which keeps only float64 sums),
``cell_data`` needs the individual normalized rows, so this collector holds the
region's cells in float32 until per-donor sampling caps them. Peak footprint is
roughly ``n_cells_region * n_present * 4`` bytes (DFC ~1.36M cells x 4785 ~= 26
GB); run one region per invocation via ``--region`` on a large-RAM host.

BUILD-ONLY: one region per invocation; run on real data separately.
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

from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
    DEFAULT_PANEL,
    REGION_INPUTS,
    TARGET_SUM,
    _iter_umi_chunks,
    _read_index,
    map_cell_type_indices,
    normalize_present_chunk,
    resolve_panel_columns,
)
from src.analysis.replication.seaad_cell_tensors import (
    assert_checkpoint_panel,
    build_cell_data,
)
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES

logger = logging.getLogger("build_seaad_cell_tensors")

_ROOT = Path(__file__).resolve().parents[3]

# Cell-tensor output root (SEPARATE from the pseudobulk substrate; the committed
# pseudobulk .pt files are never touched).
DEFAULT_OUT_ROOT = _ROOT / "outputs" / "replication" / "seaad" / "cell_tensors"

# Per-donor sampling seed (fresh generator per donor; see module docstring).
DONOR_SAMPLING_SEED = 42


class CellCollector:
    """Collect per-(donor, cell type) NORMALIZED cell rows for cell_data sampling.

    The ``cell_data`` analog of ``PseudobulkAccumulator``: it applies the SAME
    per-cell ``normalize_total(target_sum)`` + ``log1p``
    (:func:`normalize_present_chunk`) to already-panel-subsetted chunks, but KEEPS
    the individual normalized rows grouped by (donor, cell-type index) instead of
    meaning them. Rows are stored in present-panel space (``n_present``); missing
    panel genes are scattered to NaN at per-donor finalize (defensive; 0 missing
    for DFC/MTG/MEC). Cells with an unknown cell type (``-1``) or a missing donor
    id are skipped, matching the pseudobulk accumulator.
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
        # donor -> ct_idx -> list of float32 [n_rows_group, n_present] blocks.
        self._rows: dict[str, dict[int, list[np.ndarray]]] = {}

    def update(self, counts_present, donor_of_cell, ct_of_cell) -> None:
        """Normalize one chunk and append its kept rows to per-(donor, ct) buffers."""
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

        Xn = normalize_present_chunk(X, self.target_sum)  # float64 CSR

        # Keep only cells with a real (donor, cell type): skip -1 cell types
        # (unknown/unmapped supercluster) and cells whose donor id is missing
        # (NaN from a failed join) -- identical filter to PseudobulkAccumulator.
        keep = (ct_of_cell >= 0) & ~pd.isna(donor_of_cell)
        if not keep.any():
            return
        rows_kept = np.nonzero(keep)[0]
        donor_kept = donor_of_cell[rows_kept].astype(str)
        ct_kept = ct_of_cell[rows_kept]

        # Group kept rows by (donor, ct) WITHIN this chunk so each per-donor list
        # gains one coarse block per chunk-group (not one array per cell), then
        # densify only that group's rows.
        groups: dict[tuple[str, int], list[int]] = {}
        for j, local in enumerate(rows_kept):
            groups.setdefault((donor_kept[j], int(ct_kept[j])), []).append(int(local))
        for (donor, ct), local_rows in groups.items():
            block = np.asarray(Xn[local_rows].toarray(), dtype=np.float32)
            self._rows.setdefault(donor, {}).setdefault(ct, []).append(block)

    def donors(self) -> list[str]:
        return sorted(self._rows)

    def finalize_donor(
        self,
        donor: str,
        present_out_positions: np.ndarray,
        missing_out_positions: np.ndarray,
        n_panel: int,
    ) -> dict[str, np.ndarray]:
        """Return ``{cell_type_name: [n_cells, n_panel]}`` full-panel float32 rows.

        Present panel genes carry the normalized values; missing panel genes (0
        for DFC/MTG/MEC) are NaN, never zero -- the individual-row analog of
        ``assemble_full_output``'s NaN handling. Cell types are keyed by name so
        the downstream sampler places them in ``CELL_TYPE_ORDER``.
        """
        per_ct = self._rows.get(donor, {})
        cells_by_ct: dict[str, np.ndarray] = {}
        has_missing = bool(missing_out_positions.size)
        for ct_idx, blocks in per_ct.items():
            present_rows = np.concatenate(blocks, axis=0)  # [n, n_present] float32
            if has_missing:
                full = np.full(
                    (present_rows.shape[0], n_panel), np.nan, dtype=np.float32
                )
                full[:, present_out_positions] = present_rows
            else:
                # No missing genes: present space IS the full panel order.
                full = present_rows
            cells_by_ct[CELL_TYPE_ORDER[ct_idx]] = full
        return cells_by_ct


def build_region(
    region: str,
    *,
    chunk_size: int = 100_000,
    out_dir: Path | None = None,
    h5ad_path: Path | None = None,
    parquet_path: Path | None = None,
    panel_path: Path = DEFAULT_PANEL,
    region_slot: int | None = None,
    min_cells_threshold: int = 50,
    max_cells_per_type: int = 1000,
    sampling_seed: int = DONOR_SAMPLING_SEED,
    write_gene_names: bool = True,
) -> Path:
    """Stream one region's UMIs to per-donor cell_data/cell_offsets ``.pt`` files.

    Mirrors the Phase-3.1 pseudobulk driver's join + streaming + panel resolution
    (reused wholesale), then keeps individual normalized cells and samples them
    via :func:`build_cell_data`. Writes ``<out_dir>/<REGION>/<donor>.pt`` with
    keys ``{cell_data, cell_offsets, donor_id, region, n_cells_kept,
    cell_type_order}`` plus a ``manifest.json`` and (once) ``gene_names.npy``.
    Returns the region output directory.
    """
    spec = REGION_INPUTS.get(region)
    if spec is None:
        raise ValueError(
            f"unknown region {region!r}; expected one of {list(REGION_INPUTS)}"
        )
    h5ad_path = Path(h5ad_path) if h5ad_path is not None else spec["h5ad"]
    parquet_path = Path(parquet_path) if parquet_path is not None else spec["parquet"]
    region_slot = spec["region_slot"] if region_slot is None else int(region_slot)
    out_root = Path(out_dir) if out_dir is not None else DEFAULT_OUT_ROOT
    region_dir = out_root / region
    region_dir.mkdir(parents=True, exist_ok=True)

    panel = np.load(panel_path, allow_pickle=True)
    panel = [str(g) for g in panel]
    n_panel = len(panel)
    # Frozen 4785-gene checkpoint name-order gate: cell_data columns must be on
    # the exact panel the ROSMAP encoder was trained on.
    assert_checkpoint_panel(panel)

    ann = pd.read_parquet(
        parquet_path, columns=["cell_id", "donor_id", "supercluster_name"]
    )
    ann["cell_id"] = ann["cell_id"].astype(str)
    if not ann["cell_id"].is_unique:
        raise ValueError(f"{parquet_path} has non-unique cell_id")
    ann = ann.set_index("cell_id")

    with h5py.File(h5ad_path, "r") as fin:
        if "layers/UMIs" not in fin:
            raise ValueError(
                f"{h5ad_path} has no layers/UMIs (raw counts expected there)"
            )
        obs_cell_ids = _read_index(fin["obs"])
        var_names = _read_index(fin["var"])
        n_obs, n_var = len(obs_cell_ids), len(var_names)
        shape_attr = fin["layers/UMIs"].attrs.get("shape")
        if shape_attr is not None:
            s_obs, s_var = (int(v) for v in shape_attr)
            if (s_obs, s_var) != (n_obs, n_var):
                raise ValueError(
                    f"layers/UMIs shape {(s_obs, s_var)} != index-derived "
                    f"{(n_obs, n_var)}"
                )

        present_var_cols, present_out_positions, missing_genes, missing_out_positions = (
            resolve_panel_columns(var_names, panel)
        )
        n_present = len(present_var_cols)
        if missing_genes:
            logger.warning(
                "%s: %d panel genes absent from var index (excluded from CP10k "
                "denominator, cell_data column NaN): %s",
                region,
                len(missing_genes),
                missing_genes[:10],
            )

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
        ct_of_cell, unknown_ct = map_cell_type_indices(
            per_row["supercluster_name"].to_numpy()
        )
        if unknown_ct:
            logger.warning(
                "%s: %d cells carry a supercluster not in CELL_TYPE_ORDER "
                "(skipped): %s",
                region,
                sum(unknown_ct.values()),
                unknown_ct,
            )

        collector = CellCollector(n_present)
        n_cells_streamed = 0
        for start, stop, chunk in _iter_umi_chunks(fin, chunk_size, n_obs, n_var):
            chunk_present = chunk[:, present_var_cols]
            del chunk
            collector.update(
                chunk_present,
                donor_of_cell[start:stop],
                ct_of_cell[start:stop],
            )
            n_cells_streamed = stop
            logger.info("%s: streamed %d/%d cells", region, n_cells_streamed, n_obs)

    donors_sorted = collector.donors()
    if not donors_sorted:
        raise ValueError(f"{region}: no donors produced (all cells skipped?)")

    per_ct_kept_total = np.zeros(N_CELL_TYPES, dtype=np.int64)
    n_cells_grand_total = 0
    for donor in donors_sorted:
        cells_by_ct = collector.finalize_donor(
            donor, present_out_positions, missing_out_positions, n_panel
        )
        # Fresh per-donor generator (order-independent across donors).
        cell_data, cell_offsets = build_cell_data(
            cells_by_ct,
            min_cells_threshold=min_cells_threshold,
            max_cells_per_type=max_cells_per_type,
            seed=sampling_seed,
            n_genes=n_panel,
        )
        n_cells_kept = int(cell_offsets[-1])
        per_ct_kept_total += np.diff(cell_offsets)
        n_cells_grand_total += n_cells_kept
        payload = {
            "cell_data": torch.from_numpy(cell_data),          # float32 [total, 4785]
            "cell_offsets": torch.from_numpy(cell_offsets),    # int64 [32]
            "donor_id": str(donor),
            "region": region,
            "n_cells_kept": n_cells_kept,                      # rows retained in cell_data
            "cell_type_order": list(CELL_TYPE_ORDER),
        }
        torch.save(payload, region_dir / f"{donor}.pt")

    if write_gene_names:
        np.save(out_root / "gene_names.npy", np.array(panel, dtype=object))

    manifest = {
        "task": "Task4.1_build_seaad_cell_tensors",
        "phase": "SEA-AD external validation, Phase 4 (full-stack transport, cell tensors)",
        "date": datetime.date.today().isoformat(),
        "region": region,
        "region_slot": int(region_slot),
        "recipe": {
            "target_sum": TARGET_SUM,
            "log1p": True,
            "normalization": "shared_with_pseudobulk_subset_first_normalize_total_1e4_log1p",
            "aggregation": "sampled_cells_kept_individual_rows",
            "sampling": {
                "strategy": "random",
                "min_cells_threshold": int(min_cells_threshold),
                "max_cells_per_type": int(max_cells_per_type),
                "per_donor_seed": int(sampling_seed),
                "per_donor_fresh_rng": True,
            },
            "taxonomy": "Siletti-31",
            "chunk_size": int(chunk_size),
            "note": (
                "cell_data = the sampled individual cell rows of the deployed "
                "ROSMAP-scale normalized X (datasets.py _get_cell_level_data), on "
                "the SAME log1p(CP10k)-on-4785-panel scale as the pseudobulk mean; "
                "CellSampler rule reproduced via build_cell_data (n<50 drop, "
                "n<=1000 take all, n>1000 rng.choice 1000 without replacement); "
                "absent/dropped cell type -> offset does not advance"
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
        "n_cells_kept_total": int(n_cells_grand_total),
        "n_cells_unjoined": int(n_unjoined),
        "missing_panel_genes": missing_genes,
        "unknown_cell_types": unknown_ct,
        "per_cell_type_kept_counts": {
            CELL_TYPE_ORDER[i]: int(per_ct_kept_total[i]) for i in range(N_CELL_TYPES)
        },
    }
    (region_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    logger.info(
        "%s: wrote %d donor cell-tensor .pt files + manifest to %s",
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
    parser.add_argument("--min-cells-threshold", type=int, default=50)
    parser.add_argument("--max-cells-per-type", type=int, default=1000)
    parser.add_argument("--sampling-seed", type=int, default=DONOR_SAMPLING_SEED)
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
        min_cells_threshold=args.min_cells_threshold,
        max_cells_per_type=args.max_cells_per_type,
        sampling_seed=args.sampling_seed,
    )
    print(f"Task 4.1 cell-tensor build complete: SEA-AD {args.region} -> {region_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
