"""SEA-AD ``cell_data`` + ``cell_offsets`` builder (Analysis 2, Phase 4.1).

The full-stack (EXPLORATORY) efficacy-transport arm scores SEA-AD donors with
the frozen ROSMAP-trained ResDec-MHE deep encoder, which consumes per-donor
cell-level tensors in the deployed flat layout: ``cell_data [total_cells, 4785]``
(individual cell rows, concatenated in cell-type order) plus ``cell_offsets [32]``
(cumulative row boundaries, ``n_cell_types + 1``). This module holds the pure,
unit-testable core that turns per-(cell type) normalized cell matrices into that
pair; the h5ad streaming lives in the ``__main__``-guarded driver
``scripts/resdec_mhe/resilience_ops/build_seaad_cell_tensors.py``.

Deployed ROSMAP recipe reproduced here EXACTLY (verified from code):

  * Normalization (shared with the Phase-3.1 pseudobulk substrate). The deep
    encoder was trained on ``adata.X`` after ``preprocessing.py`` STEP 5 subsets
    to the fixed panel FIRST (line 501) and STEP 6 runs
    ``sc.pp.normalize_total(target_sum=1e4)`` then ``sc.pp.log1p`` (lines
    517-518). ``datasets.py::_get_cell_level_data`` (line 722) then takes the
    SAMPLED cell rows of that already-normalized ``X`` verbatim, and
    ``_compute_pseudobulk`` (line 554) takes their per-cell-type MEAN. So the
    cell rows and the pseudobulk are on the SAME ``log1p(CP10k)``-on-4785-panel
    scale; ``cell_data`` is those rows, un-meaned. The driver reuses the
    Phase-3.1 normalization (``build_seaad_pseudobulk.normalize_present_chunk``)
    so no second normalization is introduced.

  * Sampling (``CellSampler`` semantics, ``cell_sampling.py`` lines 104-135, the
    deployed ``max_cells_per_type=1000, min_cells_threshold=50,
    strategy="random"`` config). Per cell type with ``n`` cells: ``n < 50`` ->
    KEEP NONE (the cell type is dropped, its offset does not advance);
    ``n <= 1000`` -> keep ALL ``n`` rows; ``n > 1000`` -> ``rng.choice(n, 1000,
    replace=False)``. The deployed loader advances ONE ``rng`` across the
    ``CELL_TYPE_ORDER`` loop within a subject, so this core creates a single
    ``np.random.default_rng(seed)`` and advances it across cell types; the driver
    passes ``seed=42`` with a FRESH generator per donor (order-independent across
    donors; exact barcodes need not match ROSMAP, only the sampling rule).

  * Layout. ``cell_data`` concatenates the retained rows of each cell type in
    :data:`src.data.constants.CELL_TYPE_ORDER` order.
    ``cell_offsets[0] = 0`` and ``cell_offsets[i + 1] = cell_offsets[i] +
    n_kept_i``, so ``cell_offsets[-1] == cell_data.shape[0]``. A dropped or absent
    cell type contributes ``n_kept = 0`` and leaves the offset unchanged.
"""
from __future__ import annotations

import numpy as np

# Re-exported so the driver (and the panel-gate test) reach the frozen 4785-gene
# name-order gate through this module. ``assert_checkpoint_panel`` validates gene
# SYMBOLS against ``data/precomputed/gene_names.npy``; the width-only gate in
# ``build_cell_data`` is the synthetic-testable complement (matrices carry no
# names).
from src.analysis.replication.seaad_model_inputs import (
    _N_GENES_CHECKPOINT,
    assert_checkpoint_panel,
)
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES


def build_cell_data(
    cells_by_ct: dict[str, np.ndarray],
    min_cells_threshold: int = 50,
    max_cells_per_type: int = 1000,
    seed: int = 0,
    *,
    n_genes: int = _N_GENES_CHECKPOINT,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample + concatenate per-cell-type rows into ``(cell_data, cell_offsets)``.

    Reproduces the deployed ROSMAP ``CellSampler`` rule and flat layout (see the
    module docstring). Cell types are iterated in
    :data:`src.data.constants.CELL_TYPE_ORDER`; a single
    ``np.random.default_rng(seed)`` is advanced across that loop, matching the
    deployed single-``rng``-per-subject sampler.

    Parameters
    ----------
    cells_by_ct
        ``{cell_type_name: array}`` mapping a Siletti-31 cell-type name to that
        (donor's) NORMALIZED cell rows, shape ``[n_cells, n_genes]`` on the
        4785-gene checkpoint panel. Missing cell types may be absent from the
        dict (treated as zero cells). Every key MUST be in
        :data:`CELL_TYPE_ORDER`.
    min_cells_threshold
        Cell types with fewer cells are dropped (kept row count 0). Default 50.
    max_cells_per_type
        Cap per cell type; more cells are down-sampled without replacement.
        Default 1000.
    seed
        Seed for the per-call ``np.random.default_rng`` (the driver passes 42 per
        donor). Default 0.
    n_genes
        Expected gene-axis width (keyword-only). Defaults to the 4785-gene
        checkpoint panel; also fixes the width of the empty-donor output. A
        non-empty cell matrix whose width differs raises.

    Returns
    -------
    tuple
        ``(cell_data, cell_offsets)`` where ``cell_data`` is float32
        ``[total_cells, n_genes]`` (the retained rows, in cell-type order) and
        ``cell_offsets`` is int64 ``[N_CELL_TYPES + 1]`` cumulative row offsets
        with ``cell_offsets[-1] == cell_data.shape[0]``.

    Raises
    ------
    ValueError
        If ``cells_by_ct`` carries a key outside ``CELL_TYPE_ORDER``, a cell
        matrix is not 2D, or a non-empty cell matrix's gene-axis width differs
        from ``n_genes``.
    """
    if min_cells_threshold < 0 or max_cells_per_type < 1:
        raise ValueError(
            f"invalid thresholds: min_cells_threshold={min_cells_threshold}, "
            f"max_cells_per_type={max_cells_per_type}"
        )
    unknown = set(cells_by_ct) - set(CELL_TYPE_ORDER)
    if unknown:
        raise ValueError(
            f"cells_by_ct has cell types not in CELL_TYPE_ORDER: {sorted(unknown)}"
        )

    rng = np.random.default_rng(seed)
    offsets = np.zeros(N_CELL_TYPES + 1, dtype=np.int64)
    parts: list[np.ndarray] = []

    for i, ct in enumerate(CELL_TYPE_ORDER):
        mat = cells_by_ct.get(ct)
        if mat is None:
            n = 0
        else:
            mat = np.asarray(mat)
            if mat.ndim != 2:
                raise ValueError(
                    f"cells_by_ct[{ct!r}] must be 2D [n_cells, n_genes]; got "
                    f"shape {mat.shape}"
                )
            n = mat.shape[0]
            if n > 0 and mat.shape[1] != n_genes:
                raise ValueError(
                    f"cells_by_ct[{ct!r}] has {mat.shape[1]} genes, expected "
                    f"{n_genes} (the 4785-gene checkpoint panel)"
                )

        if n < min_cells_threshold:
            n_kept = 0  # dropped: offset does not advance across this cell type
        elif n <= max_cells_per_type:
            parts.append(np.ascontiguousarray(mat, dtype=np.float32))
            n_kept = n
        else:
            chosen = rng.choice(n, size=max_cells_per_type, replace=False)
            parts.append(np.ascontiguousarray(mat[chosen], dtype=np.float32))
            n_kept = int(max_cells_per_type)

        offsets[i + 1] = offsets[i] + n_kept

    if parts:
        cell_data = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    else:
        cell_data = np.empty((0, n_genes), dtype=np.float32)

    return cell_data, offsets


__all__ = ["assert_checkpoint_panel", "build_cell_data"]
