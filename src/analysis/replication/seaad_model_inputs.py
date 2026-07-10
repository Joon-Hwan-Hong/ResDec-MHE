"""SEA-AD efficacy-transport model inputs (Analysis 2, Phase 1).

Assembles the tensors the ResDec-MHE inference path consumes when it scores the
SEA-AD cohort with a ROSMAP-trained checkpoint: a per-donor pseudobulk matrix on
the frozen 4785-gene checkpoint panel, the multi-region ``region_pseudobulk`` /
``region_mask`` pair the model prefers, and the aligned cognition outcome. These
are THIN verifiers/assemblers over the already-committed SEA-AD substrate (the
Phase-3 pseudobulk builder and :class:`src.data.cohorts.seaad.SeaadCohort`), not
a new pseudobulk recipe.

The SEA-AD sampled regions map onto the ROSMAP six-region axis
(:data:`src.data.constants.REGION_ORDER`) via the Phase-0 crosswalk: DFC ->
PFC (the primary slot), MTG -> MTC, MEC -> EC. The three remaining ROSMAP slots
(AG, HC, TH) are unsampled in SEA-AD and stay zero-filled with a False region
mask so the model's region attention ignores them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.data.constants import (
    CELL_TYPE_ORDER,
    N_CELL_TYPES,
    N_REGIONS,
    PFC_REGION_IDX,
    REGION_ORDER,
)

# seaad_model_inputs.py lives at src/analysis/replication/; parents[3] is the
# repo root (mirrors ``constants.py``'s ``_PROJECT_ROOT`` anchoring pattern).
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Frozen ROSMAP checkpoint gene panel: every SEA-AD model input must be on this
# exact 4785-gene order for the trained weights to be meaningful.
_CHECKPOINT_PANEL_NPY = _REPO_ROOT / "data" / "precomputed" / "gene_names.npy"
_N_GENES_CHECKPOINT = 4785

# SEA-AD sampled region -> ROSMAP REGION_ORDER slot (Phase-0 crosswalk).
# REGION_ORDER = ["PFC", "AG", "MTC", "EC", "HC", "TH"]; DFC anchors the primary
# PFC slot, MTG -> MTC, MEC -> EC.
_SEAAD_REGION_CROSSWALK: dict[str, str] = {
    "DFC": "PFC",
    "MTG": "MTC",
    "MEC": "EC",
}


def load_seaad_pseudobulk_matrix(
    pseudobulk_dir: Path,
    gene_names_npy: Path,
    donor_ids: list[str],
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Load SEA-AD per-donor pseudobulk on the 4785-gene checkpoint panel.

    A thin verifier over
    :func:`src.analysis.pseudobulk_io.load_pseudobulk_matrix` (the Phase-3
    moderation builder's loader): it assembles the per-donor
    ``(n_donor, 31, 4785)`` tensor, then confirms the cell-type and gene axes
    match the checkpoint contract. This does NOT recompute pseudobulk.

    Parameters
    ----------
    pseudobulk_dir
        Directory of per-donor ``{donor_id}.pt`` files (one region's slice),
        each a torch dict with a ``"pseudobulk"`` tensor of shape ``(31, 4785)``.
    gene_names_npy
        ``.npy`` of the gene symbols labelling axis 2, in checkpoint order.
    donor_ids
        Donor IDs to assemble the output around, in row order.

    Returns
    -------
    tuple
        ``(array, donor_ids, cell_types, genes)`` where ``array`` has shape
        ``(len(donor_ids), 31, 4785)`` float64, ``cell_types`` is
        :data:`CELL_TYPE_ORDER`, and ``genes`` is the ``gene_names_npy`` order.

    Raises
    ------
    ValueError
        If the loaded pseudobulk does not have 31 cell types and 4785 genes, or
        the gene axis does not match the frozen checkpoint panel.
    """
    genes = list(np.load(gene_names_npy, allow_pickle=True))
    array = load_pseudobulk_matrix(Path(pseudobulk_dir), list(donor_ids))

    _, n_ct, n_gene = array.shape
    if n_ct != N_CELL_TYPES:
        raise ValueError(
            f"SEA-AD pseudobulk n_cell_types={n_ct} != {N_CELL_TYPES} "
            "(checkpoint expects the 31 Siletti superclusters)"
        )
    if n_gene != _N_GENES_CHECKPOINT:
        raise ValueError(
            f"SEA-AD pseudobulk n_genes={n_gene} != {_N_GENES_CHECKPOINT} "
            "(checkpoint panel is 4785 genes)"
        )
    if len(genes) != n_gene:
        raise ValueError(
            f"gene_names length {len(genes)} != pseudobulk n_genes={n_gene} "
            f"(checkpoint panel is {_N_GENES_CHECKPOINT} genes)"
        )

    return array, list(donor_ids), list(CELL_TYPE_ORDER), genes


__all__ = ["load_seaad_pseudobulk_matrix"]
