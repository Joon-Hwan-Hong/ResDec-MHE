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
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from src.data.cohort import Cohort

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

# Index name a Cohort's outcome/pathology Series carries (set by
# ``SeaadCohort._series``: ``s.index = pd.Index(subject_ids, name="subject_id")``).
# The Cohort Protocol (src/data/cohort.py) requires aligning by
# ``.reindex(subject_ids)`` on a donor-id index, never a positional zip.
_DONOR_INDEX_NAME = "subject_id"


def assert_checkpoint_panel(genes: list[str]) -> None:
    """Build-gate: ``genes`` must equal the frozen 4785-gene checkpoint panel.

    Compares ``list(genes)`` to ``data/precomputed/gene_names.npy`` (the panel
    the ROSMAP checkpoint was trained on) EXACTLY: length first, then
    element-wise order. A mismatch means the model would read genes into the
    wrong input columns, so this raises rather than silently mis-scoring.

    Raises
    ------
    ValueError
        If the on-disk panel file is not 4785 genes (self-anchor), or ``genes``
        differs from the checkpoint panel in length or order.
    """
    panel = list(np.load(_CHECKPOINT_PANEL_NPY, allow_pickle=True))
    # Self-anchor: the gate certifies against 4785, not merely against whatever
    # the on-disk panel happens to hold. If the panel file were ever replaced by
    # a wrong-length export (e.g. the stale 4796), the gate must still reject.
    if len(panel) != _N_GENES_CHECKPOINT:
        raise ValueError(
            f"checkpoint panel file has {len(panel)} genes, expected "
            f"{_N_GENES_CHECKPOINT} ({_CHECKPOINT_PANEL_NPY})"
        )
    genes = list(genes)
    if len(genes) != len(panel):
        raise ValueError(
            f"gene panel has {len(genes)} genes, checkpoint expects "
            f"{len(panel)} ({_N_GENES_CHECKPOINT}); inputs must be on the frozen "
            "checkpoint panel"
        )
    if genes != panel:
        first = next(
            (i for i, (g, p) in enumerate(zip(genes, panel)) if g != p), None
        )
        raise ValueError(
            f"gene order differs from the {_N_GENES_CHECKPOINT}-gene checkpoint "
            f"panel (first mismatch at index {first}: {genes[first]!r} != "
            f"{panel[first]!r}); inputs must match the checkpoint gene order"
        )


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
        If any requested donor has no pseudobulk ``.pt`` (a fully-NaN row), the
        loaded pseudobulk does not have 31 cell types and 4785 genes, or the gene
        axis does not match the frozen checkpoint panel.
    """
    genes = list(np.load(gene_names_npy, allow_pickle=True))
    array = load_pseudobulk_matrix(Path(pseudobulk_dir), list(donor_ids))

    # load_pseudobulk_matrix fills a requested-but-missing donor's row with all
    # NaN (warning only). A NaN feature row would silently pair with a real
    # outcome and NaN-out the headline metric, so a missing .pt is a hard error.
    missing = [d for d, row in zip(donor_ids, array) if np.isnan(row).all()]
    if missing:
        raise ValueError(
            f"no pseudobulk .pt for donor(s) {missing} in {pseudobulk_dir}; "
            "SEA-AD donor_ids must all have a precomputed pseudobulk row"
        )

    # The gene axis is verified against gene_names.npy below; verify the CELL-TYPE
    # axis order too. load_pseudobulk_matrix does not surface the per-donor
    # cell_type_order, so read the first donor's .pt directly (the builder writes
    # every donor identically, so the first is representative). This closes the
    # flatten alignment's silent dependency on the upstream cell-axis order.
    first_pt = Path(pseudobulk_dir) / f"{donor_ids[0]}.pt"
    first = torch.load(first_pt, map_location="cpu", weights_only=False)
    pt_cell_types = list(first.get("cell_type_order") or [])
    if pt_cell_types != list(CELL_TYPE_ORDER):
        raise ValueError(
            f"pseudobulk cell-type order in {first_pt} does not match "
            "CELL_TYPE_ORDER (the 31 Siletti superclusters in checkpoint order); "
            "the (cell_type, gene) flatten alignment depends on this axis"
        )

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

    # Exact-order build-gate: every load confirms the gene axis is the frozen
    # checkpoint panel (Task 1.4).
    assert_checkpoint_panel(genes)

    return array, list(donor_ids), list(CELL_TYPE_ORDER), genes


def build_region_pseudobulk(
    pb_by_region: dict[str, np.ndarray],
    primary: str = "DFC",
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``region_pseudobulk`` + ``region_mask`` from per-region matrices.

    This is the design-PREFERRED model input: a full six-region tensor with the
    SEA-AD sampled regions placed on their crosswalk slots and the unsampled
    slots zero-filled with a False mask. For the DFC-only case it is numerically
    identical to the single-region ``pseudobulk`` auto-expansion in
    ``full_model.py:611-620`` (which puts one region in the ``PFC_REGION_IDX``
    slot with a mask True there and False elsewhere), so a DFC-only transport run
    matches the checkpoint's primary-region training exactly.

    Parameters
    ----------
    pb_by_region
        ``{region_name: array}`` where each ``array`` has shape
        ``(n_donor, 31, 4785)`` and every region shares the SAME donor count and
        row order. ``region_name`` must be a key of the SEA-AD crosswalk
        (``DFC`` / ``MTG`` / ``MEC``).
    primary
        The anchor region that occupies the primary PFC slot; it MUST be present
        in ``pb_by_region``. Defaults to ``"DFC"``.

    Returns
    -------
    tuple
        ``(region_pb, region_mask)`` with shapes ``(n_donor, 6, 31, 4785)``
        float and ``(n_donor, 6)`` bool. ``region_mask[:, s]`` is True exactly
        for the crosswalk slots ``s`` of the supplied regions.

    Raises
    ------
    ValueError
        If ``pb_by_region`` is empty, ``primary`` is absent, a region name is
        outside the crosswalk, ``primary`` does not crosswalk to the PFC slot,
        the region arrays do not share the same ``(n, n_ct, n_gene)`` shape, or
        the arrays are not on the 31-cell-type / 4785-gene checkpoint axes.
    """
    if not pb_by_region:
        raise ValueError("pb_by_region is empty; provide at least the primary region")
    if primary not in pb_by_region:
        raise ValueError(
            f"primary region {primary!r} absent from pb_by_region "
            f"(keys={sorted(pb_by_region)})"
        )

    unknown = [r for r in pb_by_region if r not in _SEAAD_REGION_CROSSWALK]
    if unknown:
        raise ValueError(
            f"region name(s) {unknown} outside the SEA-AD crosswalk "
            f"{sorted(_SEAAD_REGION_CROSSWALK)}"
        )

    # The primary region must crosswalk to the PFC slot; that is what makes the
    # DFC-only case identical to full_model.py's single-region auto-expansion,
    # which fills PFC_REGION_IDX (the checkpoint's primary training region).
    if REGION_ORDER.index(_SEAAD_REGION_CROSSWALK[primary]) != PFC_REGION_IDX:
        raise ValueError(
            f"primary region {primary!r} crosswalks to "
            f"{_SEAAD_REGION_CROSSWALK[primary]!r}, not the PFC primary slot"
        )

    shapes = {r: np.asarray(a).shape for r, a in pb_by_region.items()}
    n_set = {s[0] for s in shapes.values()}
    if len(n_set) != 1:
        raise ValueError(
            f"region arrays must share the same donor count (n); got {shapes}"
        )
    ref_shape = next(iter(shapes.values()))
    mismatched = {r: s for r, s in shapes.items() if s != ref_shape}
    if mismatched:
        raise ValueError(
            f"region arrays must share the same (n, n_ct, n_gene) shape; "
            f"reference={ref_shape}, mismatched={mismatched}"
        )

    n, n_ct, n_gene = ref_shape
    # Gate the (cell-type, gene) axes here: this function is public + importable,
    # and a wrong-shaped array would otherwise build a silently-wrong region
    # tensor that only trips much later at the model's GeneGate.
    if n_ct != N_CELL_TYPES or n_gene != _N_GENES_CHECKPOINT:
        raise ValueError(
            f"region arrays have n_cell_types={n_ct}, n_genes={n_gene}; "
            f"checkpoint expects {N_CELL_TYPES} cell types and "
            f"{_N_GENES_CHECKPOINT} genes"
        )
    ref_dtype = np.asarray(next(iter(pb_by_region.values()))).dtype
    region_pb = np.zeros((n, N_REGIONS, n_ct, n_gene), dtype=ref_dtype)
    region_mask = np.zeros((n, N_REGIONS), dtype=bool)

    for region, arr in pb_by_region.items():
        slot = REGION_ORDER.index(_SEAAD_REGION_CROSSWALK[region])
        region_pb[:, slot] = np.asarray(arr)
        region_mask[:, slot] = True

    return region_pb, region_mask


def align_outcome(
    cohort: "Cohort",
    name: str,
    donor_ids: list[str],
) -> np.ndarray:
    """Return cognition outcome ``name`` reindexed to ``donor_ids`` as a float array.

    Delegates the construct definition entirely to the cohort adapter (the
    harmonized composite is ``SeaadCohort.outcome("harmonized_composite")``; it
    is NOT re-derived here) and aligns it to the pseudobulk donor order via the
    Cohort Protocol's ``.reindex(subject_ids)`` contract. A donor absent from the
    outcome Series becomes ``NaN`` (never dropped), preserving row correspondence
    with the pseudobulk tensor.

    The primary transport outcome is ``harmonized_composite`` (the last-visit IRT
    4-domain z-mean, defined on the widest donor set). ``casi`` (Last CASI Score)
    and ``mmse`` (Last MMSE Score) are convergence checks on narrower donor sets.

    Parameters
    ----------
    cohort
        Any :class:`src.data.cohort.Cohort` whose ``outcome(name)`` returns a
        per-donor Series indexed by donor id.
    name
        Outcome construct name (``harmonized_composite`` / ``casi`` / ``mmse``).
    donor_ids
        Pseudobulk donor order to align the outcome to.

    Returns
    -------
    np.ndarray
        Shape ``(len(donor_ids),)`` float64, NaN where a donor is absent from the
        outcome Series.

    Raises
    ------
    ValueError
        If the Series is not indexed by donor id (``index.name`` is not
        ``"subject_id"``), which would make ``.reindex`` a silent mislabel.
    """
    series = cohort.outcome(name)
    if getattr(series.index, "name", None) != _DONOR_INDEX_NAME:
        raise ValueError(
            f"cohort.outcome({name!r}) must be indexed by donor id "
            f"(index.name == {_DONOR_INDEX_NAME!r}); got "
            f"{getattr(series.index, 'name', None)!r}. Aligning a non-donor-id "
            "index via .reindex would silently mislabel donors "
            "(Cohort Protocol, src/data/cohort.py)."
        )
    return series.reindex(list(donor_ids)).to_numpy(dtype=float)


__all__ = [
    "align_outcome",
    "assert_checkpoint_panel",
    "build_region_pseudobulk",
    "load_seaad_pseudobulk_matrix",
]
