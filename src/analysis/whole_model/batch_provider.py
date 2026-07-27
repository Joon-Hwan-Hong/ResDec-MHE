"""SEA-AD interpretability batch provider for the whole-model program (Phase 1).

Assembles, from the already-built Phase-0 SEA-AD outputs, a model batch dict for
one SEA-AD region that is STRUCTURALLY IDENTICAL to a ROSMAP
``dm.val_dataloader()`` batch, so the deployed interpretability attribution code
(captum / gradient-shap / attention / loco / ccc / counterfactuals) runs UNCHANGED
on SEA-AD. Faithfulness is the whole point: the batch keys, shapes, dtypes, the
per-donor cell-offset running convention, and the CCC-edge construction all match
the deployed ROSMAP pipeline.

How the batch is assembled
--------------------------
1. For each donor a per-donor sample dict is built from the Phase-0 ``.pt`` files
   (``pseudobulk`` / ``cell_type_mask`` / ``cell_counts`` from the pseudobulk
   ``.pt``; ``cell_data`` / ``cell_offsets`` from the cell-tensors ``.pt``), the
   raw LIANA parquet (CCC edges via ``build_subject_ccc_features``), and the
   cohort-sourced ``pathology`` / ``cognition`` / ``metadata`` vectors. A single
   ``region_pseudobulk [6, 31, 4785]`` (zeros except this region's NATIVE
   anatomical slot = this donor's pseudobulk) and ``region_mask [6]`` (that slot
   True) are attached so the multiregion collate + all downstream scripts (which
   read ``region_pseudobulk``) work.
2. The per-donor samples are collated with the DEPLOYED
   ``collate_for_hgt_multiregion`` (``src/data/collate.py``) -- the exact function
   the ROSMAP val dataloader uses -- so the running cell-offset and per-donor node
   offset (``31 * i``) arithmetic is not re-implemented here. Because each sample
   carries a pre-stacked 3-D ``region_pseudobulk``, the collate takes its
   ``pre_stacked`` fast path and ``torch.stack``s the region tensors.

Region routing (D28: native anatomical slot, superseding the earlier uniform-PFC
choice) -----------------------------------------------------------------------
Each SEA-AD region lands in ITS OWN anatomical slot of ROSMAP's 6-slot
``region_pseudobulk`` (``src/data/constants.REGION_ORDER`` = PFC/AG/MTC/EC/HC/TH),
read from the pseudobulk ``.pt``'s ``region_slot`` field: DFC->PFC, AnG->AG,
MTG/ITG/STG->MTC, MEC/LEC->EC, HIP->HC (this mapping was already computed and
stored by Phase 0's ``build_seaad_pseudobulk.py`` ``REGION_INPUTS`` table; it was
simply not read here before D28). V1C and FI carry the pipeline's OOD sentinel
(``region_slot == N_REGIONS``, no anatomical analog among the 6 slots) and fall
back to the PFC slot with a logged caveat, not a claimed anatomical match. Because
the batch supplies ``region_pseudobulk`` explicitly, the model consumes it through
the region-provided branch (``full_model.py:606-610``), so this native routing
reaches the encoder's HGT region-attention exactly as it would for a ROSMAP donor
whose real data happens to live in that one slot. TH (anterior thalamus) has no
SEA-AD analog among the 10 local regions and stays permanently unpopulated.

Each SEA-AD batch remains single-region (this region's donors, this region's
slot) -- regions are never merged into one multi-region-per-donor batch. Donor
coverage overlap across SEA-AD's 10 regions (only 32 of 84 union donors have all
10) is therefore irrelevant to this routing: a donor's batch membership never
depends on what other regions that donor also has.

Why this supersedes the prior uniform-PFC choice: an empirical bracket (D28,
``docs/handoffs/whole-model-goal-decisions.md``) showed that collapsing ROSMAP's
own real multi-slot ``region_pseudobulk`` down to PFC-only drops residual per-CT
concordance to Spearman 0.878 against the deployed result, with the discordance
concentrated entirely in hippocampal / cerebellar / subcortical cell types whose
real signal lives in non-PFC anatomy -- exactly the structure uniform-PFC routing
discarded on the SEA-AD side. The previously-documented ROSMAP-vs-SEA-AD
input-regime asymmetry (ROSMAP multi-slot vs SEA-AD forced-PFC) is resolved by
this change: SEA-AD now also routes through its true anatomical slot, the same
way ROSMAP already does.

Cohort-sourced vectors
-----------------------
``pathology`` / ``cognition`` / ``metadata`` are not in any ``.pt``; they come from
:class:`src.data.cohorts.seaad.SeaadCohort` (region-agnostic donor metadata merged
by ``Donor ID``) via the existing pure builders in
``src.analysis.replication.seaad_batch`` (``build_seaad_metadata_vector`` /
``build_seaad_pathology_vector``). Age z-scoring uses ROSMAP fold-train stats
passed in as ``age_mean`` / ``age_std`` (never a leaked SEA-AD statistic). NaN
values from a donor absent from a construct are passed through, not imputed: donor
filtering / NaN handling is the caller's responsibility (matching the seaad_batch
builders' contract).
"""
from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from src.analysis.replication.seaad_batch import (
    build_seaad_metadata_vector,
    build_seaad_pathology_vector,
)
from src.analysis.replication.seaad_model_inputs import _N_GENES_CHECKPOINT
from src.data.collate import collate_for_hgt_multiregion
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX
from src.data.liana_processing import build_subject_ccc_features

if TYPE_CHECKING:
    from src.data.cohorts.seaad import SeaadCohort

logger = logging.getLogger(__name__)

# batch_provider.py lives at src/analysis/whole_model/; parents[3] is the repo root
# (mirrors seaad_model_inputs.py's anchoring).
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Phase-0 SEA-AD output roots (verified on disk). Overridable per-call.
DEFAULT_PSEUDOBULK_ROOT = _REPO_ROOT / "outputs" / "replication" / "seaad" / "pseudobulk"
DEFAULT_CELL_TENSORS_ROOT = _REPO_ROOT / "outputs" / "replication" / "seaad" / "cell_tensors"
DEFAULT_LIANA_ROOT = _REPO_ROOT / "data" / "liana_cache"

# Cohort construct names.
_DEFAULT_COGNITION_OUTCOME = "harmonized_composite"
_DEFAULT_GPATH_PATHOLOGY = "neuropath_gpath_mirror"

# The region-wide cohort reads (:func:`_region_lookup`), memoised per cohort instance.
# A cohort serves ONE region, and the three reads below return the whole region's
# construct, which is then reindexed onto whichever donors a call asks for. Keys are held
# weakly, so a cohort that goes out of scope takes its entry with it.
_REGION_LOOKUPS: weakref.WeakKeyDictionary[Any, dict[tuple[str, str], Any]] = (
    weakref.WeakKeyDictionary()
)


def _region_lookup(cohort: Any, key: tuple[str, str], build: Callable[[], Any]) -> Any:
    """One region-wide cohort read, computed on first use and reused afterwards.

    ``build_seaad_region_batch`` is called once per donor-chunk (one call per donor on
    the per-donor attribution paths), and the cognition outcome, the gpath pathology and
    the covariate frame do not vary with the chunk. ``key`` names the construct as well
    as its kind, so two constructs of the same kind never collide.

    The returned pandas object is SHARED across calls; every consumer here reindexes it,
    which copies, and none mutates it in place.
    """
    per_cohort = _REGION_LOOKUPS.get(cohort)
    if per_cohort is None:
        per_cohort = {}
        _REGION_LOOKUPS[cohort] = per_cohort
    if key not in per_cohort:
        per_cohort[key] = build()
    return per_cohort[key]


def _load_ccc_edges(
    liana_root: Path, region: str, donor: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-donor CCC edges from the RAW LIANA parquet, exactly as the deployed path.

    Reads ``<liana_root>/seaad_<region>/liana_<donor>.parquet`` and calls
    ``build_subject_ccc_features`` (no ``filter_liana_results`` pre-filter, no
    ``magnitude_rank`` threshold) with ``cell_types=CELL_TYPE_ORDER``, matching the
    deployed ROSMAP path (``datasets.py:737-755``). A missing parquet yields empty
    edge tensors (``[2, 0]`` / ``[0]`` / ``[0, 1]``) and a warning -- never a crash.
    """
    path = Path(liana_root) / f"seaad_{region}" / f"liana_{donor}.parquet"
    if not path.is_file():
        logger.warning(
            "no LIANA parquet for donor %s (region %s) at %s; using empty edges",
            donor, region, path,
        )
        return (
            torch.zeros(2, 0, dtype=torch.long),
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, 1, dtype=torch.float32),
        )
    feats = build_subject_ccc_features(
        pd.read_parquet(path), CELL_TYPE_ORDER, compute_adjacency=False,
    )
    return (
        torch.from_numpy(feats["edge_index"]).long(),
        torch.from_numpy(feats["edge_type"]).long(),
        torch.from_numpy(feats["edge_attr"]).float(),
    )


def _load_donor_sample(
    region: str,
    donor: str,
    *,
    pathology_row: np.ndarray,
    cognition_value: float,
    metadata_row: np.ndarray,
    pseudobulk_root: Path,
    cell_tensors_root: Path,
    liana_root: Path,
) -> dict[str, torch.Tensor | str]:
    """Build the per-donor sample dict the deployed collate consumes.

    Places the donor's pseudobulk in its NATIVE anatomical slot of a single-region
    ``region_pseudobulk [6, 31, 4785]``, read from the ``.pt``'s own ``region_slot``
    field (D28: this was previously hardcoded to PFC slot 0 for every region,
    discarding real anatomical routing; ``region_slot`` was already computed and
    stored by Phase 0's ``build_seaad_pseudobulk.py`` -- DFC->PFC, AnG->AG,
    MTG/ITG/STG->MTC, MEC/LEC->EC, HIP->HC -- and simply never read here). A
    ``region_slot`` equal to ``N_REGIONS`` (the pipeline's OOD sentinel, currently
    V1C and FI: neither has an anatomical analog among ROSMAP's 6 slots) falls back
    to the PFC slot with an explicit logged caveat, so those two regions' batches
    remain well-formed but are not claimed to be anatomically routed. Validates the
    per-donor cell-offset invariant (start 0, end ``n_cells``, non-decreasing) before
    collation shifts it.
    """
    pb_pt = torch.load(
        Path(pseudobulk_root) / region / f"{donor}.pt",
        map_location="cpu",
        weights_only=False,
    )
    pseudobulk = pb_pt["pseudobulk"].float()
    if tuple(pseudobulk.shape) != (N_CELL_TYPES, _N_GENES_CHECKPOINT):
        raise ValueError(
            f"donor {donor} (region {region}) pseudobulk shape "
            f"{tuple(pseudobulk.shape)} != ({N_CELL_TYPES}, {_N_GENES_CHECKPOINT})"
        )
    # The (cell_type, gene) flatten alignment depends on the cell axis being the
    # 31 Siletti superclusters in checkpoint order (build_subject_ccc_features maps
    # source/target NAMES via CELL_TYPE_ORDER, so a mislabeled axis would silently
    # mis-route both pseudobulk and edges).
    if list(pb_pt.get("cell_type_order") or []) != list(CELL_TYPE_ORDER):
        raise ValueError(
            f"donor {donor} (region {region}) pseudobulk cell_type_order does not "
            "match CELL_TYPE_ORDER (the 31 Siletti superclusters in checkpoint order)"
        )
    cell_type_mask = pb_pt["cell_type_mask"].bool()
    cell_counts = pb_pt["cell_counts"].long()

    ct_pt = torch.load(
        Path(cell_tensors_root) / region / f"{donor}.pt",
        map_location="cpu",
        weights_only=False,
    )
    cell_data = ct_pt["cell_data"].float()
    cell_offsets = ct_pt["cell_offsets"].long()
    # Symmetric with the pseudobulk guards: the cell-tensor .pt must share the
    # checkpoint gene panel AND the CELL_TYPE_ORDER grouping. cell_offsets[32]
    # partition cell_data rows into cell-type groups in CELL_TYPE_ORDER, so a
    # different order (or gene width) would silently mis-group / mis-align cells.
    if cell_data.ndim != 2 or int(cell_data.shape[1]) != _N_GENES_CHECKPOINT:
        raise ValueError(
            f"donor {donor} (region {region}) cell_data shape "
            f"{tuple(cell_data.shape)} != [n_cells, {_N_GENES_CHECKPOINT}]"
        )
    if list(ct_pt.get("cell_type_order") or []) != list(CELL_TYPE_ORDER):
        raise ValueError(
            f"donor {donor} (region {region}) cell-tensor cell_type_order does not "
            "match CELL_TYPE_ORDER (the 31 Siletti superclusters in checkpoint order)"
        )
    if tuple(cell_offsets.shape) != (N_CELL_TYPES + 1,):
        raise ValueError(
            f"donor {donor} (region {region}) cell_offsets shape "
            f"{tuple(cell_offsets.shape)} != ({N_CELL_TYPES + 1},)"
        )
    n_cells = int(cell_data.shape[0])
    if int(cell_offsets[0]) != 0 or int(cell_offsets[-1]) != n_cells:
        raise ValueError(
            f"donor {donor} (region {region}) cell_offsets must start at 0 and end "
            f"at cell_data.shape[0]={n_cells}; got first={int(cell_offsets[0])}, "
            f"last={int(cell_offsets[-1])}"
        )
    if torch.any(torch.diff(cell_offsets) < 0):
        raise ValueError(
            f"donor {donor} (region {region}) cell_offsets must be non-decreasing"
        )

    edge_index, edge_type, edge_attr = _load_ccc_edges(liana_root, region, donor)

    # Single-region region_pseudobulk: the region's NATIVE anatomical slot (D28),
    # read from the .pt's own region_slot (written by build_seaad_pseudobulk.py's
    # REGION_INPUTS table). N_REGIONS (one past the 6 real slots) is that table's
    # OOD sentinel for V1C/FI (no anatomical analog among PFC/AG/MTC/EC/HC/TH) --
    # those fall back to the PFC slot, logged, rather than routed.
    region_slot_native = int(pb_pt.get("region_slot", N_REGIONS))
    if region_slot_native == N_REGIONS:
        logger.warning(
            "region %s has no anatomical model slot (OOD; donor %s) -- routing its "
            "pseudobulk into the PFC slot as a documented fallback, not a claimed "
            "anatomical match",
            region, donor,
        )
        native_slot = PFC_REGION_IDX
    elif 0 <= region_slot_native < N_REGIONS:
        native_slot = region_slot_native
    else:
        raise ValueError(
            f"donor {donor} (region {region}) has an invalid region_slot "
            f"{region_slot_native} (expected 0..{N_REGIONS - 1} or the OOD sentinel "
            f"{N_REGIONS})"
        )
    region_pb = torch.zeros(N_REGIONS, N_CELL_TYPES, _N_GENES_CHECKPOINT, dtype=torch.float32)
    region_pb[native_slot] = pseudobulk
    region_mask = torch.zeros(N_REGIONS, dtype=torch.bool)
    region_mask[native_slot] = True

    return {
        "subject_id": donor,
        "pseudobulk": pseudobulk,
        "cell_type_mask": cell_type_mask,
        "cell_counts": cell_counts,
        "cell_data": cell_data,
        "cell_offsets": cell_offsets,
        "ccc_edge_index": edge_index,
        "ccc_edge_type": edge_type,
        "ccc_edge_attr": edge_attr,
        "pathology": torch.from_numpy(np.asarray(pathology_row)).float(),
        "cognition": torch.tensor([cognition_value], dtype=torch.float32),
        "metadata": torch.from_numpy(np.asarray(metadata_row)).float(),
        "region_pseudobulk": region_pb,
        "region_mask": region_mask,
    }


def seaad_region_roster(cohort: "SeaadCohort") -> list[str]:
    """The full SEA-AD donor roster for a region, in batch row order.

    Single source of truth for ``build_seaad_region_batch(donors=None)`` and any chunked
    caller: the roster is the cohort outcome index (construct-independent; == the donor
    ``.pt`` stems).
    """
    return list(
        _region_lookup(
            cohort,
            ("outcome", _DEFAULT_COGNITION_OUTCOME),
            lambda: cohort.outcome(_DEFAULT_COGNITION_OUTCOME),
        ).index
    )


def build_seaad_region_batch(
    region: str,
    cohort: "SeaadCohort",
    *,
    donors: list[str] | None = None,
    age_mean: float | None = None,
    age_std: float | None = None,
    metadata_mode: str = "faithful",
    pathology_mode: str = "composite",
    cognition_outcome: str = _DEFAULT_COGNITION_OUTCOME,
    gpath_pathology: str = _DEFAULT_GPATH_PATHOLOGY,
    pseudobulk_root: str | Path = DEFAULT_PSEUDOBULK_ROOT,
    cell_tensors_root: str | Path = DEFAULT_CELL_TENSORS_ROOT,
    liana_root: str | Path = DEFAULT_LIANA_ROOT,
) -> dict:
    """Assemble a ROSMAP-identical model batch for one SEA-AD region.

    The returned dict has the exact keys / shapes / dtypes a ROSMAP
    ``collate_for_hgt_multiregion`` batch carries (``pseudobulk [B, 31, 4785]``,
    ``cell_type_mask [B, 31]``, ``cell_counts [B, 31]``, ``pathology [B, 3]``,
    ``cognition [B, 1]``, ``ccc_edge_index [2, E]`` / ``ccc_edge_type [E]`` /
    ``ccc_edge_attr [E, 1]``, ``cell_data [total, 4785]``, ``cell_offsets [B, 32]``,
    ``region_pseudobulk [B, 6, 31, 4785]``, ``region_mask [B, 6]``, ``metadata
    [B, 8]``, ``subject_ids``, ``batch_size``), so the deployed attribution code runs
    unchanged. Region routing (D28): this region's donors land in ITS NATIVE
    anatomical slot (DFC->PFC, AnG->AG, MTG/ITG/STG->MTC, MEC/LEC->EC, HIP->HC);
    V1C/FI (OOD, no anatomical analog) fall back to the PFC slot with a logged
    caveat.

    Parameters
    ----------
    region
        SEA-AD region name (e.g. ``"DFC"`` / ``"LEC"``). Selects the per-donor
        ``.pt`` directories and the ``seaad_<region>`` LIANA cache.
    cohort
        A :class:`SeaadCohort` for ``region`` (source of the donor roster and the
        cohort-sourced pathology / cognition / covariate vectors).
    donors
        Donor IDs to batch, in row order. ``None`` -> the full cohort roster for the
        region (the sorted pseudobulk ``.pt`` stems).
    age_mean, age_std
        ROSMAP fold-train age stats for metadata z-scoring. Required when
        ``metadata_mode="faithful"`` (passed through to
        ``build_seaad_metadata_vector``, which raises if unset).
    metadata_mode
        ``"faithful"`` (real sex/age, apoe missing) or ``"zeros"`` (all-zero FiLM
        ablation).
    pathology_mode
        ``"composite"`` (``[gpath_mirror, 0, 0]``) or ``"zeros"``.
    cognition_outcome
        Cohort outcome name carried in the ``cognition`` key (structural parity with
        ROSMAP; inference-only, not a target). Default ``harmonized_composite``.
    gpath_pathology
        Cohort pathology name feeding the gpath slot. Default
        ``neuropath_gpath_mirror``.
    pseudobulk_root, cell_tensors_root, liana_root
        Phase-0 output roots (default the real on-disk dirs).

    Returns
    -------
    dict
        The collated batch (``collate_for_hgt_multiregion`` output).

    Raises
    ------
    ValueError
        If ``donors`` is empty, or a donor's on-disk tensors violate the shape /
        cell-type-order / cell-offset contract.
    """
    cognition_series = _region_lookup(
        cohort,
        ("outcome", cognition_outcome),
        lambda: cohort.outcome(cognition_outcome),
    )
    if donors is None:
        donors = seaad_region_roster(cohort)
    else:
        donors = list(donors)
    if not donors:
        raise ValueError(
            f"no donors to batch for region {region!r} "
            "(empty donors list / empty cohort roster)"
        )

    # Cohort-sourced per-donor vectors, aligned to donor row order (NaN where a
    # donor is absent from a construct; not imputed -- caller's responsibility).
    cognition = cognition_series.reindex(donors).to_numpy(dtype=float)
    gpath = _region_lookup(
        cohort,
        ("pathology", gpath_pathology),
        lambda: cohort.pathology(gpath_pathology),
    ).reindex(donors).to_numpy(dtype=float)
    covariates = _region_lookup(
        cohort, ("covariates", ""), cohort.covariates,
    ).reindex(donors)
    sex = covariates["sex"].to_numpy(dtype=float)
    age = covariates["age"].to_numpy(dtype=float)

    metadata = build_seaad_metadata_vector(
        sex, age, age_mean, age_std, mode=metadata_mode,
    )  # [B, 8]
    pathology = build_seaad_pathology_vector(gpath, mode=pathology_mode)  # [B, 3]

    samples = [
        _load_donor_sample(
            region,
            donor,
            pathology_row=pathology[i],
            cognition_value=float(cognition[i]),
            metadata_row=metadata[i],
            pseudobulk_root=Path(pseudobulk_root),
            cell_tensors_root=Path(cell_tensors_root),
            liana_root=Path(liana_root),
        )
        for i, donor in enumerate(donors)
    ]

    # REUSE the deployed collate (the exact ROSMAP val-dataloader collate): the
    # pre-stacked 3-D region_pseudobulk in each sample triggers its fast path, and
    # the running cell-offset + per-donor node-offset (31*i) arithmetic is done by
    # _collate_cell_data / _collate_edges, not re-implemented here.
    return collate_for_hgt_multiregion(samples)


__all__ = [
    "DEFAULT_CELL_TENSORS_ROOT",
    "DEFAULT_LIANA_ROOT",
    "DEFAULT_PSEUDOBULK_ROOT",
    "build_seaad_region_batch",
    "seaad_region_roster",
]
