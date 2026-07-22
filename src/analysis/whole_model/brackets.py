"""Attribution brackets (P13): ``raw`` (primary) + the EXP-074 full-stack ``scale-align``.

The whole-model attribution drivers (occlusion / LOCO / per-gene) report a PRIMARY
``raw`` result and a ``scale-align`` bracket-sensitivity arm on SEA-AD. The
scale-align transform is NOT re-implemented here: it is the EXP-074 full-stack
bracket, imported from ``scripts/resdec_mhe/resilience_ops/run_fullstack_transport.py``
(``_scale_align_apply`` / ``_scale_align_pseudobulk`` / ``_per_gene_stats`` /
``compute_rosmap_gene_stats``). This module only routes a whole-model BATCH (and its
chunked list form) through those functions so the three drivers share one code path.

Semantics carried over from EXP-074 (run_fullstack_transport.py:38-54)
----------------------------------------------------------------------
* The transform is a per-gene location-scale match
  ``x' = (x - seaad_mean) / seaad_std * rosmap_std + rosmap_mean`` on the 4785 panel,
  with the SEA-AD std floored at ``_SCALE_ALIGN_STD_FLOOR`` (1e-8).
* ROSMAP per-gene stats come from the fold-``f`` TRAIN subjects' flat features
  (``compute_rosmap_gene_stats``), so they are recomputed per fold and never leak a
  validation/SEA-AD statistic.
* SEA-AD per-gene stats are computed symmetrically from the scored-donor pseudobulk
  (``_per_gene_stats`` over the donor x cell-type rows, absent-cell-type structural
  zero rows INCLUDED, exactly as EXP-074 computes them from ``inputs.pseudobulk``).
  For a chunked (donor-split) batch list the stats are computed ONCE over the
  CONCATENATED roster and reused for every chunk: per-chunk statistics would make the
  transform depend on the memory-only chunking.
* ``pseudobulk`` is rescaled gated by ``cell_type_mask`` (absent-cell-type rows are
  structural zeros the encoder trained on as zeros, so they stay untouched);
  ``cell_data`` rows are all real cells and are rescaled in full.
* ``region_pseudobulk`` mirrors EXP-074's ``build_region_pseudobulk(pb_fold)``: the
  slots a donor actually carries (``region_mask`` True) hold the SAME scaled
  pseudobulk, and masked-off slots stay the zero rows the model ignores. Applying the
  gate as ``region_mask AND cell_type_mask`` reproduces that for the SEA-AD provider
  (which fills each region's own native anatomical slot, D28 -- not always PFC)
  without special-casing the slot index; the loop below is already slot-generic.

Bracket scope: ENCODER INPUTS ONLY (EXP-074 run_fullstack_transport.py:26-31)
-----------------------------------------------------------------------------
The EXP-074 full-stack bracket governs the encoder-input scaling and NOT the TabPFN
base term, which is always the ``raw`` bracket (the ResDec head was trained to
residualize against the raw-scale base, and the base transport's own brackets are
``raw``/``light`` -- there is no scale-align base). The drivers therefore keep the
RAW pseudobulk as the base-arm TabPFN query under both brackets, which
:func:`prepare_seaad_batches` hands back explicitly.

ROSMAP is the REFERENCE cohort: scale-align maps SEA-AD onto ROSMAP's per-gene
magnitudes, so it is undefined on ROSMAP and :func:`validate_bracket` rejects it.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

# LAYERING: this src/ module imports a scripts/ driver, which inverts the usual
# direction. It is deliberate and required: P13 pins the scale-align transform to the
# EXP-074 implementation and forbids both re-implementing it and relocating the
# reference, so the only faithful option is to import it where it lives. (Precedent:
# src/analysis/whole_model/occlusion.py and src/analysis/replication/base_transport.py
# import scripts/resdec_mhe/tabpfn/_helpers.py the same way.) Consequence to know:
# MOVING OR RENAMING run_fullstack_transport.py breaks this src module, so it must be
# treated as a reference artifact, not as a relocatable script.
from scripts.resdec_mhe.resilience_ops.run_fullstack_transport import (
    _SCALE_ALIGN_STD_FLOOR,
    _per_gene_stats,
    _scale_align_apply,
    _scale_align_pseudobulk,
    compute_rosmap_gene_stats,
)

logger = logging.getLogger(__name__)

RAW = "raw"
SCALE_ALIGN = "scale-align"
BRACKETS = (RAW, SCALE_ALIGN)

# Row-chunk for the cell_data rescale. The transform is row-independent, so chunking is
# exact and the value is free; it bounds the transient float64 working set of
# _scale_align_apply (asarray -> subtract -> divide -> multiply -> add), which is a few
# multiples of one chunk. 4096 rows x 4785 genes x 8 bytes is ~157 MB per copy.
_CELL_DATA_ROW_CHUNK = 4096

BRACKET_NOTE = (
    "Bracket (P13): 'raw' (PRIMARY) attributes the native log1p(CP10k) encoder inputs. "
    "'scale-align' (bracket-sensitivity arm, SEA-AD only) first rescales the SEA-AD "
    "encoder inputs (pseudobulk gated by cell_type_mask, region_pseudobulk gated by "
    "region_mask AND cell_type_mask, cell_data in full) onto the ROSMAP fold-train "
    "per-gene mean/std via the EXP-074 full-stack scale-align "
    "(run_fullstack_transport._scale_align_apply, reused not re-implemented). The base "
    "arm's TabPFN query stays RAW under both brackets: the EXP-074 full-stack bracket "
    "governs the encoder inputs only, and the deployed head residualizes against the "
    "raw-scale base. "
    "Reference-stat scope: the SEA-AD per-gene stats are computed over the FULL region "
    "roster (the set the transform is applied to, since the D19 forward is full-roster), "
    "whereas EXP-074 computed them over its 77 SCORED donors; the rule (stats over "
    "exactly the transformed rows) is unchanged. "
    "NOT aligned: only the gene-panel inputs move to ROSMAP magnitudes. ccc_edge_attr "
    "(LIANA edge weights), pathology and metadata stay native-scale, so this is an "
    "encoder-gene-input alignment, NOT a full-input alignment. "
    "Perturbation caveat: under scale-align an occluded cell type / gene is set to 0 in "
    "SCALED space, so the base-arm (raw-space) and encoder-arm interventions for the same "
    "target are no longer the same raw-space edit; and the permutation primitive is "
    "affine-invariant while occlusion is not, with the primitive selected on ROSMAP-raw. "
    "Read the raw-vs-scale-align delta as a combined input-scale + intervention-space "
    "sensitivity, not as pure input-scale sensitivity."
)


def validate_bracket(bracket: str, cohort: str) -> None:
    """Reject an unknown bracket, and scale-align on ROSMAP (the reference cohort).

    Scale-align maps SEA-AD per-gene magnitudes ONTO ROSMAP's, so it has no meaning on
    ROSMAP itself. Raising is deliberate: silently no-op'ing would emit a "scale-align"
    labelled ROSMAP result that is really the raw one.
    """
    if bracket not in BRACKETS:
        raise ValueError(f"unknown bracket {bracket!r}; expected one of {BRACKETS}")
    if bracket == SCALE_ALIGN and cohort != "seaad":
        raise ValueError(
            f"--bracket {SCALE_ALIGN} is not applicable to --cohort {cohort} (ROSMAP is "
            "the REFERENCE cohort: the EXP-074 scale-align rescales SEA-AD encoder "
            "inputs onto the ROSMAP fold-train per-gene mean/std, so on ROSMAP it is "
            f"undefined). Use --bracket {RAW} for ROSMAP."
        )


def bracket_out_dir(out_dir: Path | str, bracket: str) -> Path:
    """``raw`` -> ``out_dir`` unchanged; any other bracket -> a named subdirectory.

    Keeps the raw (primary) output paths byte-identical to the pre-bracket drivers while
    guaranteeing a bracket arm can never overwrite the primary result.
    """
    if bracket == RAW:
        return Path(out_dir)
    return Path(out_dir) / bracket.replace("-", "_")


def _batch_tensor(batch: dict, key: str) -> torch.Tensor:
    value = batch.get(key)
    if value is None or not torch.is_tensor(value):
        raise KeyError(
            f"scale-align needs the batch key {key!r} as a tensor (the SEA-AD batch "
            "provider always supplies it); got "
            f"{type(value).__name__}."
        )
    return value


def seaad_pseudobulk_gene_stats(batches: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """SEA-AD per-gene ``(mean, std)`` over the CONCATENATED roster of ``batches``.

    Reuses EXP-074's ``_per_gene_stats`` (population std, reduced over the donor x
    cell-type rows of ``[n, 31, G]``, structural zero rows included). Computing it over
    the concatenation, not per chunk, keeps the transform independent of the
    memory-only donor chunking.
    """
    if not batches:
        raise ValueError("seaad_pseudobulk_gene_stats: no batches")
    pb_all = np.concatenate(
        [_batch_tensor(b, "pseudobulk").detach().cpu().numpy() for b in batches], axis=0
    )
    return _per_gene_stats(pb_all)


def _scale_align_cell_data(
    cell_data: torch.Tensor,
    seaad_mean: np.ndarray,
    seaad_std: np.ndarray,
    rosmap_mean: np.ndarray,
    rosmap_std: np.ndarray,
) -> torch.Tensor:
    """Rescale every ``cell_data`` row (all rows are real cells; no mask gate).

    Applied in row-chunks and cast back to the input dtype per chunk. The per-gene
    transform is row-independent, so this is exact and only bounds the transient
    float64 copy.
    """
    out = torch.empty_like(cell_data)
    n_rows = int(cell_data.shape[0])
    for start in range(0, n_rows, _CELL_DATA_ROW_CHUNK):
        stop = min(start + _CELL_DATA_ROW_CHUNK, n_rows)
        block = cell_data[start:stop].detach().cpu().numpy()
        aligned = _scale_align_apply(
            block, seaad_mean, seaad_std, rosmap_mean, rosmap_std
        )
        out[start:stop] = torch.as_tensor(
            aligned, dtype=cell_data.dtype, device=cell_data.device
        )
    return out


def _scale_align_region_pseudobulk(
    region_pb: torch.Tensor,
    region_mask: torch.Tensor,
    cell_type_mask: np.ndarray,
    seaad_mean: np.ndarray,
    seaad_std: np.ndarray,
    rosmap_mean: np.ndarray,
    rosmap_std: np.ndarray,
) -> torch.Tensor:
    """Rescale ``[B, R, C, G]`` region_pseudobulk, gated by region_mask AND cell_type_mask.

    Mirrors EXP-074, which rebuilds ``region_pseudobulk`` from the already-scaled
    pseudobulk: the slots a donor carries hold the same scaled rows, absent cell types
    stay structural zeros, and masked-off region slots stay the zero rows the model
    ignores. Slots no donor carries are skipped entirely (no allocation).
    """
    rmask = region_mask.detach().cpu().numpy().astype(bool)  # [B, R]
    out = region_pb.clone()
    for r in range(int(region_pb.shape[1])):
        donors = rmask[:, r]
        if not donors.any():
            continue
        slot = region_pb[:, r].detach().cpu().numpy()  # [B, C, G]
        aligned = _scale_align_pseudobulk(
            slot, cell_type_mask, seaad_mean, seaad_std, rosmap_mean, rosmap_std
        )
        # Donors without this region slot keep their (zero) rows.
        aligned = np.where(donors[:, None, None], aligned, slot)
        out[:, r] = torch.as_tensor(
            aligned, dtype=region_pb.dtype, device=region_pb.device
        )
    return out


def scale_align_batch(
    batch: dict,
    *,
    seaad_mean: np.ndarray,
    seaad_std: np.ndarray,
    rosmap_mean: np.ndarray,
    rosmap_std: np.ndarray,
) -> dict:
    """A copy of ``batch`` with its ENCODER INPUTS scale-aligned (EXP-074 transform).

    Rescales ``pseudobulk`` (cell-type-mask gated), ``region_pseudobulk``
    (region-mask AND cell-type-mask gated) and ``cell_data`` (all rows). Every other
    key (``cell_type_mask`` / ``cell_offsets`` / ``ccc_edge_*`` / ``pathology`` /
    ``metadata`` / ``cognition`` / ``subject_ids`` / ...) is carried over unchanged, and
    the input batch is not mutated.
    """
    pseudobulk = _batch_tensor(batch, "pseudobulk")
    n_genes = int(pseudobulk.shape[-1])
    for name, stats in (
        ("seaad_mean", seaad_mean), ("seaad_std", seaad_std),
        ("rosmap_mean", rosmap_mean), ("rosmap_std", rosmap_std),
    ):
        if np.asarray(stats).shape != (n_genes,):
            raise ValueError(
                f"scale-align stats {name} have shape {np.asarray(stats).shape}, "
                f"expected ({n_genes},) to match the batch gene panel"
            )
    cell_type_mask = (
        _batch_tensor(batch, "cell_type_mask").detach().cpu().numpy().astype(bool)
    )

    aligned = dict(batch)
    aligned["pseudobulk"] = torch.as_tensor(
        _scale_align_pseudobulk(
            pseudobulk.detach().cpu().numpy(), cell_type_mask,
            seaad_mean, seaad_std, rosmap_mean, rosmap_std,
        ),
        dtype=pseudobulk.dtype,
        device=pseudobulk.device,
    )
    aligned["region_pseudobulk"] = _scale_align_region_pseudobulk(
        _batch_tensor(batch, "region_pseudobulk"),
        _batch_tensor(batch, "region_mask"),
        cell_type_mask,
        seaad_mean, seaad_std, rosmap_mean, rosmap_std,
    )
    aligned["cell_data"] = _scale_align_cell_data(
        _batch_tensor(batch, "cell_data"),
        seaad_mean, seaad_std, rosmap_mean, rosmap_std,
    )
    return aligned


def scale_align_seaad_batches(
    batches: list[dict],
    *,
    precomputed_dir: Path | str,
    train_ids,
    seaad_stats: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[list[dict], dict]:
    """Scale-align a chunked SEA-AD batch list with ONE shared set of per-gene stats.

    SEA-AD stats come from the concatenated roster (:func:`seaad_pseudobulk_gene_stats`,
    or the caller-supplied ``seaad_stats``, which are fold-INDEPENDENT) and the ROSMAP
    reference stats from the fold-``f`` TRAIN subjects (``compute_rosmap_gene_stats``,
    the EXP-074 helper), so the transform is identical across chunks and depends only on
    the fold, never on the chunking.

    Returns ``(aligned_batches, provenance)``; the provenance block is the auditable
    record of the transform (donor / fold-train counts, the ROSMAP source dir, the std
    floor, the stat scope) that the drivers write into their output json.
    """
    train_ids = list(train_ids)
    if seaad_stats is None:
        seaad_stats = seaad_pseudobulk_gene_stats(batches)
    seaad_mean, seaad_std = seaad_stats
    rosmap_mean, rosmap_std = compute_rosmap_gene_stats(precomputed_dir, train_ids)
    n_donors = sum(int(_batch_tensor(b, "pseudobulk").shape[0]) for b in batches)
    logger.info(
        "scale-align: %d chunk(s), %d donors, %d genes (ROSMAP reference from %d "
        "fold-train subjects)",
        len(batches), n_donors, int(seaad_mean.shape[0]), len(train_ids),
    )
    aligned = [
        scale_align_batch(
            b,
            seaad_mean=seaad_mean, seaad_std=seaad_std,
            rosmap_mean=rosmap_mean, rosmap_std=rosmap_std,
        )
        for b in batches
    ]
    provenance = {
        "n_seaad_donors_for_stats": int(n_donors),
        "n_rosmap_train_subjects": int(len(train_ids)),
        "rosmap_precomputed_dir": str(precomputed_dir),
        "std_floor": float(_SCALE_ALIGN_STD_FLOOR),
        "n_genes": int(seaad_mean.shape[0]),
        "stats_scope": (
            "full region roster (the set the transform is applied to, since the D19 "
            "forward is full-roster); EXP-074 used its 77 SCORED donors -- same rule "
            "(stats over exactly the transformed rows), different membership"
        ),
    }
    return aligned, provenance


def prepare_seaad_batches(
    batches: list[dict],
    bracket: str,
    *,
    precomputed_dir: Path | str,
    train_ids,
    stats_cache: dict | None = None,
) -> tuple[list[dict], np.ndarray | None]:
    """The ONE bracket seam the three whole-model drivers call.

    Returns ``(encoder_batches, raw_query_pb)``:

    * ``raw`` -- ``(batches, None)``, untouched. No scale-align helper is called and no
      per-gene statistic is computed, so the raw path is byte-identical to the
      pre-bracket drivers.
    * ``scale-align`` -- ``(scale-aligned copies, raw_query_pb)`` where ``raw_query_pb``
      is the concatenated UNSCALED ``pseudobulk`` the base-arm TabPFN query must keep
      using (the bracket governs the encoder inputs only, EXP-074
      run_fullstack_transport.py:26-31). That same concatenation is what the SEA-AD
      per-gene stats are reduced from, so the roster is materialised ONCE.

    ``stats_cache`` is a caller-owned dict threaded across the per-fold loop. The SEA-AD
    per-gene stats are fold-INDEPENDENT (EXP-074 computes them once outside its fold
    loop, run_fullstack_transport.py:642-645), so they are memoized under
    ``"seaad_stats"`` and reused by later folds; only the ROSMAP reference stats are
    legitimately per-fold. The transform's audit block is recorded under
    ``"provenance"`` for the driver to write into its output json. Passing ``None``
    disables both (every fold recomputes, nothing is recorded).
    """
    if bracket == RAW:
        return batches, None
    train_ids = list(train_ids)
    # ONE materialisation of the roster: it is both the raw base query and the array the
    # SEA-AD per-gene stats are reduced from.
    raw_query_pb = np.concatenate(
        [_batch_tensor(b, "pseudobulk").detach().cpu().numpy() for b in batches], axis=0
    )
    seaad_stats = None if stats_cache is None else stats_cache.get("seaad_stats")
    if seaad_stats is None:
        seaad_stats = _per_gene_stats(raw_query_pb)
        if stats_cache is not None:
            stats_cache["seaad_stats"] = seaad_stats
    aligned, provenance = scale_align_seaad_batches(
        batches,
        precomputed_dir=precomputed_dir,
        train_ids=train_ids,
        seaad_stats=seaad_stats,
    )
    if stats_cache is not None:
        stats_cache["provenance"] = provenance
    return aligned, raw_query_pb


__all__ = [
    "BRACKETS",
    "BRACKET_NOTE",
    "RAW",
    "SCALE_ALIGN",
    "bracket_out_dir",
    "prepare_seaad_batches",
    "scale_align_batch",
    "scale_align_seaad_batches",
    "seaad_pseudobulk_gene_stats",
    "validate_bracket",
]
