"""SEA-AD model-forward batch assembler + FiLM/pathology input helpers (Analysis 2, Phase 4.2).

The full-stack (EXPLORATORY) efficacy-transport arm scores SEA-AD donors with the
frozen ROSMAP-trained ResDec-MHE stack, inference-only. This module holds the pure,
unit-testable pieces that turn already-assembled per-cohort SEA-AD inputs into the
CPU-tensor batch dict the deployed pipeline consumes, plus the two SEA-AD-sourced
input vectors (FiLM metadata + pathology 3-vector) it feeds the model. The GPU
inference + fold-ensemble loop lives in the Phase-4.3 driver
(``scripts/resdec_mhe/resilience_ops/run_fullstack_transport.py``).

Batch contract (verified from code)
-----------------------------------
``CognitiveResilienceModel.forward`` packs its tensor kwargs into a ``batch`` dict
(``src/models/full_model.py`` lines 460-472) and consumes them via ``batch.get(...)``
in ``forward_with_cached_cell_emb`` (lines 591-601). The keys it reads:

  * ``region_pseudobulk [B, 6, 31, 4785]`` float32 + ``region_mask [B, 6]`` bool --
    the design-PREFERRED multi-region path (lines 606-610). The single-region
    ``pseudobulk`` fallback (auto-expanded into the PFC slot at lines 611-620) is
    NOT used; ``build_region_pseudobulk`` (Phase 1.2) supplies ``region_pseudobulk``.
  * ``cell_data [total_cells, 4785]`` float32 + ``cell_offsets [B, 32]`` int64
    (``n_cell_types + 1``) -- REQUIRED (raises at lines 631-635 if absent).
  * ``pathology [B, 3]`` float32 -- REQUIRED (raises at lines 636-637).
  * ``cell_type_mask [B, 31]`` bool -- optional in the model (shape-checked at lines
    625-629); SEA-AD always supplies the per-donor mask from the Phase-3.1 ``.pt``.
  * ``ccc_edge_index / ccc_edge_type / ccc_edge_attr`` -- OMITTED. When absent the
    model synthesizes empty edge tensors (lines 647-650); the PFC-only headline does
    not rest on ccc, so this batch does not invent them.
  * ``cognition`` -- OMITTED (a training-only target; this arm is inference-only).

``metadata [B, 8]`` float32 is NOT read by the encoder ``forward`` itself; it is the
FiLM-conditioning vector the ResDec head consumes downstream, carried alongside the
encoder keys in the canonical collate output (``src/data/collate.py`` lines 430-431).
The SEA-AD full stack supplies it identically, so it is part of this batch dict.

The deployed FiLM is near-inert (learned weights ~0.02, effectively identity; see
memory ``project_resdec_v8_metadata_real_near_inert``), so the faithful-vs-zeros
metadata gap is expected small. Faithful metadata is nonetheless the input the model
was TRAINED with, so the sensitivity is run both ways (user decision 2026-07-10).

Multi-donor cell collation
--------------------------
``build_seaad_batch`` receives ``cell_data`` / ``cell_offsets`` already batched. A
multi-donor batch is assembled by the caller EXACTLY as
``src/data/collate.py::_collate_cell_data`` (lines 156-172): concatenate each donor's
``cell_data`` rows in donor order, and stack each donor's per-donor ``cell_offsets
[32]`` after adding the running offset (the cumulative cell count of all prior
donors). So ``cell_offsets[i]`` for donor ``i`` starts at that running offset and
ends at the next one; the flattened offsets are non-decreasing, begin at 0, and end
at ``cell_data.shape[0]``. ``build_seaad_batch`` validates that invariant.
"""
from __future__ import annotations

import numpy as np
import torch

from src.analysis.replication.seaad_model_inputs import _N_GENES_CHECKPOINT
from src.data.constants import N_CELL_TYPES, N_REGIONS
from src.data.enriched_features import PATHOLOGY_COLUMNS
from src.data.tabpfn_input import METADATA_FIELDS

# FiLM metadata field indices, resolved from the deployed layout so this builder
# tracks ``src.data.tabpfn_input.load_metadata_vector`` EXACTLY (apoe one-hot at
# 0-2, apoe_missing 3, sex 4, sex_missing 5, age 6, age_missing 7).
_APOE_MISSING_IDX = METADATA_FIELDS.index("apoe_missing")
_SEX_IDX = METADATA_FIELDS.index("sex")
_SEX_MISSING_IDX = METADATA_FIELDS.index("sex_missing")
_AGE_IDX = METADATA_FIELDS.index("age")
_AGE_MISSING_IDX = METADATA_FIELDS.index("age_missing")
_N_METADATA = len(METADATA_FIELDS)

# Pathology 3-vector layout (ROSMAP order ["gpath", "amylsqrt", "tangsqrt"],
# src/data/enriched_features.py:36). The SEA-AD gpath-mirror composite lands in the
# gpath slot; amylsqrt / tangsqrt have no scale-faithful SEA-AD analog.
_GPATH_SLOT = PATHOLOGY_COLUMNS.index("gpath")
_N_PATHOLOGY = len(PATHOLOGY_COLUMNS)


def _as_tensor(x, dtype: torch.dtype) -> torch.Tensor:
    """Coerce a numpy array (or torch tensor) to a CPU tensor of ``dtype``."""
    if torch.is_tensor(x):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def build_seaad_batch(
    region_pb,
    region_mask,
    cell_data,
    cell_offsets,
    pathology,
    cell_type_mask,
    metadata,
) -> dict:
    """Assemble the CPU-tensor batch dict the deployed ResDec stack consumes.

    Builds EXACTLY the keys the model forward reads plus the FiLM ``metadata`` key
    (see the module docstring for the full contract). ccc edge keys are omitted (the
    model auto-fills empty edges); the single-region ``pseudobulk`` fallback and the
    training-only ``cognition`` target are not included.

    Numpy inputs are converted to torch tensors on CPU with the deployed dtypes:
    ``region_pseudobulk`` float32, ``region_mask`` bool, ``cell_data`` float32,
    ``cell_offsets`` int64, ``pathology`` float32, ``cell_type_mask`` bool,
    ``metadata`` float32. Torch inputs are accepted and dtype-coerced.

    Parameters
    ----------
    region_pb
        ``[B, 6, 31, 4785]`` region pseudobulk (Phase 1.2 ``build_region_pseudobulk``).
    region_mask
        ``[B, 6]`` bool region-availability mask.
    cell_data
        ``[total_cells, 4785]`` batched cell rows (donor-concatenated, Phase 4.1).
    cell_offsets
        ``[B, 32]`` per-donor cumulative offsets with the running-offset shift (see
        the module docstring's multi-donor collation note).
    pathology
        ``[B, 3]`` pathology 3-vector (``build_seaad_pathology_vector``).
    cell_type_mask
        ``[B, 31]`` bool per-donor present-supercluster mask (Phase 3.1 ``.pt``).
    metadata
        ``[B, 8]`` FiLM metadata (``build_seaad_metadata_vector``).

    Returns
    -------
    dict
        ``{region_pseudobulk, region_mask, cell_data, cell_offsets, pathology,
        cell_type_mask, metadata}`` of CPU tensors.

    Raises
    ------
    ValueError
        If any tensor has the wrong shape, ``B`` is inconsistent across the
        per-donor tensors, the gene axis is not 4785, or ``cell_offsets`` is not a
        valid cumulative offset for ``cell_data`` (start 0, non-decreasing, final
        entry == ``cell_data.shape[0]``).
    """
    region_pseudobulk = _as_tensor(region_pb, torch.float32)
    region_mask_t = _as_tensor(region_mask, torch.bool)
    cell_data_t = _as_tensor(cell_data, torch.float32)
    cell_offsets_t = _as_tensor(cell_offsets, torch.int64)
    pathology_t = _as_tensor(pathology, torch.float32)
    cell_type_mask_t = _as_tensor(cell_type_mask, torch.bool)
    metadata_t = _as_tensor(metadata, torch.float32)

    if region_pseudobulk.ndim != 4:
        raise ValueError(
            f"region_pseudobulk must be 4D [B, {N_REGIONS}, {N_CELL_TYPES}, "
            f"{_N_GENES_CHECKPOINT}]; got shape {tuple(region_pseudobulk.shape)}"
        )
    B = int(region_pseudobulk.shape[0])

    # Per-donor (B-indexed) tensor shapes must match the model contract exactly, on
    # a single consistent batch size B.
    expected = {
        "region_pseudobulk": (B, N_REGIONS, N_CELL_TYPES, _N_GENES_CHECKPOINT),
        "region_mask": (B, N_REGIONS),
        "cell_offsets": (B, N_CELL_TYPES + 1),
        "pathology": (B, _N_PATHOLOGY),
        "cell_type_mask": (B, N_CELL_TYPES),
        "metadata": (B, _N_METADATA),
    }
    actual = {
        "region_pseudobulk": tuple(region_pseudobulk.shape),
        "region_mask": tuple(region_mask_t.shape),
        "cell_offsets": tuple(cell_offsets_t.shape),
        "pathology": tuple(pathology_t.shape),
        "cell_type_mask": tuple(cell_type_mask_t.shape),
        "metadata": tuple(metadata_t.shape),
    }
    bad = {k: {"got": actual[k], "expected": expected[k]} for k in expected if actual[k] != expected[k]}
    if bad:
        raise ValueError(f"SEA-AD batch shape mismatch (B={B}): {bad}")

    # cell_data: [total_cells, 4785]; total_cells is free (varies per batch).
    if cell_data_t.ndim != 2 or int(cell_data_t.shape[1]) != _N_GENES_CHECKPOINT:
        raise ValueError(
            f"cell_data must be 2D [total_cells, {_N_GENES_CHECKPOINT}]; got shape "
            f"{tuple(cell_data_t.shape)}"
        )
    total_cells = int(cell_data_t.shape[0])

    # Offsets must be a valid cumulative index for cell_data, matching the
    # _collate_cell_data invariant: flatten is non-decreasing, starts at 0, ends at
    # total_cells (running-offset shift across donors). Guards a mis-collated batch.
    flat = cell_offsets_t.reshape(-1)
    if int(flat[0]) != 0 or int(flat[-1]) != total_cells:
        raise ValueError(
            f"cell_offsets must start at 0 and end at cell_data.shape[0]="
            f"{total_cells}; got first={int(flat[0])}, last={int(flat[-1])}"
        )
    if torch.any(torch.diff(flat) < 0):
        raise ValueError(
            "cell_offsets must be non-decreasing when flattened (the collate "
            "running-offset convention); got a decreasing step"
        )

    return {
        "region_pseudobulk": region_pseudobulk,
        "region_mask": region_mask_t,
        "cell_data": cell_data_t,
        "cell_offsets": cell_offsets_t,
        "pathology": pathology_t,
        "cell_type_mask": cell_type_mask_t,
        "metadata": metadata_t,
    }


def build_seaad_metadata_vector(
    sex,
    age,
    age_mean,
    age_std,
    mode: str = "faithful",
) -> np.ndarray:
    """Build the SEA-AD FiLM metadata vector mirroring ``load_metadata_vector``.

    Reproduces the deployed 8-dim FiLM layout (``src.data.tabpfn_input``:
    ``[apoe_e2, apoe_e3, apoe_e4, apoe_missing, sex, sex_missing, age, age_missing]``)
    from SEA-AD covariates:

      * APOE: SEA-AD has no APOE genotype, so the one-hot is all 0 and
        ``apoe_missing = 1`` for every donor.
      * SEX: real per-donor, Male=1 / Female=0 (matching ROSMAP ``msex`` and
        ``SeaadCohort._encode_sex``); ``sex_missing = 1`` where NaN.
      * AGE: real per-donor, z-scored ``(age - age_mean) / age_std`` where
        ``age_mean`` / ``age_std`` are the ROSMAP fold-train stats the driver passes
        (never a leaked SEA-AD statistic); ``age_missing = 1`` where NaN.

    ``mode="zeros"`` returns an all-zero ``[n, 8]`` (the ablation arm of the metadata
    sensitivity; the deployed FiLM is near-inert so the faithful-vs-zeros gap is
    expected small, but faithful matches how the model TRAINED -- see memory
    ``project_resdec_v8_metadata_real_near_inert``). Both variants are run
    (user decision 2026-07-10).

    Per-donor SEX and AGE are sourced from ``SeaadCohort.covariates()`` (the ``sex``
    and ``age`` columns) upstream; this builder is pure and takes the values directly.

    Parameters
    ----------
    sex, age
        Length-``n`` per-donor arrays (NaN allowed -> missing flag set).
    age_mean, age_std
        ROSMAP fold-train age stats for z-scoring. Required for ``mode="faithful"``.
    mode
        ``"faithful"`` (real sex/age, apoe missing) or ``"zeros"`` (all-zero ablation).

    Returns
    -------
    np.ndarray
        ``[n, 8]`` float32 metadata vector.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, ``sex`` / ``age`` lengths differ, or ``mode ==
        "faithful"`` with ``age_mean`` / ``age_std`` unset.
    """
    if mode not in ("faithful", "zeros"):
        raise ValueError(f"unknown mode {mode!r}; expected 'faithful' or 'zeros'")

    sex = np.asarray(sex, dtype=float).ravel()
    age = np.asarray(age, dtype=float).ravel()
    n = sex.shape[0]
    if age.shape[0] != n:
        raise ValueError(
            f"sex (n={n}) and age (n={age.shape[0]}) must be the same length"
        )

    out = np.zeros((n, _N_METADATA), dtype=np.float32)
    if mode == "zeros":
        return out

    if age_mean is None or age_std is None:
        raise ValueError(
            "faithful mode requires age_mean and age_std (the ROSMAP fold-train "
            "stats); pass them so age z-scoring does not leak a SEA-AD statistic"
        )

    # APOE: always missing for SEA-AD (no APOE genotype) -> one-hot stays 0, flag 1.
    out[:, _APOE_MISSING_IDX] = 1.0

    # SEX (Male=1 / Female=0), missing flag where NaN.
    sex_nan = np.isnan(sex)
    out[~sex_nan, _SEX_IDX] = sex[~sex_nan]
    out[sex_nan, _SEX_MISSING_IDX] = 1.0

    # AGE z-scored on the passed ROSMAP fold-train stats, missing flag where NaN.
    age_nan = np.isnan(age)
    out[~age_nan, _AGE_IDX] = (age[~age_nan] - age_mean) / age_std
    out[age_nan, _AGE_MISSING_IDX] = 1.0

    return out


def build_seaad_pathology_vector(gpath_mirror, mode: str = "composite") -> np.ndarray:
    """Build the SEA-AD pathology 3-vector in ROSMAP order ``[gpath, amylsqrt, tangsqrt]``.

    SEA-AD carries only the gpath-mirror scalar (the harmonized neuropath composite,
    ``SeaadCohort.pathology("neuropath_gpath_mirror")``), which maps into the gpath
    slot. amylsqrt / tangsqrt have no scale-faithful SEA-AD analog on the ROSMAP
    silver-stain-count scale, so they are set to 0 (an honest, flagged choice, not a
    silent imputation). This full-stack pathology input is run BOTH ways (composite
    and zeros) as a measured sensitivity of ``PathologyEncoder`` +
    ``PathologyStratifiedAttention`` (design v3, decision 8).

    Parameters
    ----------
    gpath_mirror
        Length-``n`` per-donor gpath-mirror composite (NaN propagates; donor
        alignment / NaN handling is the driver's responsibility, not imputed here).
    mode
        ``"composite"`` (``[gpath_mirror, 0, 0]`` per donor) or ``"zeros"``
        (``[0, 0, 0]`` per donor).

    Returns
    -------
    np.ndarray
        ``[n, 3]`` float32 pathology vector.

    Raises
    ------
    ValueError
        If ``mode`` is unknown.
    """
    if mode not in ("composite", "zeros"):
        raise ValueError(f"unknown mode {mode!r}; expected 'composite' or 'zeros'")

    g = np.asarray(gpath_mirror, dtype=float).ravel()
    out = np.zeros((g.shape[0], _N_PATHOLOGY), dtype=np.float32)
    if mode == "zeros":
        return out

    out[:, _GPATH_SLOT] = g  # amylsqrt / tangsqrt slots stay 0 (no faithful analog).
    return out


__all__ = [
    "build_seaad_batch",
    "build_seaad_metadata_vector",
    "build_seaad_pathology_vector",
]
