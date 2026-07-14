"""FULL-STACK 5-fold ensemble efficacy-transport driver (Analysis 2, Phase 4.3; EXPLORATORY).

Scores SEA-AD donors with the 5 frozen ``p5_canonical_seed42`` fold checkpoints,
inference-only, and composes the deployed residual-on-TabPFN prediction
``y_hat = y_tabpfn_base + encoder_residual`` per fold, then ensemble-averages over
the 5 folds per donor. This is the EXPLORATORY arm; the BASE in-context arm
(``run_base_transport.py``) carries the primary claim. The deployed weights are
loaded read-only and never updated.

Composite construction (verified from code, contract_notes.md option (ii))
--------------------------------------------------------------------------
``ResDecLightningModule.forward(batch)["prediction"]`` returns the RESIDUAL
``f_hat_1`` only (the sum of present stage scalars), NOT the composite -- the
composite ``pred + y_tabpfn`` is formed in ``validation_step``
(``src/training/resdec_lightning_module.py``: forward docstring lines 366-392 say
"residual sum, not yet composite"; the add is at line 536). This driver mirrors
that add EXPLICITLY: it drives ``forward`` for the residual and adds the Phase-2
SEA-AD base transport as the ``y_tabpfn`` term, keyed by donor id. To keep the
module's own TabPFN cache OUT of the path (option (ii): add the base explicitly),
the config is built with ``cfg.data.tabpfn_oof_dir = None`` and
``cfg.data.tabpfn_outer_dir = None`` so ``_tabpfn_enabled`` is False and no ROSMAP
cache is loaded; ``forward`` never reads the cache anyway (only ``validation_step``
does), so it still returns the residual.

Base term = base/raw ALWAYS. The deployed ResDec head was trained to residualize
against the RAW-scale TabPFN-2.6 predictions (``configs/resdec_mhe/canonical.yaml``
comment; contract_notes.md "Use the raw/ bracket"), so the composite base is the
Phase-2 base transport's ``raw`` bracket for BOTH full-stack brackets. The
full-stack ``bracket`` governs the ENCODER-INPUT scaling only, NOT the base term
(the base term is a cognition-space prediction, not a gene-expression input, so a
per-gene rescale does not apply to it).

Brackets (full-stack, design v3 Q5)
-----------------------------------
``raw`` (PRIMARY): native ``log1p(CP10k)`` encoder inputs, no rescale. This is the
faithful input scale the encoder trained on.

``scale-align`` (EXPLORATORY, a flagged batch-correction): rescale the SEA-AD
encoder inputs (``region_pseudobulk`` present-cell-type rows + ``cell_data`` rows,
NOT the base term) so their per-gene distribution matches the ROSMAP per-gene
mean/std on the 4785 panel. The per-cohort z-score "light" bracket is NOT run for
the full stack (z-scoring the scale-locked encoder's inputs is meaningless; the
encoder trained on raw magnitudes). The exact transform is a per-gene
location-scale match ``x' = (x - seaad_mean) / seaad_std * rosmap_std +
rosmap_mean`` (per-gene over the 4785 panel), which maps SEA-AD inputs onto
ROSMAP's per-gene magnitudes (the only transform consistent with "rescale to the
ROSMAP per-gene mean/std"; a plain ROSMAP-stat z-score would leave SEA-AD centered
off ROSMAP's location and is the dropped light bracket). ROSMAP per-gene stats are
computed from the fold-``f`` train pseudobulk features (``load_flat_features``
reshaped to ``[n, 31, 4785]``, mean/std over subject x cell-type); SEA-AD per-gene
stats are computed the same (symmetric) way from the scored-donor pseudobulk. The
``region_pseudobulk`` rescale is gated by ``cell_type_mask`` so absent-cell-type
structural zeros (which the encoder trained on as zeros) stay zero; ``cell_data``
rows are all real cells and are rescaled in full. Std is floored at 1e-8.

Pathology + metadata sensitivities (one-variable-at-a-time)
-----------------------------------------------------------
The full stack REQUIRES a ``pathology [B, 3]`` and consumes a FiLM ``metadata
[B, 8]``. SEA-AD has no scale-faithful amyloid/tau analog and no APOE genotype, so
both inputs are run as sensitivities (Task 4.0(b), user 2026-07-10):
``pathology`` = ``[gpath_mirror, 0, 0]`` (composite) vs zeros; ``metadata`` =
faithful (true all-missing-APOE encoding, sex + ROSMAP-train-z-scored age) vs
zeros. The driver runs the PRIMARY plus three one-variable-at-a-time arms:

  * primary    : raw          / composite / faithful
  * pathology  : raw          / zeros     / faithful
  * metadata   : raw          / composite / zeros
  * bracket    : scale-align  / composite / faithful

Each writes ``full/<bracket>/<pathology_mode>_<metadata_mode>/ensemble.npz`` in the
``compute_outer`` schema (plus ``fold_composites``).

BUILD-ONLY: the GPU forward + real checkpoint load live behind ``load_fold_module``
(monkeypatched away in tests) and ``if __name__ == "__main__"``; the core
(``fullstack_transport_region``) is unit-testable with a stub module + planted base
NPZs (no GPU, no real ckpt).
"""
from __future__ import annotations

import argparse
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.analysis.replication.seaad_batch import (
    build_seaad_batch,
    build_seaad_metadata_vector,
    build_seaad_pathology_vector,
)
from src.analysis.replication.seaad_model_inputs import (
    _N_GENES_CHECKPOINT,
    build_region_pseudobulk,
    load_seaad_pseudobulk_matrix,
)
from src.data.constants import N_CELL_TYPES
from src.data.feature_loaders import (
    compute_age_stats_from_training,
    load_flat_features,
)
from src.utils.device import move_batch_to_device
from src.utils.provenance import pick_max_r2_ckpt

logger = logging.getLogger("run_fullstack_transport")

# run_fullstack_transport.py lives at scripts/resdec_mhe/resilience_ops/;
# parents[3] is the repo root (mirrors run_base_transport.py:71).
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Std floor for the scale-align per-gene location-scale match (avoids div-by-zero
# on zero-variance genes; small enough not to distort real per-gene std).
_SCALE_ALIGN_STD_FLOOR = 1e-8

# One-variable-at-a-time sensitivity grid (design v3 + user decision 2026-07-10):
# name -> (bracket, pathology_mode, metadata_mode). The primary is
# raw/composite/faithful; each other arm perturbs exactly one axis.
SENSITIVITY_CONFIGS: "OrderedDict[str, tuple[str, str, str]]" = OrderedDict(
    [
        ("primary", ("raw", "composite", "faithful")),
        ("pathology", ("raw", "zeros", "faithful")),
        ("metadata", ("raw", "composite", "zeros")),
        ("bracket", ("scale-align", "composite", "faithful")),
    ]
)

DEFAULT_SEAAD_CONFIG = _REPO_ROOT / "configs" / "cohorts" / "seaad.yaml"
DEFAULT_CANONICAL_CONFIG = _REPO_ROOT / "configs" / "resdec_mhe" / "canonical.yaml"
DEFAULT_MODEL_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "default.yaml"
DEFAULT_BASE_DIR = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "efficacy_transport" / "base"
)
DEFAULT_OUT_DIR = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "efficacy_transport" / "full"
)
DEFAULT_CELL_TENSOR_ROOT = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "cell_tensors"
)
DEFAULT_CKPT_ROOT = _REPO_ROOT / "outputs" / "canonical" / "p5_canonical_seed42"
DEFAULT_SPLITS = _REPO_ROOT / "outputs" / "splits.json"
DEFAULT_ROSMAP_PRECOMPUTED = _REPO_ROOT / "data" / "precomputed"
DEFAULT_ROSMAP_METADATA = _REPO_ROOT / "data" / "metadata_ROSMAP" / "metadata.csv"


@dataclass
class SeaadFullstackInputs:
    """Per-donor SEA-AD tensors the full-stack batch is assembled from.

    Loaded ONCE (``load_seaad_inputs``) and shared across the sensitivity configs;
    the scale-align bracket works on copies so this bundle is never mutated. Donor
    order equals the Phase-2 base ``val_subject_ids`` (the scored donors).
    """

    donor_ids: list[str]
    pseudobulk: np.ndarray  # [n, 31, 4785] float64 (per-donor pseudobulk, Phase 3.1)
    cell_type_mask: np.ndarray  # [n, 31] bool (present-supercluster mask, Phase 3.1)
    cell_data: list[np.ndarray]  # per-donor [n_cells_i, 4785] float32 (Task 4.1)
    cell_offsets: list[np.ndarray]  # per-donor [32] int64 cumulative offsets (Task 4.1)
    sex: np.ndarray  # [n] Male=1/Female=0 (SeaadCohort covariate)
    age: np.ndarray  # [n] age at death (SeaadCohort covariate)
    gpath_mirror: np.ndarray  # [n] harmonized neuropath gpath-mirror (SeaadCohort)


# ---------------------------------------------------------------------------- #
# Heavy / real hooks (monkeypatched in unit tests so NO GPU / real ckpt is hit)
# ---------------------------------------------------------------------------- #
def load_fold_module(
    ckpt_root: Path | str,
    fold: int,
    canonical_config_path: Path | str,
    default_config_path: Path | str,
    device: str | torch.device,
):
    """Build the fold-``f`` config, resolve its ``best-*.ckpt``, and load the module.

    Reproduces the deployed checkpoint-load pattern (``_fold_loader.py:146-150``):
    merge ``configs/default.yaml`` <- the canonical config, force the deterministic
    head (as the interpretability drivers do -- the deployed canonical model used
    the deterministic head), set ``cfg.data.fold``, and DISABLE the module's own
    TabPFN cache (``tabpfn_oof_dir = tabpfn_outer_dir = None``) so ``forward``
    returns the residual without needing a ROSMAP cache (option (ii); the base is
    added explicitly by the caller). Loads read-only on CPU, then ``.to(device)
    .eval()``.
    """
    from omegaconf import OmegaConf

    from src.training.resdec_lightning_module import ResDecLightningModule

    cfg = OmegaConf.merge(
        OmegaConf.load(str(default_config_path)),
        OmegaConf.load(str(canonical_config_path)),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    # Option (ii): keep the module's internal ROSMAP TabPFN cache out of the path;
    # the base term is added explicitly. With both dirs None, __init__ leaves
    # _tabpfn_enabled False and forward still returns the residual.
    cfg.data.tabpfn_oof_dir = None
    cfg.data.tabpfn_outer_dir = None

    ckpt_path = pick_max_r2_ckpt(Path(ckpt_root) / f"fold{fold}" / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)
    module = ResDecLightningModule.load_from_checkpoint(
        str(ckpt_path), config=cfg, map_location="cpu"
    )
    return module.to(device).eval()


def fold_age_stats(rosmap_metadata_csv: Path | str, train_ids) -> tuple[float, float]:
    """ROSMAP fold-train ``(age_mean, age_std)`` for faithful FiLM age z-scoring.

    Thin wrapper over ``compute_age_stats_from_training`` so the faithful-metadata
    age stats have a single monkeypatch seam for the unit tests.
    """
    return compute_age_stats_from_training(Path(rosmap_metadata_csv), train_ids)


def compute_rosmap_gene_stats(
    rosmap_precomputed_dir: Path | str, train_ids
) -> tuple[np.ndarray, np.ndarray]:
    """ROSMAP per-gene ``(mean, std)`` on the 4785 panel from fold-train pseudobulk.

    Loads the fold-train subjects' flat feature-set-"A" vectors
    (``[n, 31*4785]``), reshapes to ``[n, 31, 4785]``, and reduces over the
    (subject, cell-type) axes to per-gene stats (population std, ddof=0). Used by
    the scale-align bracket only. A single monkeypatch seam for the unit tests
    (so no real ROSMAP ``.pt`` is needed).
    """
    feats = load_flat_features(Path(rosmap_precomputed_dir), list(train_ids))
    if not feats:
        raise ValueError(
            "compute_rosmap_gene_stats: no ROSMAP flat features loaded for the "
            "fold-train subjects; cannot compute scale-align per-gene stats"
        )
    mat = np.stack(list(feats.values())).astype(np.float64)  # [n, 31*4785]
    mat = mat.reshape(mat.shape[0], N_CELL_TYPES, _N_GENES_CHECKPOINT)
    return _per_gene_stats(mat)


# ---------------------------------------------------------------------------- #
# Pure helpers (unit-testable, no GPU)
# ---------------------------------------------------------------------------- #
def _per_gene_stats(pb_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene ``(mean, std)`` over the (donor, cell-type) rows of ``[n, 31, G]``.

    Population std (ddof=0), matching the codebase's StandardScaler / FiLM-age
    convention. Returns two ``[G]`` float64 arrays.
    """
    a = np.asarray(pb_array, dtype=np.float64)
    flat = a.reshape(-1, a.shape[-1])
    return flat.mean(axis=0), flat.std(axis=0, ddof=0)


def _scale_align_apply(
    x: np.ndarray,
    seaad_mean: np.ndarray,
    seaad_std: np.ndarray,
    rosmap_mean: np.ndarray,
    rosmap_std: np.ndarray,
) -> np.ndarray:
    """Per-gene location-scale match onto the ROSMAP per-gene mean/std.

    ``x' = (x - seaad_mean) / seaad_std * rosmap_std + rosmap_mean`` broadcast over
    the last (gene) axis. SEA-AD std is floored so a zero-variance gene passes
    through as ``(x - seaad_mean) * rosmap_std + rosmap_mean`` rather than dividing
    by zero (which reduces to ~``rosmap_mean`` at a true zero-variance gene, where
    x approx seaad_mean).
    """
    denom = np.where(seaad_std < _SCALE_ALIGN_STD_FLOOR, 1.0, seaad_std)
    return (np.asarray(x, dtype=np.float64) - seaad_mean) / denom * rosmap_std + rosmap_mean


def _scale_align_pseudobulk(
    pseudobulk: np.ndarray,
    cell_type_mask: np.ndarray,
    seaad_mean: np.ndarray,
    seaad_std: np.ndarray,
    rosmap_mean: np.ndarray,
    rosmap_std: np.ndarray,
) -> np.ndarray:
    """Scale-align ``[n, 31, G]`` pseudobulk, gated by the present-CT mask.

    Only present-cell-type rows (``cell_type_mask`` True) are rescaled; absent-CT
    rows are structural zeros (the encoder trained on absent CTs as zero rows), so
    they are kept as-is rather than shifted to ``rosmap_mean``.
    """
    aligned = _scale_align_apply(
        pseudobulk, seaad_mean, seaad_std, rosmap_mean, rosmap_std
    )
    keep = np.asarray(cell_type_mask, dtype=bool)[:, :, None]
    out = np.where(keep, aligned, np.asarray(pseudobulk, dtype=np.float64))
    return out


def _collate_cell_tensors(
    cell_data_list: list[np.ndarray], cell_offsets_list: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Collate per-donor cell tensors EXACTLY as ``collate._collate_cell_data``.

    Concatenates each donor's ``cell_data`` rows in donor order and shifts each
    donor's ``cell_offsets [32]`` by the running cumulative cell count, then stacks
    to ``[B, 32]``. The flattened offsets are non-decreasing, start at 0, and end
    at ``cell_data.shape[0]`` (the invariant ``build_seaad_batch`` validates).
    """
    all_data: list[np.ndarray] = []
    batch_offsets: list[np.ndarray] = []
    cumulative = 0
    for cd, off in zip(cell_data_list, cell_offsets_list):
        off = np.asarray(off, dtype=np.int64)
        batch_offsets.append(off + cumulative)
        cumulative += int(off[-1])
        cd = np.asarray(cd, dtype=np.float32)
        if cd.shape[0] > 0:
            all_data.append(cd)
    cell_data = (
        np.concatenate(all_data, axis=0)
        if all_data
        else np.zeros((0, _N_GENES_CHECKPOINT), dtype=np.float32)
    )
    cell_offsets = np.stack(batch_offsets)  # [B, 32]
    return cell_data, cell_offsets


def _load_fold_base(
    base_dir: Path | str, fold: int, donor_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load fold-``f`` base (ALWAYS the ``raw`` bracket) and gather it in donor order.

    Reads ``base_dir/raw/tabpfn_outer_fold{f}.npz`` (``compute_outer`` schema) and
    gathers ``(y_tabpfn, sigma_tabpfn, y_true)`` for ``donor_ids`` by donor id. A
    donor absent from a fold's base RAISES (mirrors the ResDec raise-on-missing
    guard at ``resdec_lightning_module.py:324-329``): the full-stack composite
    requires every scored donor in every fold's base transport.
    """
    path = Path(base_dir) / "raw" / f"tabpfn_outer_fold{fold}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"fold {fold} base transport NPZ not found: {path}. Run Phase-2 "
            "run_base_transport.py (raw bracket) first."
        )
    d = np.load(path, allow_pickle=True)
    base_ids = [str(s) for s in d["val_subject_ids"]]
    pos = {sid: i for i, sid in enumerate(base_ids)}
    missing = [x for x in donor_ids if x not in pos]
    if missing:
        raise KeyError(
            f"fold {fold} base cache {path} is missing donor(s) "
            f"{missing[:10]} (of {len(missing)} missing); the full-stack composite "
            "requires every scored donor in each fold's base transport."
        )
    idx = [pos[x] for x in donor_ids]
    return (
        np.asarray(d["y_tabpfn"], dtype=np.float64)[idx],
        np.asarray(d["sigma_tabpfn"], dtype=np.float64)[idx],
        np.asarray(d["y_true"], dtype=np.float64)[idx],
    )


def load_seaad_inputs(
    *,
    pseudobulk_dir: Path | str,
    cell_tensor_dir: Path | str,
    gene_names_npy: Path | str,
    cohort,
    donor_ids: list[str],
) -> SeaadFullstackInputs:
    """Load every per-donor SEA-AD tensor the full-stack batch needs, in donor order.

    Reuses the Phase-1 ``load_seaad_pseudobulk_matrix`` (with its 4785-panel
    build-gate) for the pseudobulk array; reads each donor's Phase-3.1 ``.pt`` for
    ``cell_type_mask`` and each donor's Task-4.1 ``.pt`` for ``cell_data`` /
    ``cell_offsets``; and reads sex / age (``cohort.covariates()``) + the
    gpath-mirror (``cohort.pathology("neuropath_gpath_mirror")``), all reindexed to
    ``donor_ids``. A scored donor missing a cell-tensor ``.pt`` RAISES (the Task-4.1
    build must cover every scored donor).
    """
    donor_ids = list(donor_ids)
    pseudobulk_dir = Path(pseudobulk_dir)
    cell_tensor_dir = Path(cell_tensor_dir)

    pb_array, _ids, _cts, _genes = load_seaad_pseudobulk_matrix(
        pseudobulk_dir, Path(gene_names_npy), donor_ids
    )

    masks = np.empty((len(donor_ids), N_CELL_TYPES), dtype=bool)
    cell_data_list: list[np.ndarray] = []
    cell_offsets_list: list[np.ndarray] = []
    for i, donor in enumerate(donor_ids):
        pb_pt = torch.load(
            pseudobulk_dir / f"{donor}.pt", map_location="cpu", weights_only=False
        )
        masks[i] = np.asarray(pb_pt["cell_type_mask"], dtype=bool)

        ct_path = cell_tensor_dir / f"{donor}.pt"
        if not ct_path.exists():
            raise FileNotFoundError(
                f"missing SEA-AD cell-tensor .pt for scored donor {donor!r}: "
                f"{ct_path}. The Task-4.1 cell-tensor build must cover every "
                "scored donor."
            )
        ct = torch.load(ct_path, map_location="cpu", weights_only=False)
        cell_data_list.append(np.asarray(ct["cell_data"], dtype=np.float32))
        cell_offsets_list.append(np.asarray(ct["cell_offsets"], dtype=np.int64))

    cov = cohort.covariates().reindex(donor_ids)
    sex = cov["sex"].to_numpy(dtype=float)
    age = cov["age"].to_numpy(dtype=float)
    gpath = (
        cohort.pathology("neuropath_gpath_mirror")
        .reindex(donor_ids)
        .to_numpy(dtype=float)
    )

    return SeaadFullstackInputs(
        donor_ids=donor_ids,
        pseudobulk=pb_array,
        cell_type_mask=masks,
        cell_data=cell_data_list,
        cell_offsets=cell_offsets_list,
        sex=sex,
        age=age,
        gpath_mirror=gpath,
    )


# ---------------------------------------------------------------------------- #
# Core: one sensitivity config, 5-fold ensemble
# ---------------------------------------------------------------------------- #
def fullstack_transport_region(
    *,
    region: str = "DFC",
    bracket: str,
    pathology_mode: str,
    metadata_mode: str,
    inputs: SeaadFullstackInputs,
    base_dir: Path | str,
    splits: dict,
    rosmap_precomputed_dir: Path | str,
    rosmap_metadata_csv: Path | str,
    ckpt_root: Path | str,
    canonical_config_path: Path | str,
    default_config_path: Path | str,
    out_dir: Path | str,
    device: str | torch.device = "cpu",
    n_folds: int = 5,
) -> dict:
    """Run one full-stack sensitivity config over the 5 fold checkpoints.

    Donor set + order is the Phase-2 base ``raw/fold0`` ``val_subject_ids`` (the
    scored donors), asserted identical to ``inputs.donor_ids`` and to every fold's
    base cache. Per fold ``f``: build the SEA-AD batch (bracket-scaled encoder
    inputs, ``pathology_mode`` / ``metadata_mode`` vectors), drive
    ``module.forward`` for the residual, and add the fold-``f`` base term
    (``composite_f = residual + base_f.y_tabpfn``). The ensemble is the per-donor
    mean composite over folds; the pooled sigma is
    ``sqrt(mean_f base_sigma_f^2 + var_f composite_f)`` (base within-fold predictive
    variance plus between-fold composite disagreement). Writes
    ``out_dir/<bracket>/<pathology_mode>_<metadata_mode>/ensemble.npz``.
    """
    if bracket not in ("raw", "scale-align"):
        raise ValueError(f"unknown bracket {bracket!r}; expected 'raw' or 'scale-align'")

    # Fix the donor order from the base raw/fold0 cache and assert the preloaded
    # inputs are aligned to it (guards a caller passing mis-ordered inputs).
    fold0_path = Path(base_dir) / "raw" / "tabpfn_outer_fold0.npz"
    if not fold0_path.exists():
        raise FileNotFoundError(
            f"base raw/fold0 NPZ not found: {fold0_path}; cannot fix the donor order."
        )
    base0 = np.load(fold0_path, allow_pickle=True)
    donor_order = [str(s) for s in base0["val_subject_ids"]]
    if list(inputs.donor_ids) != donor_order:
        raise ValueError(
            "inputs.donor_ids must be aligned to the base raw/fold0 val_subject_ids "
            f"order (got {len(inputs.donor_ids)} inputs vs {len(donor_order)} base "
            "donors, or a different order)."
        )
    n = len(donor_order)

    # SEA-AD per-gene stats for scale-align are fold-independent -> compute once.
    seaad_mean = seaad_std = None
    if bracket == "scale-align":
        seaad_mean, seaad_std = _per_gene_stats(inputs.pseudobulk)

    fold_composites = np.empty((n_folds, n), dtype=np.float64)
    fold_base_sigma = np.empty((n_folds, n), dtype=np.float64)
    y_true_ref: np.ndarray | None = None

    for fold in range(n_folds):
        base_y, base_sigma, base_ytrue = _load_fold_base(base_dir, fold, donor_order)
        if y_true_ref is None:
            y_true_ref = base_ytrue
        elif not np.allclose(y_true_ref, base_ytrue, equal_nan=True):
            raise ValueError(
                f"fold {fold} base y_true differs from fold 0; the scored outcome "
                "must be identical across folds (same scored donors)."
            )

        # Encoder-input scaling per the bracket (base term untouched).
        if bracket == "scale-align":
            rosmap_mean, rosmap_std = compute_rosmap_gene_stats(
                rosmap_precomputed_dir, splits["folds"][fold]["train"]
            )
            pb_fold = _scale_align_pseudobulk(
                inputs.pseudobulk, inputs.cell_type_mask,
                seaad_mean, seaad_std, rosmap_mean, rosmap_std,
            )
            cell_data_fold = [
                _scale_align_apply(cd, seaad_mean, seaad_std, rosmap_mean, rosmap_std)
                for cd in inputs.cell_data
            ]
        else:  # raw
            pb_fold = inputs.pseudobulk
            cell_data_fold = inputs.cell_data

        # FiLM metadata: faithful uses fold-train ROSMAP age stats; zeros ignores them.
        if metadata_mode == "faithful":
            age_mean, age_std = fold_age_stats(
                rosmap_metadata_csv, splits["folds"][fold]["train"]
            )
        else:
            age_mean, age_std = None, None
        metadata = build_seaad_metadata_vector(
            inputs.sex, inputs.age, age_mean, age_std, metadata_mode
        )
        pathology = build_seaad_pathology_vector(inputs.gpath_mirror, pathology_mode)

        region_pb, region_mask = build_region_pseudobulk({region: pb_fold}, primary=region)
        cell_data, cell_offsets = _collate_cell_tensors(cell_data_fold, inputs.cell_offsets)

        batch = build_seaad_batch(
            region_pb, region_mask, cell_data, cell_offsets,
            pathology, inputs.cell_type_mask, metadata,
        )
        batch = move_batch_to_device(batch, torch.device(str(device)))

        module = load_fold_module(
            ckpt_root, fold, canonical_config_path, default_config_path, device
        )
        with torch.no_grad():
            out = module.forward(batch)
        residual = out["prediction"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        if residual.shape[0] != n:
            raise ValueError(
                f"fold {fold} residual length {residual.shape[0]} != n_donors {n}"
            )

        fold_composites[fold] = residual + base_y
        fold_base_sigma[fold] = base_sigma

    ensemble = fold_composites.mean(axis=0)
    ens_sigma = np.sqrt(
        (fold_base_sigma ** 2).mean(axis=0) + fold_composites.var(axis=0)
    )

    out_sub = Path(out_dir) / bracket / f"{pathology_mode}_{metadata_mode}"
    out_sub.mkdir(parents=True, exist_ok=True)
    npz_path = out_sub / "ensemble.npz"
    np.savez(
        npz_path,
        val_subject_ids=np.array(donor_order, dtype=object),
        y_true=np.asarray(y_true_ref, dtype=np.float32),
        y_tabpfn=ensemble.astype(np.float32),
        sigma_tabpfn=ens_sigma.astype(np.float32),
        fold_composites=fold_composites.astype(np.float32),
    )
    logger.info(
        "[%s/%s_%s] wrote ensemble.npz (%d donors, %d folds) -> %s",
        bracket, pathology_mode, metadata_mode, n, n_folds, npz_path,
    )
    return {
        "region": region,
        "bracket": bracket,
        "pathology_mode": pathology_mode,
        "metadata_mode": metadata_mode,
        "n_donors": n,
        "n_folds": n_folds,
        "out_path": str(npz_path),
    }


def run_grid(
    selected: list[str],
    *,
    region: str,
    inputs: SeaadFullstackInputs,
    base_dir: Path | str,
    splits: dict,
    rosmap_precomputed_dir: Path | str,
    rosmap_metadata_csv: Path | str,
    ckpt_root: Path | str,
    canonical_config_path: Path | str,
    default_config_path: Path | str,
    out_dir: Path | str,
    device: str | torch.device = "cpu",
    n_folds: int = 5,
) -> "OrderedDict[str, dict]":
    """Run the requested sensitivity configs, each to its own output dir.

    Each config re-runs the 5-fold loop (and reloads each fold checkpoint) rather
    than caching the 5 modules across configs: the deep encoder forward is the
    dominant cost and is NOT redundant (each config feeds different inputs), the
    checkpoint reload is a small fraction of it, and holding all 5 fold modules
    resident would raise the GPU footprint against a shared job. The reload is a
    deliberate simplicity/footprint choice for this run-once exploratory arm.
    """
    results: "OrderedDict[str, dict]" = OrderedDict()
    for name in selected:
        bracket, pathology_mode, metadata_mode = SENSITIVITY_CONFIGS[name]
        logger.info(
            "config %s: bracket=%s pathology=%s metadata=%s",
            name, bracket, pathology_mode, metadata_mode,
        )
        results[name] = fullstack_transport_region(
            region=region,
            bracket=bracket,
            pathology_mode=pathology_mode,
            metadata_mode=metadata_mode,
            inputs=inputs,
            base_dir=base_dir,
            splits=splits,
            rosmap_precomputed_dir=rosmap_precomputed_dir,
            rosmap_metadata_csv=rosmap_metadata_csv,
            ckpt_root=ckpt_root,
            canonical_config_path=canonical_config_path,
            default_config_path=default_config_path,
            out_dir=out_dir,
            device=device,
            n_folds=n_folds,
        )
    return results


def _resolve_seaad_pseudobulk_paths(
    config_path: Path | str, region: str, root: Path | None = None
) -> tuple[Path, Path]:
    """Resolve the region pseudobulk dir + shared gene-names npy from the cohort config.

    Mirrors ``run_base_transport._resolve_seaad_pseudobulk_paths`` /
    ``SeaadCohort.from_config``: ``paths.pseudobulk_root`` is repo-relative, the
    region dir is ``<pseudobulk_root>/<region>``, and ``paths.gene_names_npy`` is
    relative to ``pseudobulk_root``.
    """
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text())
    root = _REPO_ROOT if root is None else Path(root)
    paths = cfg["paths"]
    pseudobulk_root = root / paths["pseudobulk_root"]
    return pseudobulk_root / region, pseudobulk_root / paths["gene_names_npy"]


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--region",
        choices=["DFC"],
        default="DFC",
        help=(
            "SEA-AD region anchored to the PFC slot. Only DFC is wired in Task 4.3: "
            "the base cache + build_region_pseudobulk are DFC-anchored (primary -> PFC). "
            "MTG/MEC-alone and multi-region slot routing (DFC->0, MTG->2, MEC->3) are a "
            "deferred extension (design v3 decisions-7, Considered+deferred)."
        ),
    )
    parser.add_argument(
        "--configs",
        default="all",
        help=(
            "Comma-separated subset of "
            f"{{{','.join(SENSITIVITY_CONFIGS)}}} or 'all' (default)."
        ),
    )
    parser.add_argument("--seaad-config", type=Path, default=DEFAULT_SEAAD_CONFIG)
    parser.add_argument(
        "--canonical-config", type=Path, default=DEFAULT_CANONICAL_CONFIG
    )
    parser.add_argument(
        "--default-config", type=Path, default=DEFAULT_MODEL_DEFAULT_CONFIG
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--cell-tensor-root", type=Path, default=DEFAULT_CELL_TENSOR_ROOT
    )
    parser.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument(
        "--precomputed-dir", type=Path, default=DEFAULT_ROSMAP_PRECOMPUTED
    )
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_ROSMAP_METADATA)
    args = parser.parse_args(argv)

    selected = (
        list(SENSITIVITY_CONFIGS)
        if args.configs == "all"
        else [c.strip() for c in args.configs.split(",") if c.strip()]
    )
    unknown = [c for c in selected if c not in SENSITIVITY_CONFIGS]
    if unknown:
        raise SystemExit(
            f"unknown --configs {unknown}; choose from {list(SENSITIVITY_CONFIGS)} "
            "or 'all'"
        )

    from src.data.cohorts.seaad import SeaadCohort
    from src.data.splits import load_splits

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    # Donor order is fixed by the Phase-2 base raw/fold0 scored set.
    base0 = np.load(
        Path(args.base_dir) / "raw" / "tabpfn_outer_fold0.npz", allow_pickle=True
    )
    donor_ids = [str(s) for s in base0["val_subject_ids"]]
    logger.info("Fixed donor order from base/raw/fold0: %d scored donors", len(donor_ids))

    pseudobulk_dir, gene_names_npy = _resolve_seaad_pseudobulk_paths(
        args.seaad_config, args.region
    )
    cell_tensor_dir = Path(args.cell_tensor_root) / args.region
    cohort = SeaadCohort.from_config(args.seaad_config, region=args.region)
    inputs = load_seaad_inputs(
        pseudobulk_dir=pseudobulk_dir,
        cell_tensor_dir=cell_tensor_dir,
        gene_names_npy=gene_names_npy,
        cohort=cohort,
        donor_ids=donor_ids,
    )
    splits = load_splits(str(args.splits_path))

    results = run_grid(
        selected,
        region=args.region,
        inputs=inputs,
        base_dir=args.base_dir,
        splits=splits,
        rosmap_precomputed_dir=args.precomputed_dir,
        rosmap_metadata_csv=args.metadata_csv,
        ckpt_root=args.ckpt_root,
        canonical_config_path=args.canonical_config,
        default_config_path=args.default_config,
        out_dir=args.out_dir,
        device=device,
    )
    logger.info(
        "Full-stack transport done (region=%s): %s",
        args.region, {k: v["out_path"] for k, v in results.items()},
    )
    return results


if __name__ == "__main__":
    main()
