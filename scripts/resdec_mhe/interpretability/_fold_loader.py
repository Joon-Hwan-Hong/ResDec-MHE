"""Shared per-fold checkpoint-load scaffold for the interpretability entry points.

Every interpretability / re-inference entry point that loads a canonical fold
checkpoint repeats the same preamble: read the splits, read ``metadata.csv``,
build a :class:`CognitiveResilienceDataModule`, call ``dm.setup(stage="fit")``
(so ``_val_ds`` is materialised, which the ``"validate"`` stage alone does not
do), optionally assert the as-trained full-cohort NPT batching, then
``load_from_checkpoint(..., map_location="cpu").to(device).eval()`` and collect
the validation batches.

This module factors that preamble into :func:`load_fold_model_and_val_batches`
so the calls are made identically across callers. The caller still builds its
own ``cfg`` (the merge / overrides / ``cfg.data.fold`` assignment differ per
entry point) and resolves its own checkpoint path (the per-fold root argument
name and logging differ per entry point), then hands both to the helper.

:func:`move_batch_to_device` consolidates the batch-dict device move. The
float-coercing form (used by the gradient-based attribution scripts, where a
short bf16 mantissa would corrupt integrated-gradients / gradient-SHAP signal)
is gated behind ``cast_float`` and defaults off so the plain extract callers
keep their behavior.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig

from src.data.datamodule import CognitiveResilienceDataModule
from src.data.splits import load_splits
from src.models.resdec_head.npt_stage import (
    assert_canonical_npt_inference_batching,
)
from src.training.resdec_lightning_module import ResDecLightningModule


def move_batch_to_device(
    batch: dict,
    device: torch.device,
    cast_float: bool = False,
) -> dict:
    """Move tensor entries of ``batch`` to ``device``; pass non-tensors through.

    With ``cast_float=True`` floating-point tensors are additionally cast to
    fp32 (``v.to(device).float()``), matching the gradient-based attribution
    callers that require an fp32 graph. Integer / bool tensors are moved
    without a dtype change, and non-tensor values are passed through unchanged.
    """
    if cast_float:
        return {
            k: (
                v.to(device).float()
                if (torch.is_tensor(v) and v.is_floating_point())
                else v.to(device) if torch.is_tensor(v) else v
            )
            for k, v in batch.items()
        }
    return {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def load_fold_model_and_val_batches(
    cfg: DictConfig,
    ckpt_path: Path | str,
    splits_path: Path | str,
    fold: int,
    device: torch.device,
    *,
    metadata: pd.DataFrame | None = None,
    precomputed_dir: str | None = None,
    assert_canonical_batching: bool = False,
    move_eval: bool = True,
    to_float: bool = False,
    collect_val_batches: bool = True,
) -> tuple[ResDecLightningModule, CognitiveResilienceDataModule, list[dict] | None]:
    """Build the datamodule, load the fold checkpoint, and collect val batches.

    The caller supplies an already-merged ``cfg`` (with ``cfg.data.fold`` set and
    any ``metadata_path`` / ``precomputed_dir`` overrides applied) and the
    resolved ``ckpt_path``. This helper then makes the shared calls:

    * ``load_splits(str(splits_path))``
    * read ``metadata.csv`` from ``cfg.data.metadata_path`` (unless a
      pre-loaded ``metadata`` frame is passed, for callers that resolve the
      path differently)
    * build :class:`CognitiveResilienceDataModule` with
      ``precomputed_dir=cfg.data.precomputed_dir`` and ``adata=None``
    * ``dm.setup(stage="fit")``
    * optionally ``assert_canonical_npt_inference_batching(dm.batch_size,
      shuffle=False)``
    * ``ResDecLightningModule.load_from_checkpoint(str(ckpt_path), config=cfg,
      map_location="cpu").to(device).eval()`` (and ``.float()`` when
      ``to_float``)

    Parameters
    ----------
    metadata
        Pre-loaded metadata frame. When ``None`` (the default), the frame is
        read from ``Path(cfg.data.metadata_path) / "metadata.csv"``.
    precomputed_dir
        Override for the datamodule's ``precomputed_dir``. When ``None`` (the
        default), ``cfg.data.precomputed_dir`` is used.
    assert_canonical_batching
        When True, assert the as-trained full-cohort NPT batching before
        loading the checkpoint. Callers that deliberately use a non-canonical
        ``batch_size`` (per-subject attribution / counterfactual search) leave
        this off.
    move_eval
        When True (the default), the loaded module is moved with
        ``.to(device).eval()``. The re-inference caller leaves this off and
        lets the Lightning trainer place the model.
    to_float
        When True, cast the loaded module to fp32 (``model.float()``) after
        ``.eval()``, for the gradient-based attribution callers that need it.
    collect_val_batches
        When True, drain the validation loader into a list and return it.
        Callers that iterate the dataloader inline (e.g. under a tqdm progress
        bar) pass False and receive ``None`` so the dataloader is not
        materialised twice.

        The draining loader is built unpinned. Holding the whole fold at once
        under the configured pinning page-locks every batch simultaneously and
        charges one process's locked-memory limit for all of them, while buying
        nothing: each batch is consumed once and its copy to the device overlaps
        with nothing. Pinning is a host-allocation attribute, so the batches,
        their order and the bytes that reach the device are the same either way.
        The non-collecting path passes no override and reaches the datamodule
        with its configured pinning.

    Returns
    -------
    (model, dm, val_batches)
        ``val_batches`` is ``None`` when ``collect_val_batches`` is False.
    """
    splits = load_splits(str(splits_path))
    if metadata is None:
        metadata = pd.read_csv(Path(cfg.data.metadata_path) / "metadata.csv")
    dm = CognitiveResilienceDataModule(
        config=cfg, metadata=metadata, splits=splits,
        fold_idx=fold,
        precomputed_dir=(
            precomputed_dir if precomputed_dir is not None
            else cfg.data.precomputed_dir
        ),
        adata=None,
    )
    dm.setup(stage="fit")
    if assert_canonical_batching:
        # Reported metrics assume the as-trained full-cohort NPT batching.
        assert_canonical_npt_inference_batching(dm.batch_size, shuffle=False)

    model = ResDecLightningModule.load_from_checkpoint(
        str(ckpt_path), config=cfg, map_location="cpu",
    )
    if move_eval:
        model = model.to(device).eval()
    if to_float:
        model = model.float()

    val_batches = (
        list(dm.val_dataloader(pin_memory=False)) if collect_val_batches else None
    )
    return model, dm, val_batches
