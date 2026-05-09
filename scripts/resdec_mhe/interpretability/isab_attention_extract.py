"""Extract per-subject ISAB self-attention weights from canonical ResDec-MHE ckpts.

Two ISAB layers per ckpt (``n_isab_layers=2`` in canonical config) live at
``encoder.cell_transformer.set_encoder.isab_layers``. Each layer's
``mab1`` is a ``MultiheadAttentionBlock`` that produces per-head attention
weights of shape ``(B*n_types, n_heads, n_inducing, n_cells_max)`` when
called with ``return_attention=True``.

Capture mechanism — instance-level swap (NOT source-code patching):
  Each fold ckpt's ``isab.mab1`` is temporarily replaced by a small
  :class:`Mab1AttentionCapture` wrapper which always asks the underlying
  ``mab1`` for attention weights and stashes the result in a per-layer
  capture dict. The original ``mab1`` is restored in a ``finally`` block.

Reduction — per-(subject, CT, layer, inducing-point):
  Each cell of ``isab_attention[subj, ct, layer, ip]`` is the **normalized
  attention entropy** of that inducing point's attention distribution over
  the cell-type's valid cells, in ``[0, 1]``. ``0`` = peaked entirely on a
  single cell; ``1`` = uniform over all valid cells. Empty CTs (zero valid
  cells) and singleton CTs (one valid cell, log(1)=0 degenerate) yield 0.

  This summary is preferred over a masked-mean over the kv (cells) axis,
  which is mathematically degenerate here: ``nn.MultiheadAttention``
  softmaxes attention rows over the kv axis so ``sum_kv attn[h, q, kv]==1``
  and a masked-mean over valid kv positions collapses to
  ``1 / n_valid_cells`` — a value constant across ``n_inducing`` and
  ``n_layers``. Normalized attention entropy is a well-established
  transformer-attention summary in the analysis literature; see
  Vig & Belinkov 2019 (ACL W19-4808) for layer/head attention-entropy
  analysis and HIES 2025 (arXiv:2510.13832) for head-importance ×
  attention-entropy in transformer interpretability.

  Steps:
  1. Per-(head, induced-point) Shannon entropy of the post-softmax row,
     restricted to valid kv positions.
  2. Mean over the ``n_heads`` axis.
  3. Normalize each (sample, induced-point) entropy by ``log(n_valid_cells)``
     to get a uniformity score in ``[0, 1]`` (independent of n_valid).
  4. Scatter back to ``(B*n_types, n_inducing)`` so empty CTs (whose
     attention was never computed by the encoder, see ``SetTransformerEncoder``
     all-empty / mixed-empty branches) become zero rows.
  5. Reshape to ``(B, n_types, n_inducing)``; stack layers → ``(B, n_types,
     n_layers, n_inducing)``.
  6. Concatenate folds → ``(516, 31, n_layers, n_inducing)``.

Outputs (default
``outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/isab_attention``):
  - ``isab_attention_per_subject.npz`` — keys:
      isab_attention: (n_subj, n_ct, n_layers, n_inducing)  float32
      subject_ids:    (n_subj,)                              object
      fold:           (n_subj,)                              int32
  - ``provenance.json`` co-located.
  - manifest record appended via :func:`src.analysis.manifest.append_record`.

Tier-B recontrast adapter: :func:`collapse_layers_mean` collapses the
``n_layers`` axis with the arithmetic mean to give
``(n_subj, n_ct, n_inducing)``.

Usage
-----
::

    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/isab_attention_extract.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/cogn_residual/resilience_operationalization/\
model_attention_readouts/isab_attention
"""
from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.analysis.extract_helpers import (  # noqa: E402
    append_extraction_manifest_record,
    git_sha,
    write_provenance,
)
from src.analysis.manifest import config_hash_of, is_stale  # noqa: E402
from src.data.datamodule import CognitiveResilienceDataModule  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.training.resdec_lightning_module import ResDecLightningModule  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Instance-level swap that captures attention from a real ISAB.mab1 call.     #
# --------------------------------------------------------------------------- #
class Mab1AttentionCapture(nn.Module):
    """Wrap a ``MultiheadAttentionBlock`` to always capture attention weights.

    Used as a scope-limited instance-level replacement for ``ISAB.mab1``
    so we can read attention weights without modifying the source ``ISAB``
    class or monkey-patching ``MultiheadAttentionBlock`` globally. The
    original ``mab1`` instance must be restored by the caller in a
    ``finally`` block.

    Why instance swap, not forward hooks
    ------------------------------------
    PyTorch's :class:`torch.nn.MultiheadAttention` only returns attention
    weights when called with ``need_weights=True``. ``ISAB.mab1`` calls the
    underlying MAB without that flag, so a ``register_forward_hook`` on
    either ``mab1`` or ``mab1.attention`` cannot retrieve the weights —
    they were never computed. A second forward pass with ``need_weights=True``
    would double the compute and require reconstructing the inputs after
    masking and CT-conditioned inducing-point offsets — fragile.

    The least-invasive alternative is to substitute ``isab.mab1`` for one
    forward call with a wrapper module whose ``forward`` always sets
    ``return_attention=True`` on the underlying mab1, captures the result,
    and then returns the same outputs the caller expected. This avoids
    monkey-patching the source ``ISAB.forward`` (which would touch
    ``src/models/components/set_transformer.py``, the canonical training
    code). The original ``mab1`` is restored in a ``finally`` block so the
    model is byte-equivalent before and after extraction.

    Args:
        wrapped:    The original ``ISAB.mab1`` instance to delegate to.
        layer_idx:  Index used as the key in ``capture``.
        capture:    Mutable dict the wrapper writes captured attention into.

    Behavior:
        ``forward(query, key_value, key_padding_mask, return_attention=False)``
        runs the wrapped MAB with ``return_attention=True``, stores the
        attention tensor (detached, no grad) in ``capture[layer_idx]``, and
        returns ``(out, attn_or_None)`` consistent with the caller's
        ``return_attention`` flag.
    """

    def __init__(self, wrapped: nn.Module, layer_idx: int,
                 capture: dict[int, torch.Tensor]):
        super().__init__()
        # add_module so .eval(), .to(), state-dict etc. propagate as expected.
        self.add_module("wrapped", wrapped)
        self._layer_idx = layer_idx
        self._capture = capture

    def forward(  # type: ignore[override]
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out, attn = self.wrapped(  # type: ignore[misc]
            query, key_value,
            key_padding_mask=key_padding_mask,
            return_attention=True,
        )
        # attn shape: (batch, n_heads, n_inducing, n_cells_max)
        self._capture[self._layer_idx] = attn.detach()
        if return_attention:
            return out, attn
        return out, None


# --------------------------------------------------------------------------- #
# Pure-Python helpers (covered by unit tests).                                 #
# --------------------------------------------------------------------------- #
def reduce_attention_per_subject(
    *,
    attn: torch.Tensor,
    mask_grouped: torch.Tensor,
    valid_indices: torch.Tensor,
    B: int,
    n_types: int,
    n_inducing: int,
) -> torch.Tensor:
    """Reduce captured attention to ``(B, n_types, n_inducing)`` via normalized entropy.

    Per (subject, CT, inducing-point) value is the normalized Shannon
    entropy of that inducing point's post-softmax attention distribution
    over the cell-type's valid cells, averaged across heads, then divided
    by ``log(n_valid_cells)`` so the score lies in ``[0, 1]`` independent
    of ``n_valid_cells``: ``0`` = attention peaked on a single cell;
    ``1`` = uniform over all valid cells. References: Vig & Belinkov 2019
    (ACL W19-4808); HIES 2025 (arXiv:2510.13832).

    Steps
    -----
    1. Renormalize each post-softmax row over the valid kv positions only
       (defensive — ``mab.key_padding_mask`` should already zero padded
       positions, but be safe on residual numerical mass).
    2. Per-(head, inducing-point) Shannon entropy ``H = -Σ p log p`` over
       valid cells, computed via :func:`torch.special.xlogy` for NaN-safe
       handling at ``p=0``.
    3. Mean over ``n_heads``.
    4. Normalize by ``log(n_valid_cells)``. Singleton rows
       (``n_valid_cells == 1``) and empty rows (``n_valid_cells == 0``) are
       set to ``0`` (degenerate: ``log(1) = 0``; nothing to be entropic
       about with one or zero options).
    5. Scatter the reduced ``(n_valid, n_inducing)`` rows into a full
       ``(B*n_types, n_inducing)`` grid; empty CTs stay zero (matching how
       ``SetTransformerEncoder`` emits zero attention for empty cell sets,
       see set_transformer.py L444-L450).
    6. Reshape to ``(B, n_types, n_inducing)``.

    Note
    ----
    Masked-mean over the kv axis is degenerate because each attention row
    softmaxes to 1 (``sum_kv attn[h, q, kv] == 1``); masked-mean over valid
    kv collapses to ``1 / n_valid_cells``, which is constant across
    ``n_inducing`` and ``n_layers``. Normalized entropy preserves
    per-inducing-point discriminative signal.

    Args:
        attn:           ``(n_valid, n_heads, n_inducing, n_cells_max)`` —
                        the encoder's valid-sub-batch attention tensor (or
                        ``(B*n_types, n_heads, n_inducing, n_cells_max)``
                        for the all-valid branch).
        mask_grouped:   ``(B*n_types, n_cells_max)`` boolean cell mask.
        valid_indices:  ``(n_valid,)`` int64; rows of ``mask_grouped`` and
                        positions in the output grid that ``attn`` aligns to.
        B:              Number of samples in the batch.
        n_types:        Number of cell types.
        n_inducing:     Number of inducing points.

    Returns:
        ``torch.Tensor`` of shape ``(B, n_types, n_inducing)``, dtype
        float32, on CPU. Values lie in ``[0, 1]``.
    """
    out_grid = torch.zeros(
        B * n_types, n_inducing, dtype=torch.float32,
    )
    n_valid = int(valid_indices.shape[0])
    if n_valid == 0:
        return out_grid.reshape(B, n_types, n_inducing)

    attn = attn.detach().to(torch.float32).cpu()
    mask_grouped = mask_grouped.detach().cpu()
    valid_indices = valid_indices.detach().cpu().to(torch.long)

    # Per-row valid-cell mask aligned to the captured attention rows.
    valid_mask = mask_grouped[valid_indices]               # (n_valid, n_cells_max)

    # 1. Zero padded kv positions explicitly and renormalize. The MAB's
    #    key_padding_mask should already do this, but be defensive.
    mask3 = valid_mask.unsqueeze(1).unsqueeze(1).to(attn.dtype)  # (n_valid,1,1,n_cells)
    attn_masked = attn * mask3
    row_sum = attn_masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p = attn_masked / row_sum                              # (n_valid,n_h,n_iq,n_cells)

    # 2. Per-(head, inducing-point) Shannon entropy via xlogy (0 at p=0).
    H_per = -(torch.special.xlogy(p, p)).sum(dim=-1)       # (n_valid, n_h, n_iq)

    # 3. Mean over heads.
    H_meanh = H_per.mean(dim=1).to(torch.float32)          # (n_valid, n_iq)

    # 4. Normalize by log(n_valid_cells); set degenerate rows to 0.
    n_valid_cells = valid_mask.sum(dim=-1).to(torch.float32)            # (n_valid,)
    log_nv = torch.log(n_valid_cells.clamp_min(1.0)).unsqueeze(-1)      # (n_valid, 1)
    norm_H = torch.where(
        log_nv > 1e-12,
        H_meanh / log_nv.clamp_min(1e-12),
        torch.zeros_like(H_meanh),
    )
    # Singleton rows: log(1) = 0 → degenerate; force exact 0.
    # Empty rows: n_valid_cells == 0 → log(1) clamp also yields 0; force 0.
    degenerate = (n_valid_cells <= 1).unsqueeze(-1)                     # (n_valid, 1)
    norm_H = torch.where(degenerate, torch.zeros_like(norm_H), norm_H)

    # 5. Scatter into the full grid; empty rows in the grid stay zero.
    out_grid.index_copy_(0, valid_indices, norm_H.to(torch.float32))

    # 6. Reshape.
    return out_grid.reshape(B, n_types, n_inducing)


def collapse_layers_mean(arr: np.ndarray) -> np.ndarray:
    """Tier-B adapter: collapse ``n_layers`` axis with arithmetic mean.

    Args:
        arr: ``(n_subj, n_ct, n_layers, n_inducing)`` 4D numpy array.

    Returns:
        ``(n_subj, n_ct, n_inducing)`` numpy array, ``arr.mean(axis=2)``.

    Raises:
        ValueError: if ``arr.ndim != 4``.
    """
    if arr.ndim != 4:
        raise ValueError(
            f"Expected 4D (n_subj, n_ct, n_layers, n_inducing); "
            f"got shape {arr.shape}."
        )
    return arr.mean(axis=2)


def save_npz_outputs(
    out_path: Path,
    *,
    isab_attention: np.ndarray,
    subject_ids: np.ndarray,
    fold: np.ndarray,
) -> None:
    """Write the 3-key NPZ; creates parent directories as needed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        isab_attention=isab_attention,
        subject_ids=subject_ids,
        fold=fold,
    )


# --------------------------------------------------------------------------- #
# Inference (one fold)                                                         #
# --------------------------------------------------------------------------- #
def _capture_set_encoder_inputs(set_encoder: nn.Module
                                ) -> tuple[dict[str, torch.Tensor],
                                           torch.utils.hooks.RemovableHandle]:
    """Register a forward pre-hook that captures (x, mask) into a dict.

    The returned dict is overwritten on each forward; the caller reads it
    immediately after each ``model(batch)`` invocation. Handle is returned
    so the caller can ``.remove()`` it after the loop.
    """
    captured_inputs: dict[str, torch.Tensor] = {}

    def _pre_hook(module, args, kwargs):
        # SetTransformerEncoder.forward(x, mask=None, return_attention=False, ct_idx=None)
        # CellTransformer always passes positional x and named mask=...
        if len(args) >= 1:
            captured_inputs["x"] = args[0]
        elif "x" in kwargs:
            captured_inputs["x"] = kwargs["x"]
        if len(args) >= 2:
            captured_inputs["mask"] = args[1]
        elif "mask" in kwargs:
            captured_inputs["mask"] = kwargs["mask"]
        return None  # don't modify args

    handle = set_encoder.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    return captured_inputs, handle


def extract_one_fold(args: argparse.Namespace, fold: int,
                     device: torch.device) -> dict[str, Any]:
    """Load fold ckpt, run val inference with ISAB-attention capture.

    Returns:
        Dict with keys:
            - subject_ids (np.ndarray[object]): (n_val,)
            - isab_attention (np.ndarray[float32]): (n_val, n_ct, n_layers, n_inducing)
            - fold (np.ndarray[int32]): (n_val,) filled with ``fold``.
    """
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    if args.metadata_path is not None:
        cfg.data.metadata_path = str(args.metadata_path)
    if args.precomputed_dir is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)

    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    splits = load_splits(str(args.splits_path))
    metadata = pd.read_csv(Path(cfg.data.metadata_path) / "metadata.csv")
    dm = CognitiveResilienceDataModule(
        config=cfg, metadata=metadata, splits=splits,
        fold_idx=fold,
        precomputed_dir=cfg.data.precomputed_dir,
        adata=None,
    )
    dm.setup(stage="fit")  # creates _val_ds (validate stage alone won't)

    model = ResDecLightningModule.load_from_checkpoint(
        str(ckpt_path), config=cfg, map_location="cpu",
    ).to(device).eval()

    set_encoder = model.encoder.cell_transformer.set_encoder
    isab_layers = set_encoder.isab_layers
    n_layers = len(isab_layers)
    n_inducing = isab_layers[0].n_inducing
    n_types = model.encoder.cell_transformer.n_cell_types

    sids_all: list[str] = []
    per_batch_attn: list[np.ndarray] = []  # entries: (B, n_types, n_layers, n_inducing)

    captured_inputs, pre_hook_handle = _capture_set_encoder_inputs(set_encoder)
    captured_attn: dict[int, torch.Tensor] = {}
    originals = [layer.mab1 for layer in isab_layers]
    # Read n_heads from each layer's underlying nn.MultiheadAttention BEFORE
    # the wrapper swap. Using the wrapper's nested attribute later relies on
    # hasattr fallbacks; reading once up-front avoids that magic-number path.
    n_heads_per_layer = [int(orig.attention.num_heads) for orig in originals]

    try:
        # Install instance-level capture wrappers on each ISAB.mab1.
        for i, layer in enumerate(isab_layers):
            layer.mab1 = Mab1AttentionCapture(originals[i], i, captured_attn)

        with torch.no_grad():
            for batch in dm.val_dataloader():
                sids = list(batch["subject_ids"])
                batch_d = {
                    k: v.to(device) if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                # Reset captures for this batch.
                captured_attn.clear()
                captured_inputs.clear()
                # Forward via __call__ so hooks fire (canonical semantics).
                _ = model(batch_d)

                # Recover B and the encoder's valid_indices.
                B = len(sids)
                # set_encoder receives padded x of shape (B*n_types, n_cells_max, d_model)
                if "x" not in captured_inputs or "mask" not in captured_inputs:
                    raise RuntimeError(
                        "Forward pre-hook on set_encoder did not capture "
                        "(x, mask). The encoder forward signature may have "
                        "changed; re-check src/models/components/set_transformer.py."
                    )
                x_in = captured_inputs["x"]
                mask_in = captured_inputs["mask"]
                # mask_in shape: (B*n_types, n_cells_max)
                has_valid = mask_in.any(dim=1)
                valid_indices = has_valid.nonzero(as_tuple=True)[0]

                # Per-layer reduction → (B, n_types, n_inducing); stack layers.
                layer_arrs: list[torch.Tensor] = []
                for i in range(n_layers):
                    if i in captured_attn:
                        attn_i = captured_attn[i]
                    else:
                        # All-empty branch in encoder skipped ISAB; emit zeros.
                        attn_i = torch.zeros(
                            0, n_heads_per_layer[i],
                            n_inducing, mask_in.shape[-1],
                            device=mask_in.device,
                        )
                    reduced = reduce_attention_per_subject(
                        attn=attn_i,
                        mask_grouped=mask_in,
                        valid_indices=valid_indices,
                        B=B, n_types=n_types, n_inducing=n_inducing,
                    )  # (B, n_types, n_inducing) on CPU
                    layer_arrs.append(reduced)
                # Stack along new layer axis: (B, n_types, n_layers, n_inducing)
                stacked = torch.stack(layer_arrs, dim=2).cpu().numpy().astype(
                    np.float32, copy=False,
                )
                sids_all.extend(sids)
                per_batch_attn.append(stacked)
    finally:
        for i, layer in enumerate(isab_layers):
            layer.mab1 = originals[i]
        pre_hook_handle.remove()

    isab_attention = np.concatenate(per_batch_attn, axis=0)
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "isab_attention": isab_attention,
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


# --------------------------------------------------------------------------- #
# Method-specific constants                                                    #
# --------------------------------------------------------------------------- #
METHOD = "isab_attention"
LIT_CITATIONS: list[dict[str, str]] = [
    {
        "author": "Vig & Belinkov",
        "venue": "ACL 2019 BlackboxNLP Workshop",
        "title": (
            "Analyzing the Structure of Attention in a Transformer Language "
            "Model — layer/head attention-entropy analysis."
        ),
        "id": "ACL W19-4808",
    },
    {
        "author": "HIES authors",
        "venue": "arXiv 2025",
        "title": (
            "Head Importance × attention Entropy Score for transformer "
            "interpretability."
        ),
        "id": "arXiv:2510.13832",
    },
]


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    out_npz = out_dir / "isab_attention_per_subject.npz"
    config_dict_for_hash = {
        "method": METHOD,
        "config": str(args.config),
        "pred_root": str(args.pred_root),
        "splits_path": str(args.splits_path),
        "n_folds": 5,
    }
    manifest_path = (
        Path(args.manifest_path) if args.manifest_path is not None else None
    )
    if (
        manifest_path is not None
        and manifest_path.is_file()
        and not args.force
        and not is_stale(
            manifest_path, out_npz, config_hash_of(config_dict_for_hash),
        )
    ):
        logger.info(
            "Output is fresh per manifest (path + config_hash match); skipping. "
            "Pass --force to rerun."
        )
        return 0

    produced_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = datetime.datetime.now(datetime.timezone.utc)

    sids_per: list[np.ndarray] = []
    attn_per: list[np.ndarray] = []
    fold_per: list[np.ndarray] = []
    for f in range(5):
        d = extract_one_fold(args, f, device)
        sids_per.append(d["subject_ids"])
        attn_per.append(d["isab_attention"])
        fold_per.append(d["fold"])
        logger.info(
            "fold %d: extracted %d val subjects; isab_attention %s",
            f, len(d["subject_ids"]), d["isab_attention"].shape,
        )

    sids = np.concatenate(sids_per)
    isab_attention = np.concatenate(attn_per, axis=0).astype(np.float32, copy=False)
    folds = np.concatenate(fold_per)
    n_subj, n_ct, n_layers, n_inducing = isab_attention.shape

    logger.info(
        "Total: %d subjects; isab_attention %s",
        len(sids), isab_attention.shape,
    )

    save_npz_outputs(
        out_npz, isab_attention=isab_attention,
        subject_ids=sids, fold=folds,
    )
    logger.info("Wrote %s", out_npz)

    # Degeneracy check: low std along the (layer, ip) within-(subj, CT) axis
    # means the value collapses to an across-subject indicator and downstream
    # per-(axis_2) tests will see near-identical columns. Flag clearly.
    within_axis_std = float(isab_attention.std(axis=(2, 3)).mean())
    if within_axis_std < 1e-3:
        logger.warning(
            "DEGENERATE: within-(subj, CT) std-over-collapsed-axis = %.2e < 1e-3. "
            "Most variance is across-subject only (binary indicator-like). "
            "Downstream Tier-B per-(axis_2) tests will see near-identical "
            "values per axis_2 column.",
            within_axis_std,
        )

    runtime_sec = (datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds()
    config_dict = {
        **config_dict_for_hash,
        "n_subjects": int(len(sids)),
        "n_cell_types": int(n_ct),
        "n_layers": int(n_layers),
        "n_inducing": int(n_inducing),
        "reduction": (
            "normalized Shannon entropy H/log(n_valid_cells) per "
            "(subj, CT, layer, inducing_point); head-mean over n_heads."
        ),
        "within_axis_std": within_axis_std,
    }
    deps: dict[str, str] = {"torch": torch.__version__}
    write_provenance(
        out_dir,
        method=METHOD,
        config=config_dict,
        deps=deps,
        lit_citations=LIT_CITATIONS,
        runtime_sec=runtime_sec,
        produced_at=produced_at,
    )

    if manifest_path is not None:
        # Pass ``config_dict_for_hash`` (the basis-hash subset) — NOT the
        # data-shape-extended ``config_dict`` — so the manifest's
        # ``config_hash`` matches what the next run's ``is_stale`` check
        # recomputes from the same basis CLI args. The extended dict's
        # extra keys (``n_subjects``, ``n_cell_types``, ``n_layers``,
        # ``n_inducing``, ``reduction``, ``within_axis_std``) are runtime-
        # determined and continue to flow into ``provenance.json`` only,
        # where they're informational rather than hash-basis.
        append_extraction_manifest_record(
            manifest_path,
            tier="model_attention_readouts",
            method=METHOD,
            out_npz=out_npz,
            config=config_dict_for_hash,
            git_sha=git_sha(_WORKTREE_ROOT),
            produced_at=produced_at,
            runtime_sec=runtime_sec,
            deps=deps,
            lit_citations=LIT_CITATIONS,
        )
        logger.info("Appended manifest record to %s", manifest_path)

    # Per-layer summary stats.
    print(
        f"\n=== isab_attention stats "
        f"(n_subj={n_subj}, n_ct={n_ct}, n_layers={n_layers}, "
        f"n_inducing={n_inducing}) ==="
    )
    print(
        f"  overall: mean={isab_attention.mean():.6f}, "
        f"std={isab_attention.std():.6f}, "
        f"frac>median={(isab_attention > np.median(isab_attention)).mean():.4f}"
    )
    for i in range(n_layers):
        layer_arr = isab_attention[:, :, i, :]
        print(
            f"  layer {i}: mean={layer_arr.mean():.6f}, "
            f"std={layer_arr.std():.6f}, "
            f"frac>median={(layer_arr > np.median(layer_arr)).mean():.4f}"
        )
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract per-subject ISAB self-attention "
                    "from canonical 5-fold ckpts.",
    )
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml",
                   help="Phase YAML merged on top of configs/default.yaml.")
    p.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42",
                   help="Per-fold output dir with fold{0..4}/checkpoints/best-*.ckpt.")
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument(
        "--out-dir",
        default=(
            "outputs/canonical/cogn_residual/resilience_operationalization/"
            "model_attention_readouts/isab_attention"
        ),
    )
    p.add_argument("--metadata-path", default=None,
                   help="Optional override for cfg.data.metadata_path "
                        "(handles sanitized configs/default.yaml placeholders).")
    p.add_argument("--precomputed-dir", default=None,
                   help="Optional override for cfg.data.precomputed_dir.")
    p.add_argument(
        "--manifest-path",
        default=(
            "outputs/canonical/cogn_residual/resilience_operationalization/"
            "manifest.json"
        ),
        help="Manifest path to append a record to (set empty string to skip).",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-run even if the manifest reports a fresh output for this "
             "(path, config_hash) — overrides the is_stale skip.",
    )
    return p


if __name__ == "__main__":
    parser = _build_argparser()
    parsed = parser.parse_args()
    if parsed.manifest_path == "":
        parsed.manifest_path = None
    sys.exit(main(parsed))
