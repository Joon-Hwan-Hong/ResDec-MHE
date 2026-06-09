"""Extract per-subject PMA pooling-attention from canonical ResDec-MHE ckpts.

One PMA layer per ckpt (``n_pma_seeds=1`` in canonical config) lives at
``encoder.cell_transformer.set_encoder.pma``. The PMA's ``mab`` is a
``MultiheadAttentionBlock`` that produces per-head attention weights of
shape ``(B*n_types, n_heads=4, n_seeds=1, n_cells_max)`` when the
encoder is called with ``return_attention=True``.

Capture mechanism — encoder ``return_attention=True`` flag:
  Unlike the ISAB attention readout (isab_attention_extract.py) which
  requires an instance-level ``mab1`` swap because ``ISAB.forward``
  discards attention internally,
  :meth:`SetTransformerEncoder.forward` already exposes PMA attention
  through its ``return_attention`` kwarg. We invoke
  ``model.encoder.cell_transformer(cell_data, cell_offsets,
  return_attention=True)``; the returned attention tensor has shape
  ``(B, n_types, n_heads, n_seeds, n_cells_max)``.

  We still install a forward pre-hook on ``set_encoder`` to capture the
  exact ``(x, mask)`` tensors fed to it, so we can reconstruct the
  ``(B*n_types, n_cells_max)`` valid-cell mask for the entropy reduction.

Reduction — per-(subject, CT, head):
  Each cell of ``pma_attention[subj, ct, h]`` is the **normalized
  attention entropy** of head ``h``'s pooling distribution over the
  cell-type's valid cells, in ``[0, 1]``. ``0`` = peaked entirely on a
  single cell; ``1`` = uniform over all valid cells. Empty CTs (zero
  valid cells) and singleton CTs (one valid cell, log(1)=0 degenerate)
  yield 0.

  This summary is preferred over a masked-mean over the kv (cells) axis,
  which is mathematically degenerate here: ``nn.MultiheadAttention``
  softmaxes attention rows over the kv axis so ``sum_kv attn[h, q, kv]==1``
  and a masked-mean over valid kv positions collapses to
  ``1 / n_valid_cells`` — a value constant across heads. Normalized
  attention entropy is a well-established transformer-attention summary
  in the analysis literature; see Vig & Belinkov 2019 (ACL W19-4808) for
  layer/head attention-entropy analysis and HIES 2025
  (arXiv:2510.13832) for head-importance × attention-entropy in
  transformer interpretability.

  Steps (per fold):
  1. PMA attention captured at shape
     ``(B*n_types, n_heads, n_seeds=1, n_cells_max)``; squeeze the seed
     axis (or mean over seeds when ``n_pma_seeds > 1`` — flagged as a
     deviation since canonical = 1).
  2. Per-(head) Shannon entropy of the post-softmax row, restricted to
     valid kv positions (zeroed before renormalization for defensive
     numerical safety).
  3. Normalize each (sample, head) entropy by ``log(n_valid_cells)`` to
     get a uniformity score in ``[0, 1]`` (independent of n_valid).
  4. Scatter back to ``(B*n_types, n_heads)`` so empty CTs (whose
     attention was never computed by the encoder, see
     ``SetTransformerEncoder`` all-empty / mixed-empty branches) become
     zero rows.
  5. Reshape to ``(B, n_types, n_heads)``.
  6. Concatenate folds → ``(516, 31, 4)``.

Outputs (default
``outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/pma_attention``):
  - ``pma_attention_per_subject.npz`` — keys:
      pma_attention: (n_subj, n_ct, n_heads)  float32
      subject_ids:   (n_subj,)                 object
      fold:          (n_subj,)                 int32
  - ``provenance.json`` co-located.
  - manifest record appended via :func:`src.analysis.manifest.append_record`.

Usage
-----
::

    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/pma_attention_extract.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/cogn_residual/resilience_operationalization/\
model_attention_readouts/pma_attention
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
# Pure-Python helpers (covered by unit tests).                                 #
# --------------------------------------------------------------------------- #
def pma_entropy_per_subject_ct_head(
    *,
    attn: torch.Tensor,
    valid_mask: torch.Tensor,
    valid_indices: torch.Tensor,
    full_n: int,
    n_heads: int,
) -> torch.Tensor:
    """Reduce captured PMA attention to ``(full_n, n_heads)`` via normalized entropy.

    Per (sample, head) value is the normalized Shannon entropy of that
    head's post-softmax pooling-attention distribution over the cell-type's
    valid cells, divided by ``log(n_valid_cells)`` so the score lies in
    ``[0, 1]`` independent of ``n_valid_cells``: ``0`` = attention peaked
    on a single cell; ``1`` = uniform over all valid cells. References:
    Vig & Belinkov 2019 (ACL W19-4808); HIES 2025 (arXiv:2510.13832).

    Steps
    -----
    1. Squeeze the ``n_seeds=1`` axis (canonical config) or mean over
       seeds when ``n_pma_seeds > 1`` (flagged DEVIATION since canonical
       has a single seed).
    2. Renormalize each post-softmax row over the valid kv positions only
       (defensive — ``mab.key_padding_mask`` should already zero padded
       positions, but be safe on residual numerical mass).
    3. Per-(head) Shannon entropy ``H = -Σ p log p`` over valid cells,
       computed via :func:`torch.special.xlogy` for NaN-safe handling at
       ``p=0``.
    4. Normalize by ``log(n_valid_cells)``. Singleton rows
       (``n_valid_cells == 1``) and empty rows (``n_valid_cells == 0``)
       are set to ``0`` (degenerate: ``log(1) = 0``; nothing to be
       entropic about with one or zero options).
    5. Scatter the reduced ``(n_valid, n_heads)`` rows into a full
       ``(full_n, n_heads)`` grid; empty CTs stay zero (matching how
       ``SetTransformerEncoder`` emits zero attention for empty cell sets,
       see set_transformer.py L444-L450).

    Note
    ----
    Masked-mean over the kv axis is degenerate because each attention row
    softmaxes to 1 (``sum_kv attn[h, kv] == 1``); masked-mean over valid
    kv collapses to ``1 / n_valid_cells``, which is constant across
    heads. Normalized entropy preserves per-head discriminative signal.

    Args:
        attn:           ``(n_valid, n_heads, n_seeds, n_cells_max)`` —
                        the encoder's valid-sub-batch attention tensor,
                        with ``n_seeds = n_pma_seeds`` (1 in canonical).
        valid_mask:     ``(n_valid, n_cells_max)`` boolean mask for the
                        rows present in ``attn`` (NOT the full grid mask;
                        the caller is responsible for indexing the grid
                        mask by ``valid_indices`` before passing).
        valid_indices:  ``(n_valid,)`` int64; positions in the output grid
                        that ``attn`` rows align to.
        full_n:         Full grid size (``B * n_types``).
        n_heads:        Number of attention heads.

    Returns:
        ``torch.Tensor`` of shape ``(full_n, n_heads)``, dtype float32, on
        CPU. Values lie in ``[0, 1]``.
    """
    dtype = torch.float32
    out_grid = torch.zeros(full_n, n_heads, dtype=dtype)
    n_valid = int(valid_indices.shape[0])
    if n_valid == 0:
        return out_grid

    attn = attn.detach().to(dtype).cpu()
    valid_mask = valid_mask.detach().cpu()
    valid_indices = valid_indices.detach().cpu().to(torch.long)

    # 1. Squeeze (or mean over) the seed axis.
    if attn.shape[2] == 1:
        attn = attn.squeeze(2)              # (n_valid, n_heads, n_cells_max)
    else:
        # n_pma_seeds > 1: mean over seeds (each seed is a distinct
        # subpopulation summary; the mean gives an aggregate). Flag as
        # DEVIATION since canonical config has n_pma_seeds=1.
        logger.warning(
            "n_pma_seeds=%d > 1 detected; mean-reducing seeds to a single "
            "(head)-level entropy. DEVIATION FROM CANONICAL (n_pma_seeds=1).",
            int(attn.shape[2]),
        )
        attn = attn.mean(dim=2)             # (n_valid, n_heads, n_cells_max)

    # 2. Zero padded kv positions explicitly and renormalize.
    mask2 = valid_mask.unsqueeze(1).to(attn.dtype)        # (n_valid, 1, n_cells_max)
    attn_masked = attn * mask2
    row_sum = attn_masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p = attn_masked / row_sum                             # (n_valid, n_heads, n_cells_max)

    # 3. Per-(head) Shannon entropy via xlogy (0 at p=0).
    H = -(torch.special.xlogy(p, p)).sum(dim=-1)          # (n_valid, n_heads)

    # 4. Normalize by log(n_valid_cells); set degenerate rows (<= 1 valid cell) to 0.
    n_valid_cells = valid_mask.sum(dim=-1).to(dtype)      # (n_valid,)
    log_nv = torch.log(n_valid_cells.clamp_min(1.0)).unsqueeze(-1)  # (n_valid, 1)
    norm_H = torch.where(
        log_nv > 1e-12,
        H / log_nv.clamp_min(1e-12),
        torch.zeros_like(H),
    )
    # Singleton rows: log(1) = 0 → degenerate; force exact 0.
    # Empty rows: n_valid_cells == 0 → log(1) clamp also yields 0; force 0.
    degenerate = (n_valid_cells <= 1).unsqueeze(-1)       # (n_valid, 1)
    norm_H = torch.where(degenerate, torch.zeros_like(norm_H), norm_H)

    # 5. Scatter into the full grid; empty rows stay zero.
    out_grid.index_copy_(0, valid_indices, norm_H.to(dtype))
    return out_grid


def save_npz_outputs(
    out_path: Path,
    *,
    pma_attention: np.ndarray,
    subject_ids: np.ndarray,
    fold: np.ndarray,
) -> None:
    """Write the 3-key NPZ; creates parent directories as needed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        pma_attention=pma_attention,
        subject_ids=subject_ids,
        fold=fold,
    )


# --------------------------------------------------------------------------- #
# Inference (one fold)                                                         #
# --------------------------------------------------------------------------- #
def _capture_set_encoder_inputs(set_encoder: torch.nn.Module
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
    """Load fold ckpt, run val inference with PMA-attention capture.

    Returns:
        Dict with keys:
            - subject_ids (np.ndarray[object]): (n_val,)
            - pma_attention (np.ndarray[float32]): (n_val, n_ct, n_heads)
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

    cell_transformer = model.encoder.cell_transformer
    set_encoder = cell_transformer.set_encoder
    pma = set_encoder.pma
    n_heads = pma.mab.n_heads
    n_pma_seeds = set_encoder.n_pma_seeds
    n_types = cell_transformer.n_cell_types

    sids_all: list[str] = []
    per_batch_attn: list[np.ndarray] = []  # entries: (B, n_types, n_heads)

    captured_inputs, pre_hook_handle = _capture_set_encoder_inputs(set_encoder)

    try:
        with torch.no_grad():
            for batch in dm.val_dataloader():
                sids = list(batch["subject_ids"])
                batch_d = {
                    k: v.to(device) if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                # Reset captured inputs for this batch.
                captured_inputs.clear()

                # Direct call into CellTransformer with return_attention=True
                # so we get the PMA attention tensor of shape
                # (B, n_types, n_heads, n_pma_seeds, n_cells_max).
                cell_data = batch_d["cell_data"]
                cell_offsets = batch_d["cell_offsets"]
                _, attention_out = cell_transformer(
                    cell_data, cell_offsets, return_attention=True,
                )
                # attention_out: (B, n_types, n_heads, n_pma_seeds, n_cells_max)
                # or None if no valid cells anywhere (defensive).
                B = len(sids)

                # Recover the (B*n_types, n_cells_max) mask and valid_indices.
                if "x" not in captured_inputs or "mask" not in captured_inputs:
                    raise RuntimeError(
                        "Forward pre-hook on set_encoder did not capture "
                        "(x, mask). The encoder forward signature may have "
                        "changed; re-check src/models/components/set_transformer.py."
                    )
                mask_in = captured_inputs["mask"]
                # mask_in shape: (B*n_types, n_cells_max)
                has_valid = mask_in.any(dim=1)
                valid_indices = has_valid.nonzero(as_tuple=True)[0]
                full_n = B * n_types

                if attention_out is None:
                    # All-empty branch: emit zeros.
                    reduced_full = torch.zeros(
                        full_n, n_heads, dtype=torch.float32,
                    )
                else:
                    # Flatten attention to (B*n_types, n_heads, n_pma_seeds, n_cells_max)
                    n_cells_max = mask_in.shape[-1]
                    attn_flat = attention_out.reshape(
                        full_n, n_heads, n_pma_seeds, n_cells_max,
                    )
                    # Index to valid rows only for entropy reduction (mirrors
                    # how the encoder's valid sub-batch is processed).
                    attn_valid = attn_flat[valid_indices]
                    valid_mask = mask_in[valid_indices]
                    reduced_full = pma_entropy_per_subject_ct_head(
                        attn=attn_valid,
                        valid_mask=valid_mask,
                        valid_indices=valid_indices,
                        full_n=full_n,
                        n_heads=n_heads,
                    )  # (full_n, n_heads) on CPU

                # Reshape (B*n_types, n_heads) → (B, n_types, n_heads)
                reduced = reduced_full.reshape(B, n_types, n_heads).cpu().numpy().astype(
                    np.float32, copy=False,
                )
                sids_all.extend(sids)
                per_batch_attn.append(reduced)
    finally:
        pre_hook_handle.remove()

    pma_attention = np.concatenate(per_batch_attn, axis=0)
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "pma_attention": pma_attention,
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


# --------------------------------------------------------------------------- #
# Method-specific constants                                                    #
# --------------------------------------------------------------------------- #
METHOD = "pma_attention"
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

    out_npz = out_dir / "pma_attention_per_subject.npz"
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
        attn_per.append(d["pma_attention"])
        fold_per.append(d["fold"])
        logger.info(
            "fold %d: extracted %d val subjects; pma_attention %s",
            f, len(d["subject_ids"]), d["pma_attention"].shape,
        )

    sids = np.concatenate(sids_per)
    pma_attention = np.concatenate(attn_per, axis=0).astype(np.float32, copy=False)
    folds = np.concatenate(fold_per)
    n_subj, n_ct, n_heads = pma_attention.shape

    logger.info(
        "Total: %d subjects; pma_attention %s",
        len(sids), pma_attention.shape,
    )

    save_npz_outputs(
        out_npz, pma_attention=pma_attention,
        subject_ids=sids, fold=folds,
    )
    logger.info("Wrote %s", out_npz)

    # Degeneracy check: low std along the head axis within-(subj, CT) means
    # values collapse to an across-subject indicator. Flag clearly so the
    # downstream Tier-B per-(axis_2) test is aware.
    within_axis_std = float(pma_attention.std(axis=(2,)).mean())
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
        "n_heads": int(n_heads),
        "reduction": (
            "normalized Shannon entropy H/log(n_valid_cells) per "
            "(subj, CT, head) over PMA pooling-attention rows."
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
        # extra keys (``n_subjects``, ``n_cell_types``, ``n_heads``,
        # ``reduction``, ``within_axis_std``) are runtime-determined and
        # continue to flow into ``provenance.json`` only, where they're
        # informational rather than hash-basis.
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

    # Stats — overall + per-head + frac-zero (empty/singleton CT) +
    # across-subject and within-(subj, CT) across-head std summaries.
    print(
        f"\n=== pma_attention stats "
        f"(n_subj={n_subj}, n_ct={n_ct}, n_heads={n_heads}) ==="
    )
    finite_mask = np.isfinite(pma_attention)
    print(
        f"  finite frac: {finite_mask.mean():.6f}  "
        f"(min={pma_attention.min():.6f}, max={pma_attention.max():.6f})"
    )
    print(
        f"  overall: mean={pma_attention.mean():.6f}, "
        f"std={pma_attention.std():.6f}"
    )
    print(
        f"  frac at 0 (empty/singleton CT): "
        f"{(pma_attention == 0.0).mean():.6f}"
    )
    # Across-subject std (mean over CT/head): Tier-B downstream usability.
    across_subj_std = pma_attention.std(axis=0).mean()
    print(f"  across-subject std (mean over CT/head): {across_subj_std:.6f}")
    # Within-(subj, CT) across-head std — mirrors the uniformity check in
    # isab_attention_extract.py.
    within_head_std = pma_attention.std(axis=2).mean()
    print(f"  within-(subj, CT) across-head std (mean): {within_head_std:.6f}")
    for h in range(n_heads):
        head_arr = pma_attention[:, :, h]
        print(
            f"  head {h}: mean={head_arr.mean():.6f}, "
            f"std={head_arr.std():.6f}"
        )
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract per-subject PMA pooling-attention "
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
            "model_attention_readouts/pma_attention"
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
