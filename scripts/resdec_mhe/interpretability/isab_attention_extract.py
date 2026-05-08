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

Reduction — per-(subject, CT, layer):
  1. ``mean`` over the ``n_heads`` axis.
  2. Masked-mean over the ``n_cells_max`` axis (using the cell mask).
  3. Scatter back to ``(B*n_types, n_inducing)`` so empty CTs (whose
     attention was never computed by the encoder, see ``SetTransformerEncoder``
     all-empty / mixed-empty branches) become zero rows.
  4. Reshape to ``(B, n_types, n_inducing)``; stack layers → ``(B, n_types,
     n_layers, n_inducing)``.
  5. Concatenate folds → ``(516, 31, n_layers, n_inducing)``.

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
import json
import logging
import subprocess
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

from src.analysis.manifest import (  # noqa: E402
    ManifestRecord,
    append_record,
    config_hash_of,
)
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
    """Reduce captured attention to ``(B, n_types, n_inducing)``.

    Steps
    -----
    1. ``mean`` over ``n_heads`` axis of ``attn`` (per-head pooling).
    2. Masked-mean over the ``n_cells_max`` axis using ``mask_grouped`` rows
       at ``valid_indices``. Rows whose mask is all-False produce zero
       attention (matching how ``SetTransformerEncoder`` emits zero
       attention for empty cell sets, see set_transformer.py L444-L450).
    3. Scatter the reduced ``(n_valid, n_inducing)`` rows into a full
       ``(B*n_types, n_inducing)`` grid; empty rows stay zero.
    4. Reshape to ``(B, n_types, n_inducing)``.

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
        ``torch.Tensor`` of shape ``(B, n_types, n_inducing)``, dtype float32,
        on CPU.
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

    # 1. Mean over heads → (n_valid, n_inducing, n_cells_max).
    head_mean = attn.mean(dim=1)
    # 2. Masked-mean over cells.
    valid_mask = mask_grouped[valid_indices]            # (n_valid, n_cells_max)
    counts = valid_mask.sum(dim=1).to(torch.float32)    # (n_valid,)
    # broadcast mask: (n_valid, 1, n_cells_max) → (n_valid, n_inducing, n_cells_max)
    masked_sum = (head_mean * valid_mask.unsqueeze(1)).sum(dim=-1)  # (n_valid, n_inducing)
    safe_counts = counts.clamp(min=1.0).unsqueeze(-1)
    reduced = masked_sum / safe_counts  # (n_valid, n_inducing)
    # Empty rows (counts==0) → zero out so they don't pick up rounding noise.
    if (counts == 0).any():
        reduced = torch.where(
            (counts > 0).unsqueeze(-1).expand_as(reduced),
            reduced, torch.zeros_like(reduced),
        )
    # 3. Scatter into the full grid.
    out_grid.index_copy_(0, valid_indices, reduced.to(torch.float32))
    # 4. Reshape.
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
                            0, isab_layers[i].mab1.wrapped.attention.num_heads
                            if hasattr(isab_layers[i].mab1, "wrapped") else 1,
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
# Provenance + manifest                                                        #
# --------------------------------------------------------------------------- #
def _git_sha(root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root,
    ).decode().strip()


def _write_provenance(
    out_dir: Path,
    *,
    config: dict[str, Any],
    runtime_sec: float | None,
) -> Path:
    payload = {
        "method": "isab_attention",
        "splitter": None,
        "config": config,
        "deps": {},
        "lit_citations": [],
        "produced_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "runtime_sec": runtime_sec,
    }
    path = out_dir / "provenance.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def _append_manifest_record(
    manifest_path: Path,
    *,
    out_npz: Path,
    config: dict[str, Any],
    git_sha: str,
    produced_at: str,
    runtime_sec: float | None,
) -> None:
    record = ManifestRecord(
        tier="model_attention_readouts",
        method="isab_attention",
        file_type=out_npz.stem,
        path=str(out_npz),
        config_hash=config_hash_of(config),
        produced_at=produced_at,
        git_sha=git_sha,
        size_bytes=out_npz.stat().st_size if out_npz.is_file() else None,
        runtime_sec=runtime_sec,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    append_record(manifest_path, record)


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

    out_npz = out_dir / "isab_attention_per_subject.npz"
    save_npz_outputs(
        out_npz, isab_attention=isab_attention,
        subject_ids=sids, fold=folds,
    )
    logger.info("Wrote %s", out_npz)

    runtime_sec = (datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds()
    config_dict = {
        "method": "isab_attention",
        "config": str(args.config),
        "pred_root": str(args.pred_root),
        "splits_path": str(args.splits_path),
        "n_folds": 5,
        "n_subjects": int(len(sids)),
        "n_cell_types": int(n_ct),
        "n_layers": int(n_layers),
        "n_inducing": int(n_inducing),
    }
    _write_provenance(out_dir, config=config_dict, runtime_sec=runtime_sec)

    if args.manifest_path is not None:
        _append_manifest_record(
            Path(args.manifest_path),
            out_npz=out_npz,
            config=config_dict,
            git_sha=_git_sha(_WORKTREE_ROOT),
            produced_at=datetime.datetime.now(
                datetime.timezone.utc,
            ).isoformat(),
            runtime_sec=runtime_sec,
        )
        logger.info("Appended manifest record to %s", args.manifest_path)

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
    return p


if __name__ == "__main__":
    parser = _build_argparser()
    parsed = parser.parse_args()
    if parsed.manifest_path == "":
        parsed.manifest_path = None
    sys.exit(main(parsed))
