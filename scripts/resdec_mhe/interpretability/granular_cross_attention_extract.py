"""Extract per-subject pre-aggregation cross-attention from canonical ResDec-MHE ckpts.

The canonical fusion layer is :class:`CrossAttentionFusionLayer` (see
``configs/default.yaml`` ``model.fusion.type: cross_attention``). It exposes
two pairwise cross-attention operations that each produce per-head attention
weights of shape ``[B, n_heads, n_cell_types=31, n_cell_types=31]``:

  - ``hgt_from_ct``: HGT-branch query attending to CT-branch key/value.
  - ``ct_from_hgt``: CT-branch query attending to HGT-branch key/value.

Each row over the n_kv axis (axis -1) sums to 1 (softmax inside the
``PairwiseCrossAttention.forward(return_attention=True)`` path; see
``src/models/fusion/cross_attention_fusion.py``). The plan spec calls for a
single 3D NPZ key ``q_to_k_attention: (n_subj, n_q_pos=31, n_k_pos=31)``;
since the layer naturally produces TWO directions, the controller decision
is to emit the **mean of head-meaned hgt_from_ct and ct_from_hgt**:

  q_to_k_attention[subj, q, k] = 0.5 *
      ( head_mean( hgt_from_ct[subj, :, q, k] )
      + head_mean( ct_from_hgt[subj, :, q, k] ) )

Mean of two probability distributions is still a probability distribution,
so each (subj, q) row sums to ~1 over k. Flagged in commit + provenance.

Capture mechanism — direct fusion-layer call (NOT a forward hook):
  PyTorch hooks see args/output but cannot inject ``return_attention=True``
  through the model's outer ``forward()``. Instead we run the encoder
  pipeline up through the fusion layer ourselves, calling
  ``model.fusion_layer(hgt_emb, cell_emb, return_attention=True)`` directly
  on a per-batch basis. The prediction head and pathology attention are
  bypassed — they are not needed for fusion-layer attention.

Outputs (default
``outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/granular_cross_attention``):
  - ``granular_cross_attention_per_subject.npz`` — keys:
      q_to_k_attention: (n_subj, 31, 31)  float32
      subject_ids:      (n_subj,)         object
      fold:             (n_subj,)         int32
  - ``provenance.json`` co-located.
  - manifest record appended via :func:`src.analysis.manifest.append_record`.

Tier-B recontrast adapter: the natural pre-aggregation form for Tier-B
(per-CT) is to collapse the ``k_pos`` axis with the arithmetic mean (or
sum), giving ``(n_subj, n_q=31)``. Since the sum of any softmax row equals
1 by construction, the mean over k yields ``1/n_k = 1/31`` for every
(subj, q), so ``mean`` carries no signal for this attention; downstream
recontrast can either max-pool over k or use ``q_to_k_attention[:, q, q]``
(the diagonal) as a per-CT score. Both are uses of this NPZ; this script
emits the full 3D tensor and leaves the reduction choice to the consumer.

Usage
-----
::

    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/granular_cross_attention_extract.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/cogn_residual/resilience_operationalization/\
model_attention_readouts/granular_cross_attention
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
from src.models.fusion.cross_attention_fusion import (  # noqa: E402
    CrossAttentionFusionLayer,
)
from src.training.resdec_lightning_module import ResDecLightningModule  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pure-Python helpers (covered by unit tests)                                  #
# --------------------------------------------------------------------------- #
def reduce_cross_attention(attn_info: dict) -> torch.Tensor:
    """Mean over heads (per direction), then mean over the two directions.

    Args:
        attn_info: Dict with keys ``"hgt_from_ct"`` and ``"ct_from_hgt"``;
                   each value is a tensor of shape
                   ``[B, n_heads, n_q, n_k]``. Per-row softmax sums to 1
                   over ``n_k``. ``"branch_weights"`` may also be present
                   (returned by ``CrossAttentionFusionLayer``); ignored.

    Returns:
        ``torch.Tensor`` of shape ``[B, n_q, n_k]``, dtype float32.
        Each (B, q) row sums to ~1 over n_k (mean of two probability
        distributions is still a probability distribution).

    Raises:
        KeyError: when ``"hgt_from_ct"`` or ``"ct_from_hgt"`` is missing.
        ValueError: when the two directions have mismatched shapes.
    """
    if "hgt_from_ct" not in attn_info or "ct_from_hgt" not in attn_info:
        raise KeyError(
            "attn_info must contain both 'hgt_from_ct' and 'ct_from_hgt'; "
            f"got keys={list(attn_info.keys())}"
        )
    hgt_from_ct = attn_info["hgt_from_ct"]
    ct_from_hgt = attn_info["ct_from_hgt"]
    if hgt_from_ct.shape != ct_from_hgt.shape:
        raise ValueError(
            f"Shape mismatch between attention directions: "
            f"hgt_from_ct {tuple(hgt_from_ct.shape)} vs ct_from_hgt "
            f"{tuple(ct_from_hgt.shape)}"
        )
    if hgt_from_ct.dim() != 4:
        raise ValueError(
            "Expected 4D attention tensors [B, n_heads, n_q, n_k]; "
            f"got hgt_from_ct.shape={tuple(hgt_from_ct.shape)}"
        )
    hgt_q_ct_k = hgt_from_ct.to(torch.float32).mean(dim=1)  # [B, n_q, n_k]
    ct_q_hgt_k = ct_from_hgt.to(torch.float32).mean(dim=1)  # [B, n_q, n_k]
    return 0.5 * (hgt_q_ct_k + ct_q_hgt_k)                  # [B, n_q, n_k]


def verify_cross_attention_fusion_layer(layer: torch.nn.Module) -> None:
    """Raise if ``layer`` is not a :class:`CrossAttentionFusionLayer`.

    Used to abort early when a non-canonical ckpt (e.g. concat fusion) is
    fed in. Plan-spec key ``q_to_k_attention`` only makes sense for the
    cross-attention fusion variants.

    Args:
        layer: Module expected to be a ``CrossAttentionFusionLayer``.

    Raises:
        TypeError: with a clear message naming the expected class when the
            argument is any other module.
    """
    if not isinstance(layer, CrossAttentionFusionLayer):
        raise TypeError(
            f"Expected model.fusion_layer to be CrossAttentionFusionLayer "
            f"(canonical fusion_type='cross_attention'); got "
            f"{type(layer).__name__}. Cross-attention extraction requires "
            f"the canonical config; rebuild the ckpt with "
            f"model.fusion.type=cross_attention or rerun this script "
            f"against the canonical 5-fold output."
        )


def save_npz_outputs(
    out_path: Path,
    *,
    q_to_k_attention: np.ndarray,
    subject_ids: np.ndarray,
    fold: np.ndarray,
) -> None:
    """Write the 3-key NPZ; creates parent directories as needed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        q_to_k_attention=q_to_k_attention,
        subject_ids=subject_ids,
        fold=fold,
    )


# --------------------------------------------------------------------------- #
# Inference (one fold)                                                         #
# --------------------------------------------------------------------------- #
def _compute_branch_embeddings(
    model: torch.nn.Module, batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run encoder + cell branches up to the fusion layer.

    Mirrors the prefix of ``CognitiveResilienceModel.forward_with_cached_cell_emb``
    (single-region & multi-region fallback handled identically), returning
    the two pre-fusion embeddings ``(hgt_emb, cell_emb)``. We do not call
    the model's ``__call__`` because we need to pass
    ``return_attention=True`` to the fusion layer itself, not through the
    outer signature.

    Args:
        model: ``CognitiveResilienceModel`` instance (in eval mode).
        batch: Standard ResDec collate dict on the model's device.

    Returns:
        ``(hgt_emb, cell_emb)`` each of shape ``[B, n_cell_types, d_*]``.
    """
    region_pseudobulk = batch.get("region_pseudobulk")
    region_mask = batch.get("region_mask")
    pseudobulk = batch.get("pseudobulk")
    ccc_edge_index = batch.get("ccc_edge_index")
    ccc_edge_type = batch.get("ccc_edge_type")
    ccc_edge_attr = batch.get("ccc_edge_attr")
    cell_data = batch.get("cell_data")
    cell_offsets = batch.get("cell_offsets")

    # PFC_REGION_IDX import is local to keep the helper standalone.
    from src.data.constants import PFC_REGION_IDX

    if region_pseudobulk is not None:
        B = region_pseudobulk.size(0)
        device = region_pseudobulk.device
        if region_mask is None:
            region_mask = torch.ones(B, model.n_regions, dtype=torch.bool,
                                     device=device)
    elif pseudobulk is not None:
        B = pseudobulk.size(0)
        device = pseudobulk.device
        region_pseudobulk = torch.zeros(
            B, model.n_regions, model.n_cell_types, model.n_genes,
            device=device, dtype=pseudobulk.dtype,
        )
        region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
        region_mask = torch.zeros(B, model.n_regions, dtype=torch.bool,
                                  device=device)
        region_mask[:, PFC_REGION_IDX] = True
    else:
        raise ValueError("Must provide either region_pseudobulk or pseudobulk")

    if cell_data is None or cell_offsets is None:
        raise ValueError(
            "Must provide (cell_data, cell_offsets) — "
            "check collate function output"
        )

    # HGT branch.
    region_encoded = model._encode_hgt_input_per_region(
        region_pseudobulk, region_mask,
    )
    hgt_node_features, _, _ = model.region_handler(region_encoded, region_mask)
    if model.use_hgt_encoder:
        if ccc_edge_index is None:
            ccc_edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
            ccc_edge_type = torch.zeros(0, dtype=torch.long, device=device)
            ccc_edge_attr = torch.zeros(0, 1, device=device)
        hgt_emb = model.hgt_encoder(
            hgt_node_features, ccc_edge_index, ccc_edge_type, ccc_edge_attr,
        )
    else:
        hgt_emb = torch.zeros(B, model.n_cell_types, model.d_embed,
                              device=device)

    # Cell branch.
    if model.use_cell_transformer:
        cell_emb, _ = model.cell_transformer(
            cell_data, cell_offsets, return_attention=False,
        )
    else:
        cell_emb = torch.zeros(
            B, model.n_cell_types, model.n_pma_seeds * model.d_embed,
            device=device,
        )
    return hgt_emb, cell_emb


def extract_one_fold(args: argparse.Namespace, fold: int,
                     device: torch.device) -> dict[str, Any]:
    """Load fold ckpt, run val inference with cross-attention capture.

    Returns:
        Dict with keys:
            - subject_ids (np.ndarray[object]): (n_val,)
            - q_to_k_attention (np.ndarray[float32]): (n_val, 31, 31)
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

    module = ResDecLightningModule.load_from_checkpoint(
        str(ckpt_path), config=cfg, map_location="cpu",
    ).to(device).eval()
    model = module.encoder

    # Hard typecheck — abort with a clear error if a non-canonical ckpt
    # (concat fusion etc.) is fed in.
    verify_cross_attention_fusion_layer(model.fusion_layer)

    sids_all: list[str] = []
    per_batch_attn: list[np.ndarray] = []  # entries: (B, 31, 31)

    with torch.no_grad():
        for batch in dm.val_dataloader():
            sids = list(batch["subject_ids"])
            batch_d = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            hgt_emb, cell_emb = _compute_branch_embeddings(model, batch_d)
            _, attn_info = model.fusion_layer(
                hgt_emb, cell_emb, return_attention=True,
            )
            reduced = reduce_cross_attention(attn_info)  # (B, 31, 31)
            per_batch_attn.append(
                reduced.cpu().numpy().astype(np.float32, copy=False),
            )
            sids_all.extend(sids)

    q_to_k_attention = np.concatenate(per_batch_attn, axis=0)
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "q_to_k_attention": q_to_k_attention,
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
        "method": "granular_cross_attention",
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
        method="granular_cross_attention",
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
        attn_per.append(d["q_to_k_attention"])
        fold_per.append(d["fold"])
        logger.info(
            "fold %d: extracted %d val subjects; q_to_k_attention %s",
            f, len(d["subject_ids"]), d["q_to_k_attention"].shape,
        )

    sids = np.concatenate(sids_per)
    q_to_k_attention = np.concatenate(attn_per, axis=0).astype(
        np.float32, copy=False,
    )
    folds = np.concatenate(fold_per)
    n_subj, n_q, n_k = q_to_k_attention.shape

    logger.info(
        "Total: %d subjects; q_to_k_attention %s",
        len(sids), q_to_k_attention.shape,
    )

    out_npz = out_dir / "granular_cross_attention_per_subject.npz"
    save_npz_outputs(
        out_npz, q_to_k_attention=q_to_k_attention,
        subject_ids=sids, fold=folds,
    )
    logger.info("Wrote %s", out_npz)

    runtime_sec = (datetime.datetime.now(
        datetime.timezone.utc,
    ) - t0).total_seconds()
    config_dict = {
        "method": "granular_cross_attention",
        "config": str(args.config),
        "pred_root": str(args.pred_root),
        "splits_path": str(args.splits_path),
        "n_folds": 5,
        "n_subjects": int(len(sids)),
        "n_q_pos": int(n_q),
        "n_k_pos": int(n_k),
        "reduction": (
            "mean(head_mean(hgt_from_ct), head_mean(ct_from_hgt)); "
            "mean of both attention directions"
        ),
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

    # Summary stats — the within-subject (q, k) variance is the headline
    # uniform-attention diagnostic.
    row_sums = q_to_k_attention.sum(axis=-1)              # (n_subj, n_q)
    within_subj_qk_std = q_to_k_attention.std(axis=(1, 2))  # (n_subj,)
    print(
        f"\n=== granular_cross_attention stats "
        f"(n_subj={n_subj}, n_q={n_q}, n_k={n_k}) ==="
    )
    print(
        f"  overall: mean={q_to_k_attention.mean():.6f}, "
        f"std={q_to_k_attention.std():.6f}, "
        f"min={q_to_k_attention.min():.6f}, "
        f"max={q_to_k_attention.max():.6f}"
    )
    print(
        f"  frac at 0:    {(q_to_k_attention == 0).mean():.6f}"
    )
    print(
        f"  frac at 1:    {(q_to_k_attention >= 1.0 - 1e-6).mean():.6f}"
    )
    print(
        f"  mean per-row sum (should be ~1): "
        f"{row_sums.mean():.6f}  "
        f"(std={row_sums.std():.6f})"
    )
    print(
        f"  within-subject (q, k) std: mean={within_subj_qk_std.mean():.6f}, "
        f"std={within_subj_qk_std.std():.6f}, "
        f"min={within_subj_qk_std.min():.6f}, "
        f"max={within_subj_qk_std.max():.6f}"
    )
    print(
        f"  uniform-attention check: mean within-subject (q,k) std "
        f"{within_subj_qk_std.mean():.6e}; threshold 1e-3 "
        f"{'(near-uniform)' if within_subj_qk_std.mean() < 1e-3 else '(non-uniform)'}"
    )
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract per-subject pre-aggregation cross-attention "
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
            "model_attention_readouts/granular_cross_attention"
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
