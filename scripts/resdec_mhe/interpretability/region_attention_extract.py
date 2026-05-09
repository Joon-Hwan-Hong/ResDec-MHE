"""Extract per-subject RegionHandler softmax attention from canonical ResDec-MHE ckpts.

The canonical encoder pools per-region pseudobulk through a learned softmax
over the ``R = 6`` ROSMAP brain regions (``PFC``, ``AG``, ``MTC``, ``EC``,
``HC``, ``TH`` — see :data:`src.data.constants.REGION_ORDER`). The per-subject
weights live as the third return value of
:meth:`src.models.components.region_handler.RegionHandler.forward`
(``normalized_weights`` of shape ``[B, R]`` at ``region_handler.py:109``).
This script extracts those weights for every val-fold subject, concatenates
across the 5 outer folds, and writes a 3-key NPZ.

Capture mechanism — direct submodule call (NOT a hook / monkey-patch):
  We run the encoder's HGT input pipeline manually up through the region
  handler:

      region_encoded = model._encode_hgt_input_per_region(
          region_pseudobulk, region_mask,
      )
      _, _, region_attn = model.region_handler(region_encoded, region_mask)

  This is the exact prefix of
  :meth:`CognitiveResilienceModel.forward_with_cached_cell_emb` (see
  ``src/models/full_model.py:610-611``); we just stop there instead of
  continuing to the HGT encoder + fusion + prediction head, because all we
  need is the third return.

Outputs (default
``outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/region_attention``):
  - ``region_attention_per_subject.npz`` — keys:
      region_attention: (n_subj, R=6)  float32
      subject_ids:      (n_subj,)      object
      fold:             (n_subj,)      int32
  - ``provenance.json`` co-located.
  - manifest record appended via :func:`src.analysis.manifest.append_record`.

NOTE: This NPZ does NOT feed the Tier-B per-(CT, gene-axis) recontrast — the
axis here is per-region, not per-CT. The provenance.json explicitly notes
this as a "stand-alone region-resolved analysis" (separate region-by-region
resilient-vs-vulnerable test, not part of the per-(CT, axis-2) consensus
framework).

Region mask state on the canonical 516-subject ROSMAP cohort
-------------------------------------------------------------
Audited at the time of this script's first canonical run (2026-05-08):
  - 450 of 516 subjects have ``region_mask = [True, F, F, F, F, F]`` —
    the PFC-only path, where the masked softmax forces PFC weight = 1.0.
  - 66 of 516 subjects have ``region_mask`` with multiple True entries
    (PFC + at least one of AG/MTC/EC/HC/TH), where the softmax distributes
    weight across the unmasked regions and PFC weight ≠ 1.0.

The cohort-mean PFC weight observed in this canonical run (~0.89) therefore
reflects:
  * The model attending to PFC for the 450 PFC-only subjects (PFC weight = 1.0).
  * A learned, mostly-uniform softmax (~0.16-0.21 per region) across the
    available regions for the 66 multi-region subjects.

In particular, the 0.89 mean does NOT reflect a "softmax over zero-vector
inputs" artefact: the masked-softmax in
:meth:`src.models.components.region_handler.RegionHandler.forward` sets
non-available logits to ``-inf`` BEFORE softmax (region_handler.py:95),
so masked-out regions get weight 0 exactly, regardless of input content.

Usage
-----
::

    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/region_attention_extract.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --metadata-path /host/milan/tank/Joon/proj_ml_snrna/data/metadata_ROSMAP \\
        --precomputed-dir /host/milan/tank/Joon/proj_ml_snrna/data/precomputed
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
from src.data.constants import PFC_REGION_IDX, REGION_ORDER  # noqa: E402
from src.data.datamodule import CognitiveResilienceDataModule  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.models.components.region_handler import RegionHandler  # noqa: E402
from src.training.resdec_lightning_module import ResDecLightningModule  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pure-Python helpers (covered by unit tests)                                  #
# --------------------------------------------------------------------------- #
def capture_region_attention(
    region_handler: RegionHandler,
    x: torch.Tensor,
    region_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the per-subject ``[B, R]`` softmax weights from a RegionHandler.

    Calls ``region_handler.forward(x, region_mask)`` and returns only the
    third element of the returned tuple (``normalized_weights``). This is
    the exact tensor produced by
    ``F.softmax(masked_logits, dim=1)`` at ``region_handler.py:109``.

    Args:
        region_handler: A :class:`RegionHandler` instance (typically
            ``model.encoder.region_handler``).
        x: Per-region embeddings ``[B, n_regions, n_cell_types, d_model]``.
        region_mask: Available regions ``[B, n_regions]`` (bool or float).

    Returns:
        ``torch.Tensor`` of shape ``[B, n_regions]``, dtype matches the
        softmax output (float32 in the canonical config). Each row is a
        valid probability distribution over regions; masked regions are
        exactly 0.
    """
    _, _, normalized_weights = region_handler(x, region_mask)
    return normalized_weights


def save_npz_outputs(
    out_path: Path,
    *,
    region_attention: np.ndarray,
    subject_ids: np.ndarray,
    fold: np.ndarray,
) -> None:
    """Write the 3-key NPZ; creates parent directories as needed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        region_attention=region_attention,
        subject_ids=subject_ids,
        fold=fold,
    )


# --------------------------------------------------------------------------- #
# Inference (one fold)                                                         #
# --------------------------------------------------------------------------- #
def _compute_region_encoded(
    model: torch.nn.Module, batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run encoder's HGT input pipeline up to (but not through) the region handler.

    Mirrors the prefix of
    :meth:`CognitiveResilienceModel.forward_with_cached_cell_emb` (single-
    region & multi-region fallback handled identically). Returns
    ``(region_encoded, region_mask)`` so the caller can call
    ``model.region_handler`` directly to obtain the softmax weights.

    Args:
        model: ``CognitiveResilienceModel`` instance (in eval mode).
        batch: Standard ResDec collate dict on the model's device.

    Returns:
        ``(region_encoded, region_mask)`` where ``region_encoded`` has
        shape ``[B, n_regions, n_cell_types, d_embed]`` and ``region_mask``
        has shape ``[B, n_regions]`` (bool).
    """
    region_pseudobulk = batch.get("region_pseudobulk")
    region_mask = batch.get("region_mask")
    pseudobulk = batch.get("pseudobulk")

    if region_pseudobulk is not None:
        B = region_pseudobulk.size(0)
        device = region_pseudobulk.device
        if region_mask is None:
            region_mask = torch.ones(
                B, model.n_regions, dtype=torch.bool, device=device,
            )
    elif pseudobulk is not None:
        B = pseudobulk.size(0)
        device = pseudobulk.device
        region_pseudobulk = torch.zeros(
            B, model.n_regions, model.n_cell_types, model.n_genes,
            device=device, dtype=pseudobulk.dtype,
        )
        region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
        region_mask = torch.zeros(
            B, model.n_regions, dtype=torch.bool, device=device,
        )
        region_mask[:, PFC_REGION_IDX] = True
    else:
        raise ValueError("Must provide either region_pseudobulk or pseudobulk")

    region_encoded = model._encode_hgt_input_per_region(
        region_pseudobulk, region_mask,
    )
    return region_encoded, region_mask


def extract_one_fold(args: argparse.Namespace, fold: int,
                     device: torch.device) -> dict[str, Any]:
    """Load fold ckpt, run val inference with region-attention capture.

    Returns:
        Dict with keys:
            - subject_ids (np.ndarray[object]): (n_val,)
            - region_attention (np.ndarray[float32]): (n_val, n_regions)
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

    sids_all: list[str] = []
    per_batch_attn: list[np.ndarray] = []  # entries: (B, n_regions)

    with torch.no_grad():
        for batch in dm.val_dataloader():
            sids = list(batch["subject_ids"])
            batch_d = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            region_encoded, region_mask = _compute_region_encoded(model, batch_d)
            weights = capture_region_attention(
                model.region_handler, region_encoded, region_mask,
            )  # (B, n_regions)
            per_batch_attn.append(
                weights.cpu().numpy().astype(np.float32, copy=False),
            )
            sids_all.extend(sids)

    region_attention = np.concatenate(per_batch_attn, axis=0)
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "region_attention": region_attention,
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


# --------------------------------------------------------------------------- #
# Method-specific constants                                                    #
# --------------------------------------------------------------------------- #
METHOD = "region_attention"
LIT_CITATIONS: list[dict[str, str]] = []  # per-region softmax; no extra cite
PROVENANCE_NOTE = (
    "Stand-alone region-resolved attention readout. The axis here is "
    "per-region (R=6), NOT per-CT, so this NPZ does not feed the "
    "per-(CT, axis-2) Tier-B consensus framework. Use it for a "
    "separate region-by-region resilient-vs-vulnerable analysis. "
    "On the canonical 516-subject ROSMAP cohort, region_mask is mostly "
    "PFC-only (~450/516 subjects: [True, F, F, F, F, F]) with the "
    "remaining ~66 subjects having multiple True regions; the "
    "cohort-mean PFC weight (~0.89) is the average over both groups, "
    "and the masked softmax in RegionHandler.forward zeros out "
    "unavailable regions exactly (no zero-vector-input artefact)."
)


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

    out_npz = out_dir / "region_attention_per_subject.npz"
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
        attn_per.append(d["region_attention"])
        fold_per.append(d["fold"])
        logger.info(
            "fold %d: extracted %d val subjects; region_attention %s",
            f, len(d["subject_ids"]), d["region_attention"].shape,
        )

    sids = np.concatenate(sids_per)
    region_attention = np.concatenate(attn_per, axis=0).astype(
        np.float32, copy=False,
    )
    folds = np.concatenate(fold_per)
    n_subj, R = region_attention.shape

    logger.info(
        "Total: %d subjects; region_attention %s",
        len(sids), region_attention.shape,
    )

    save_npz_outputs(
        out_npz,
        region_attention=region_attention,
        subject_ids=sids,
        fold=folds,
    )
    logger.info("Wrote %s", out_npz)

    runtime_sec = (datetime.datetime.now(
        datetime.timezone.utc,
    ) - t0).total_seconds()
    config_dict = {
        **config_dict_for_hash,
        "n_subjects": int(len(sids)),
        "n_regions": int(R),
        "region_order": list(REGION_ORDER),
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
        extra={"note": PROVENANCE_NOTE},
    )

    if manifest_path is not None:
        # Pass ``config_dict_for_hash`` (the basis-hash subset) — NOT the
        # data-shape-extended ``config_dict`` — so the manifest's
        # ``config_hash`` matches what the next run's ``is_stale`` check
        # recomputes from the same basis CLI args. The extended dict's
        # extra keys (``n_subjects``, ``n_regions``, ``region_order``)
        # are runtime-determined and continue to flow into
        # ``provenance.json`` only, where they're informational rather
        # than hash-basis.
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

    # Summary stats.
    row_sums = region_attention.sum(axis=-1)
    per_region_mean = region_attention.mean(axis=0)
    per_region_std = region_attention.std(axis=0)
    top1_region = region_attention.argmax(axis=1)
    top1_counts = np.bincount(top1_region, minlength=R)

    print(
        f"\n=== region_attention stats "
        f"(n_subj={n_subj}, n_regions={R}) ==="
    )
    print(
        f"  overall: mean={region_attention.mean():.6f}, "
        f"std={region_attention.std():.6f}, "
        f"min={region_attention.min():.6f}, "
        f"max={region_attention.max():.6f}"
    )
    print(
        f"  finite: {np.isfinite(region_attention).all()}  "
        f"(any NaN={np.isnan(region_attention).any()}, "
        f"any inf={np.isinf(region_attention).any()})"
    )
    print(
        f"  range check: min in [0, 1+1e-5]={region_attention.min() >= -1e-7}, "
        f"max <= 1+1e-5={region_attention.max() <= 1.0 + 1e-5}"
    )
    print(
        f"  per-row sum (should be ~1): "
        f"mean={row_sums.mean():.6f}, std={row_sums.std():.6f}, "
        f"min={row_sums.min():.6f}, max={row_sums.max():.6f}"
    )
    print(f"\n  per-region statistics (REGION_ORDER={REGION_ORDER}):")
    for i, name in enumerate(REGION_ORDER):
        print(
            f"    {name:>4}  mean={per_region_mean[i]:.6f}  "
            f"std={per_region_std[i]:.6f}"
        )

    print(f"\n  top-1 region per subject distribution:")
    for i, name in enumerate(REGION_ORDER):
        frac = top1_counts[i] / n_subj
        print(
            f"    {name:>4}  count={int(top1_counts[i])}  ({frac*100:.1f}%)"
        )

    # Degeneracy check: across-subject variance < 1e-3 for ALL 6 regions
    # means the model uses identical region weights for every subject —
    # potentially degenerate. Flag it loudly so the user notices.
    if (per_region_std < 1e-3).all():
        logger.warning(
            "DEGENERATE: across-subject std < 1e-3 for ALL %d regions "
            "(per-region std = %s). The model appears to use identical "
            "region weights for every subject. Inspect the ckpt before "
            "running the downstream resilient-vs-vulnerable region analysis.",
            R, per_region_std.tolist(),
        )
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract per-subject RegionHandler softmax attention "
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
            "model_attention_readouts/region_attention"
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
