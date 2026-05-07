"""Extract per-subject gene-attention-gate weights from canonical ResDec-MHE ckpts.

Two gates per model:
  - ``encoder.hgt_gene_gate``           — HGT branch
  - ``encoder.cell_transformer.gene_gate`` — CellTransformer branch

Both are sigmoid-multiplicative gates over (n_ct=31, n_genes=4785).

The gate parameters live on the model (no input dependency). They are
therefore extracted once per fold ckpt and **averaged across the 5 folds**
to give the canonical learned gate. Per-subject ``applied_*`` arrays are
the broadcast product ``gate × pseudobulk`` for each val-fold subject;
they are concatenated across all 5 folds → one row per subject (n=516).

Outputs (default
``outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/gene_attention_gate``):
  - ``gene_gate_per_subject.npz`` — keys:
      gate_hgt:    (n_ct, n_genes)             — 5-fold averaged HGT gate
      gate_ct:     (n_ct, n_genes)             — 5-fold averaged CT gate
      applied_hgt: (n_subj, n_ct, n_genes)     — gate_hgt × pseudobulk per subj
      applied_ct:  (n_subj, n_ct, n_genes)     — gate_ct × pseudobulk per subj
      subject_ids: (n_subj,)                   — string IDs aligned to axis 0
      fold:        (n_subj,)                   — int fold each subj was val in
  - ``provenance.json``           — co-located, schema matches the rest of
                                    the resilience_operationalization tree.
  - manifest record appended to the tier-level manifest.json via
    :func:`src.analysis.manifest.append_record`.

Usage
-----
::

    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/gene_attention_gate_extract.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/cogn_residual/resilience_operationalization/\
model_attention_readouts/gene_attention_gate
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
from src.training.resdec_lightning_module import ResDecLightningModule  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pure-Python helpers (covered by unit tests)                                  #
# --------------------------------------------------------------------------- #
def extract_gate_weights(module: torch.nn.Module) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(gate_hgt, gate_ct)`` numpy arrays from a Lightning module.

    Both gates are read as ``sigmoid(gate_logits)`` — matching
    :meth:`GeneAttentionGate.get_gate_weights`. The lightning module is
    expected to expose the encoder at ``module.encoder`` (canonical
    ``ResDecLightningModule`` layout); the encoder must in turn carry
    ``hgt_gene_gate`` and ``cell_transformer.gene_gate`` sub-modules.

    Args:
        module: Loaded Lightning module (real or mock) holding the gates.

    Returns:
        ``(gate_hgt, gate_ct)`` — each of shape ``(n_ct, n_genes)``,
        dtype ``float32``.
    """
    encoder = module.encoder
    hgt_gate = encoder.hgt_gene_gate
    ct_gate = encoder.cell_transformer.gene_gate

    with torch.no_grad():
        gate_hgt = torch.sigmoid(hgt_gate.gate_logits.detach().cpu().float())
        gate_ct = torch.sigmoid(ct_gate.gate_logits.detach().cpu().float())
    return gate_hgt.numpy(), gate_ct.numpy()


def apply_gate_to_pseudobulk(
    gate: np.ndarray, pseudobulk: np.ndarray,
) -> np.ndarray:
    """Broadcast ``gate × pseudobulk`` over the subject dim.

    Args:
        gate:       ``(n_ct, n_genes)``
        pseudobulk: ``(n_subj, n_ct, n_genes)``

    Returns:
        ``(n_subj, n_ct, n_genes)`` array, dtype matches ``pseudobulk``.

    Raises:
        ValueError: if ``gate.shape != pseudobulk.shape[1:]``.
    """
    if gate.ndim != 2 or pseudobulk.ndim != 3:
        raise ValueError(
            f"Expected gate.ndim==2 and pseudobulk.ndim==3; got "
            f"gate.shape={gate.shape}, pseudobulk.shape={pseudobulk.shape}."
        )
    if gate.shape != pseudobulk.shape[1:]:
        raise ValueError(
            f"Shape mismatch: gate {gate.shape} vs pseudobulk[1:] "
            f"{pseudobulk.shape[1:]}."
        )
    # Cast gate to pseudobulk dtype to keep float32-in/float32-out.
    gate_t = gate.astype(pseudobulk.dtype, copy=False)
    return pseudobulk * gate_t[None, :, :]


def save_npz_outputs(
    out_path: Path,
    *,
    gate_hgt: np.ndarray,
    gate_ct: np.ndarray,
    applied_hgt: np.ndarray,
    applied_ct: np.ndarray,
    subject_ids: np.ndarray,
    fold: np.ndarray,
) -> None:
    """Write the 6-key NPZ; creates parent directories as needed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        gate_hgt=gate_hgt,
        gate_ct=gate_ct,
        applied_hgt=applied_hgt,
        applied_ct=applied_ct,
        subject_ids=subject_ids,
        fold=fold,
    )


# --------------------------------------------------------------------------- #
# Inference (one fold)                                                         #
# --------------------------------------------------------------------------- #
def extract_one_fold(args: argparse.Namespace, fold: int,
                     device: torch.device) -> dict[str, Any]:
    """Load fold ckpt, return gates + per-subject pseudobulk for the val cohort.

    Returns:
        Dict with keys ``subject_ids`` (np.ndarray[object]), ``pseudobulk``
        (np.ndarray[float32, (n_val, n_ct, n_genes)]), ``gate_hgt``,
        ``gate_ct`` ((n_ct, n_genes) each), ``fold`` (int32 array filled
        with ``fold``).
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

    gate_hgt, gate_ct = extract_gate_weights(model)

    sids_all: list[str] = []
    pb_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dm.val_dataloader():
            sids = list(batch["subject_ids"])
            pb = batch["pseudobulk"].detach().cpu().float().numpy()
            sids_all.extend(sids)
            pb_chunks.append(pb)

    pseudobulk = np.concatenate(pb_chunks, axis=0).astype(np.float32, copy=False)
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "pseudobulk": pseudobulk,
        "gate_hgt": gate_hgt,
        "gate_ct": gate_ct,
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
        "method": "gene_attention_gate",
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
        method="gene_attention_gate",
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
    pb_per: list[np.ndarray] = []
    fold_per: list[np.ndarray] = []
    gate_hgt_stack: list[np.ndarray] = []
    gate_ct_stack: list[np.ndarray] = []

    for f in range(5):
        d = extract_one_fold(args, f, device)
        sids_per.append(d["subject_ids"])
        pb_per.append(d["pseudobulk"])
        fold_per.append(d["fold"])
        gate_hgt_stack.append(d["gate_hgt"])
        gate_ct_stack.append(d["gate_ct"])
        logger.info(
            "fold %d: extracted %d val subjects; pseudobulk %s; "
            "gate_hgt %s; gate_ct %s",
            f, len(d["subject_ids"]), d["pseudobulk"].shape,
            d["gate_hgt"].shape, d["gate_ct"].shape,
        )

    sids = np.concatenate(sids_per)
    pseudobulk = np.concatenate(pb_per, axis=0).astype(np.float32, copy=False)
    folds = np.concatenate(fold_per)

    # Gates are model parameters → no input dependency. Average over folds
    # for the canonical "learned gate".
    gate_hgt_mean = np.mean(np.stack(gate_hgt_stack, axis=0), axis=0)
    gate_ct_mean = np.mean(np.stack(gate_ct_stack, axis=0), axis=0)
    gate_hgt = gate_hgt_mean.astype(np.float32, copy=False)
    gate_ct = gate_ct_mean.astype(np.float32, copy=False)

    applied_hgt = apply_gate_to_pseudobulk(gate_hgt, pseudobulk)
    applied_ct = apply_gate_to_pseudobulk(gate_ct, pseudobulk)

    logger.info(
        "Total: %d subjects; pseudobulk %s; gate_hgt %s; gate_ct %s; "
        "applied_hgt %s; applied_ct %s",
        len(sids), pseudobulk.shape, gate_hgt.shape, gate_ct.shape,
        applied_hgt.shape, applied_ct.shape,
    )

    out_npz = out_dir / "gene_gate_per_subject.npz"
    save_npz_outputs(
        out_npz,
        gate_hgt=gate_hgt,
        gate_ct=gate_ct,
        applied_hgt=applied_hgt,
        applied_ct=applied_ct,
        subject_ids=sids,
        fold=folds,
    )
    logger.info("Wrote %s", out_npz)

    runtime_sec = (datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds()
    config_dict = {
        "method": "gene_attention_gate",
        "config": str(args.config),
        "pred_root": str(args.pred_root),
        "splits_path": str(args.splits_path),
        "n_folds": 5,
        "n_subjects": int(len(sids)),
        "n_cell_types": int(gate_hgt.shape[0]),
        "n_genes": int(gate_hgt.shape[1]),
        "gates_averaged_over_folds": True,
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

    print(
        f"\n=== gate stats (5-fold averaged) ===\n"
        f"  gate_hgt: mean={gate_hgt.mean():.4f}, "
        f"std={gate_hgt.std():.4f}, "
        f"frac>0.5={(gate_hgt > 0.5).mean():.4f}\n"
        f"  gate_ct:  mean={gate_ct.mean():.4f}, "
        f"std={gate_ct.std():.4f}, "
        f"frac>0.5={(gate_ct > 0.5).mean():.4f}"
    )
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract gene-attention-gate weights from canonical 5-fold ckpts.",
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
            "model_attention_readouts/gene_attention_gate"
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
