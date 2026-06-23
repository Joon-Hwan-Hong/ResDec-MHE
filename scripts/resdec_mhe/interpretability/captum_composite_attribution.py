"""Captum Integrated Gradients composite attribution for ResDec-MHE canonical model.

For each fold, loads the max-R² ``best-*.ckpt``, wraps the encoder + ResDec-MHE
head as a single-input module that takes pseudobulk ``[B, n_cell_types, n_genes]``
as the differentiable input and returns the head's residual scalar ``f̂_1`` (the
neural correction on top of TabPFN). Runs Integrated Gradients with a zero
baseline, then aggregates across all 5 folds → per-subject ``[N, n_cell_types,
n_genes]`` attribution matrix.

Why we attribute ``f̂_1`` rather than the composite ``ŷ = ŷ_tabpfn + f̂_1``:
TabPFN-2.6 predictions are pre-cached (in-context learning, not differentiable
in our PyTorch graph). IG on f̂_1 isolates what the encoder + head learned to
contribute on top of TabPFN, exactly the biologically interpretable signal
unique to our architecture. The TabPFN base is OUTSIDE the attributed function
by construction (it is added at val time outside the gradient graph), so
"attribution through the model" here means the encoder + head residual only,
not the composite prediction.

Output (default ``outputs/canonical/interpretability/captum_ig/``):
  - composite_attributions.npz       — keys: subject_ids [N], attributions [N, C, G],
                                        predictions_residual [N], folds [N]
  - composite_attribution_summary.json
                                      — global top-K genes, per-cell-type top-K,
                                        top-K (cell_type, gene) pairs
  - top_pairs_table.csv               — top-100 (cell_type, gene) pairs by mean |attribution|

Usage
-----
    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/captum_composite_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/interpretability/captum_ig \\
        --n-steps 50 --internal-batch-size 4

Arguments
---------
    --config <path>            Phase YAML merged on top of configs/default.yaml
                               (default: canonical configs/resdec_mhe/canonical.yaml).
    --pred-root <path>         Per-fold output dir with fold{0..4}/checkpoints/best-*.ckpt.
    --splits-path <path>       Splits JSON (default: outputs/splits.json).
    --out-dir <path>           Output directory (created if missing).
    --n-steps <int>            IG interpolation steps (default 50; lower = faster but noisier).
    --internal-batch-size <int> IG's micro-batch size (default 4; raise if VRAM permits).
    --top-k <int>              Top-K rows to surface in summary tables (default 50).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from omegaconf import OmegaConf
from tqdm import tqdm

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

from src.data.constants import CELL_TYPE_ORDER, N_REGIONS, PFC_REGION_IDX
from src.data.datamodule import CognitiveResilienceDataModule
from src.data.splits import load_splits
from src.training.resdec_lightning_module import ResDecLightningModule
from src.utils.cell_types import pad_cell_type_names
from src.utils.gene_names import load_gene_names as _load_gene_names_util
from src.utils.provenance import pick_max_r2_ckpt

logger = logging.getLogger(__name__)


class _ResDecCompositeWrapper(torch.nn.Module):
    """Wraps ResDecLightningModule's encoder + head as pseudobulk → scalar.

    Builds region_pseudobulk on the fly from the pseudobulk input (placing it
    in PFC region only, matching the cohort's mostly-PFC sampling). All other
    encoder inputs (CCC edges, cell_data, pathology, cell_type_mask) are held
    fixed via ``set_fixed_inputs()`` so they're treated as constants by autograd.

    Returns f̂_1 (the head's residual scalar) — TabPFN base is added at val
    time outside the gradient graph.
    """

    def __init__(self, lit_module: ResDecLightningModule):
        super().__init__()
        self.lit_module = lit_module
        self._fixed_kwargs: dict = {}
        self._d_metadata = lit_module._d_metadata

    def set_fixed_inputs(self, batch: dict) -> None:
        """Cache non-pseudobulk batch keys for the encoder forward."""
        self._fixed_kwargs = {
            "ccc_edge_index": batch.get("ccc_edge_index"),
            "ccc_edge_type": batch.get("ccc_edge_type"),
            "ccc_edge_attr": batch.get("ccc_edge_attr"),
            "cell_type_mask": batch.get("cell_type_mask"),
            "pathology": batch.get("pathology"),
            "cell_data": batch.get("cell_data"),
            "cell_offsets": batch.get("cell_offsets"),
        }

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        """pseudobulk: [B, n_cell_types, n_genes] → scalar [B] head output."""
        B, n_ct, n_genes = pseudobulk.shape
        device, dtype = pseudobulk.device, pseudobulk.dtype

        # Place pseudobulk in PFC region; all other regions zero. region_mask
        # marks only PFC as present. This matches the cohort's mostly-PFC
        # sampling (RegionHandler's masked softmax handles the zero regions).
        region_pseudobulk = torch.zeros(B, N_REGIONS, n_ct, n_genes,
                                        device=device, dtype=dtype)
        region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
        region_mask = torch.zeros(B, N_REGIONS, dtype=torch.bool, device=device)
        region_mask[:, PFC_REGION_IDX] = True

        kwargs = dict(self._fixed_kwargs)
        kwargs["region_pseudobulk"] = region_pseudobulk
        kwargs["region_mask"] = region_mask
        # cognition not needed for forward-only; pop if present.
        kwargs.pop("cognition", None)

        enc_out = self.lit_module.encoder.forward_encoder_only(**kwargs)
        z = enc_out["attended"]  # [B, d_subject]

        # Metadata wiring is not needed for attribution — fall back to zeros.
        # FiLM is near-identity init at zero metadata, so prediction is
        # well-defined; this also matches the canonical zero-metadata FiLM
        # decision (real metadata HURTS — see project_resdec_mhe_phase5_results
        # and agent.md).
        metadata = torch.zeros(B, self._d_metadata, device=device, dtype=dtype)

        head_out = self.lit_module.head(z, metadata)
        return head_out["prediction"]  # [B]


def attribute_one_fold(args: argparse.Namespace, fold: int,
                       device: torch.device) -> dict:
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
    metadata_csv = pd.read_csv(Path(cfg.data.metadata_path) / "metadata.csv")
    dm = CognitiveResilienceDataModule(
        config=cfg, metadata=metadata_csv, splits=splits,
        fold_idx=fold,
        precomputed_dir=cfg.data.precomputed_dir,
        adata=None,
    )
    dm.setup(stage="fit")

    model = ResDecLightningModule.load_from_checkpoint(
        str(ckpt_path), config=cfg, map_location="cpu",
    ).to(device).eval()

    # IG requires fp32 for stable gradients (bf16 mantissa is too short).
    model = model.float()

    wrapper = _ResDecCompositeWrapper(model).to(device)
    ig = IntegratedGradients(wrapper)

    sids_all: list[str] = []
    attrs_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []

    val_loader = dm.val_dataloader()
    for batch in tqdm(val_loader, desc=f"fold {fold} IG", unit="batch"):
        sids = list(batch["subject_ids"])
        batch_d = {
            k: (v.to(device).float() if (torch.is_tensor(v) and v.is_floating_point())
                else v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        wrapper.set_fixed_inputs(batch_d)
        pseudobulk = batch_d["pseudobulk"]  # [B, n_ct, n_genes]

        baseline = torch.zeros_like(pseudobulk)
        attr = ig.attribute(
            pseudobulk,
            baselines=baseline,
            n_steps=int(args.n_steps),
            internal_batch_size=int(args.internal_batch_size),
        )
        with torch.no_grad():
            pred = wrapper(pseudobulk)

        sids_all.extend(sids)
        attrs_all.append(attr.detach().cpu().numpy())
        preds_all.append(pred.detach().cpu().numpy())

    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "attributions": np.concatenate(attrs_all, axis=0).astype(np.float32),
        "predictions_residual": np.concatenate(preds_all, axis=0).astype(np.float32),
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


def summarize(attr_npz_path: Path, ct_names: list[str], gene_names: list[str],
              top_k: int = 50, attr: np.ndarray | None = None) -> dict:
    """Build top-K summaries from the per-subject attribution array.

    Pass ``attr`` to use an in-memory array directly; otherwise the array is
    read back from ``attr_npz_path``. The path-based entry point is kept for
    callers (e.g. tests) that only have the saved ``.npz``.
    """
    if attr is None:
        attr = np.load(attr_npz_path, allow_pickle=True)["attributions"]  # [N, C, G]
    abs_attr = np.abs(attr)

    global_importance = abs_attr.mean(axis=(0, 1))  # [G]
    per_ct_importance = abs_attr.mean(axis=0)       # [C, G]

    # All argsort calls below use ``kind="stable"`` so ties break by
    # original index — matches gsea_from_captum.py and keeps top-K rankings
    # deterministic across reruns.
    # Global top-K genes (averaged over subjects + cell types).
    top_global_idx = np.argsort(-global_importance, kind="stable")[:top_k]
    top_global = [
        {"gene": gene_names[i] if i < len(gene_names) else f"gene_{i}",
         "mean_abs_attribution": float(global_importance[i])}
        for i in top_global_idx
    ]

    # Per-cell-type top-K genes.
    top_per_ct: dict[str, list[dict]] = {}
    for c, ct in enumerate(ct_names[:per_ct_importance.shape[0]]):
        idx = np.argsort(-per_ct_importance[c], kind="stable")[:top_k]
        top_per_ct[ct] = [
            {"gene": gene_names[i] if i < len(gene_names) else f"gene_{i}",
             "mean_abs_attribution": float(per_ct_importance[c, i])}
            for i in idx
        ]

    # Top-K (cell_type, gene) pairs across the entire C × G heatmap.
    flat = per_ct_importance.flatten()
    top_pair_idx = np.argsort(-flat, kind="stable")[:top_k]
    top_pairs = []
    for k in top_pair_idx:
        c, g = divmod(int(k), per_ct_importance.shape[1])
        top_pairs.append({
            "cell_type": ct_names[c] if c < len(ct_names) else f"ct_{c}",
            "gene": gene_names[g] if g < len(gene_names) else f"gene_{g}",
            "mean_abs_attribution": float(per_ct_importance[c, g]),
        })

    # Per-cell-type total importance (summed over genes).
    per_ct_total = per_ct_importance.sum(axis=1)
    ct_rank = [
        {"cell_type": ct_names[c] if c < len(ct_names) else f"ct_{c}",
         "total_abs_attribution": float(per_ct_total[c])}
        for c in np.argsort(-per_ct_total, kind="stable")
    ]

    return {
        "n_subjects": int(attr.shape[0]),
        "n_cell_types": int(attr.shape[1]),
        "n_genes": int(attr.shape[2]),
        "top_global_genes": top_global,
        "top_genes_per_cell_type": top_per_ct,
        "top_cell_type_gene_pairs": top_pairs,
        "cell_types_ranked_by_total_attribution": ct_rank,
    }


def _load_gene_names(precomputed_dir: Path, n_genes: int) -> tuple[list[str], bool]:
    """Try to load the gene-name list from precomputed feature metadata.

    Thin wrapper over ``src.utils.gene_names.load_gene_names`` that returns
    a ``(names, used_real_names)`` tuple. The boolean flag lets the caller
    stamp ``_no_gene_names`` in the summary JSON when placeholders are
    used (downstream interpretability output is unreadable in that case).

    Used by both ``captum_composite_attribution`` and
    ``gradient_shap_smoothgrad_attribution`` (which imports this name).
    """
    return _load_gene_names_util(precomputed_dir, n_genes)


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    sids_per: list[np.ndarray] = []
    attrs_per: list[np.ndarray] = []
    preds_per: list[np.ndarray] = []
    folds_per: list[np.ndarray] = []
    for f in range(5):
        d = attribute_one_fold(args, f, device)
        sids_per.append(d["subject_ids"])
        attrs_per.append(d["attributions"])
        preds_per.append(d["predictions_residual"])
        folds_per.append(d["fold"])
        logger.info("fold %d: %s attributions extracted", f, d["attributions"].shape)

    sids = np.concatenate(sids_per)
    attr = np.concatenate(attrs_per, axis=0)
    preds = np.concatenate(preds_per)
    folds = np.concatenate(folds_per)

    n_subj, n_ct, n_genes = attr.shape
    logger.info("Total: %d subjects × %d cell types × %d genes (%.1f MB)",
                n_subj, n_ct, n_genes, attr.nbytes / 1e6)

    out_npz = out_dir / "composite_attributions.npz"
    np.savez(out_npz, subject_ids=sids, attributions=attr,
             predictions_residual=preds, fold=folds)
    logger.info("Wrote %s", out_npz)

    # Cell-type names from constants (truncate / pad to actual n_ct).
    ct_names = pad_cell_type_names(CELL_TYPE_ORDER, n_ct)

    # Gene names — best-effort from precomputed_dir; fall back to placeholders.
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    if args.precomputed_dir is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)
    gene_names, used_real_gene_names = _load_gene_names(
        Path(cfg.data.precomputed_dir), n_genes
    )

    # Pass the in-memory attribution array (still live from the savez above)
    # so summarize() does not re-read the multi-MB .npz from disk.
    summary = summarize(out_npz, ct_names, gene_names, top_k=int(args.top_k), attr=attr)
    # Stamp gene-name provenance so a downstream consumer can detect that
    # ``gene_<i>`` placeholders were used (the summary is then unreadable
    # without re-running with a real sidecar).
    summary["_no_gene_names"] = not used_real_gene_names
    summary_path = out_dir / "composite_attribution_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", summary_path)

    # Top-100 (cell_type, gene) pairs CSV — paper-table-ready. List slicing
    # already truncates if fewer than 100 pairs exist; no min() guard needed.
    top_pairs_top100 = summary["top_cell_type_gene_pairs"][:100]
    pd.DataFrame(top_pairs_top100).to_csv(out_dir / "top_pairs_table.csv", index=False)
    logger.info("Wrote %s", out_dir / "top_pairs_table.csv")

    print()
    print("=== Top-10 (cell_type, gene) pairs by mean |attribution| ===")
    for i, p in enumerate(summary["top_cell_type_gene_pairs"][:10], 1):
        print(f"  {i:>2}. {p['cell_type']:<40s}  {p['gene']:<20s}  {p['mean_abs_attribution']:.6f}")

    print()
    print("=== Cell types ranked by total attribution mass ===")
    for i, c in enumerate(summary["cell_types_ranked_by_total_attribution"][:10], 1):
        print(f"  {i:>2}. {c['cell_type']:<40s}  {c['total_abs_attribution']:.4f}")

    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Captum IG composite attribution.")
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    p.add_argument("--splits-path", default="outputs/splits.json")
    # CC1 fix: default must match downstream consumers which read
    # outputs/canonical/interpretability/captum_ig/ (e.g., make_attention_figures,
    # make_figures, gradient_shap_smoothgrad_attribution). Writing to the parent
    # dir would conflict with sibling artifacts there.
    p.add_argument("--out-dir", default="outputs/canonical/interpretability/captum_ig")
    p.add_argument("--n-steps", type=int, default=50)
    p.add_argument("--internal-batch-size", type=int, default=4)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument(
        "--metadata-path", type=Path, default=None,
        help="Override cfg.data.metadata_path (the directory containing "
             "metadata.csv). Useful when configs/default.yaml ships placeholder paths.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=None,
        help="Override cfg.data.precomputed_dir (PrecomputedDataset cache "
             "of R*.pt files).",
    )
    sys.exit(main(p.parse_args()))
