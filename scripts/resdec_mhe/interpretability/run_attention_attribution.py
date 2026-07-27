"""GPU integration of AttnLRP / GMAR / GAF for ResDec-MHE pathology-stratified attention.

For each canonical fold checkpoint, runs forward + backward to obtain per-subject
attention weights and gradients on the PathologyStratifiedAttention layer, then
applies AttnLRP / GMAR / GAF reference implementations from
``src/analysis/attention_attribution.py`` to produce per-CT relevance scores.
(On ``--cohort rosmap`` the 5 folds PARTITION the cohort, so this is one
out-of-fold row per subject; on ``--cohort seaad`` every fold model attributes the
FULL SEA-AD roster, so the raw output carries ~5 rows per donor pending Phase-3
per-donor fold-averaging -- see the seaad branch in attribute_one_fold.)

How attention is put into the autograd graph
--------------------------------------------
``PathologyStratifiedAttention`` carries a supported in-graph branch, selected by
its ``compute_attention_with_grad`` flag: it computes the attention weights with
an explicit einsum + softmax and derives ``attended`` from those weights, so both
share one node and a gradient taken on the weights reaches the head. The default
fast path instead runs SDPA and re-derives the weights under ``torch.no_grad()``,
which no gradient can traverse. This producer therefore sets the flag on the
loaded module and calls the module's own forward; the only thing that branch does
not hand back is the softmax INPUT, which AttnLRP's rule needs, so the scores are
captured off the softmax call itself (:class:`_SoftmaxInputCapture`).

Output (two files under ``--out-dir``):
  - per_subject_attribution.npz       — keys: subject_ids [N], attnlrp [N, C],
                                          gmar [N, C], gaf_af [N, C], gaf_gf [N, C],
                                          gaf_agf [N, C], fold [N]
  - attention_attribution_summary.json
                                      — per-CT mean importance per method;
                                          rank-1 CT per method; cross-method top-5

An ``--out-dir`` that is a direct child of ``outputs/canonical/interpretability/``
is REFUSED unless ``--allow-canonical-overwrite`` is passed, and an out-dir already
holding either file is refused unless ``--allow-overwrite`` is.

Usage
-----
    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/run_attention_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/interpretability/attention_attribution \\
        --allow-canonical-overwrite
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.overrides import TorchFunctionMode
from tqdm import tqdm

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.attention_attribution import attnlrp_softmax
from src.analysis.whole_model.batch_provider import (
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.inputs import (
    refuse_canonical_interpretability_write,
    refuse_existing_outputs,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER, N_REGIONS, PFC_REGION_IDX
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.utils.cell_types import pad_cell_type_names
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
    SeaadRegionBatches,
)

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load("configs/default.yaml") convention). Only read on the
# ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

# The artifacts THIS producer writes, and therefore the ones whose presence in the
# out-dir means a previous run is about to be clobbered.
OUTPUT_FILENAMES = (
    "per_subject_attribution.npz",
    "attention_attribution_summary.json",
)

logger = logging.getLogger(__name__)


def _route_region_pseudobulk_per_row(
    pseudobulk: torch.Tensor, batch_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``region_pseudobulk``/``region_mask`` from ``pseudobulk``, per donor row.

    Each row lands in its OWN active slot, read from ``batch_mask`` when EVERY row
    has exactly one active slot (SEA-AD's single-region-per-batch regime: a
    region's real native anatomical slot, e.g. EC for MEC/LEC). Falls back to
    ``PFC_REGION_IDX`` for every row when ``batch_mask`` is ``None`` or ANY row has
    zero/multiple active slots (the deployed multi-region ROSMAP regime) --
    byte-identical to the original PFC-only reconstruction in that case.
    """
    B, n_ct, n_genes = pseudobulk.shape
    device, dtype = pseudobulk.device, pseudobulk.dtype
    region_pseudobulk = torch.zeros(B, N_REGIONS, n_ct, n_genes, device=device, dtype=dtype)
    region_mask = torch.zeros(B, N_REGIONS, dtype=torch.bool, device=device)
    if torch.is_tensor(batch_mask) and bool(torch.all(batch_mask.sum(dim=1) == 1).item()):
        rows = torch.arange(B, device=device)
        slots = batch_mask.long().argmax(dim=1)
        region_pseudobulk[rows, slots, :, :] = pseudobulk
        region_mask[rows, slots] = True
    else:
        region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
        region_mask[:, PFC_REGION_IDX] = True
    return region_pseudobulk, region_mask


class _SoftmaxInputCapture(TorchFunctionMode):
    """Record the argument every ``softmax`` call inside the context is applied to.

    AttnLRP's softmax rule needs the softmax INPUT, and the attention module returns
    only its output. Recomputing the scores here from the module's projections would
    put a second copy of the score expression in this file, which is exactly what
    goes stale when the module changes; intercepting the call records the tensor the
    module itself passed, so there is no second copy to drift.

    A torch-function mode is disabled while it is servicing a call, so a functional
    ``softmax`` that dispatches to the tensor method is recorded once rather than
    twice. :meth:`only` therefore refuses anything but exactly one call, which is
    what a single-layer, single-query attention makes: more than one means the
    context wrapped more than the attention module.
    """

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if getattr(func, "__name__", None) == "softmax" and args:
            self.inputs.append(args[0])
        return func(*args, **kwargs)

    def only(self) -> torch.Tensor:
        """The single recorded softmax input."""
        if len(self.inputs) != 1:
            raise RuntimeError(
                f"expected exactly one softmax call inside the attention forward, "
                f"recorded {len(self.inputs)}"
            )
        return self.inputs[0]


def attention_forward_backward(
    model, kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention weights, ``d prediction / d A`` and the softmax scores for one batch.

    The encoder branches run under ``torch.no_grad``, so the fused representation and
    the pathology embedding enter attention as constants. The gradient is unaffected:
    the backward path of the returned gradient is
    ``prediction -> head -> out_proj -> einsum(A, V) -> A``, which never enters the
    encoder, so the branches contribute activations to a graph nothing differentiates.
    They dominate that graph's size (the 3-layer HGT over a whole-roster batch), so
    excluding them is the difference between a SEA-AD region fitting on one card and
    not.

    The roster is NOT split, on either side of the seam. ``NPTStage`` attends over the
    BATCH axis, so a subject's latent depends on the subjects co-batched with it, and
    chunking either the encoder or the head would change the attributed function and
    with it the comparability to the other whole-model attributions.

    Returns
    -------
    (A, grad_A, scores)
        Each ``[B, n_heads, n_cell_types]`` and detached.
    """
    pa = model.encoder.pathology_attention
    if not getattr(pa, "compute_attention_with_grad", False):
        raise ValueError(
            "pathology_attention.compute_attention_with_grad is False, so the module "
            "takes its SDPA fast path and re-derives the attention weights under "
            "torch.no_grad(); a gradient cannot be taken on them. Set the flag before "
            "attributing."
        )
    with torch.no_grad():
        branches = model.encoder.forward_fusion_only(**kwargs)
    fused, path_emb = branches["fused"], branches["path_emb"]

    with torch.enable_grad(), _SoftmaxInputCapture() as capture:
        attended, A = pa(
            fused, path_emb,
            cell_type_mask=kwargs.get("cell_type_mask"),
            return_attention_weights=True,
        )
    scores = capture.only()
    with torch.enable_grad():
        metadata = torch.zeros(
            fused.shape[0], model._d_metadata,
            device=attended.device, dtype=attended.dtype,
        )
        scalar = model.head(attended, metadata)["prediction"].sum()
    grad_A = torch.autograd.grad(scalar, A, retain_graph=False)[0]
    return A.detach(), grad_A.detach(), scores.detach()


def _per_subject_attribution(
    A: np.ndarray,        # [H, C]   softmax outputs
    grad_A: np.ndarray,   # [H, C]   d output / d A
    scores: np.ndarray,   # [H, C]   pre-softmax scores
) -> dict[str, np.ndarray]:
    """Return per-CT vectors for AttnLRP (softmax rule), GMAR (L2 head weights),
    and GAF (AF / GF / AGF information-tensor variants).

    Outputs are 1D arrays of length C (one entry per cell type).
    """
    H = A.shape[0]
    # Clamp -inf scores at masked CTs (attn_bias = -inf for absent cell types
    # or -1e9 for fully-masked subjects). These positions have A=0 and grad=0
    # by construction; -inf * 0 = NaN in IEEE float, so we replace -inf with 0
    # before AttnLRP. The relevance at those positions stays 0.
    scores_safe = np.where(np.isfinite(scores), scores, 0.0)
    # AttnLRP: R^l = A * grad_A (canonical relevance of softmax output);
    # propagate through softmax to scores: R^{l-1}_i = x_i (R^l_i - s_i Σ_j R^l_j)
    R_l = A * grad_A  # [H, C]
    R_input = attnlrp_softmax(R_l, A, scores_safe)  # [H, C]
    # Force masked positions (where A is at-or-near zero across all heads) to
    # 0 relevance. Threshold 1e-10 is robust to float32 underflow of
    # softmax(-inf) ≈ subnormal vs exact 0; both should be treated as masked.
    R_input = np.where(A < 1e-10, 0.0, R_input)
    attnlrp_per_ct = R_input.mean(axis=0)  # mean over heads → [C]

    # GMAR Algorithm 1 (L2 norm) — DEVIATION from literal Algorithm 1 noted:
    # The literal GMAR algorithm operates on the full multi-token attention
    # matrix [H, N, N] and applies a weighted rollout across L layers. Here
    # we have a single-query attention [H, C] (pathology query attending over
    # C cell types) and only ONE attention layer (PathologyStratifiedAttention),
    # so the rollout step degenerates to identity and we apply only the
    # gradient-based per-head L2 weighting + weighted-mean across heads.
    # Output is therefore "GMAR-style head-weighted attention" (single-query,
    # single-layer adaptation), NOT literal Algorithm 1. Same per-head L2
    # weighting as the paper; only the rollout step is simplified-by-degeneracy.
    per_head_l2 = np.sqrt(np.sum(grad_A ** 2, axis=-1))  # [H]
    denom = per_head_l2.sum()
    w_h = per_head_l2 / denom if denom > 1e-12 else np.full(H, 1.0 / H)
    gmar_per_ct = (w_h[:, None] * A).sum(axis=0)

    # GAF AF / GF / AGF — compute per-CT importance directly
    # (full information-tensor not applicable since query length = 1)
    af_per_ct = A.mean(axis=0)
    gf_per_ct = np.maximum(grad_A, 0).mean(axis=0)
    agf_per_ct = np.maximum(A * grad_A, 0).mean(axis=0)

    return {
        "attnlrp": attnlrp_per_ct.astype(np.float32),
        "gmar": gmar_per_ct.astype(np.float32),
        "gaf_af": af_per_ct.astype(np.float32),
        "gaf_gf": gf_per_ct.astype(np.float32),
        "gaf_agf": agf_per_ct.astype(np.float32),
    }


def _seaad_val_batches(
    args: argparse.Namespace, cfg, fold: int,
    cache: dict[str, SeaadRegionBatches] | None = None,
) -> list[dict]:
    """SEA-AD region batch that replaces ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does
    (``compute_age_stats_from_training`` on ``splits["folds"][fold]["train"]``),
    reads the ROSMAP ``metadata.csv`` from the same ``cfg.data.metadata_path`` the
    shared model-load used, and returns a one-element list holding the region's
    ``build_seaad_region_batch`` batch (so the fold attn-attr loop below is
    unchanged).

    Returns the FULL region roster for THIS fold (all donors) in a SINGLE batch:
    ``attribute_one_fold`` already iterates subjects WITHIN a batch (the
    ``for b in range(B)`` loop below), so one multi-subject batch is the natural
    input, matching the ROSMAP val batches, and the roster is the attributed
    function's own batch axis (see :func:`attention_forward_backward`). The
    across-fold 5-rows-per-donor reduction is a Phase-3 step (see the seaad branch).

    ``cache`` is the fold loop's region cache (``main`` owns one per run, keyed by
    region). The region is fold-invariant apart from its FiLM metadata vector, so a
    cached region is rebuilt from disk only once per run rather than once per fold;
    see :class:`SeaadRegionBatches` for what that costs and for what is refreshed per
    fold. With ``cache=None`` the region is rebuilt for this fold.

    The ROSMAP ``splits`` / ``metadata.csv`` are re-read on EVERY fold either way (a
    small JSON plus the same CSV the model-load already used) so the age stats are
    guaranteed identical to the loaded fold model's. Note the attribution here feeds
    the head zero metadata (see the loop), so these FiLM stats do not change the
    attribution; they are carried for structural parity with the other seam'd scripts.
    """
    splits = load_splits(str(args.splits_path))
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)

    region = str(args.region)
    batches = None if cache is None else cache.get(region)
    if batches is None:
        cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=region)
        batches = SeaadRegionBatches.build(
            region, cohort,
            donor_chunks=[seaad_region_roster(cohort)],
            batch_builder=build_seaad_region_batch,
            age_mean=age_mean, age_std=age_std,
        )
        if cache is not None:
            cache[region] = batches
    return batches.for_fold(age_mean=age_mean, age_std=age_std)


def attribute_one_fold(args: argparse.Namespace, fold: int,
                       device: torch.device,
                       seaad_cache: dict[str, SeaadRegionBatches] | None = None,
                       ) -> dict:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to "
            "attribute, e.g. DFC/MTG/MEC); got --region=None."
        )
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    if getattr(args, "metadata_path", None) is not None:
        cfg.data.metadata_path = str(args.metadata_path)
    if getattr(args, "precomputed_dir", None) is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)

    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, fold, device,
        to_float=True, collect_val_batches=False,
    )

    # Select the module's in-graph attention branch for the whole fold. The loaded
    # checkpoint carries the flag off (the canonical run trains with no loss term on
    # attention), and with it off no gradient can be taken on the attention weights.
    model.encoder.pathology_attention.compute_attention_with_grad = True

    sids_all: list[str] = []
    out: dict[str, list[np.ndarray]] = {
        "attnlrp": [], "gmar": [], "gaf_af": [], "gaf_gf": [], "gaf_agf": [],
    }

    if args.cohort == "seaad":
        # Only the batch SOURCE changes: the SEA-AD region batch is structurally
        # identical to a ROSMAP val batch, so the attributed function, the attention
        # methods and the loop below are all unchanged.
        # NOTE (aggregation, THIS script): ROSMAP folds PARTITION the cohort (one
        # out-of-fold attribution per donor), but every ROSMAP-trained fold model
        # attributes the FULL SEA-AD roster here, so main()'s across-fold concatenate
        # yields ~5 rows per SEA-AD donor (one per fold). The raw seaad npz thus holds
        # 5 rows/donor; per-donor fold-averaging (ensemble, as in EXP-074) is still a
        # driver step for this script. The gradient-trio scripts no longer share that
        # state: they collapse in main() via fold_ensemble.collapse_or_concat.
        val_loader = _seaad_val_batches(args, cfg, fold, cache=seaad_cache)
    else:
        val_loader = dm.val_dataloader()
    for batch in tqdm(val_loader, desc=f"fold {fold} attn-attr", unit="batch"):
        sids = list(batch["subject_ids"])
        sids_all.extend(sids)
        batch_d = move_batch_to_device(batch, device, cast_float=True)
        pseudobulk = batch_d["pseudobulk"]
        B = pseudobulk.shape[0]
        region_pseudobulk, region_mask = _route_region_pseudobulk_per_row(
            pseudobulk, batch_d.get("region_mask"),
        )

        kwargs = {
            "ccc_edge_index": batch_d.get("ccc_edge_index"),
            "ccc_edge_type": batch_d.get("ccc_edge_type"),
            "ccc_edge_attr": batch_d.get("ccc_edge_attr"),
            "cell_type_mask": batch_d.get("cell_type_mask"),
            "pathology": batch_d.get("pathology"),
            "cell_data": batch_d.get("cell_data"),
            "cell_offsets": batch_d.get("cell_offsets"),
            "region_pseudobulk": region_pseudobulk,
            "region_mask": region_mask,
        }
        A_full, grad_A, scores = attention_forward_backward(model, kwargs)
        A_np = A_full.cpu().numpy()
        grad_np = grad_A.cpu().numpy()
        scores_np = scores.cpu().numpy()  # [B, H, C]

        for b in range(B):
            res = _per_subject_attribution(A_np[b], grad_np[b], scores_np[b])
            for k in out:
                out[k].append(res[k])

        # Drop this batch's device tensors before the next batch allocates its own,
        # so two batches' peaks do not overlap.
        del A_full, grad_A, scores, kwargs
        del batch_d, pseudobulk, region_pseudobulk, region_mask

    # Release this fold's model before the next fold's checkpoint is loaded, so two
    # models are never resident at once. The SEA-AD region cache is unaffected: it
    # holds CPU batch tensors and is owned by main's fold loop.
    del model, dm, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "subject_ids": np.array(sids_all, dtype=object),
        **{k: np.stack(v).astype(np.float32) for k, v in out.items()},
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


def summarize(per_subject: dict[str, np.ndarray],
              ct_names: list[str], top_k: int = 10) -> dict:
    """Aggregate per-subject [N, C] attribution matrices into per-CT ranks per method."""
    methods = ["attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf"]
    summary: dict[str, dict] = {}
    for m in methods:
        arr = np.abs(per_subject[m]) if m == "attnlrp" else per_subject[m]
        per_ct_mean = arr.mean(axis=0)  # [C]
        order = np.argsort(-per_ct_mean)
        summary[m] = {
            "rank_by_mean_importance": [
                {"cell_type": ct_names[c], "mean_importance": float(per_ct_mean[c])}
                for c in order
            ],
            "top_1_cell_type": ct_names[int(order[0])],
            "top_k_cell_types": [ct_names[int(c)] for c in order[:top_k]],
        }
    return summary


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    # Both guards run BEFORE mkdir: a directory created before the refusal would leave
    # a stray empty run dir behind on every refused run.
    refuse_canonical_interpretability_write(
        out_dir, allow_canonical_overwrite=args.allow_canonical_overwrite,
    )
    refuse_existing_outputs(
        out_dir, OUTPUT_FILENAMES, allow_overwrite=args.allow_overwrite,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    sids_per: list[np.ndarray] = []
    out_per_method: dict[str, list[np.ndarray]] = {
        "attnlrp": [], "gmar": [], "gaf_af": [], "gaf_gf": [], "gaf_agf": [],
    }
    fold_per: list[np.ndarray] = []
    # One region cache for the WHOLE fold loop: the region is fold-invariant apart
    # from its FiLM metadata (SeaadRegionBatches).
    seaad_cache: dict[str, SeaadRegionBatches] = {}
    for f in range(int(args.n_folds)):
        d = attribute_one_fold(args, f, device, seaad_cache=seaad_cache)
        sids_per.append(d["subject_ids"])
        fold_per.append(d["fold"])
        for k in out_per_method:
            out_per_method[k].append(d[k])
        logger.info("fold %d: shape=%s", f, d["attnlrp"].shape)

    sids = np.concatenate(sids_per)
    folds = np.concatenate(fold_per)
    merged = {k: np.concatenate(v, axis=0) for k, v in out_per_method.items()}

    n_subj, n_ct = merged["attnlrp"].shape
    logger.info("Total: %d subjects × %d cell types per method", n_subj, n_ct)

    out_npz = out_dir / "per_subject_attribution.npz"
    np.savez(out_npz, subject_ids=sids, fold=folds, **merged)
    logger.info("Wrote %s", out_npz)

    ct_names = pad_cell_type_names(CELL_TYPE_ORDER, n_ct)

    summary = summarize(merged, ct_names, top_k=int(args.top_k))
    summary_path = out_dir / "attention_attribution_summary.json"
    summary["cohort"] = {"n_subjects": int(n_subj), "n_cell_types": int(n_ct),
                         "n_folds": int(args.n_folds)}
    summary["provenance"] = {
        "git_commit": git_sha(_WORKTREE_ROOT),
        "config_path": str(args.config),
        "pred_root": str(args.pred_root),
        "splits_path": str(args.splits_path),
    }
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s", summary_path)
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AttnLRP / GMAR / GAF on ResDec-MHE pathology-stratified attention",
    )
    p.add_argument("--config", type=Path,
                   default=Path("configs/resdec_mhe/canonical.yaml"))
    p.add_argument("--pred-root", type=Path, required=True,
                   help="Per-fold output root (canonical seed42 default).")
    p.add_argument("--splits-path", type=Path,
                   default=Path("outputs/splits.json"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--metadata-path", type=Path, default=None,
                   help="Override cfg.data.metadata_path (variant pipelines).")
    p.add_argument("--precomputed-dir", type=Path, default=None,
                   help="Override cfg.data.precomputed_dir.")
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to attribute. 'rosmap' (default) is the deployed ROSMAP val "
             "path, byte-unchanged. 'seaad' attributes the SEA-AD region batch from "
             "build_seaad_region_batch instead of dm.val_dataloader() (requires "
             "--region); the monkey-patch, attributed function, attention methods, "
             "and outputs are identical. NOTE: on seaad every fold attributes the "
             "full roster, so the raw npz carries ~5 rows/donor (per-donor "
             "fold-averaging is a Phase-3 step).",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to attribute (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--allow-overwrite", action="store_true",
        help="Permit writing into an out-dir that already holds this producer's npz "
             "or summary. Off by default: a retry writes to a NEW suffixed directory, "
             "so a rerun cannot silently replace an artifact a consumer has already "
             "read.",
    )
    p.add_argument(
        "--allow-canonical-overwrite", action="store_true",
        help="Permit writing into a DIRECT CHILD of "
             "outputs/canonical/interpretability/, the deployed v8 attribution tree "
             "read by run_fidelity_anchor (the G1 gate), the supplementary-table "
             "builders and the consensus figure. Off by default: regenerating those "
             "artifacts is legitimate but must be intentional.",
    )
    return p


if __name__ == "__main__":
    sys.exit(main(_build_argparser().parse_args()))
