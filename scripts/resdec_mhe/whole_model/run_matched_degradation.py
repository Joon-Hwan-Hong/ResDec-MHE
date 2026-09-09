"""Base vs residual at MATCHED predictive degradation (#428, D213/EXP-100).

**The defect this exists for.** The deployed `random_model_control` applies two different
manipulations under one JSON key: the BASE arm gets permuted CONTEXT LABELS, the
RESIDUAL arm gets an UNTRAINED ENCODER (`run_structural_floor.py`, verified through the
call graph). Its headline numbers, rho(observed, control) = +0.9586 for base against
+0.1923 for residual, therefore compare a LABEL manipulation with a WEIGHT manipulation.
The base-vs-residual dissociation is exactly a BETWEEN-target contrast, so that control
cannot license it.

**Why a like-for-like control is buildable rather than impossible.** The base is a frozen
in-context learner whose parameters ARE its context; the residual is a trained network
whose parameters are weights. No single manipulation is "the same variable" for both, and
concluding from that that no matched control exists would convert missing work into a
finding. **The common currency is not the MECHANISM of degradation but its AMOUNT:** sweep
each arm's own knob, measure the composite R2 each setting costs, and compare per-cell-type
rankings at settings that cost the SAME.

**The metric is composite R2 against raw cognition**, deliberately. Both knobs move it,
it is the quantity the model exists to optimize, and it is on one scale for both arms.
Scoring each arm against its own target instead would reintroduce the per-arm spread
difference that already turned a "22x" gap into 4.78x once normalized.

**What this does NOT do.** It does not floor the rankings (that is the structural-floor
driver's job) and it does not settle the protocol asymmetry (EXP-106 did). All three are
needed before the dissociation is writeable, and they are independent.

Usage:
    PYTHONPATH=$PWD .venv/bin/python \
        scripts/resdec_mhe/whole_model/run_matched_degradation.py --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.matched_degradation import (  # noqa: E402
    calibrate_to_target_r2,
    common_degradation_targets,
    partial_label_shuffle,
    weight_noise_scales,
)
from src.analysis.whole_model.occlusion import per_ct_importance_from_deltas  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.utils.provenance import git_sha, pick_max_r2_ckpt  # noqa: E402
from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
)
from scripts.resdec_mhe.tabpfn._helpers import resolve_tabpfn_cache_dir  # noqa: E402
from scripts.resdec_mhe.whole_model.run_occlusion import move_batch_to_device  # noqa: E402
from scripts.resdec_mhe.whole_model.run_structural_floor import (  # noqa: E402
    _load_base_context,
    _target_deltas,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | [%(levelname)s] %(message)s",
)
logger = logging.getLogger("run_matched_degradation")

_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"

_DEFAULT_OUT = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/matched_degradation"
)


def _r2(pred: np.ndarray, true: np.ndarray) -> float:
    """Composite R2, the single currency both knobs are calibrated against."""
    pred = np.asarray(pred, float).reshape(-1)
    true = np.asarray(true, float).reshape(-1)
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def _perturb_weights(model, scale: float, seed: int):
    """Add N(0, scale * std(param)) noise to every floating parameter, in place.

    Scaled PER PARAMETER TENSOR by that tensor's own std, so one `scale` means the same
    relative disturbance to a layer whose weights are order 1e-3 and one whose weights
    are order 1. A single absolute sigma would destroy the small layers and leave the
    large ones untouched, which would make the knob a layer selector rather than a
    degradation dial.
    """
    if scale <= 0.0:
        # Short-circuit rather than multiply by zero. A single-element tensor has an
        # undefined unbiased std, and `0.0 * nan` is `nan`, so the zero setting was
        # writing NaN weights into the model: the identity point of the sweep silently
        # destroyed it.
        return
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if not p.is_floating_point():
                continue
            sd = float(p.detach().float().std().cpu())
            # A NaN std comes from a 1-element parameter (a scalar bias), where there is
            # no spread to scale against. Skipping it perturbs one scalar less; letting a
            # NaN through poisons every downstream prediction, so this is not a close call.
            if not np.isfinite(sd) or sd == 0.0:
                continue
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32)
            p.add_(noise.to(p.device, p.dtype) * (scale * sd))


def build_cfg(args: argparse.Namespace) -> DictConfig:
    """Assemble the run config. Separated from ``main`` so it can be tested directly.

    Four properties have to hold together, and the crash that kept this driver unrun
    came from the first two being absent:

    * ``configs/default.yaml`` is MERGED IN. It is the only file defining
      ``data.metadata_path`` and ``data.precomputed_dir``; ``canonical.yaml`` has
      neither. Assigning them without the merge would appear to work, because
      ``set_struct(False)`` creates missing keys on assignment, while every other key
      default.yaml supplies would still be missing.
    * both data paths are taken from the ARGS, because default.yaml ships PLACEHOLDER
      values. ``_load_base_context`` reads the args directly and the fold loader reads
      them off ``cfg``, so both routes must agree.
    * the head is forced DETERMINISTIC. The merged config would otherwise be
      ``head.type: bayesian``, inherited from ``configs/default.yaml``, which
      ``canonical.yaml`` does not override. A stochastic head would put sampling noise
      into the very composite R2 the knob calibration targets, as well as differing
      from the occlusion arms this control exists to license.
    """
    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(args.metadata_path)
    cfg.data.precomputed_dir = str(args.precomputed_dir)
    return cfg


def main(args: argparse.Namespace) -> int:
    device = torch.device(args.device)

    # _target_deltas reaches base_ct_deltas, which builds a real TabPFN V2_6.
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)

    cfg = build_cfg(args)

    splits = load_splits(args.splits_path)
    out_dir = Path(args.out_dir) if args.out_dir else _DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)

    fold = args.fold
    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_struct(fold_cfg, False)
    fold_cfg.data.fold = fold

    logger.info("fold %d: loading %s", fold, ckpt_path.name)
    model, _dm, val_batches = load_fold_model_and_val_batches(
        fold_cfg, ckpt_path, args.splits_path, fold, device,
        assert_canonical_batching=True, collect_val_batches=True,
    )
    X_ctx_topk, y_ctx, top_k_indices = _load_base_context(fold_cfg, args, fold, splits)
    batches = [move_batch_to_device(b, device) for b in val_batches]

    def evaluate(*, label_frac: float, weight_scale: float, seed: int) -> dict:
        """One (knob setting) -> composite R2 + per-CT deltas."""
        y_use = (
            partial_label_shuffle(np.asarray(y_ctx, float), label_frac,
                                  np.random.default_rng(seed))
            if label_frac > 0 else np.asarray(y_ctx, float)
        )
        if weight_scale > 0:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            _perturb_weights(model, weight_scale, seed)
        try:
            got = _target_deltas(
                model, batches, X_ctx_topk, y_use, top_k_indices, args, device,
                chunked=False, want_unocc=True,
            )
        finally:
            if weight_scale > 0:
                model.load_state_dict(state)
        composite_pred = np.asarray(got["base_unocc"], float) + np.asarray(got["f1_unocc"], float)
        return {
            "r2": _r2(composite_pred, got["true_y"]),
            "base": per_ct_importance_from_deltas(np.asarray(got["base"], float)).tolist(),
            "residual": per_ct_importance_from_deltas(np.asarray(got["residual"], float)).tolist(),
        }

    t0 = time.time()
    baseline = evaluate(label_frac=0.0, weight_scale=0.0, seed=args.seed)
    logger.info("undegraded composite R2 = %.4f", baseline["r2"])

    # Sweep each arm's own knob and record its (setting -> R2) curve.
    label_grid = np.linspace(0.0, 1.0, args.n_grid)
    weight_grid = np.concatenate(([0.0], weight_noise_scales(args.noise_lo, args.noise_hi,
                                                             args.n_grid - 1)))
    base_curve, residual_curve, cache = [], [], {}
    for f in label_grid:
        got = evaluate(label_frac=float(f), weight_scale=0.0, seed=args.seed)
        base_curve.append((float(f), got["r2"]))
        cache[("base", float(f))] = got
        logger.info("base knob: label_frac=%.3f -> R2 %.4f", f, got["r2"])
    for w in weight_grid:
        got = evaluate(label_frac=0.0, weight_scale=float(w), seed=args.seed)
        residual_curve.append((float(w), got["r2"]))
        cache[("residual", float(w))] = got
        logger.info("residual knob: noise=%.4g -> R2 %.4f", w, got["r2"])

    targets = common_degradation_targets(base_curve, residual_curve, args.n_targets)
    if not targets:
        logger.warning(
            "the two arms' reachable R2 ranges DO NOT OVERLAP; no matched comparison "
            "exists and none will be reported. base=[%.4f, %.4f] residual=[%.4f, %.4f]",
            min(r for _, r in base_curve), max(r for _, r in base_curve),
            min(r for _, r in residual_curve), max(r for _, r in residual_curve),
        )

    matched = []
    for tgt in targets:
        b = calibrate_to_target_r2(lambda s: dict(base_curve)[s], np.array([s for s, _ in base_curve]), tgt)
        r = calibrate_to_target_r2(lambda s: dict(residual_curve)[s], np.array([s for s, _ in residual_curve]), tgt)
        matched.append({
            "target_r2": tgt,
            "base": {"setting": b["setting"], "achieved_r2": b["achieved_r2"],
                     "abs_error": b["abs_error"],
                     "per_ct": cache[("base", b["setting"])]["base"]},
            "residual": {"setting": r["setting"], "achieved_r2": r["achieved_r2"],
                         "abs_error": r["abs_error"],
                         "per_ct": cache[("residual", r["setting"])]["residual"]},
        })
        logger.info(
            "matched at R2=%.4f: base label_frac=%.3f (R2 %.4f), residual noise=%.4g (R2 %.4f)",
            tgt, b["setting"], b["achieved_r2"], r["setting"], r["achieved_r2"],
        )

    payload = {
        "cohort": "rosmap",
        "fold": fold,
        # Name the axis the per_ct vectors are indexed on. Without this a consumer has
        # to resolve names from a constant living elsewhere, which can be reordered
        # independently of this artifact; every sibling artifact in this family names
        # its own axis.
        "cell_types": list(CELL_TYPE_ORDER),
        "undegraded_r2": baseline["r2"],
        "base_curve": base_curve,
        "residual_curve": residual_curve,
        "matched": matched,
        "no_overlap": not targets,
        "knobs": {
            "base": "partial_label_shuffle of the TabPFN context labels",
            "residual": "N(0, scale * per-tensor std) added to every encoder weight",
            "currency": "composite R2 against raw cognition",
        },
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "git_commit": git_sha(_WORKTREE_ROOT),
        "seed": args.seed,
    }
    out_path = out_dir / f"matched_degradation_fold{fold}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    logger.info("wrote %s (%.1f min)", out_path, payload["elapsed_min"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", default=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42")
    p.add_argument("--splits-path", default=_WORKTREE_ROOT / "outputs/splits.json")
    p.add_argument("--metadata-path", default=_WORKTREE_ROOT / "data/metadata_ROSMAP")
    p.add_argument("--precomputed-dir", default=_WORKTREE_ROOT / "data/precomputed")
    p.add_argument("--top-k-dir", default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument("--tabpfn-dir", default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cohort", default="rosmap", choices=["rosmap"],
                   help="ROSMAP only: the SEA-AD path reduces through a chunked primitive "
                        "with no matched-degradation equivalent.")
    p.add_argument("--region", default=None, help=argparse.SUPPRESS)
    p.add_argument("--residual-per-subject", action="store_true",
                   help="Use the per-subject residual occlusion protocol (EXP-106) so this "
                        "control matches the arm it is meant to license.")
    p.add_argument("--n-grid", type=int, default=6,
                   help="Points per knob curve. A GRID, not a bisection: a fixed-seed weight "
                        "perturbation is monotone only in expectation, and the curve shows "
                        "whether a matched point sits on a plateau or a cliff.")
    p.add_argument("--n-targets", type=int, default=3,
                   help="Matched R2 levels inside the overlap of the two arms' reachable ranges.")
    p.add_argument("--noise-lo", type=float, default=1e-3)
    p.add_argument("--noise-hi", type=float, default=1.0)
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
