"""Residual-head dynamic range per fold, the scale every counterfactual result lives on.

WHY THIS EXISTS. The counterfactual search optimizes the RESIDUAL head alone: its
closure runs ``encoder -> head`` and never adds the frozen TabPFN term, while the
composite is ``head_prediction + y_tabpfn``. So a counterfactual target expressed in
absolute units is a target on the residual scale, and whether it is reachable depends on
how wide that scale actually is for the deployed weights.

Two checkpoints of the SAME config (only a comment differs between their config commits)
were measured at composite val R2 0.4842 and 0.4824, a gap of 0.0018, yet their residual
ranges over the same 20 donors differed by a factor of 3.0 and their counterfactual
success rates were 20/20 and 0/20. That makes the residual head's dynamic range a
run-to-run property rather than a configured one, which is a claim about the model worth
measuring directly instead of inferring from counterfactual by-products.

WHICH HEAD. ``deterministic``, forced exactly as the counterfactual driver forces it
(``run_counterfactuals.main``), because a Bayesian head's ``pyro.sample`` is what that
driver cannot differentiate through. This is NOT the head the deployed
``val_predictions_best.npz`` was written with (that config resolves to ``bayesian``), so
the Bayesian-derived residual is emitted alongside rather than substituted. Measured,
the two heads agree closely: at most 0.0043 across all five folds.

BATCHING IS PART OF THE ESTIMAND, NOT A NUISANCE. The residual head attends ACROSS
donors, so a subject's prediction depends on which other subjects share its batch. On
fold 0, the same 20 donors move by up to 0.209 between batch 1 and batch 24, and the
SPAN moves 3.2x (0.1722 against 0.5517). Every fold here is therefore measured at the
same deployed batching, which is stamped per fold. A counterfactual run stacks its 20
SELECTED donors into one batch, a different context again, so the range reported here is
the deployed-inference range and NOT the range a counterfactual search sees.

WHAT IS NOT CLAIMED. The superseded checkpoints were overwritten in place by the
2026-06-25 retraining, so this runs on the deployed weights only. Any cross-model
statement rests on the single fold where a counterfactual run exists for both. The
epoch/val-R2 association is n = 5 folds of ONE model, and the selected epoch is CHOSEN by
validation fit, so the two are not independent by construction even though they
dissociate empirically here.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import torch

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from omegaconf import OmegaConf  # noqa: E402

from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from src.models.heads import DeterministicPredictionHead  # noqa: E402
from src.utils.provenance import git_sha, pick_max_r2_ckpt  # noqa: E402

logger = logging.getLogger(__name__)

_CKPT_RE = re.compile(r"best-(\d+)-([0-9.]+)\.ckpt")


def spread(values: np.ndarray) -> dict:
    """Three yardsticks, reported together because they disagree in magnitude.

    Span is a two-point statistic and is the one a fixed absolute target is measured
    against; sd and IQR use every donor. On the two counterfactual checkpoints these
    ranked the same way but differed in ratio (2.99x, 2.39x, 1.84x), so quoting one
    alone would understate or overstate the compression depending on which is picked.
    """
    v = np.asarray(values, dtype=np.float64)
    return {
        "n": int(v.size),
        "span": float(np.ptp(v)),
        "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "iqr": float(np.subtract(*np.percentile(v, [75, 25]))),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def residual_from_composite(pred_root: Path, tabpfn_dir: Path, fold: int) -> dict:
    """The BAYESIAN-head residual, ``composite - y_tabpfn``, aligned by subject id.

    Emitted for comparison only. ``val_predictions_best.npz`` holds the COMPOSITE (the
    project has a recorded instance of that field being read as a residual), so the base
    must be subtracted, and the base cache is keyed by its own subject list which is
    intersected rather than assumed to be in the same order.
    """
    vp = np.load(pred_root / f"fold{fold}" / "val_predictions_best.npz", allow_pickle=True)
    tb = np.load(tabpfn_dir / f"tabpfn_outer_fold{fold}.npz", allow_pickle=True)
    comp = {str(s): float(p) for s, p in zip(vp["subject_ids"], vp["predictions"])}
    base = {str(s): float(p) for s, p in zip(tb["val_subject_ids"], tb["y_tabpfn"])}
    shared = sorted(set(comp) & set(base))
    if not shared:
        raise ValueError(
            f"fold {fold}: the composite predictions and the TabPFN base cache share no "
            "subject ids, so the residual cannot be formed"
        )
    return {
        "subject_ids": shared,
        "residual": np.array([comp[s] - base[s] for s in shared], dtype=np.float64),
    }


@torch.no_grad()
def deterministic_residual(model, dm, device) -> dict:
    """The residual head's prediction per val subject, the quantity the CF search moves.

    Mirrors ``_build_pfc_only_closures``'s ``_run_head`` exactly:
    ``compute_cell_emb_only`` then ``forward_with_cached_cell_emb`` then ``head``, with
    the FiLM vector from ``_get_metadata``. Calling ``encoder(batch)`` instead would not
    be the same call at all: ``full_model.forward`` takes the inputs as individual
    keyword arguments and assembles its own batch dict, so a dict passed positionally
    lands in ``region_pseudobulk`` and every other input silently defaults to None.

    Nothing is perturbed and no base term is added, so this is the unperturbed value the
    counterfactual search starts from.
    """
    inner = getattr(model, "_orig_mod", model)
    sids: list[str] = []
    preds: list[float] = []
    for batch in dm.val_dataloader():
        batch = move_batch_to_device(batch, device)
        cell_emb = inner.encoder.compute_cell_emb_only(batch)
        enc = inner.encoder.forward_with_cached_cell_emb(batch, cell_emb)
        meta = inner._get_metadata(batch, batch_size=batch["pseudobulk"].shape[0])
        out = inner.head(enc["attended"], meta)["prediction"].reshape(-1)
        sids.extend(str(s) for s in batch["subject_ids"])
        preds.extend(float(v) for v in out.detach().cpu().numpy())
    return {"subject_ids": sids, "residual": np.array(preds, dtype=np.float64)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", type=Path,
                   default=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42")
    p.add_argument("--tabpfn-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument("--metadata-path", default="data/metadata_ROSMAP")
    p.add_argument("--precomputed-dir", default="data/precomputed")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", type=Path,
                   default=_WORKTREE_ROOT
                   / "outputs/canonical/interpretability/whole_model/residual_range")
    return p


def main(args) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    folds: list[dict] = []
    for fold in range(args.n_folds):
        cfg = OmegaConf.merge(
            OmegaConf.load("configs/default.yaml"), OmegaConf.load(args.config),
        )
        OmegaConf.set_struct(cfg, False)
        deployed_head = str(cfg.model.head.type)
        # Forced exactly as run_counterfactuals does, so the reported range is the one
        # the counterfactual search actually operates on.
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = args.metadata_path
        cfg.data.precomputed_dir = args.precomputed_dir

        ckpt = pick_max_r2_ckpt(Path(args.pred_root) / f"fold{fold}" / "checkpoints")
        model, dm, _ = load_fold_model_and_val_batches(
            cfg, ckpt, args.splits_path, fold, device, collect_val_batches=False,
        )
        assert isinstance(model.encoder.prediction_head, DeterministicPredictionHead), (
            "the residual range must be read from the deterministic head, the one the "
            f"counterfactual search differentiates through; got "
            f"{type(model.encoder.prediction_head).__name__}"
        )
        # The batch size is STAMPED because it is not a nuisance here: the residual
        # head attends across donors, so a subject's prediction depends on which other
        # subjects share its batch. Measured on fold 0, the same 20 donors move by up to
        # 0.209 between batch 1 and batch 24, and the SPAN moves 3.2x (0.1722 to
        # 0.5517). Every fold below is therefore measured at the SAME deployed batching,
        # and this range is not the one a 20-donor counterfactual batch would see.
        batch_size = int(getattr(dm, "batch_size", -1))
        det = deterministic_residual(model, dm, device)
        bay = residual_from_composite(Path(args.pred_root), Path(args.tabpfn_dir), fold)

        m = _CKPT_RE.match(ckpt.name)
        shared = sorted(set(det["subject_ids"]) & set(bay["subject_ids"]))
        di = {s: v for s, v in zip(det["subject_ids"], det["residual"])}
        bi = {s: v for s, v in zip(bay["subject_ids"], bay["residual"])}
        agree = float(np.max(np.abs([di[s] - bi[s] for s in shared]))) if shared else float("nan")

        folds.append({
            "fold": fold,
            "ckpt": ckpt.name,
            "selected_epoch": int(m.group(1)) if m else None,
            "ckpt_val_r2": float(m.group(2)) if m else None,
            "deterministic_residual": spread(det["residual"]),
            "bayesian_derived_residual": spread(bay["residual"]),
            "max_abs_head_disagreement": agree,
            "n_shared_subjects": len(shared),
            "batch_size": batch_size,
        })
        logger.info(
            "fold %d (%s): deterministic span %.4f sd %.4f | bayesian-derived span %.4f "
            "| heads disagree by at most %.4f",
            fold, ckpt.name, folds[-1]["deterministic_residual"]["span"],
            folds[-1]["deterministic_residual"]["sd"],
            folds[-1]["bayesian_derived_residual"]["span"], agree,
        )
        del model, dm
        torch.cuda.empty_cache()

    payload = {
        "estimand": (
            "Per-fold dynamic range of the RESIDUAL head's prediction over the fold's "
            "validation roster. The counterfactual search optimizes this quantity and "
            "never adds the frozen TabPFN base, so an absolute counterfactual target is "
            "measured against this range."
        ),
        "head_used": "deterministic (forced, as run_counterfactuals does)",
        "deployed_head_in_config": deployed_head,
        "folds": folds,
        "provenance": {
            "pred_root": str(args.pred_root),
            "tabpfn_dir": str(args.tabpfn_dir),
            "config_path": str(args.config),
            "git_commit": git_sha(_WORKTREE_ROOT),
        },
    }
    path = out_dir / "residual_range.json"
    path.write_text(json.dumps(payload, indent=2))
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
