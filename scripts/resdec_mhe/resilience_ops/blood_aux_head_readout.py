"""Ask whether the auxiliary head learned the serum signature at all, on held-out donors.

WHY THIS EXISTS. A transport comparison that finds no difference between the blood arm and its
permuted control has two readings, and they call for opposite next steps. Either the encoder learned
the serum signature and that information does not help the model travel, or the auxiliary task never
learned anything and the transport comparison had no upstream signal to detect. Nothing in the
transport artifacts separates them.

THE MEASUREMENT. Both arms' heads are scored against the SAME TRUE signature on the fold's held-out
donors. The blood arm's head was trained on that target; the control's was trained on a permutation
of it, so the control can only learn the target's mean and should read zero. A blood arm that also
reads zero has not learned the signature, whatever its transport does.

SCORED WITHIN FOLD, NEVER POOLED. The signature's components are refitted per fold on that fold's
training donors, so component 1 of fold 0 is not component 1 of fold 1 and may carry the opposite
sign. Pooling held-out predictions across folds would compare quantities that are not the same
quantity. Correlations are aggregated on the Fisher z scale instead.

THE NULL IS A PERMUTATION OF THE PREDICTIONS, NOT A FORMULA. The statistic is the mean absolute
correlation over eight components, and those eight are not independent: they all come from one
linear map of one representation, so the spread of that mean under no information is wider than
eight independent correlations would give. Permuting which donor carries which prediction and
recomputing keeps that dependence and prices it. A closed-form expectation at this n would look
tighter than the truth and would make a chance result read as a weak one.

THE PREDICTIONS AND TARGETS ARE SAVED BESIDE THE REPORT, because the expensive part of this is the
forward pass and every later question about these arms would otherwise have to repeat it.

WHICH CHECKPOINT IS READ IS A REAL CHOICE, not a detail. `best-*.ckpt` is selected on the MAIN task's
validation coefficient of determination, which peaks early: across these twenty runs the selected
epoch runs 0 to 12 of a 20-epoch budget with a median of 4, and the head's distance from its
initialisation tracks that epoch at Spearman +0.9290. So reading the head from `best` reads it at
whatever point the main task happened to peak, and a head that looks untrained there may simply have
been stopped early. `--checkpoint last` reads the end of the run instead, at no training cost, and
answers whether the chance-level result survives a head that trained for the full budget.

THE CONTROL ARM'S HEAD IS SCORED AGAINST THE TRUE SIGNATURE, not against the permuted one it was
trained on. Scoring each arm against its own training target would ask two different questions and
answer neither, and the control would look as good as the blood arm by construction.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/blood_aux_head_readout.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
)
from src.utils.device import move_batch_to_device  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402

SIG = _ROOT / "outputs/canonical/serum_signature_per_fold.npz"
SPLITS = _ROOT / "outputs/splits.json"
CANONICAL = _ROOT / "configs/resdec_mhe/canonical.yaml"
DEFAULTS = _ROOT / "configs/default.yaml"
RUN_ROOT = _ROOT / "outputs/blood_aux"
OUT = _ROOT / "outputs/canonical/blood_aux_head_readout.json"
PRED = _ROOT / "outputs/canonical/blood_aux_head_readout_predictions.npz"
ARMS = ("blood", "control")
SEEDS = (42, 21)
FOLDS = (0, 1, 2, 3, 4)
N_PERM = 200


def build_cfg(fold: int, permuted: bool, aux_weight: float = 0.1) -> "OmegaConf":
    """The training config for this arm, so the module builds a head of the right width.

    The head's weights are only kept by `ResDecLightningModule.on_load_checkpoint` when the loading
    module HAS a head, so the signature path and weight have to be set here exactly as the arm was
    trained. `blood_aux_permute` changes only which signature the module stores internally, which
    this producer does not read: the scoring target is loaded from the npz directly.
    """
    cfg = OmegaConf.merge(OmegaConf.load(str(DEFAULTS)), OmegaConf.load(str(CANONICAL)))
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    cfg.data.metadata_path = str(_ROOT / "data/metadata_ROSMAP")
    cfg.data.precomputed_dir = str(_ROOT / "data/precomputed")
    cfg.data.blood_signature_npz = str(SIG)
    cfg.data.blood_aux_weight = float(aux_weight)
    cfg.data.blood_aux_permute = bool(permuted)
    return cfg


def fisher_z_mean(rs) -> float:
    a = np.asarray([r for r in rs if np.isfinite(r)], dtype=float)
    if a.size == 0:
        return float("nan")
    return float(np.tanh(np.arctanh(np.clip(a, -0.999999, 0.999999)).mean()))


def seeded(label: str) -> np.random.Generator:
    """A generator whose stream depends only on `label`, so a draw does not depend on run order."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big"))


def _mean_abs_r(P: np.ndarray, T: np.ndarray) -> float:
    """Mean absolute correlation over the components, refusing a degenerate one.

    A constant column makes `pearsonr` return NaN, and a NaN statistic silently reads as the MOST
    significant possible result: `(draws >= nan).sum()` is 0, so the add-one p lands on its floor,
    and `fisher_z_mean` drops the same NaN so it never appears in the aggregate. The fold would be
    counted as clearing its null while contributing nothing to the number beside it.
    """
    rs = [float(stats.pearsonr(P[:, k], T[:, k]).statistic) for k in range(P.shape[1])]
    if not all(np.isfinite(rs)):
        raise ValueError(f"a component correlation is not finite ({rs}); a constant predicted or "
                         f"target column cannot be scored and must not be counted as significant")
    return float(np.mean(np.abs(rs)))


def permutation_null(P: np.ndarray, T: np.ndarray, label: str) -> dict:
    """Price the mean absolute correlation against shuffled donor-to-prediction correspondence.

    Permuting the prediction rows destroys the donor correspondence and keeps everything else: the
    same eight predicted components with the same dependence among them, the same targets, the same
    n. That dependence is what a closed-form expectation at this n would ignore.
    """
    rng = seeded(label)
    obs = _mean_abs_r(P, T)
    draws = np.array([_mean_abs_r(P[rng.permutation(P.shape[0])], T) for _ in range(N_PERM)])
    sd = float(draws.std(ddof=1))
    return {
        "observed_mean_abs_r": round(obs, 4),
        "null_mean": round(float(draws.mean()), 4),
        "null_sd": round(sd, 4),
        "sd_above_null": round((obs - float(draws.mean())) / sd, 2) if sd > 0 else None,
        # Add-one p, so its floor is 1/(N_PERM+1) and a value there means no draw reached the
        # observed one rather than a smaller probability.
        "p_add_one": round((1 + int((draws >= obs).sum())) / (N_PERM + 1), 4),
        "n_perm": N_PERM,
    }


def score_fold(arm: str, seed: int, fold: int, device: str, which: str = "best",
               run_root: Path = RUN_ROOT,
               aux_weight: float = 0.1) -> tuple[dict, np.ndarray, np.ndarray]:
    """Held-out correlation between the head's prediction and the true signature, per component.

    Returns the scored row plus the raw prediction and target matrices, so the caller can keep them
    and no later question has to repeat the forward pass.
    """
    z = np.load(SIG, allow_pickle=True)
    ids = [str(v) for v in z["subject_ids"]]
    true_sig, has = z["signature"][fold], z["has_serum"][fold]
    row_of = {d: i for i, d in enumerate(ids)}

    cfg = build_cfg(fold, permuted=(arm == "control"), aux_weight=aux_weight)
    ckdir = Path(run_root) / arm / f"seed{seed}" / f"fold{fold}" / "checkpoints"
    ckpt = pick_max_r2_ckpt(ckdir) if which == "best" else ckdir / "last.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} is missing")
    model, _dm, val_batches = load_fold_model_and_val_batches(
        cfg, ckpt, SPLITS, fold, torch.device(device), to_float=True,
    )
    if model.blood_head is None:
        raise RuntimeError(f"{arm} seed{seed} fold{fold}: the module built no blood head, so the "
                           f"checkpoint's auxiliary weights were dropped and cannot be scored")

    preds, targets = [], []
    with torch.no_grad():
        for batch in val_batches:
            batch = move_batch_to_device(batch, torch.device(device))
            out = model(batch)
            p = model.blood_head(out["attended"]).float().cpu().numpy()
            for sid, row in zip(batch["subject_ids"], p):
                i = row_of.get(str(sid))
                # A held-out donor without a serum draw has no target. That is the sample, not a
                # defect: 253 of 516 donors carry a metabolome and the mask is what the loss used.
                if i is None or not bool(has[i]):
                    continue
                preds.append(row)
                targets.append(true_sig[i])

    P, T = np.asarray(preds, dtype=float), np.asarray(targets, dtype=float)
    if P.shape[0] < 10:
        raise RuntimeError(f"{arm} seed{seed} fold{fold}: only {P.shape[0]} held-out donors carry a "
                           f"signature; a per-component correlation is not estimable")
    per_component = [float(stats.pearsonr(P[:, k], T[:, k]).statistic) for k in range(P.shape[1])]
    # Variance explained against the held-out set's own mean.
    ss_res = float(((P - T) ** 2).sum())
    ss_tot = float(((T - T.mean(axis=0)) ** 2).sum())
    return {
        "n_heldout_with_serum": int(P.shape[0]),
        "per_component_r": [round(v, 4) for v in per_component],
        "mean_abs_r": round(float(np.mean(np.abs(per_component))), 4),
        "r2_against_target_mean": round(1.0 - ss_res / ss_tot, 4),
        # Chance is NOT zero here. `ss_tot` centres on the held-out set's own mean, so a head that
        # learned only the TRAINING mean scores about -(1 + n/n_train)/n, which is near -0.02 at
        # these donor counts. A small negative value is what a mean-predictor gives, not evidence of
        # anything worse, and the permutation null above is what the reading rests on.
        "r2_chance_for_a_training_mean_predictor": round(-1.0 / P.shape[0], 4),
        "null": permutation_null(P, T, f"{arm}|seed{seed}|fold{fold}"),
    }, P, T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT,
                    help="the directory holding <arm>/seed<S>/fold<F>; point it at a probe tree to "
                         "score a variant of the arms")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    ap.add_argument("--aux-weight", type=float, default=0.1,
                    help="the weight the runs were trained at, so the module rebuilds the same head")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best",
                    help="best selects on the MAIN task's val R2 and stops the head wherever that "
                         "peaked; last reads the end of the 20-epoch budget")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    # A `last` run must not overwrite the `best` artifact; the two answer different questions
    # and the comparison between them is the point.
    args.out = args.out.resolve()
    out = args.out if args.checkpoint == "best" else args.out.with_name(
        args.out.stem + "_last" + args.out.suffix)
    pred = PRED if args.checkpoint == "best" else PRED.with_name(
        PRED.stem + "_last" + PRED.suffix)

    report = {
        "question": "Did the auxiliary head learn a donor's serum signature from the encoder's "
                    "representation, on donors held out of that fold?",
        "why_it_decides_the_reading_of_a_transport_null": "a transport comparison that finds "
                    "nothing means one thing if the signature was learned and another if it was "
                    "never learned; nothing in the transport artifacts separates them",
        "both_arms_scored_against_the_TRUE_signature": "the control's head was trained on a "
                    "permutation of this target, so it can only learn the target's mean and should "
                    "read zero; scoring each arm against its own training target would compare "
                    "nothing",
        "within_fold": "the components are refitted per fold on that fold's training donors, so "
                       "they are not the same quantity across folds and are never pooled",
        "null": f"{N_PERM} draws permuting which donor carries which prediction, per fold, which "
                f"keeps the dependence among the eight predicted components that a closed-form "
                f"expectation at this n would ignore",
        "checkpoint": args.checkpoint,
        "arms": {},
    }
    saved: dict[str, np.ndarray] = {}
    for arm in ARMS:
        for seed in args.seeds:
            folds = {}
            for fold in args.folds:
                row, P, T = score_fold(arm, seed, fold, args.device, args.checkpoint,
                                       args.run_root, args.aux_weight)
                folds[f"fold{fold}"] = row
                saved[f"{arm}_seed{seed}_fold{fold}_pred"] = P
                saved[f"{arm}_seed{seed}_fold{fold}_true"] = T
                print(f"{arm} seed{seed} fold{fold}: {row}", flush=True)
            report["arms"][f"{arm}_seed{seed}"] = {
                "folds": folds,
                "mean_abs_r_fisherz": round(fisher_z_mean(
                    [f["mean_abs_r"] for f in folds.values()]), 4),
                "null_mean_abs_r_fisherz": round(fisher_z_mean(
                    [f["null"]["null_mean"] for f in folds.values()]), 4),
                "r2_mean_over_folds": round(float(np.mean(
                    [f["r2_against_target_mean"] for f in folds.values()])), 4),
                "folds_clearing_their_own_null_at_p05": sum(
                    f["null"]["p_add_one"] <= 0.05 for f in folds.values()),
            }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    np.savez(pred, **saved)
    def _rel(q: Path) -> str:
        try:
            return str(q.relative_to(_ROOT))
        except ValueError:
            return str(q)
    print(f"\n[WROTE] {_rel(out)}")
    print(f"[WROTE] {_rel(pred)}")


if __name__ == "__main__":
    main()
