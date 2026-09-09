"""Ask how far the auxiliary head moved during training, and how far the two arms moved apart.

WHY THIS EXISTS. The held-out readout finds the auxiliary head reading the true serum signature at
chance in both arms. That has two mechanisms and they call for different next steps: the head learned
a mapping that does not generalise, or the head barely trained at all. The weights say which.

TWO MEASUREMENTS, BOTH FROM THE CHECKPOINTS AND NEITHER NEEDING A FORWARD PASS.

  * SCALE AGAINST A FRESH INITIALISATION. `nn.Linear` initialises uniform on plus and minus
    1/sqrt(fan_in), so a head at that scale has not been pulled anywhere by its loss. The reference
    is measured from freshly constructed heads rather than taken from the formula, so it reflects
    the constructor this code actually calls.
  * ANGLE BETWEEN THE ARMS. Both arms are seeded identically and build the head at the same point in
    `__init__`, so they START from the same weights and differ only through their targets, one true
    and one permuted. The cosine between the trained pair is how far the true serum signature pulled
    the head away from where a permuted one pulled it.

THE HEAD IS IN THE OPTIMIZER, checked rather than assumed: `configure_optimizers` passes
`self.parameters()`, so every registered submodule receives updates. A head that had been left out
would show cosine exactly 1 between the arms, since they would both still hold their shared
initialisation.

  * DISTANCE FROM THE ACTUAL INITIALISATION, reconstructed rather than approximated. The trainer
    calls `seed_everything(seed)` before building the module, so rebuilding it under the same seed
    and config reproduces the weights the run started from. The reconstruction is self-checking: a
    wrong one would put the two arms at unrelated distances from it, where the true one puts them at
    nearly the same distance, because they differ only in their target.

WHY THE ANGLE BETWEEN THE ARMS MATTERS MORE THAN EITHER DISTANCE. Both arms moved, and they moved
TOGETHER: each sits further from its initialisation than the two sit from each other. A target drives
a head somewhere particular, so two heads trained on a true signature and a shuffled one should
diverge. Converging instead is what learning the target's MEAN looks like, which is the same
destination for both, and it says gradient descent found nothing in the representation it preferred
over that mean.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/blood_aux_head_geometry.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from src.training.blood_auxiliary import BloodAuxiliaryHead  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402

SIG = _ROOT / "outputs/canonical/serum_signature_per_fold.npz"

RUN_ROOT = _ROOT / "outputs/blood_aux"
OUT = _ROOT / "outputs/canonical/blood_aux_head_geometry.json"
SEEDS = (42, 21)
FOLDS = (0, 1, 2, 3, 4)
D_SUBJECT, D_SIGNATURE = 64, 8


def head_weights(arm: str, seed: int, fold: int) -> tuple[np.ndarray, int]:
    """The head weights and the EPOCH they were saved at.

    The epoch matters and is reported per row: `pick_max_r2_ckpt` selects on the MAIN task's val R2,
    which is unrelated to the auxiliary head, so the two arms of one fold can be read at different
    points in their training and one run's head sits at epoch 0. Averaging across rows without the
    epoch beside them hides that.
    """
    ckpt = pick_max_r2_ckpt(RUN_ROOT / arm / f"seed{seed}" / f"fold{fold}" / "checkpoints")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    return blob["state_dict"]["blood_head.net.weight"].numpy().astype(np.float64), int(blob["epoch"])


def seeded_init(seed: int, fold: int) -> np.ndarray:
    """The head weights the run of this seed and fold actually started from.

    `train.py` calls `pl.seed_everything(seed)` before constructing the module, and the head is
    built at a fixed point inside `__init__`, so rebuilding under the same seed and config
    reproduces the initial weights exactly. Both arms share this, since they differ only in their
    target.
    """
    import lightning.pytorch as pl
    from omegaconf import OmegaConf

    from src.training.resdec_lightning_module import ResDecLightningModule

    cfg = OmegaConf.merge(OmegaConf.load(str(_ROOT / "configs/default.yaml")),
                          OmegaConf.load(str(_ROOT / "configs/resdec_mhe/canonical.yaml")))
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    cfg.data.metadata_path = str(_ROOT / "data/metadata_ROSMAP")
    cfg.data.precomputed_dir = str(_ROOT / "data/precomputed")
    cfg.data.blood_signature_npz = str(SIG)
    cfg.data.blood_aux_weight = 0.1
    cfg.data.blood_aux_permute = False
    pl.seed_everything(int(seed), workers=True)
    return ResDecLightningModule(cfg).blood_head.net.weight.detach().numpy().astype(np.float64)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def init_scale(n: int = 200) -> dict:
    """The weight scale a freshly constructed head carries, measured not assumed."""
    rms = [float(np.sqrt((BloodAuxiliaryHead(D_SUBJECT, D_SIGNATURE).net.weight
                          .detach().numpy() ** 2).mean())) for _ in range(n)]
    return {"mean_rms": round(float(np.mean(rms)), 5), "sd_rms": round(float(np.std(rms)), 5),
            "n_draws": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    ref = init_scale()
    rows = []
    for seed in SEEDS:
        for fold in FOLDS:
            (wb, eb), (wc, ec) = head_weights("blood", seed, fold), head_weights("control", seed, fold)
            w0 = seeded_init(seed, fold)
            n0 = np.linalg.norm(w0)
            # The reconstruction is checked, not asserted in prose. A desynchronised RNG stream, from
            # a changed head type or a submodule built before the blood head, would leave the trained
            # weights unrelated to `w0` and would make every conclusion below trivially true.
            for name, w in (("blood", wb), ("control", wc)):
                if cos(w, w0) < 0.5:
                    raise RuntimeError(
                        f"{name} seed{seed} fold{fold} sits at cosine {cos(w, w0):+.4f} from the "
                        f"reconstructed initialisation; a trained head cannot be near-orthogonal to "
                        f"its own start, so the reconstruction has desynchronised from the trainer")
            rows.append({
                "seed": seed, "fold": fold,
                "blood_epoch": eb, "control_epoch": ec,
                "same_epoch": eb == ec,
                # Against the run's OWN initialisation, not a population mean: the reference's own
                # spread over fresh draws is 1.8 percent, which is most of the between-seed pattern
                # a population denominator shows.
                "blood_rms_over_own_init": round(float(np.sqrt((wb ** 2).mean())
                                                       / np.sqrt((w0 ** 2).mean())), 4),
                "control_rms_over_own_init": round(float(np.sqrt((wc ** 2).mean())
                                                         / np.sqrt((w0 ** 2).mean())), 4),
                "blood_drift_from_init": round(float(np.linalg.norm(wb - w0) / n0), 4),
                "control_drift_from_init": round(float(np.linalg.norm(wc - w0) / n0), 4),
                "cosine_blood_init": round(cos(wb, w0), 4),
                "cosine_control_init": round(cos(wc, w0), 4),
                "blood_rms": round(float(np.sqrt((wb ** 2).mean())), 5),
                "control_rms": round(float(np.sqrt((wc ** 2).mean())), 5),
                "blood_rms_over_init": round(float(np.sqrt((wb ** 2).mean())) / ref["mean_rms"], 4),
                "control_rms_over_init": round(
                    float(np.sqrt((wc ** 2).mean())) / ref["mean_rms"], 4),
                "cosine_blood_control": round(float(
                    (wb * wc).sum() / (np.linalg.norm(wb) * np.linalg.norm(wc))), 4),
            })

    report = {
        "question": "Did the auxiliary blood head move during training, and did the true signature "
                    "pull it anywhere the permuted one did not?",
        "why_it_matters": "the held-out readout finds both arms at chance; a head still at its "
                          "initialisation scale says the auxiliary task barely trained, which is a "
                          "different finding from a task that trained and did not generalise",
        "the_two_arms_start_identical": "both are seeded the same and construct the head at the "
                                        "same point in __init__, so the cosine between the trained "
                                        "pair is what the true signature added over the permuted one",
        "head_is_in_the_optimizer": "configure_optimizers passes self.parameters(), so a cosine of "
                                    "exactly 1 would be the signature of a head receiving no updates",
        "fresh_initialisation_reference": ref,
        "per_run": rows,
        "summary": {
            "blood_rms_over_init_mean": round(
                float(np.mean([r["blood_rms_over_init"] for r in rows])), 4),
            "control_rms_over_init_mean": round(
                float(np.mean([r["control_rms_over_init"] for r in rows])), 4),
            "cosine_blood_control_min": round(
                float(min(r["cosine_blood_control"] for r in rows)), 4),
            "cosine_blood_control_mean": round(
                float(np.mean([r["cosine_blood_control"] for r in rows])), 4),
            "blood_drift_from_init_mean": round(
                float(np.mean([r["blood_drift_from_init"] for r in rows])), 4),
            "control_drift_from_init_mean": round(
                float(np.mean([r["control_drift_from_init"] for r in rows])), 4),
            "cosine_to_init_mean": round(float(np.mean(
                [r["cosine_blood_init"] for r in rows] + [r["cosine_control_init"] for r in rows])), 4),
            "blood_rms_over_own_init_mean": round(
                float(np.mean([r["blood_rms_over_own_init"] for r in rows])), 4),
            # Reported as a count over rows, not as a comparison of two means. The means differ by
            # 0.0056, which a single row can move, and three of ten rows go the other way.
            "rows_where_the_arms_are_closer_to_each_other_than_to_their_start": sum(
                r["cosine_blood_control"] > max(r["cosine_blood_init"], r["cosine_control_init"])
                for r in rows),
            "rows": len(rows),
            "rows_where_the_two_arms_were_read_at_the_same_epoch": sum(r["same_epoch"] for r in rows),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["fresh_initialisation_reference"], indent=1))
    for r in rows:
        print(f"seed{r['seed']} fold{r['fold']} ep {r['blood_epoch']}/{r['control_epoch']}: "
              f"drift blood {r['blood_drift_from_init']:.4f} "
              f"control {r['control_drift_from_init']:.4f} | cos-to-init "
              f"{r['cosine_blood_init']:+.4f}/{r['cosine_control_init']:+.4f} | "
              f"cos(blood,control) {r['cosine_blood_control']:+.4f}")
    print(json.dumps(report["summary"], indent=1))
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
