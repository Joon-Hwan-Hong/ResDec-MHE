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

RUN_ROOT = _ROOT / "outputs/blood_aux"
OUT = _ROOT / "outputs/canonical/blood_aux_head_geometry.json"
SEEDS = (42, 21)
FOLDS = (0, 1, 2, 3, 4)
D_SUBJECT, D_SIGNATURE = 64, 8


def head_weights(arm: str, seed: int, fold: int) -> np.ndarray:
    ckpt = pick_max_r2_ckpt(RUN_ROOT / arm / f"seed{seed}" / f"fold{fold}" / "checkpoints")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    return state["blood_head.net.weight"].numpy().astype(np.float64)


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
            wb, wc = head_weights("blood", seed, fold), head_weights("control", seed, fold)
            rows.append({
                "seed": seed, "fold": fold,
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
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["fresh_initialisation_reference"], indent=1))
    for r in rows:
        print(f"seed{r['seed']} fold{r['fold']}: blood {r['blood_rms']:.5f} "
              f"({r['blood_rms_over_init']:.3f} of init), control {r['control_rms']:.5f} "
              f"({r['control_rms_over_init']:.3f}), cosine {r['cosine_blood_control']:+.4f}")
    print(json.dumps(report["summary"], indent=1))
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
