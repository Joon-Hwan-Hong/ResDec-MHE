"""The decline-resilience arm's accuracy across BOTH model seeds, from one matched producer.

WHY THIS EXISTS. EXP-363 quotes the arm at a Fisher-z Pearson of +0.2747 and a mean R2 of 0.0615,
both from seed 42 alone, because seed 42 was the only seed the arm had. A number that goes into a
manuscript sentence about this arm has to carry both seeds, the way the deployed target's own
prose does ("averaged over the two seeds that hold the same donor out in the same fold").

THE MATCHED PAIR IS THE LOCO PROVENANCE, NOT THE TRAINING LOGS. Seed 21 was trained without the
re-inference step that writes `val_predictions_best.npz`, so it has no per-donor best-epoch
predictions on disk and no `best_vs_tabpfn_summary.json`. Both seeds DO have a LOCO run, and
`run_loco_zero_out.py` loads each fold's best checkpoint through `pick_max_r2_ckpt` and records the
canonical per-fold R2 and Spearman it scores. That is the same instrument applied to both seeds in
the same shape, which is what makes them comparable; reading seed 42 from a training summary and
seed 21 from a LOCO run would compare two different re-inferences.

WHAT IS AGGREGATED AND HOW. Correlations combine through Fisher's z and are never averaged raw. R2
is averaged directly, which is what the arm's own record does. The count of positive fold-seed runs
is reported beside both, because directional consistency is the statistic a modest effect size in
this field is read on.

THE PEARSON STAYS A ONE-SEED NUMBER and is carried through from seed 42's training summary with its
source named, since seed 21 cannot produce it without a re-inference this does not run.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/score_decline_arm_two_seeds.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

ARM = _ROOT / "outputs/canonical/cogn_residual/panel_slope_cogn_global"
SEED_LOCO = {42: ARM / "interpretability/loco/loco_per_celltype.json",
             21: ARM / "interpretability/loco_seed21/loco_per_celltype.json"}
PEARSON_SOURCE = ARM / "p5_seed42/best_vs_tabpfn_summary.json"
OUT = _ROOT / "outputs/canonical/decline_arm_two_seed_score.json"


def fisher_z_mean(rs: list[float]) -> float:
    """Mean correlation through Fisher's z, the project's aggregation for correlations."""
    z = np.arctanh(np.clip(np.asarray(rs, dtype=float), -0.999999, 0.999999))
    return float(np.tanh(z.mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    seeds = {}
    for seed, path in SEED_LOCO.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run the LOCO for seed {seed} first")
        prov = json.loads(path.read_text())["provenance"]
        r2 = [float(x) for x in prov["canonical_5fold_r2"]]
        rho = [float(x) for x in prov["residual_canonical_5fold_spearman"]]
        seeds[seed] = {
            "per_fold_r2": [round(x, 4) for x in r2],
            "per_fold_spearman": [round(x, 4) for x in rho],
            "mean_r2": round(float(np.mean(r2)), 4),
            "fisher_z_spearman": round(fisher_z_mean(rho), 4),
            "n_folds_positive_r2": int(sum(x > 0 for x in r2)),
            "source": str(path.relative_to(_ROOT)),
        }

    all_r2 = [x for s in seeds.values() for x in s["per_fold_r2"]]
    all_rho = [x for s in seeds.values() for x in s["per_fold_spearman"]]

    pearson = None
    if PEARSON_SOURCE.exists():
        folds = json.loads(PEARSON_SOURCE.read_text())["per_fold"]
        pearson = {
            "fisher_z_pearson": round(fisher_z_mean([f["ours"]["pearson_r"] for f in folds]), 4),
            "per_fold": [round(float(f["ours"]["pearson_r"]), 4) for f in folds],
            "seeds": 1,
            "why_one_seed": "seed 21 was trained without the re-inference that writes per-donor "
                            "best-epoch predictions, so it has no summary to read a Pearson from",
            "source": str(PEARSON_SOURCE.relative_to(_ROOT)),
        }

    report = {
        "arm": "panel_slope_cogn_global, the decline-resilience target: each donor's own slope of "
               "cogn_global over dated visits, residualised on the same fifteen pathology columns "
               "as the deployed target",
        "cohort": "the 468 donors with at least three dated visits, on splits that preserve every "
                  "retained donor's fold; n = 468 belongs beside every number here",
        "instrument": "both seeds read from run_loco_zero_out.py's canonical scoring, which loads "
                      "each fold's best checkpoint via pick_max_r2_ckpt; the same re-inference on "
                      "both seeds is what makes them comparable",
        "per_seed": seeds,
        "two_seed": {
            "n_fold_seed_runs": len(all_r2),
            "n_positive_r2": int(sum(x > 0 for x in all_r2)),
            "n_positive_spearman": int(sum(x > 0 for x in all_rho)),
            "mean_r2": round(float(np.mean(all_r2)), 4),
            "fisher_z_spearman": round(fisher_z_mean(all_rho), 4),
            "r2_range": [round(min(all_r2), 4), round(max(all_r2), 4)],
        },
        "pearson_one_seed": pearson,
        "read_it_as_biology": "an R2 of this size is a non-event on a machine-learning benchmark "
                              "and a result in this field: the quantity predicted is the rate a "
                              "person's cognition fell, from post-mortem tissue, after removing "
                              "fifteen pathology axes. Lead with the effect size and the "
                              "directional consistency, with the permutation null as context.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for seed, s in seeds.items():
        print(f"seed {seed}: R2 {s['per_fold_r2']} mean {s['mean_r2']:+.4f} | "
              f"Spearman Fisher-z {s['fisher_z_spearman']:+.4f} | "
              f"{s['n_folds_positive_r2']}/5 folds positive")
    t = report["two_seed"]
    print(f"\nBOTH SEEDS: {t['n_positive_r2']} of {t['n_fold_seed_runs']} fold-seed runs positive, "
          f"mean R2 {t['mean_r2']:+.4f} (range {t['r2_range'][0]:+.4f} to {t['r2_range'][1]:+.4f}), "
          f"Fisher-z Spearman {t['fisher_z_spearman']:+.4f}")
    if pearson:
        print(f"Pearson {pearson['fisher_z_pearson']:+.4f}, SEED 42 ONLY ({pearson['why_one_seed']})")
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
