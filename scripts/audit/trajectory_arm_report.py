"""Read the trajectory arm: epoch selection under two rules, then both outputs against their arms.

WHY TWO SELECTION RULES AND NOT ONE. The arm runs with no early stopping and every epoch saved, so
which epoch is "the" epoch is a post-hoc reading rather than a decision made during training. Two
rules are named in advance and both are reported:

  * ``within_donor_r2``, the metric that is a function of the RATE output alone;
  * ``pearson_rate``, the rate output's correlation with the deployed decline target.

They can pick different epochs and that is not a problem to resolve. The rate residual's sd is
0.1505, an order of magnitude below the level target's, and this project has already measured an R2
on that scale swinging from +0.03 to -0.29 inside one run while the correlation held at 0.23 and the
Spearman at 0.27; the decline arm's own config header says the metric stays comparable while the
optimisation is not guaranteed to be, and the rule from that episode is to quote the correlation on
this scale. The instrument check agrees independently: ``pearson_rate`` had the smallest
step-to-span ratio of the five candidates, 0.196 against 0.281 to 0.320. **A disagreement between
the two rules is therefore a finding about the target's scale.**

WHAT IS COMPARED, AND EACH COMPARATOR IS READ FROM ITS OWN ARTIFACT RATHER THAN TYPED IN HERE.

  * the LEVEL output against the deployed level arm, per fold, on the same folds and the same
    donors, from ``copath_all/p5_seed42/best_vs_tabpfn_summary.json``;
  * the RATE output against the deployed decline arm's two-seed figures, from
    ``decline_arm_two_seed_score.json``, on ITS OWN 468 donors, whose count travels with the number;
  * the WITHIN-DONOR reading with all four reference values beside it.

SCORING IS WITHIN FOLD. Both pathology designs are refit per fold, so a donor's target carries a
fold-specific level and a fold-specific rate; pooling across folds over a per-fold-refit target has
already inverted an arm's sign in this project. Correlations are aggregated by Fisher z, which is
what the sibling producers do.

RUN, after training and after re-inference at each rule's epoch:
    ./py scripts/audit/trajectory_arm_report.py --arm <arm_root> --rule within_donor_r2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.training.trajectory_loss import within_donor_r2

_ROOT = Path(__file__).resolve().parents[2]

DEPLOYED_LEVEL = _ROOT / "outputs/canonical/cogn_residual/copath_all/p5_seed42/best_vs_tabpfn_summary.json"
DECLINE_TWO_SEED = _ROOT / "outputs/canonical/decline_arm_two_seed_score.json"

RULES = {
    "within_donor_r2": "val/r2_within_donor",
    "pearson_rate": "val/pearson_rate",
}

# Measured on the 3,952 visits of the 493 donors with two or more dated visits. Every within-donor
# value is read against these and never against 1.0.
REFERENCE_POINTS = {
    "per_donor_line_fitted_on_the_donors_own_outcome": 0.5324,
    "cohort_constant_rate_ORACLE_fitted_in_sample_on_all_donors": 0.0913,
    "cohort_constant_rate_fitted_OUT_OF_FOLD_the_matched_bar": 0.0777,
    "a_zero_rate_for_every_donor": 0.0,
    "per_donor_line_fitted_after_permuting_that_donors_lags": -0.1015,
}


def pick_epochs(arm_root: Path, n_folds: int) -> dict:
    """Per fold, the epoch each named rule picks and what every metric reads there.

    ONLY EPOCHS THAT HAVE A CHECKPOINT ARE CANDIDATES, and the one this excludes is not an epoch.
    `train.py` calls `trainer.validate()` after `fit`, which logs a further validation row at
    `current_epoch = max_epochs`. That row re-reads the SAME final weights as the last training
    epoch: measured across five folds the two agree to about 1e-4, which is bf16 nondeterminism in
    the encoder forward and not a different model. It has no checkpoint, because none was ever
    saved for it. Selecting it would name a "best epoch" that is a second measurement of another
    epoch's weights and would then fail to load.
    """
    out: dict[str, dict] = {}
    for rule, column in RULES.items():
        per_fold = []
        for f in range(n_folds):
            fold_dir = arm_root / f"fold{f}"
            csv = fold_dir / "csv_logs" / "metrics.csv"
            df = pd.read_csv(csv)
            if column not in df.columns:
                raise KeyError(f"{csv} has no {column}; columns are {sorted(df.columns)}")
            g = df.groupby("epoch")[list({*RULES.values(), "val/r2"} & set(df.columns))].max()
            have = {int(q.stem.split("-")[1]) for q in (fold_dir / "checkpoints").glob("epoch-*.ckpt")}
            if not have:
                raise FileNotFoundError(
                    f"{fold_dir/'checkpoints'} holds no epoch-*.ckpt, so no epoch can be selected. "
                    "The run needs --save-every-epoch for a post-hoc selection to be possible."
                )
            g = g.loc[[e for e in g.index if int(e) in have]]
            ep = int(g[column].idxmax())
            row = {"fold": f, "epoch": ep,
                   "ckpt": str(fold_dir / "checkpoints" / f"epoch-{ep}.ckpt")}
            row.update({k.replace("val/", ""): round(float(g.loc[ep, k]), 4) for k in g.columns})
            per_fold.append(row)
        out[rule] = {"column": column, "per_fold": per_fold,
                     "epochs": [r["epoch"] for r in per_fold]}
    a, b = (out[r]["epochs"] for r in RULES)
    out["the_two_rules_pick_the_same_epoch_in"] = (
        f"{sum(1 for x, y in zip(a, b) if x == y)} of {len(a)} folds"
    )
    out["how_to_read_a_disagreement"] = (
        "a finding about the target's scale, not a problem to resolve: the rate residual's sd is "
        "0.1505 and an R2 on that scale has been measured swinging while its correlation held"
    )
    return out


def _fisher_z(rs: list[float]) -> float:
    rs = [r for r in rs if np.isfinite(r)]
    if not rs:
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999)))))


def score(arm_root: Path, visit_cache: Path, n_folds: int, npz_name: str) -> dict:
    """Both outputs, per fold, against their own comparators."""
    deployed = {r["fold"]: r["ours"] for r in json.loads(DEPLOYED_LEVEL.read_text())["per_fold"]}
    decline = json.loads(DECLINE_TWO_SEED.read_text())

    per_fold = []
    for f in range(n_folds):
        z = np.load(arm_root / f"fold{f}" / npz_name, allow_pickle=True)
        ids = [str(s) for s in z["subject_ids"]]
        level, rate = z["predictions"].astype(float), z["rate"].astype(float)
        target = z["targets"].astype(float)

        cache = np.load(visit_cache / f"trajectory_target_fold{f}.npz", allow_pickle=True)
        if bool(cache["lags_permuted_within_donor"]):
            raise ValueError(f"{visit_cache} is a lag-permuted cache; score against the real one")
        c_ids = [str(s) for s in cache["subject_ids"]]
        pos = {s: i for i, s in enumerate(c_ids)}
        off, lag_all, tgt_all = cache["visit_offsets"], cache["visit_lag"], cache["visit_target"]
        rate_target = cache["rate_target"].astype(float)

        v_max = max(int(off[pos[s] + 1] - off[pos[s]]) for s in ids)
        L = torch.zeros(len(ids), v_max)
        T = torch.zeros(len(ids), v_max)
        M = torch.zeros(len(ids), v_max, dtype=torch.bool)
        for i, s in enumerate(ids):
            lo, hi = int(off[pos[s]]), int(off[pos[s] + 1])
            k = hi - lo
            L[i, :k] = torch.as_tensor(lag_all[lo:hi])
            T[i, :k] = torch.as_tensor(tgt_all[lo:hi])
            M[i, :k] = True

        # LEVEL, against the deployed arm's own fold value.
        ss_res = float(((target - level) ** 2).sum())
        ss_tot = float(((target - target.mean()) ** 2).sum())
        lvl_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        lvl_r = float(np.corrcoef(level, target)[0, 1]) if level.std() > 0 else float("nan")

        # RATE, against the deployed decline target, on the donors that target is defined for.
        y = np.array([rate_target[pos[s]] for s in ids], dtype=float)
        ok = np.isfinite(y) & np.isfinite(rate)
        rate_r = (float(np.corrcoef(rate[ok], y[ok])[0, 1])
                  if int(ok.sum()) >= 5 and y[ok].std() > 0 and rate[ok].std() > 0
                  else float("nan"))
        from scipy.stats import spearmanr
        rate_rho = (float(spearmanr(rate[ok], y[ok]).correlation)
                    if int(ok.sum()) >= 5 else float("nan"))
        rate_r2 = (float(1.0 - ((y[ok] - rate[ok]) ** 2).sum()
                         / ((y[ok] - y[ok].mean()) ** 2).sum())
                   if int(ok.sum()) >= 5 and y[ok].std() > 0 else float("nan"))

        per_fold.append({
            "fold": f, "n_donors": len(ids),
            "level": {"r2": round(lvl_r2, 4), "pearson": round(lvl_r, 4),
                      "deployed_arm_r2": round(float(deployed[f]["r2"]), 4),
                      "deployed_arm_pearson": round(float(deployed[f]["pearson_r"]), 4)},
            "rate": {"n_donors_with_a_rate_target": int(ok.sum()),
                     "pearson": round(rate_r, 4), "spearman": round(rate_rho, 4),
                     "r2": round(rate_r2, 4)},
            "within_donor_r2": round(within_donor_r2(
                torch.as_tensor(level).float(), torch.as_tensor(rate).float(), L, T, M), 4),
        })

    return {
        "per_fold": per_fold,
        "level": {
            "fold_mean_r2": round(float(np.mean([r["level"]["r2"] for r in per_fold])), 4),
            "fisher_z_pearson": round(_fisher_z([r["level"]["pearson"] for r in per_fold]), 4),
            "deployed_arm_fold_mean_r2": round(
                float(np.mean([r["level"]["deployed_arm_r2"] for r in per_fold])), 4),
            "deployed_arm_fisher_z_pearson": round(
                _fisher_z([r["level"]["deployed_arm_pearson"] for r in per_fold]), 4),
            "comparator": str(DEPLOYED_LEVEL.relative_to(_ROOT)),
        },
        "rate": {
            "fold_mean_r2": round(float(np.mean([r["rate"]["r2"] for r in per_fold])), 4),
            "fisher_z_pearson": round(_fisher_z([r["rate"]["pearson"] for r in per_fold]), 4),
            "fisher_z_spearman": round(_fisher_z([r["rate"]["spearman"] for r in per_fold]), 4),
            "folds_with_a_positive_pearson":
                f"{sum(1 for r in per_fold if r['rate']['pearson'] > 0)} of {len(per_fold)}",
            "n_donors_with_a_rate_target":
                sum(r["rate"]["n_donors_with_a_rate_target"] for r in per_fold),
            "decline_arm_two_seed": decline["two_seed"],
            "decline_arm_pearson_seed42_only": decline["pearson_one_seed"]["fisher_z_pearson"],
            "decline_arm_cohort": decline["cohort"],
        },
        "within_donor": {
            "fold_mean": round(float(np.mean([r["within_donor_r2"] for r in per_fold])), 4),
            "per_fold": [r["within_donor_r2"] for r in per_fold],
            "reference_points": REFERENCE_POINTS,
            "how_to_read_it": "against the reference points, never against 1.0. A single cohort-wide "
                              "rate using nothing about any donor reaches +0.0913 fitted IN SAMPLE "
                              "on all of them and +0.0777 fitted out of fold, and an arm scored as "
                              "a fold-mean of out-of-fold values is comparable only with the "
                              "second (EXP-394).",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", type=Path, required=True)
    ap.add_argument("--visit-cache", type=Path, required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--rule", choices=sorted(RULES), default=None,
                    help="Score the predictions re-inferred under this rule. Omit to only report "
                         "which epoch each rule picks, which needs no re-inference.")
    ap.add_argument("--npz-name", default=None,
                    help="Prediction file inside each fold dir. Defaults to "
                         "val_predictions_{rule}.npz.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    report: dict = {"arm": str(args.arm), "epoch_selection": pick_epochs(args.arm, args.n_folds)}
    if args.rule:
        name = args.npz_name or f"val_predictions_{args.rule}.npz"
        report["selection_rule"] = args.rule
        report["scored"] = score(args.arm, args.visit_cache, args.n_folds, name)

    print(json.dumps(report, indent=1))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[WROTE] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
