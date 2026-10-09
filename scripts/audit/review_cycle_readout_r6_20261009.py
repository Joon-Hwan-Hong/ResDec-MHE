"""R6: donor-level intervals for the Fig. 4B blood-encoder excess over its outcome-shuffled control.

Claim served: manuscript [50], excess 0.3612 [0.2540, 0.4806] on raw cognition and 0.0603
[-0.0089, 0.1296] on pathology-adjusted cognitive level. Those intervals come from
`scripts/resdec_mhe/resilience_ops/blood_encoder_vs_null.py`, which resamples only the five
per-fold excesses (4,000 draws, seed 20260912), so they carry fold-to-fold variation and none of
the donor sampling inside a fold.

What is read (no training, no forward pass): every run's saved validation predictions,
`val_predictions_final.npz`, for the arm and its outcome-shuffled control, four initialization seeds
(21, 42, 67, 2000) on the same five donor folds (272 donors), for both targets:
  raw cognition      arm outputs/canonical/blood_encoder            control .../blood_encoder_cogn_perm
  adjusted level     arm outputs/canonical/blood_encoder_residual   control .../blood_encoder_residual_perm
Each file's own target vector is used: the control's validation targets are the shuffled labels it
was trained and scored on, exactly as its stored val/spearman_rho.

Reproduction gates (asserted): every run's Spearman equals its summary.json val/spearman_rho; the
per-fold excesses, arm and control means and the stored fold-bootstrap interval reproduce.

Estimand (unchanged from the stored one): excess = mean over the 5 folds of [mean over the 4 runs
of (Spearman(arm prediction, target) - Spearman(control prediction, control target))].

Interval, fold-and-donor cluster bootstrap, 2,000 draws, seed 20261009: draw 5 folds with
replacement; inside each drawn fold draw its donors with replacement; on those donor indices
recompute every run's arm and control Spearman, so all four runs and both members of each pair
see the same resampled donors; average over runs, then over the drawn folds. Runs are technical
reruns on the same donors, so they are averaged and never resampled as independent units.
The primary keeps the stored per-run statistic (mean of per-run Spearmans). A secondary reading
averages the four runs' predictions per donor first and takes one Spearman per fold; its point
estimate differs from the stored one and is labelled as such. A donor-only component (folds fixed,
donors resampled within fold) shows how much of the width is donor sampling.

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
         scripts/audit/review_cycle_readout_r6_20261009.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
CANON = ROOT / "outputs/canonical"
OUT_DIR = CANON / "review_cycle_20261009/readouts"
OUT_JSON = OUT_DIR / "r6_fig4b_donor_intervals.json"
STORED_PRODUCER = ROOT / "scripts/resdec_mhe/resilience_ops/blood_encoder_vs_null.py"
TARGETS = {
    "raw_cognition": {"arm": "blood_encoder", "control": "blood_encoder_cogn_perm",
                      "stored": "blood_encoder_residual/arm_vs_null_cogn.json"},
    "pathology_adjusted_level": {"arm": "blood_encoder_residual",
                                 "control": "blood_encoder_residual_perm",
                                 "stored": "blood_encoder_residual/arm_vs_null.json"},
}
SEEDS = (21, 42, 67, 2000)
FOLDS = (0, 1, 2, 3, 4)
B, SEED = 2000, 20261009
STORED_B, STORED_SEED = 4000, 20260912


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return str(Path(p).relative_to(ROOT))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def ci(v: np.ndarray) -> dict:
    ok = np.isfinite(v)
    return {"ci95": [float(np.quantile(v[ok], 0.025)), float(np.quantile(v[ok], 0.975))],
            "n_draws_finite": int(ok.sum()), "n_draws": int(v.size)}


def load(target: str, inputs: dict) -> dict:
    spec = TARGETS[target]
    data = {}
    for f in FOLDS:
        runs = {"arm": [], "control": []}
        ids = y_arm = y_ctl = None
        for role in ("arm", "control"):
            for s in SEEDS:
                d = CANON / spec[role] / f"fold{f}_seed{s}" / f"fold{f}"
                npz, summ = d / "val_predictions_final.npz", d / "summary.json"
                inputs[rel(npz)] = sha(npz)
                z = np.load(npz, allow_pickle=True)
                stored = json.loads(summ.read_text())["val_results"][0]["val/spearman_rho"]
                sid = z["subject_ids"].astype(str)
                yt = np.asarray(z["targets"], float)
                pr = np.asarray(z["predictions"], float)
                r = spearman(pr, yt)
                if abs(r - stored) > 1e-5:
                    raise RuntimeError(f"{target} {role} fold {f} seed {s}: Spearman {r} != stored {stored}")
                if ids is None:
                    ids = sid
                elif not (sid == ids).all():
                    raise RuntimeError(f"{target} fold {f}: donor order differs across runs/roles")
                if role == "arm":
                    if y_arm is None:
                        y_arm = yt
                    elif not np.allclose(yt, y_arm):
                        raise RuntimeError(f"{target} fold {f}: arm targets differ across seeds")
                else:
                    if y_ctl is None:
                        y_ctl = yt
                    elif not np.allclose(yt, y_ctl):
                        raise RuntimeError(f"{target} fold {f}: control targets differ across seeds")
                runs[role].append(pr)
        data[f] = {"ids": ids, "y_arm": y_arm, "y_ctl": y_ctl,
                   "arm": np.stack(runs["arm"]), "control": np.stack(runs["control"])}
    return data


def fold_excess(d: dict, i: np.ndarray) -> float:
    """Mean over runs of arm-minus-control Spearman on donor indices i (stored statistic)."""
    ya, yc = d["y_arm"][i], d["y_ctl"][i]
    return float(np.mean([spearman(d["arm"][k][i], ya) - spearman(d["control"][k][i], yc)
                          for k in range(len(SEEDS))]))


def fold_excess_avgpred(d: dict, i: np.ndarray) -> float:
    """Secondary: Spearman of the four-run mean prediction, arm minus control."""
    return (spearman(d["arm"][:, i].mean(0), d["y_arm"][i])
            - spearman(d["control"][:, i].mean(0), d["y_ctl"][i]))


def analyse(target: str, inputs: dict) -> dict:
    stored_path = CANON / TARGETS[target]["stored"]
    inputs[rel(stored_path)] = sha(stored_path)
    stored = json.loads(stored_path.read_text())
    data = load(target, inputs)

    full = {f: np.arange(len(data[f]["ids"])) for f in FOLDS}
    per_fold = {f: fold_excess(data[f], full[f]) for f in FOLDS}
    per_fold_avg = {f: fold_excess_avgpred(data[f], full[f]) for f in FOLDS}
    run_by_fold = {f"fold{f}_seed{s}": {
        "arm": spearman(data[f]["arm"][k], data[f]["y_arm"]),
        "control": spearman(data[f]["control"][k], data[f]["y_ctl"])}
        for f in FOLDS for k, s in enumerate(SEEDS)}
    for v in run_by_fold.values():
        v["excess"] = v["arm"] - v["control"]
    point = float(np.mean(list(per_fold.values())))
    arm_mean = float(np.mean([v["arm"] for v in run_by_fold.values()]))
    ctl_mean = float(np.mean([v["control"] for v in run_by_fold.values()]))

    # gate: stored point values
    for f in FOLDS:
        if abs(per_fold[f] - stored["per_fold_difference"][str(f)]) > 1e-5:
            raise RuntimeError(f"{target} fold {f}: excess {per_fold[f]} != stored")
    for k, mine in (("paired_difference", point), ("arm_mean", arm_mean), ("null_mean", ctl_mean)):
        if abs(mine - stored[k]) > 1e-5:
            raise RuntimeError(f"{target} {k}: {mine} != stored {stored[k]}")
    # gate: stored fold-only interval, the producer's own resampling
    pf = np.array([stored["per_fold_difference"][str(f)] for f in FOLDS])
    rs = np.random.default_rng(STORED_SEED)
    draws = np.array([np.mean(rs.choice(pf, size=len(pf), replace=True)) for _ in range(STORED_B)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    if abs(lo - stored["interval"][0]) > 1e-9 or abs(hi - stored["interval"][1]) > 1e-9:
        raise RuntimeError(f"{target}: stored fold-bootstrap interval not reproduced ({lo}, {hi})")

    rng = np.random.default_rng(SEED)
    b_cluster, b_cluster_avg, b_donor = np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        fsel = rng.choice(len(FOLDS), size=len(FOLDS), replace=True)
        vals, vals_avg = [], []
        for f in fsel:
            n = len(data[f]["ids"])
            i = rng.integers(0, n, n)
            vals.append(fold_excess(data[f], i))
            vals_avg.append(fold_excess_avgpred(data[f], i))
        b_cluster[b], b_cluster_avg[b] = np.mean(vals), np.mean(vals_avg)
    rng_d = np.random.default_rng(SEED + 1)
    for b in range(B):
        b_donor[b] = np.mean([fold_excess(data[f], rng_d.integers(0, len(data[f]["ids"]),
                                                                  len(data[f]["ids"])))
                              for f in FOLDS])
    n_per_fold = {str(f): int(len(data[f]["ids"])) for f in FOLDS}
    return {
        "arm_dir": f"outputs/canonical/{TARGETS[target]['arm']}",
        "control_dir": f"outputs/canonical/{TARGETS[target]['control']}",
        "n_donors": int(sum(n_per_fold.values())), "n_per_fold": n_per_fold,
        "n_runs": len(SEEDS), "seeds": list(SEEDS),
        "arm_mean_spearman": arm_mean, "control_mean_spearman": ctl_mean,
        "excess": point,
        "per_fold_excess": {str(f): v for f, v in per_fold.items()},
        "folds_excess_positive": int(sum(v > 0 for v in per_fold.values())),
        "run_by_fold": run_by_fold,
        "stored": {"artifact": rel(stored_path), "paired_difference": stored["paired_difference"],
                   "interval_fold_bootstrap": stored["interval"],
                   "construction": f"{rel(STORED_PRODUCER)}: the five per-fold excesses (each the "
                                   f"mean over the four runs) resampled with replacement, "
                                   f"{STORED_B} draws, seed {STORED_SEED}, percentile 2.5/97.5",
                   "reproduced": True},
        "fold_and_donor_cluster_bootstrap": {**ci(b_cluster), "seed": SEED, "resamples": B,
                                             "se": float(np.nanstd(b_cluster, ddof=1)),
                                             "share_of_draws_above_zero": float(np.mean(b_cluster > 0))},
        "donor_only_bootstrap_folds_fixed": {**ci(b_donor), "seed": SEED + 1, "resamples": B,
                                             "se": float(np.nanstd(b_donor, ddof=1))},
        "fold_only_bootstrap_stored_se": float(np.std(draws, ddof=1)),
        "secondary_run_averaged_prediction": {
            "excess": float(np.mean(list(per_fold_avg.values()))),
            "per_fold_excess": {str(f): float(v) for f, v in per_fold_avg.items()},
            "fold_and_donor_cluster_bootstrap": ci(b_cluster_avg),
            "note": "Spearman of the per-donor mean of the four runs' predictions; a different "
                    "statistic from the stored mean of per-run Spearmans, so its point estimate "
                    "differs and it does not replace the reported value"},
    }


def main() -> None:
    inputs: dict[str, str] = {STORED_PRODUCER.relative_to(ROOT).as_posix(): sha(STORED_PRODUCER)}
    res = {"readout": "R6 Fig. 4B donor-level intervals",
           "claim_served": "[50] excess 0.3612 [0.2540, 0.4806] raw cognition; 0.0603 "
                           "[-0.0089, 0.1296] pathology-adjusted cognitive level",
           "estimand": "mean over 5 folds of the mean over 4 runs of Spearman(arm) - "
                       "Spearman(outcome-shuffled control), each on its own validation targets",
           "bootstrap": "fold-and-donor cluster: folds drawn with replacement, then donors drawn "
                        "with replacement within each drawn fold; all four runs and both members "
                        "of each pair on the same donor indices; runs averaged, never resampled; "
                        "percentile 2.5/97.5",
           "targets": {}}
    for t in TARGETS:
        res["targets"][t] = analyse(t, inputs)
        r = res["targets"][t]
        print(f"[{t}] excess {r['excess']:+.4f} stored {r['stored']['interval_fold_bootstrap']} "
              f"cluster {r['fold_and_donor_cluster_bootstrap']['ci95']} "
              f"donor-only {r['donor_only_bootstrap_folds_fixed']['ci95']} "
              f"avgpred {r['secondary_run_averaged_prediction']['excess']:+.4f} "
              f"{r['secondary_run_averaged_prediction']['fold_and_donor_cluster_bootstrap']['ci95']}")
    res["provenance"] = {"created_utc": datetime.now(timezone.utc).isoformat(),
                         "script": rel(Path(__file__).resolve()),
                         "script_sha256": sha(Path(__file__).resolve()), "inputs": inputs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[WROTE] {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
