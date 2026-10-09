"""Split the Fig. 4B blood encoder's excess into its blood part and its non-blood part.

Claim served: Results [50] / Fig. 4B report the five-assay encoder's raw-cognition Spearman 0.3382
and its excess 0.3612 over the outcome-shuffled control. Its inputs include autopsy pathology and
donor covariates, so that excess is not attributable to blood. The blood-content-shuffled arm
(`build_blood_content_shuffled_precomputed.py`, `run_blood_encoder_content_shuffle.sh`) keeps
pathology, covariates and the outcome with each donor and moves only the assay content.

Arms, all four initialization seeds (21, 42, 67, 2000) on the same five donor folds (272 donors),
final-epoch validation predictions (`summary.json` val/spearman_rho = `val_predictions_final.npz`):
  observed           outputs/canonical/blood_encoder
  outcome_shuffled   outputs/canonical/blood_encoder_cogn_perm
  content_shuffled   outputs/canonical/blood_encoder_content_shuffle
  observed_rerun     outputs/canonical/review_cycle_20261009/gpu_queue/blood/observed_rerun

Contrasts (each: mean over folds of [mean over the four runs of arm-minus-reference Spearman]):
  blood_contribution                    observed_rerun - content_shuffled   (PRIMARY: both
                                        arms trained the same day on the same code tree)
  blood_contribution_vs_stored_observed observed - content_shuffled         (the 12 September arm)
  non_blood_contribution                content_shuffled - outcome_shuffled (pathology + covariates)
  total_excess                          observed - outcome_shuffled         (must reproduce 0.3612)
If the rerun arm is incomplete, the primary falls back to the stored-observed contrast and the
payload says so.
Each contrast carries the stored instrument's fold bootstrap (4,000 draws, seed 20260912, five
folds resampled; `blood_encoder_vs_null.py`) and the R6 fold-and-donor cluster bootstrap (2,000
draws, seed 20261009; `review_cycle_readout_r6_20261009.py`). Runs are technical reruns on the same
donors: averaged, never resampled as independent units.

Gates (asserted): every run's Spearman recomputed from its npz equals its summary; the stored
0.3612 / 0.3382 reproduce from the observed and outcome-shuffled runs; the content-shuffled arm's
targets equal the observed arm's (the outcome was not moved).

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
         scripts/resdec_mhe/resilience_ops/blood_content_shuffle_contrast.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
CANON = ROOT / "outputs/canonical"
ARMS = {
    "observed": CANON / "blood_encoder",
    "outcome_shuffled": CANON / "blood_encoder_cogn_perm",
    "content_shuffled": CANON / "blood_encoder_content_shuffle",
    "observed_rerun": CANON / "review_cycle_20261009/gpu_queue/blood/observed_rerun",
}
CONTRASTS = {
    "blood_contribution": ("observed_rerun", "content_shuffled"),
    "blood_contribution_vs_stored_observed": ("observed", "content_shuffled"),
    "non_blood_contribution": ("content_shuffled", "outcome_shuffled"),
    "total_excess": ("observed", "outcome_shuffled"),
}
STORED = CANON / "blood_encoder_residual/arm_vs_null_cogn.json"
OUT = CANON / "review_cycle_20261009/gpu_queue/blood/blood_content_shuffle_contrast.json"
SEEDS = (21, 42, 67, 2000)
FOLDS = (0, 1, 2, 3, 4)
FOLD_B, FOLD_SEED = 4000, 20260912
CLUSTER_B, CLUSTER_SEED = 2000, 20261009


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def load_arm(root: Path) -> dict:
    """{fold: {"ids", "y", "pred" [runs, n], "rho" [runs]}} with the summary gate applied."""
    out = {}
    for f in FOLDS:
        ids = y = None
        preds, rhos = [], []
        for s in SEEDS:
            d = root / f"fold{f}_seed{s}" / f"fold{f}"
            z = np.load(d / "val_predictions_final.npz", allow_pickle=True)
            stored = json.loads((d / "summary.json").read_text())["val_results"][0]["val/spearman_rho"]
            sid = z["subject_ids"].astype(str)
            yt, pr = np.asarray(z["targets"], float), np.asarray(z["predictions"], float)
            r = spearman(pr, yt)
            if abs(r - stored) > 1e-5:
                raise RuntimeError(f"{root.name} fold {f} seed {s}: Spearman {r} != summary {stored}")
            if ids is None:
                ids, y = sid, yt
            elif not (sid == ids).all() or not np.allclose(yt, y):
                raise RuntimeError(f"{root.name} fold {f}: donors or targets differ across runs")
            preds.append(pr)
            rhos.append(stored)
        out[f] = {"ids": ids, "y": y, "pred": np.stack(preds), "rho": np.array(rhos)}
    return out


def complete(root: Path) -> bool:
    """Every (fold, seed) run of an arm has its summary; a partial arm is not scored."""
    return all((root / f"fold{f}_seed{s}" / f"fold{f}" / "summary.json").exists()
               for f in FOLDS for s in SEEDS)


def fold_contrast(a: dict, b: dict, idx: np.ndarray | None = None) -> float:
    """Mean over runs of (Spearman arm a - Spearman arm b) on donor indices idx."""
    if idx is None:
        return float(np.mean(a["rho"] - b["rho"]))
    return float(np.mean([spearman(a["pred"][k][idx], a["y"][idx])
                          - spearman(b["pred"][k][idx], b["y"][idx]) for k in range(len(SEEDS))]))


def contrast(arms: dict, hi: str, lo: str) -> dict:
    A, B = arms[hi], arms[lo]
    for f in FOLDS:
        if not (A[f]["ids"] == B[f]["ids"]).all():
            raise RuntimeError(f"{hi} vs {lo} fold {f}: donor order differs")
    per_fold = np.array([fold_contrast(A[f], B[f]) for f in FOLDS])
    rng = np.random.default_rng(FOLD_SEED)
    fold_draws = np.array([np.mean(rng.choice(per_fold, size=len(FOLDS), replace=True))
                           for _ in range(FOLD_B)])
    rng = np.random.default_rng(CLUSTER_SEED)
    cl = np.empty(CLUSTER_B)
    for t in range(CLUSTER_B):
        fs = rng.choice(FOLDS, size=len(FOLDS), replace=True)
        cl[t] = np.mean([fold_contrast(A[f], B[f], rng.integers(0, len(A[f]["y"]), len(A[f]["y"])))
                         for f in fs])
    ok = np.isfinite(cl)
    return {"arm": hi, "reference": lo, "estimate": float(per_fold.mean()),
            "per_fold": {str(f): float(v) for f, v in zip(FOLDS, per_fold)},
            "folds_positive": int((per_fold > 0).sum()),
            "arm_mean_spearman": float(np.mean([A[f]["rho"] for f in FOLDS])),
            "reference_mean_spearman": float(np.mean([B[f]["rho"] for f in FOLDS])),
            "fold_bootstrap_ci95": [float(v) for v in np.percentile(fold_draws, [2.5, 97.5])],
            "fold_donor_cluster_ci95": [float(np.quantile(cl[ok], 0.025)),
                                        float(np.quantile(cl[ok], 0.975))],
            "cluster_draws_finite": int(ok.sum())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    arms = {k: load_arm(v) for k, v in ARMS.items() if complete(v)}
    missing = sorted(set(ARMS) - set(arms))
    if {"observed", "outcome_shuffled", "content_shuffled"} - set(arms):
        raise SystemExit(f"required arms missing: {missing}")
    for f in FOLDS:
        if not np.allclose(arms["content_shuffled"][f]["y"], arms["observed"][f]["y"]):
            raise SystemExit(f"fold {f}: content-shuffled targets differ from observed; outcome moved")

    stored = json.loads(STORED.read_text())
    res = {k: contrast(arms, hi, lo) for k, (hi, lo) in CONTRASTS.items()
           if hi in arms and lo in arms}
    te = res["total_excess"]
    if abs(te["estimate"] - stored["paired_difference"]) > 1e-9 or \
            abs(te["arm_mean_spearman"] - stored["arm_mean"]) > 1e-9 or \
            max(abs(x - y) for x, y in zip(te["fold_bootstrap_ci95"], stored["interval"])) > 1e-9:
        raise SystemExit(f"stored excess does not reproduce: {te['estimate']} vs "
                         f"{stored['paired_difference']}, interval {te['fold_bootstrap_ci95']} vs "
                         f"{stored['interval']}")
    if "observed_rerun" in arms:
        d = np.array([arms["observed_rerun"][f]["rho"] - arms["observed"][f]["rho"] for f in FOLDS])
        res["observed_rerun_minus_stored"] = {
            "per_run_spearman_difference": {f"fold{f}": d[i].tolist() for i, f in enumerate(FOLDS)},
            "mean": float(d.mean()), "max_abs": float(np.abs(d).max()),
            "note": "technical rerun of the observed arm on today's tree; GPU training is not "
                    "bitwise deterministic, so this is measured agreement, not a gate"}
    inputs = {}
    for k, v in ARMS.items():
        if k in arms:
            for f in FOLDS:
                for s in SEEDS:
                    p = v / f"fold{f}_seed{s}" / f"fold{f}" / "val_predictions_final.npz"
                    inputs[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    payload = {"claim": "Results [50] / Fig. 4B: what part of the blood encoder's raw-cognition "
                        "excess needs the donor's own blood",
               "target": "raw global cognition (cogn_global), outcome intact in the content arm",
               "population": "272 donors carrying at least two of five assays, five blood folds",
               "runs": "four initialization seeds per fold; technical reruns, averaged",
               "checkpoint": "final-epoch weights for every arm (as the stored contrast)",
               "primary": "blood_contribution" if "blood_contribution" in res
                          else "blood_contribution_vs_stored_observed (rerun arm incomplete)",
               "contrasts": res, "missing_arms": missing,
               "stored_reproduced": {"paired_difference": stored["paired_difference"],
                                     "arm_mean": stored["arm_mean"],
                                     "interval": stored["interval"]},
               "inputs_sha256": inputs,
               "written": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=1) + "\n")
    for k, v in res.items():
        if "estimate" in v:
            print(f"{k:<26} {v['estimate']:+.4f}  fold CI [{v['fold_bootstrap_ci95'][0]:+.4f}, "
                  f"{v['fold_bootstrap_ci95'][1]:+.4f}]  cluster CI [{v['fold_donor_cluster_ci95'][0]:+.4f}, "
                  f"{v['fold_donor_cluster_ci95'][1]:+.4f}]  folds>0 {v['folds_positive']}/5")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
