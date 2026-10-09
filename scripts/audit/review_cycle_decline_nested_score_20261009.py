"""Selection-free accuracy of the historical-decline model (Results [65], Fig. 6C,D).

Claim served: the decline model's mean R2 0.0698 and Fisher-z Spearman 0.2459 (468 donors, two
technical runs, seeds 42 and 21) come from checkpoints selected on the scored folds. The cognitive
level headline carries a nested reading (selection on an inner split of each fold's training
donors, `run_nested_variant.sh`); this reports the same for the decline model.

Runs read (all on the 468-donor slope folds, `outputs/splits_slope468.json`):
  nested        outputs/audit_nested_variants/panel_slope_cogn_global/seed{42,21}
                (trained on outputs/splits_slope468_nested.json; epoch chosen on the inner val)
  scored-fold   outputs/canonical/cogn_residual/panel_slope_cogn_global/p5_seed{42,21}

PRIMARY INSTRUMENT = the one behind 0.0698: `run_loco_zero_out.py --targets residual` canonical
scoring (full-precision forward, best checkpoint by `pick_max_r2_ckpt`, which for a nested run is
the inner-val maximum), stacked base fixed. Its scored-fold readings are the stored
`interpretability/loco{,_seed21}/loco_per_celltype.json`; a same-day re-score of seed 42's
scored-fold checkpoints checks the instrument still reproduces them (per-fold R2 within 5e-5).
SECONDARY INSTRUMENT = the nested headline's: Lightning re-inference `val_predictions_best.npz`
(bf16), for nested runs and for both seeds' scored-fold checkpoints re-inferred the same day into
the review folder (symlinked checkpoints), so both sides of the secondary premium share one tree.

Estimates: mean of the ten fold-run R2 (the reported aggregation), Fisher-z mean Spearman, count of
positive fold-runs, and the selection premium (scored-fold minus nested, paired by fold and run;
mean over runs within fold, then over folds) with a fold bootstrap (4,000 draws, seed 20261009;
five folds are the independent unit, runs are technical reruns on the same donors).

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
         scripts/audit/review_cycle_decline_nested_score_20261009.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
ARM = ROOT / "outputs/canonical/cogn_residual/panel_slope_cogn_global"
NESTED = ROOT / "outputs/audit_nested_variants/panel_slope_cogn_global"
Q = ROOT / "outputs/canonical/review_cycle_20261009/gpu_queue/decline"
STORED_LOCO = {42: ARM / "interpretability/loco/loco_per_celltype.json",
               21: ARM / "interpretability/loco_seed21/loco_per_celltype.json"}
NESTED_LOCO = {s: Q / f"loco_nested_seed{s}/loco_per_celltype.json" for s in (42, 21)}
RECHECK_LOCO = Q / "loco_scored_seed42_recheck/loco_per_celltype.json"
SCORED_REINFER = {s: Q / f"scoredfold_reinfer/seed{s}" for s in (42, 21)}
SEEDS = (42, 21)
FOLDS = (0, 1, 2, 3, 4)
TOL = 5e-5
B, BOOT_SEED = 4000, 20261009


def fisher_z_mean(rs) -> float:
    z = np.arctanh(np.clip(np.asarray(rs, dtype=float), -0.999999, 0.999999))
    return float(np.tanh(z.mean()))


def loco_reading(path: Path) -> dict:
    p = json.loads(path.read_text())["provenance"]
    return {"r2": [float(v) for v in p["canonical_5fold_r2"]],
            "spearman": [float(v) for v in p["residual_canonical_5fold_spearman"]],
            "scored_donors_per_fold": p["scored_donors_per_fold"]}


def reinfer_reading(run_dir: Path) -> dict:
    r2, rho, n = [], [], []
    for f in FOLDS:
        z = np.load(run_dir / f"fold{f}" / "val_predictions_best.npz", allow_pickle=True)
        r2.append(float(z["r2"]))
        rho.append(float(spearmanr(z["predictions"], z["targets"]).statistic))
        n.append(int(len(z["targets"])))
    return {"r2": r2, "spearman": rho, "n_per_fold": n}


def aggregate(runs: dict) -> dict:
    allr2 = [v for s in SEEDS for v in runs[s]["r2"]]
    allrho = [v for s in SEEDS for v in runs[s]["spearman"]]
    return {"mean_r2": float(np.mean(allr2)), "fisher_z_spearman": fisher_z_mean(allrho),
            "n_positive_r2": int(sum(v > 0 for v in allr2)), "n_fold_runs": len(allr2),
            "per_seed": {str(s): runs[s] for s in SEEDS}}


def premium(scored: dict, nested: dict) -> dict:
    per_fold = np.array([np.mean([scored[s]["r2"][f] - nested[s]["r2"][f] for s in SEEDS])
                         for f in FOLDS])
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.array([rng.choice(per_fold, size=len(FOLDS), replace=True).mean() for _ in range(B)])
    return {"estimate": float(per_fold.mean()),
            "per_fold": {str(f): float(v) for f, v in zip(FOLDS, per_fold)},
            "fold_bootstrap_ci95": [float(v) for v in np.percentile(draws, [2.5, 97.5])],
            "folds_scored_above_nested": int((per_fold > 0).sum())}


def main() -> int:
    stored = {s: loco_reading(STORED_LOCO[s]) for s in SEEDS}
    recheck = loco_reading(RECHECK_LOCO)
    d = max(abs(a - b) for a, b in zip(recheck["r2"], stored[42]["r2"]))
    if d > TOL:
        raise SystemExit(f"instrument recheck: seed-42 scored-fold R2 moved by {d:.2e} > {TOL}")
    missing = [str(NESTED_LOCO[s]) for s in SEEDS if not NESTED_LOCO[s].exists()]
    if missing:
        # A nested run with a failed fold has no checkpoint for it, so its LOCO scoring raises and
        # writes nothing. The run is then reported missing rather than averaged over fewer folds.
        primary = {"missing": missing, "scored_fold_stored": aggregate(stored),
                   "instrument_recheck_max_abs_d_r2": d}
    else:
        nested = {s: loco_reading(NESTED_LOCO[s]) for s in SEEDS}
        primary = {"nested": aggregate(nested), "scored_fold_stored": aggregate(stored),
                   "selection_premium": premium(stored, nested),
                   "instrument_recheck_max_abs_d_r2": d}
    secondary = None
    try:
        nre = {s: reinfer_reading(NESTED / f"seed{s}") for s in SEEDS}
        sre = {s: reinfer_reading(SCORED_REINFER[s]) for s in SEEDS}
        secondary = {"nested": aggregate(nre), "scored_fold": aggregate(sre),
                     "selection_premium": premium(sre, nre)}
    except FileNotFoundError as e:
        secondary = {"missing": str(e)}
    selected = {}
    for s in SEEDS:
        for f in FOLDS:
            bs = NESTED / f"seed{s}" / f"fold{f}" / "best_summary.json"
            if bs.exists():
                j = json.loads(bs.read_text())
                selected[f"seed{s}_fold{f}"] = {"ckpt": j["ckpt_filename"], "epoch": j["ckpt_epoch"],
                                                "inner_val_r2": j["ckpt_filename_r2"]}
    out = {"claim": "Results [65] / Fig. 6C,D: decline model accuracy without scored-fold selection",
           "target": "historical cognitive decline (OLS slope of cogn_global on follow-up years), "
                     "residualized per fold on the fifteen-column pathology design",
           "population": "468 donors with >= 3 dated assessments; scored folds 94/94/95/91/94",
           "selection": "nested: epoch chosen on an inner split (splits_nested.json restricted to "
                        "the 468) of each fold's training donors; residual target and stacked base "
                        "reused, as for the cognitive-level nested arm",
           "runs": "two technical runs (seeds 42, 21) on the same folds",
           "primary_instrument": "run_loco_zero_out.py canonical scoring (the 0.0698 instrument)",
           "primary": primary, "secondary_instrument": "reinfer_best_ckpt.py val_predictions_best.npz",
           "secondary": secondary, "nested_selected_checkpoints": selected,
           "written": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Q.mkdir(parents=True, exist_ok=True)
    (Q / "decline_nested_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    if "missing" in primary:
        print(f"primary nested reading missing: {primary['missing']}; wrote {Q / 'decline_nested_summary.json'}")
        return 4
    n, s = primary["nested"], primary["scored_fold_stored"]
    print(f"nested      mean R2 {n['mean_r2']:+.4f}  Fisher-z rho {n['fisher_z_spearman']:+.4f}  "
          f"positive {n['n_positive_r2']}/10")
    print(f"scored-fold mean R2 {s['mean_r2']:+.4f}  Fisher-z rho {s['fisher_z_spearman']:+.4f}  "
          f"positive {s['n_positive_r2']}/10")
    p = primary["selection_premium"]
    print(f"premium {p['estimate']:+.4f} CI [{p['fold_bootstrap_ci95'][0]:+.4f}, "
          f"{p['fold_bootstrap_ci95'][1]:+.4f}]")
    print(f"wrote {Q / 'decline_nested_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
