"""Does conditioning the encoder on ante-mortem serum change what the model can predict?

THE COMPARISON. `configs/resdec_mhe/serum_film.yaml` is `canonical.yaml` with one difference: the
FiLM vector that modulates the encoder grows from 8 dims to 17, the extra nine being the fold's
serum signature and its own missingness bit. Same architecture, same folds, same target, same
optimiser, same stopping rule. So a difference here is a difference the blood made.

IT IS PAIRED BY FOLD AND BY DONOR, AND NEVER POOLED. This arm's target is cognition minus that
fold's own TabPFN out-of-fold base, so the target is REFIT PER FOLD and pooling held-out predictions
across folds would compare quantities on different scales; a constant-per-fold predictor has scored
r -0.2403 pooled in this project while carrying no information at all. Every statistic is therefore
computed inside a fold, correlations are combined through Fisher's z, and the bootstrap resamples
DONORS WITHIN each fold before aggregating the draws the same way.

BEST AGAINST BEST. Both arms are read from `val_predictions_best.npz`, the re-inference at the
checkpoint each fold's own validation score selected. Comparing one arm's best epoch against the
other's final epoch is a mistake this project has made twice and it flatters whichever arm is read
at its peak.

READ IT AT A BIOLOGY BAR. 253 of 516 donors carry a serum metabolome, so roughly half of each fold's
validation set has a real block and the rest carry a missingness bit. A difference that holds its
direction across five folds is a result at this sample size even when a single fold's interval spans
zero; the count of folds moving the same way is reported beside the effect size for that reason.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/score_serum_film_arm.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

DEPLOYED = _ROOT / "outputs/canonical/p5_canonical_seed42"
SERUM = _ROOT / "outputs/canonical/serum_film/p5_seed42"
SIGNATURE = _ROOT / "outputs/canonical/serum_signature_per_fold.npz"
OUT = _ROOT / "outputs/canonical/serum_film_vs_deployed.json"
N_BOOT = 2000


def fisher_mean(rs) -> float:
    z = np.arctanh(np.clip(np.asarray(rs, float), -0.999999, 0.999999))
    return float(np.tanh(np.mean(z)))


def fold_arrays(root: Path, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(subject_ids, prediction, target)` at the fold's BEST checkpoint."""
    p = root / f"fold{fold}" / "val_predictions_best.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing. Train the fold, then re-infer it: "
            f"`.venv/bin/python scripts/resdec_mhe/training/reinfer_best_ckpt.py "
            f"--config <arm yaml> --fold {fold} --output-dir {root.relative_to(_ROOT)}`")
    d = np.load(p, allow_pickle=True)
    return (np.array([str(s) for s in d["subject_ids"]]),
            np.asarray(d["predictions"], float).ravel(),
            np.asarray(d["targets"], float).ravel())


def r2(y: np.ndarray, f: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return float(1.0 - ((y - f) ** 2).sum() / ss) if ss > 0 else float("nan")


def has_serum_map(fold: int, path: Path = SIGNATURE) -> dict[str, bool]:
    """Which donors carry the arm's ante-mortem block in this fold.

    The single-assay file records `has_serum`; the multi-assay one records `has_any` over five
    platforms. Reading the metabolome mask for a union arm would undercount its covered donors by
    the 93 who carry another platform and no metabolome.
    """
    z = np.load(path, allow_pickle=True)
    key = "has_any" if "has_any" in z.files else "has_serum"
    return {str(s): bool(v) for s, v in zip(z["subject_ids"], np.asarray(z[key])[fold])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployed", type=Path, default=DEPLOYED)
    ap.add_argument("--serum", type=Path, default=SERUM)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--signature", type=Path, default=SIGNATURE,
                    help="the arm's own signature file, for the coverage column")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out = args.out.resolve()

    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(b"serum_film_vs_deployed").digest()[:8], "big"))
    rows, draws_r2, draws_rho = [], [], []
    for fold in args.folds:
        ids_d, pred_d, y_d = fold_arrays(args.deployed, fold)
        ids_s, pred_s, y_s = fold_arrays(args.serum, fold)
        if list(ids_d) != list(ids_s):
            raise RuntimeError(f"fold {fold}: the two arms scored different donors or a different "
                               f"order ({len(ids_d)} vs {len(ids_s)}); the comparison would not be "
                               f"paired")
        if not np.allclose(y_d, y_s, atol=1e-5):
            raise RuntimeError(f"fold {fold}: the two arms carry different targets, so a difference "
                               f"between them is not a difference the conditioning made")
        hs = has_serum_map(fold, args.signature)
        carries = np.array([hs.get(s, False) for s in ids_d])
        rows.append({
            "fold": fold, "n": int(len(ids_d)), "n_with_serum": int(carries.sum()),
            "deployed_r2": round(r2(y_d, pred_d), 4), "serum_r2": round(r2(y_d, pred_s), 4),
            "deployed_spearman": round(float(stats.spearmanr(pred_d, y_d).statistic), 4),
            "serum_spearman": round(float(stats.spearmanr(pred_s, y_d).statistic), 4),
        })
        rows[-1]["delta_r2"] = round(rows[-1]["serum_r2"] - rows[-1]["deployed_r2"], 4)
        rows[-1]["delta_spearman"] = round(
            rows[-1]["serum_spearman"] - rows[-1]["deployed_spearman"], 4)
        # Donors are resampled INSIDE the fold; the draws are aggregated across folds the same way
        # the point estimates are, which is what keeps a per-fold target from being pooled.
        b_r2, b_rho = [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(ids_d), len(ids_d))
            b_r2.append(r2(y_d[i], pred_s[i]) - r2(y_d[i], pred_d[i]))
            b_rho.append(stats.spearmanr(pred_s[i], y_d[i]).statistic
                         - stats.spearmanr(pred_d[i], y_d[i]).statistic)
        draws_r2.append(np.asarray(b_r2)); draws_rho.append(np.asarray(b_rho))

    agg_r2 = np.mean(np.stack(draws_r2), axis=0)
    agg_rho = np.mean(np.stack(draws_rho), axis=0)
    d_r2 = float(np.mean([r["delta_r2"] for r in rows]))
    report = {
        "what": "the deployed model with ante-mortem serum conditioning its encoder's FiLM vector, "
                "against the deployed model, paired by fold and by donor",
        "one_difference": "d_metadata 8 -> 17: the fold's serum signature plus a missingness bit. "
                          "Same architecture, folds, target, optimiser and stopping rule.",
        "never_pooled": "the target is cognition minus that fold's own TabPFN out-of-fold base, so "
                        "it is refit per fold; every statistic is computed inside a fold and "
                        "correlations combine through Fisher's z",
        "per_fold": rows,
        "aggregate": {
            "deployed_mean_r2": round(float(np.mean([r["deployed_r2"] for r in rows])), 4),
            "serum_mean_r2": round(float(np.mean([r["serum_r2"] for r in rows])), 4),
            "mean_delta_r2": round(d_r2, 4),
            "delta_r2_ci95": [round(float(np.percentile(agg_r2, 2.5)), 4),
                              round(float(np.percentile(agg_r2, 97.5)), 4)],
            "deployed_fisher_z_spearman": round(
                fisher_mean([r["deployed_spearman"] for r in rows]), 4),
            "serum_fisher_z_spearman": round(fisher_mean([r["serum_spearman"] for r in rows]), 4),
            "delta_spearman_ci95": [round(float(np.percentile(agg_rho, 2.5)), 4),
                                    round(float(np.percentile(agg_rho, 97.5)), 4)],
            "n_folds_serum_higher_r2": int(sum(r["delta_r2"] > 0 for r in rows)),
            "n_folds": len(rows),
        },
        "read_it_as_biology": "the count of folds moving the same way carries as much as the "
                              "interval at this sample size; a consistent direction at a modest "
                              "effect is a result, and an unresolved interval is not a null",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"{'fold':>5}{'n':>5}{'n_serum':>9}{'deployed R2':>13}{'serum R2':>10}{'delta':>9}")
    for r in rows:
        print(f"{r['fold']:>5}{r['n']:>5}{r['n_with_serum']:>9}{r['deployed_r2']:>13.4f}"
              f"{r['serum_r2']:>10.4f}{r['delta_r2']:>+9.4f}")
    a = report["aggregate"]
    print(f"\nmean R2 {a['deployed_mean_r2']:+.4f} -> {a['serum_mean_r2']:+.4f}, "
          f"delta {a['mean_delta_r2']:+.4f} CI [{a['delta_r2_ci95'][0]:+.4f}, "
          f"{a['delta_r2_ci95'][1]:+.4f}], serum higher in "
          f"{a['n_folds_serum_higher_r2']} of {a['n_folds']} folds")
    print(f"Fisher-z Spearman {a['deployed_fisher_z_spearman']:+.4f} -> "
          f"{a['serum_fisher_z_spearman']:+.4f}, delta CI "
          f"[{a['delta_spearman_ci95'][0]:+.4f}, {a['delta_spearman_ci95'][1]:+.4f}]")
    print(f"\n[WROTE] {args.out}")


if __name__ == "__main__":
    main()
