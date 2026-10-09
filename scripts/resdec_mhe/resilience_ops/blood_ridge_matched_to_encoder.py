"""The ridge comparator the blood encoder needs, on its donors, its folds and its target.

WHY A NEW COMPARATOR. The manuscript's serum arm reaches r 0.3897, but on 253 donors carrying a
metabolome, scored outside the modelling cohort, as a Pearson correlation. The blood encoder runs on
the 272 donors carrying two or more platforms, scored on within-cohort held-out folds, as a Spearman.
Reading one against the other would compare three differences at once. This fits a ridge on exactly
the encoder's donors, folds, features and target, so the only difference left is the estimator.

RUN: .venv/bin/python scripts/resdec_mhe/resilience_ops/blood_ridge_matched_to_encoder.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[3]
NPZ = ROOT / "outputs/canonical/antemortem_panels_per_fold.npz"
CACHE = ROOT / "outputs/canonical/blood_encoder_residual/cache"
SPLITS = ROOT / "outputs/splits_blood.json"
OUT = ROOT / "outputs/canonical/blood_encoder_residual/ridge_matched.json"
ALPHAS = np.logspace(-2, 6, 40)


def main() -> None:
    z = np.load(NPZ, allow_pickle=True)
    ids = [str(s) for s in z["subject_ids"]]
    index = {s: i for i, s in enumerate(ids)}
    sig = z["signature"]
    # The component columns only: the five missingness bits are the model's mask, not features.
    comp = np.concatenate([np.arange(a, b) for a, b in z["component_slices"]])

    folds = json.loads(SPLITS.read_text())
    folds = folds["folds"] if isinstance(folds, dict) and "folds" in folds else folds
    folds = folds if isinstance(folds, list) else list(folds.values())

    rows = []
    for f, spec in enumerate(folds):
        tgt = np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)
        y_by = {str(s): float(v) for s, v in zip(tgt["subject_ids"], tgt["target"])}

        def block(subs):
            keep = [s for s in subs if s in index and s in y_by]
            X = np.nan_to_num(sig[f][[index[s] for s in keep]][:, comp], nan=0.0)
            y = np.array([y_by[s] for s in keep], dtype=float)
            return X, y, keep

        Xtr, ytr, _ = block(spec["train"])
        Xte, yte, kept = block(spec["val"])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        m = RidgeCV(alphas=ALPHAS).fit((Xtr - mu) / sd, ytr - ytr.mean())
        pred = m.predict((Xte - mu) / sd)
        rho = float(stats.spearmanr(pred, yte).statistic)
        rows.append({"fold": f, "n_train": len(ytr), "n_val": len(yte),
                     "spearman": rho, "alpha": float(m.alpha_)})
        print(f"  fold {f}: train {len(ytr):>3}  val {len(yte):>3}  Spearman {rho:+.4f}  alpha {m.alpha_:.3g}")

    v = np.array([r["spearman"] for r in rows])
    summary = {"what": "ridge on the encoder's own donors, folds, features and target",
               "n_features": int(len(comp)), "per_fold": rows,
               "mean_spearman": float(v.mean()),
               "folds_positive": int((v > 0).sum()), "n_folds": len(rows)}
    print(f"\n  mean Spearman {v.mean():+.4f}, positive in {(v > 0).sum()}/{len(v)} folds")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
