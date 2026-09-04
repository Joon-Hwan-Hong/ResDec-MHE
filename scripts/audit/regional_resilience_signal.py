"""Does cognitive resilience read differently from one brain region to another?

WHY THIS HAS NEVER BEEN ASKED. The deployed tensors already carry `region_0_pseudobulk` through
`region_5_pseudobulk`, one (31, 4785) block per region, alongside the pooled array the model is
trained on. The encoder combines them by a learned weighted mean, so every reported result is a
POOLED quantity and the regional axis has never been read on its own. ROSMAP's multiregion component
is 111 donors over six regions, 2,263,395 nuclei, 58 percent of the merged object, with 43 donors
carrying all six.

THE ERROR THIS CORRECTS, recorded because it was mine. I judged that component against the
516-donor denominator, where 405 donors have no multiregion cells, saw a median of one populated row
and called it unviable. Twice. Post-mortem human tissue is assayed once per region at cost; a design
that only accepts complete coverage throws away the regional structure that is the point. All 111
donors carry cognition, gpath, Braak, amyloid, tangles, age, sex and education, 111 of 111. Nothing
about the phenotype is partial. Only region coverage varies, and that is the structure.

WHAT THIS MEASURES. Per region, a cross-validated ridge from that region's own pseudobulk to
cognitive resilience, over the donors who have that region, against a permutation null built by
shuffling the outcome inside the same fold structure. Six numbers, each conditioned on what its
region HAS, with its own n printed beside it. This is the regional analogue of the pooled accuracy
the paper reports, and it asks whether the signal is regional or global.

WHAT IT DOES NOT DO. It does not retrain the encoder, so it is not the model's own regional
attribution; that is the separate region-occlusion run. It uses the deployed residual target, so the
estimand matches the ante-mortem arm rather than the composite.

THE SECOND ARM IS THE ONE WORTH HAVING. Restricted to the donors carrying ALL six regions, each
donor is their own control: same person, same genome, same pathology burden, six tissues. A
difference between regions there cannot be a between-donor confound. That arm is small and it is
reported with its n rather than withheld for being small.

RUN: .venv/bin/python scripts/audit/regional_resilience_signal.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PRE = ROOT / "data/precomputed"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/interpretability/regional_resilience_signal.json"
REGIONS = ["PFC", "AG", "MTC", "EC", "HC", "TH"]
ALPHAS = np.logspace(-1, 6, 29)
N_PERM = 200
SEED = 42


def target() -> pd.Series:
    z = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    return pd.Series(z["target"], index=[str(s) for s in z["subject_ids"]])


def fit(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> float:
    kf = KFold(5, shuffle=True, random_state=seed)
    pred = np.zeros_like(y)
    for tr, te in kf.split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        m = RidgeCV(alphas=ALPHAS).fit((X[tr] - mu) / sd, y[tr] - y[tr].mean())
        pred[te] = m.predict((X[te] - mu) / sd) + y[tr].mean()
    return float(np.corrcoef(pred, y)[0, 1])


def main() -> None:
    y_all = target()
    files = sorted(PRE.glob("R*.pt"))
    per_region = {r: {"ids": [], "X": []} for r in REGIONS}
    complete = []

    for f in files:
        sid = f.stem
        if sid not in y_all.index:
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        avail = list(d.get("available_regions", []))
        if len(avail) == 6:
            complete.append(sid)
        for slot in avail:
            key = f"region_{slot}_pseudobulk"
            if key not in d or slot >= len(REGIONS):
                continue
            arr = d[key].numpy().ravel()
            if not np.isfinite(arr).all() or arr.sum() == 0:
                continue
            per_region[REGIONS[slot]]["ids"].append(sid)
            per_region[REGIONS[slot]]["X"].append(arr)

    rng = np.random.default_rng(SEED)
    rows = []
    for r in REGIONS:
        ids = per_region[r]["ids"]
        if len(ids) < 30:
            rows.append({"region": r, "n": len(ids), "r": None,
                         "note": "fewer than 30 donors carry this region; not fitted"})
            continue
        X = np.vstack(per_region[r]["X"])
        y = y_all.reindex(ids).to_numpy(dtype=float)
        obs = fit(X, y)
        null = np.array([fit(X, rng.permutation(y), seed=SEED) for _ in range(N_PERM)])
        rows.append({"region": r, "n": len(ids), "r": round(obs, 4),
                     "null_mean": round(float(null.mean()), 4),
                     "null_sd": round(float(null.std()), 4),
                     "z": round(float((obs - null.mean()) / null.std()), 3),
                     "p_add_one": round(float((np.sum(null >= obs) + 1) / (N_PERM + 1)), 4)})
        print(f"  {r:4s} n {len(ids):3d}  r {obs:+.4f}  null {null.mean():+.4f} "
              f"+/- {null.std():.4f}  z {(obs-null.mean())/null.std():+.2f}")

    within = []
    for r in REGIONS:
        ids = [s for s in per_region[r]["ids"] if s in set(complete)]
        if len(ids) < 30:
            within.append({"region": r, "n": len(ids), "r": None,
                           "note": "the six-region subset is under 30 donors; not fitted"})
            continue
        idx = [per_region[r]["ids"].index(s) for s in ids]
        X = np.vstack([per_region[r]["X"][i] for i in idx])
        y = y_all.reindex(ids).to_numpy(dtype=float)
        # THE NULL THIS ARM WAS MISSING. Reported without one, the six within-donor values read as
        # a ranking; against a null at n 43 they are not individually estimable, and saying so
        # needs the null rather than a caveat. Same construction and draw count as the arm above,
        # so the two are read on one scale. 200 draws put the p floor at 1/201 = 0.00498, below a
        # Bonferroni alpha of 0.05/6 = 0.00833 across the six regions.
        obs_w = fit(X, y)
        null_w = np.array([fit(X, rng.permutation(y), seed=SEED) for _ in range(N_PERM)])
        within.append({"region": r, "n": len(ids), "r": round(obs_w, 4),
                       "null_mean": round(float(null_w.mean()), 4),
                       "null_sd": round(float(null_w.std()), 4),
                       "z": round(float((obs_w - null_w.mean()) / null_w.std()), 3),
                       "p_add_one": round(float((np.sum(null_w >= obs_w) + 1) / (N_PERM + 1)), 4)})
        print(f"  within {r:4s} n {len(ids):3d}  r {obs_w:+.4f}  null {null_w.mean():+.4f} "
              f"+/- {null_w.std():.4f}  z {(obs_w-null_w.mean())/null_w.std():+.2f}")

    payload = {
        "estimand": "Per brain region, the cross-validated correlation between that region's own "
                    "pseudobulk and cognitive resilience, over the donors carrying that region.",
        "target": "the deployed fold-0 resilience residual",
        "n_donors_with_all_six_regions": len(complete),
        "n_permutations": N_PERM,
        "all_donors_carrying_the_region": rows,
        "within_the_six_region_donors": within,
        "why_the_second_arm": "each of those donors is their own control, so a difference between "
                              "regions there cannot be a between-donor confound",
        "the_within_donor_arm_now_carries_its_null": (
            f"{N_PERM} draws per region, the same construction as the all-donor arm above so the "
            "two read on one scale. The p floor is 1/(n_perm+1) = "
            f"{1/(N_PERM+1):.5f}, below a Bonferroni alpha of 0.05/6 = 0.00833 across six regions. "
            "Reported without a null these six values read as a ranking; at n 43 they are not "
            "individually estimable and only the null shows that."),
        "coverage_is_the_structure": "Region coverage varies because post-mortem tissue is assayed "
                                     "once per region at cost. Every donor here carries complete "
                                     "cognition and pathology; nothing about the phenotype is "
                                     "partial. Each region's n is printed beside its own estimate.",
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")
    print(f"  {len(complete)} donors carry all six regions")


if __name__ == "__main__":
    main()
