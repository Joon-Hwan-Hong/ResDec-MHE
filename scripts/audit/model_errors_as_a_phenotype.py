"""Who does the model get wrong, and do they share anything?

WHY THIS HAS NOT BEEN ASKED. Standard practice everywhere else and never applied here. The deployed
model reaches a fold-mean R2 of 0.4550, which means it is wrong about most of the variance, and the
donors it is most wrong about have never been looked at as a group. If they share a rare
co-pathology, an unusual cognitive profile, an ancestry, a demographic or a technical property, the
model has a blind spot with a name and the paper can say so. If they share nothing measurable, that
is worth saying too, because it is what an unbiased error looks like.

THE PREDICTIONS ARE THE DEPLOYED ONES, out of fold. Each of the five folds' `val_predictions_best`
holds its held-out donors' composite predictions against that fold's own residual target, and the
five R2 values are 0.4824, 0.4255, 0.5540, 0.3312 and 0.4818 whose mean is the 0.4550 the project
reports. Every donor appears exactly once.

TWO ERRORS, because they answer different questions. The SIGNED error says whom the model
over- or under-rates, which is a bias. The ABSOLUTE error says whom it is uncertain about, which is
a blind spot. A variable can drive one and not the other.

MULTIPLICITY IS CARRIED BY THE NULL, not by a correction afterwards. Many candidate variables are
screened, so the reference is the distribution of the MAXIMUM absolute correlation across all of
them under donor permutation. A candidate that beats that has survived the screen it was found in.

RUN: .venv/bin/python scripts/audit/model_errors_as_a_phenotype.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CAN = ROOT / "outputs/canonical/p5_canonical_seed42"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/model_errors_as_a_phenotype.json"
N_PERM, SEED = 2000, 42

SKIP = {"projid", "study", "scaled_to", "ROSMAP_IndividualID", "race7", "spanish",
        "apoe_genotype", "tomm40_hap", "r523_a1", "r523_a2"}


def main() -> None:
    sid, pred, targ, fold = [], [], [], []
    for f in range(5):
        z = np.load(CAN / f"fold{f}" / "val_predictions_best.npz", allow_pickle=True)
        sid += [str(s) for s in z["subject_ids"]]
        pred += list(z["predictions"]); targ += list(z["targets"])
        fold += [f] * len(z["subject_ids"])
    sid = np.array(sid, dtype=object)
    err = np.array(pred, float) - np.array(targ, float)
    abserr = np.abs(err)
    fold = np.array(fold)
    print(f"out-of-fold donors: {len(sid)}, unique {len(set(sid))}")
    print(f"signed error mean {err.mean():+.4f}, sd {err.std():.4f}; "
          f"absolute error median {np.median(abserr):.4f}, max {abserr.max():.4f}")

    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    d = md.reindex(sid)
    print(f"metadata matched for {int(d['cogn_global'].notna().sum())} of {len(sid)}")

    cand = {}
    for c in md.columns:
        if c in SKIP:
            continue
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)
        if np.isfinite(v).sum() >= 100 and np.nanstd(v) > 0:
            cand[c] = v
    # the target itself and the fold, because "extremes are mispredicted" and "one fold is worse"
    # are the two explanations that need ruling out before any donor variable is interesting
    cand["THE_TARGET_ITSELF"] = np.array(targ, float)
    cand["THE_FOLD"] = fold.astype(float)
    print(f"candidate variables screened: {len(cand)}\n")

    def screen(y):
        out = {}
        for k, v in cand.items():
            m = np.isfinite(v) & np.isfinite(y)
            r = stats.pearsonr(v[m], y[m])
            out[k] = {"n": int(m.sum()), "r": round(float(r.statistic), 4),
                      "p_analytic": float(r.pvalue)}
        return out

    rng = np.random.default_rng(SEED)
    results = {}
    for label, y in (("absolute_error", abserr), ("signed_error", err)):
        obs = screen(y)
        best = max(obs.items(), key=lambda kv: abs(kv[1]["r"]))
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            yp = y[rng.permutation(len(y))]
            null[i] = max(abs(float(np.corrcoef(v[np.isfinite(v)], yp[np.isfinite(v)])[0, 1]))
                          for v in cand.values())
        p = float((np.sum(null >= abs(best[1]["r"])) + 1) / (N_PERM + 1))
        top = sorted(obs.items(), key=lambda kv: -abs(kv[1]["r"]))[:8]
        results[label] = {
            "n_candidates": len(cand),
            "family_wise_null_of_the_max": {
                "mean": round(float(null.mean()), 4), "sd": round(float(null.std()), 4),
                "p95": round(float(np.percentile(null, 95)), 4), "n_perm": N_PERM},
            "best": {"variable": best[0], **best[1], "family_wise_p": round(p, 5)},
            "top8": [{"variable": k, **s} for k, s in top],
            "all": obs}
        print(f"=== {label} ===")
        print(f"  null of the max over {len(cand)} candidates: {null.mean():.4f} "
              f"+/- {null.std():.4f}, p95 {np.percentile(null, 95):.4f}")
        for k, s in top:
            flag = " *" if abs(s["r"]) > np.percentile(null, 95) else ""
            print(f"    {k:24s} r {s['r']:+.4f}  n {s['n']:4d}{flag}")
        print(f"  best is {best[0]} at {best[1]['r']:+.4f}, family-wise p {p:.5f}\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether the donors the model gets most wrong share anything measurable.",
        "predictions": "the deployed out-of-fold composite, five folds of val_predictions_best, "
                       "R2 0.4824 0.4255 0.5540 0.3312 0.4818, fold mean 0.4550",
        "n_donors": len(sid),
        "signed_error": {"mean": round(float(err.mean()), 4), "sd": round(float(err.std()), 4)},
        "absolute_error": {"median": round(float(np.median(abserr)), 4),
                           "max": round(float(abserr.max()), 4)},
        "two_errors": "signed says whom the model over- or under-rates, a bias; absolute says whom "
                      "it is uncertain about, a blind spot. A variable can drive one and not the "
                      "other.",
        "controls_included_as_candidates": ["THE_TARGET_ITSELF", "THE_FOLD"],
        "results": results,
    }, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
