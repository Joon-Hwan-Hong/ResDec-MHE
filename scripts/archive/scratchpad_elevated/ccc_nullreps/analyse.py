"""Does the OBSERVED CCC p-vector deviate more than a CORRECT null does? (#430, D226)

Four mechanism-level fixes were built for this analysis's "non-uniform null" before
anyone asked whether the observed deviation exceeds what a correct null produces. At a
400-channel subsample it did not (observed KS 0.0729 inside null draws 0.0632 / 0.0806 /
0.1160, EXP-107). That result CANNOT be carried to the full vector: the deployed KS of
0.1007 is over 10542 channels, and a KS statistic at n=10542 is far more extreme than the
same value at n=400.

This compares like with like. Each replicate is a full deployed-configuration run with
cognition PERMUTED, so it has the same channels, the same confounds, the same dependence
structure and the same n. The observed statistic is then placed in that distribution.

Reported for BOTH p-vectors:
  * `p_perm`  -- the permutation p-value, the one the "broken null" claim was about;
  * `p_hc3`   -- the parametric p-value, which involves no shuffle at all.

An empirical p of "how many null replicates deviate at least as much as the observed"
is the actual answer. With 12 replicates the finest resolution is 1/13 = 0.077, which is
enough to separate "obviously inside" from "obviously outside" and NOT enough to claim a
precise tail probability. That limit is stated in the output rather than hidden.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import kstest

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEPLOYED = ROOT / "outputs/canonical/ccc_moderation/per_channel.csv"
REPS = ROOT / "outputs/canonical/ccc_moderation_nullrep"
KEY = ["source", "target", "ligand_complex", "receptor_complex"]


def stats(p: np.ndarray) -> dict:
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    return {
        "n": int(p.size),
        "ks": float(kstest(p, "uniform").statistic),
        "mean": float(p.mean()),
        "frac_lt_05": float((p < 0.05).mean()),
    }


def main() -> int:
    obs = pd.read_csv(DEPLOYED)
    obs = obs[obs["status"] == "ok"].set_index(KEY)

    rep_dirs = sorted(d for d in REPS.glob("seed*") if (d / "per_channel.csv").exists())
    if not rep_dirs:
        print(f"no replicates yet under {REPS}")
        return 1
    print(f"replicates found: {len(rep_dirs)}")

    reps = []
    for d in rep_dirs:
        man = json.loads((d / "manifest.json").read_text())
        # Refuse anything not marked a replicate: a real result here would silently
        # widen the null and make the observed look ordinary.
        if not man.get("is_null_replicate"):
            raise SystemExit(f"{d} is NOT marked is_null_replicate; refusing to pool it")
        r = pd.read_csv(d / "per_channel.csv")
        reps.append(r[r["status"] == "ok"].set_index(KEY))

    common = obs.index
    for r in reps:
        common = common.intersection(r.index)
    print(f"tested channels: observed {len(obs)}, common across all replicates {len(common)}")
    obs = obs.loc[common]
    reps = [r.loc[common] for r in reps]

    for col in ("p_perm", "p_hc3"):
        o = stats(obs[col].to_numpy())
        nulls = [stats(r[col].to_numpy()) for r in reps]
        ks_null = np.array([s["ks"] for s in nulls])
        n_ge = int((ks_null >= o["ks"]).sum())
        emp_p = (1 + n_ge) / (len(ks_null) + 1)

        print(f"\n=== {col} (n={o['n']} channels) ===")
        print(f"  OBSERVED   KS {o['ks']:.4f}   mean {o['mean']:.4f}   frac<0.05 {o['frac_lt_05']:.4f}")
        print(f"  NULL reps  KS min {ks_null.min():.4f}  median {np.median(ks_null):.4f}  "
              f"max {ks_null.max():.4f}  (n={len(ks_null)})")
        print(f"  null mean p: {np.mean([s['mean'] for s in nulls]):.4f}   "
              f"null frac<0.05: {np.mean([s['frac_lt_05'] for s in nulls]):.4f}")
        print(f"  replicates with KS >= observed: {n_ge}/{len(ks_null)}   "
              f"empirical p = {emp_p:.4f}  (floor 1/{len(ks_null)+1} = {1/(len(ks_null)+1):.4f})")
        if n_ge == 0:
            print("  -> the observed deviation EXCEEDS every null replicate: a real anomaly,")
            print("     though with this many replicates the tail cannot be quantified further.")
        else:
            print("  -> the observed deviation is INSIDE the null's own range: on this evidence")
            print("     the vector's non-uniformity is what channel dependence produces, NOT a")
            print("     broken null, and the four mechanism fixes were aimed at a non-defect.")
    print("\nNOTE: Storey pi0 remains invalid regardless of this result, because pi0 assumes")
    print("independence and the dependence was measured directly (D222, per-pair z-sd 1.83).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
