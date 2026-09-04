"""Is "resilience" one quantity, or one per pathology?

THE QUESTION AND WHY IT COMES FIRST. The project residualizes cognition on every measured pathology
axis at once and predicts the single number that comes out. The median donor carries four of the
axes and only five of 516 carry none, so that number is an average over several different diseases.
Resilience to amyloid is not obviously the same biology as resilience to TDP-43, to Lewy pathology
or to arteriolosclerosis, and if it is not, then one number is hiding a profile.

BUT THE PROFILE IDEA HAS A PREREQUISITE THAT CAN BE TESTED FOR NOTHING. If residualizing cognition
on one axis gives nearly the same donor ordering as residualizing on another, there is no profile to
find and the per-cell-type work that would follow is not worth running. Cognition is one variable,
the axes are correlated with each other, and each single-axis residual is cognition minus a small
correction, so they could easily agree at 0.95 and above by construction.

WHAT IS MEASURED. For each axis in the DEPLOYED design, cognition regressed on that axis alone, and
the residual kept. Then every pairwise correlation among those residuals, each residual against the
joint residual the project actually uses, and the variance each axis removes on its own. The
deployed design's own axis list is used rather than a new one: seven continuous axes plus two
sparse axes as present/absent, from `run_resilience_arm.CONT` and `.SPARSE`.

DONOR CRITERION. `cogn_global` AND `gpath`, copied from `build_sample_manifest.has_target`, which
is what the rest of the project uses. A secondary axis that is missing is mean-filled with an
indicator, exactly as the deployed target does it, so a donor is not dropped for lacking one.

RUN: .venv/bin/python scripts/audit/per_axis_resilience_profile.py
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import (  # noqa: E402
    CONT, SPARSE, pathology_design,
)

META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/per_axis_resilience_profile.json"


def one_axis(d: pd.DataFrame, axis: str, sparse: bool) -> np.ndarray:
    v = pd.to_numeric(d[axis], errors="coerce")
    if sparse:
        x = (v > 0).astype(float).fillna(0.0).to_numpy()[:, None]
    else:
        x = v.fillna(v.mean()).to_numpy()[:, None]
    miss = v.isna().to_numpy().astype(float)[:, None]
    X = np.hstack([x, miss]) if miss.any() else x
    return X


def main() -> None:
    md = pd.read_csv(META, low_memory=False)
    cog_ok = pd.to_numeric(md["cogn_global"], errors="coerce").notna()
    gp_ok = pd.to_numeric(md["gpath"], errors="coerce").notna()
    d = md[cog_ok & gp_ok].copy()
    cog = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy(float)
    n = len(d)
    print(f"donors with cognition AND gpath: {n}")

    axes = [(a, False) for a in CONT] + [(a, True) for a in SPARSE]
    resid, removed, present = {}, {}, {}
    for a, sp in axes:
        X = one_axis(d, a, sp)
        ols = LinearRegression().fit(X, cog)
        resid[a] = cog - ols.predict(X)
        removed[a] = round(float(ols.score(X, cog)), 4)
        present[a] = int(pd.to_numeric(d[a], errors="coerce").notna().sum())

    P, pnames = pathology_design(d)
    joint = cog - LinearRegression().fit(P, cog).predict(P)
    joint_r2 = round(float(LinearRegression().fit(P, cog).score(P, cog)), 4)
    print(f"the JOINT design removes R2 {joint_r2} of cognition over {len(pnames)} columns\n")

    print(f"{'axis':18s} {'n present':>10s} {'R2 alone':>9s} {'r vs joint':>11s}")
    vs_joint = {}
    for a, _ in axes:
        r = float(np.corrcoef(resid[a], joint)[0, 1])
        vs_joint[a] = round(r, 4)
        print(f"{a:18s} {present[a]:10d} {removed[a]:9.4f} {r:11.4f}")

    pair = {}
    vals = []
    for a, b in combinations([x for x, _ in axes], 2):
        r = float(np.corrcoef(resid[a], resid[b])[0, 1])
        pair[f"{a}|{b}"] = round(r, 4)
        vals.append(r)
    vals = np.array(vals)
    print(f"\npairwise correlation among the single-axis residuals, {len(vals)} pairs:")
    print(f"  min {vals.min():.4f}   median {np.median(vals):.4f}   max {vals.max():.4f}")
    lo = sorted(pair.items(), key=lambda kv: kv[1])[:5]
    print("  least alike: " + ", ".join(f"{k} {v:.4f}" for k, v in lo))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether residualizing cognition on one pathology axis gives a materially "
                    "different donor ordering from residualizing on another, which is the "
                    "prerequisite for treating resilience as a profile rather than a scalar.",
        "donor_criterion": "cogn_global AND gpath, as build_sample_manifest.has_target defines it",
        "n_donors": n,
        "axes": [a for a, _ in axes],
        "n_present_per_axis": present,
        "variance_each_axis_removes_alone": removed,
        "joint_design_r2": joint_r2, "joint_design_columns": len(pnames),
        "single_axis_residual_vs_joint_residual": vs_joint,
        "pairwise_among_single_axis_residuals": {
            "n_pairs": int(len(vals)),
            "min": round(float(vals.min()), 4),
            "median": round(float(np.median(vals)), 4),
            "max": round(float(vals.max()), 4),
            "all": pair},
        "how_to_read_it": "A median pairwise correlation near 1 means the axes are not separable "
                          "in this outcome and a per-axis profile has nothing to profile. Values "
                          "well below 1 mean the single number the project predicts is an average "
                          "over orderings that differ.",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
