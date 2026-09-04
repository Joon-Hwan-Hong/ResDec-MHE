"""Is the resilience residual AD-shaped, or is it domain-general reserve?

THE ALTERNATIVE THIS TESTS, and it is the strongest one standing against the project's headline.
The model predicts cognition after pathology is regressed out and the paper calls that resilience to
Alzheimer pathology. If the same quantity is really general cognitive or neural reserve, then the
pathology adjustment is doing less than the framing implies, and a reviewer will ask.

WHAT IS AND IS NOT ANSWERABLE FROM DATA ON DISK. The full version of the question needs motor
decline, depression, frailty and mortality, and none of those variables is in either RADC file
here; that version needs a new data request and is recorded as such rather than approximated.

WHAT IS ANSWERABLE IS SHARPER, and stays inside the outcome the estimand is built from. RADC's own
`dataset_810` carries pathology-adjusted longitudinal slopes for SIX cognitive domains, computed by
the cohort rather than by us: `cognep_path_slope` (episodic memory), `cognse_path_slope`
(semantic), `cognwo_path_slope` (working memory), `cognps_path_slope` (perceptual speed),
`cognpo_path_slope` (perceptual orientation) and `cogng_path_slope` (global). Alzheimer pathology
strikes episodic memory earliest and hardest; general reserve does not prefer a domain. **So the
profile of the residual across these six domains separates the two readings**, and it does so
without leaving cognition.

IT ALSO GIVES A CONSTRUCT CHECK FOR FREE. `cogng_path_slope` is RADC's own pathology-adjusted global
slope, an independent construction of the quantity this project builds. Agreement between them is
external validation of the target; disagreement would matter more than any downstream result.

RUN: .venv/bin/python scripts/audit/ad_specific_or_general_reserve.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import pathology_design  # noqa: E402

RADC = (Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata")
        / "dataset_810_cross-sectional_05-27-2024.xlsx")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/ad_specific_or_general_reserve.json"

DOMAINS = {"cognep_path_slope": "episodic memory", "cognse_path_slope": "semantic memory",
           "cognwo_path_slope": "working memory", "cognps_path_slope": "perceptual speed",
           "cognpo_path_slope": "perceptual orientation", "cogng_path_slope": "global"}
DEMOG = {k.replace("_path_", "_demog_"): v for k, v in DOMAINS.items()}


def corr(a: np.ndarray, b: np.ndarray) -> dict:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return {"n": int(m.sum()), "note": "too few"}
    r = stats.pearsonr(a[m], b[m])
    z = np.arctanh(r.statistic)
    se = 1 / np.sqrt(m.sum() - 3)
    return {"n": int(m.sum()), "r": round(float(r.statistic), 4),
            "ci95": [round(float(np.tanh(z - 1.96 * se)), 4),
                     round(float(np.tanh(z + 1.96 * se)), 4)],
            "p": float(r.pvalue)}


def main() -> None:
    radc = pd.read_excel(RADC).drop_duplicates("projid").set_index("projid")
    md = pd.read_csv(META, low_memory=False).drop_duplicates("projid").set_index("projid")
    common = [p for p in md.index if p in radc.index]
    d, r810 = md.loc[common], radc.loc[common]

    cog = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy(float)
    gp = pd.to_numeric(d["gpath"], errors="coerce").to_numpy(float)
    ok = np.isfinite(cog) & np.isfinite(gp)
    d, r810, cog = d[ok], r810[ok], cog[ok]
    P, _ = pathology_design(d)
    resid = cog - LinearRegression().fit(P, cog).predict(P)
    print(f"donors with cognition, gpath and a RADC row: {len(d)}")

    # The DEPLOYED residual, for the 516 who have one, as a second reading of the same construct.
    z = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    dep = {str(s): float(v) for s, v in zip(z["subject_ids"], z["target"])}
    rid = d["ROSMAP_IndividualID"].astype(str).to_numpy()
    dep_vec = np.array([dep.get(i, np.nan) for i in rid])
    construct = corr(resid, dep_vec)
    print(f"\nCONSTRUCT CHECK, this residual against the DEPLOYED fold-0 target: "
          f"r {construct.get('r')} on n {construct['n']}")

    path_arm = {v: corr(resid, pd.to_numeric(r810[k], errors="coerce").to_numpy(float))
                for k, v in DOMAINS.items()}
    demog_arm = {v: corr(resid, pd.to_numeric(r810[k], errors="coerce").to_numpy(float))
                 for k, v in DEMOG.items()}

    print("\nthe residual against RADC's own PATHOLOGY-ADJUSTED domain slopes:")
    for v, s in sorted(path_arm.items(), key=lambda kv: -abs(kv[1].get("r", 0))):
        print(f"  {v:24s} r {s['r']:+.4f}  CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  n {s['n']}")
    print("\nand against the DEMOGRAPHICS-adjusted slopes, for contrast:")
    for v, s in sorted(demog_arm.items(), key=lambda kv: -abs(kv[1].get("r", 0))):
        print(f"  {v:24s} r {s['r']:+.4f}  n {s['n']}")

    spec = [path_arm[v]["r"] for v in path_arm if v != "global"]
    ep = path_arm["episodic memory"]["r"]
    others = [path_arm[v]["r"] for v in path_arm if v not in ("global", "episodic memory")]
    print(f"\n  episodic memory {ep:+.4f} against the other four domains "
          f"{min(others):+.4f} to {max(others):+.4f}, spread {max(spec) - min(spec):.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether the resilience residual is AD-shaped, which would concentrate it in "
                    "episodic memory, or domain-general reserve, which would not prefer a domain.",
        "what_is_not_answerable_here": "Motor decline, depression, frailty and mortality are in "
                                       "NEITHER RADC file on disk. The full reserve question needs "
                                       "a new data request; this is not an approximation of it.",
        "n_donors": int(len(d)),
        "construct_check_against_the_deployed_target": construct,
        "against_pathology_adjusted_domain_slopes": path_arm,
        "against_demographics_adjusted_domain_slopes": demog_arm,
        "episodic_memory_r": ep,
        "other_four_domains_range": [round(min(others), 4), round(max(others), 4)],
        "spread_across_the_five_specific_domains": round(max(spec) - min(spec), 4),
        "how_to_read_it": "A residual concentrated in episodic memory is AD-shaped. One that is "
                          "flat across the five specific domains is domain-general, and the "
                          "pathology adjustment is doing less than the framing implies.",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
