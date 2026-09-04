"""Does the post-mortem resilience residual predict a LIVING donor's later rate of decline?

THE CLAIM THIS PRODUCES IS THE MANUSCRIPT'S CLOSE, and until 2026-08-27 it had no producer in the
tree. `outputs/canonical/modalities_snapshot/decline_clean_window.json` was written on 2026-08-19 by
something uncommitted, so the figure reproduced from nothing. This script re-derives it.

THE ENDPOINT CIRCULARITY, which is why a naive version overstates by about a third. The residual is
cognition AT DEATH minus a pathology fit, so a decline slope whose last point is that same final
visit shares an endpoint with its own predictor. EXP-155's original r +0.5228 (n 524) carried that
overlap. Dropping the final visit and requiring a widening gap between the last USED visit and death
removes it: the association falls once, then holds.

WHY THE SWEEP IS THE RESULT RATHER THAN ANY SINGLE WINDOW. A proximity-to-death artifact keeps
decaying as the gap widens. A real prospective association does not. Reading the four windows
together is what separates those, so report the sweep and never one cut alone.

Slope is OLS of cogn_global on age_at_visit over the retained visits, requiring MIN_VISITS. A
positive correlation means a higher residual (more resilient) goes with a less negative slope.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
DS = B / "metadata/from_proj_molecular_determinants"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/modalities_snapshot/decline_clean_window.json"
STORED = OUT

MIN_VISITS = 3
GAPS = (0.0, 1.0, 2.0, 3.0)


def num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def residual_by_id() -> dict[str, float]:
    """Per-donor resilience residual, pooled over the fold caches that define it."""
    out: dict[str, float] = {}
    for f in range(5):
        z = np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)
        ids = [str(x) for x in z["subject_ids"]]
        for i, t in zip(ids, np.asarray(z["target"], float)):
            out.setdefault(i, float(t))
    return out


def slopes(min_gap: float) -> dict[str, float]:
    """OLS slope of cogn_global on age, over visits at least `min_gap` years before death.

    The final visit is excluded by construction whenever min_gap is above zero, which is the
    endpoint correction; at min_gap 0 the shared endpoint is still present and that window is
    reported to show what the correction costs.
    """
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    adeath = {str(i): num(a) for i, a in zip(clin["individualID"].astype(str), clin["age_death"])}

    lg = pd.read_csv(DS / "dataset_810_long_10-30-2023.csv", low_memory=False)
    lg["ID"] = lg["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    lg = lg[lg["ID"].notna()]

    out: dict[str, float] = {}
    for i, g in lg.groupby("ID"):
        dd = adeath.get(i)
        if dd is None or not np.isfinite(dd):
            continue
        g = g.dropna(subset=["cogn_global", "age_at_visit"])
        if g.empty:
            continue
        age = g["age_at_visit"].map(num).to_numpy(float)
        cog = g["cogn_global"].map(num).to_numpy(float)
        keep = (dd - age) >= min_gap
        if keep.sum() < MIN_VISITS:
            continue
        a, c = age[keep], cog[keep]
        if np.ptp(a) <= 0:
            continue
        out[i] = float(np.polyfit(a, c, 1)[0])
    return out


def main() -> int:
    resid = residual_by_id()
    res: dict[str, dict] = {}
    for gap in GAPS:
        sl = slopes(gap)
        ids = sorted(set(resid) & set(sl))
        x = np.array([resid[i] for i in ids], float)
        y = np.array([sl[i] for i in ids], float)
        r, p = stats.pearsonr(x, y)
        rho, _ = stats.spearmanr(x, y)
        res[f"gap{int(gap)}y"] = {"n": len(ids), "r": round(float(r), 4),
                                  "rho": round(float(rho), 4), "p": float(p)}

    res["estimand"] = (
        "Pearson and Spearman correlation between the post-mortem resilience residual and the donor's "
        "OLS slope of cogn_global on age, over visits at least gap years before death, requiring "
        f"{MIN_VISITS} such visits. Positive means a more resilient donor declines more slowly.")
    res["bounds"] = (
        "gap0y shares an endpoint with the residual (cognition at death) and is reported to show what "
        "the correction costs, never as the result. Requiring three retained visits selects donors who "
        "survived and stayed in follow-up, under-representing the fastest decliners, which restricts "
        "the outcome range and biases toward the null. Read the SWEEP: a proximity-to-death artifact "
        "keeps decaying as the gap widens, a prospective association does not.")

    if STORED.exists():
        old = json.loads(STORED.read_text())
        res["reproduces_stored"] = {
            k: {"stored": old[k], "recomputed": res[k],
                "agree": old[k]["n"] == res[k]["n"] and abs(old[k]["r"] - res[k]["r"]) < 5e-4}
            for k in old if k.startswith("gap") and k in res}

    OUT.write_text(json.dumps(res, indent=1))
    for k in (f"gap{int(g)}y" for g in GAPS):
        v = res[k]
        print(f"  {k}: n {v['n']:4d}  r {v['r']:+.4f}  rho {v['rho']:+.4f}  p {v['p']:.3g}")
    if "reproduces_stored" in res:
        bad = [k for k, v in res["reproduces_stored"].items() if not v["agree"]]
        print(f"\nreproduces stored: {'ALL' if not bad else 'MISMATCH ' + str(bad)}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
