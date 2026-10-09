"""R3b (post-hoc diagnostic beside R3, not pre-registered): does the sex-only serum prediction of
each brain protein track the measured protein beyond age at death and post-mortem interval in the
scoring donors themselves?

R3 adjusted serum features and protein targets for sex, age and PMI with a training-donor fit before
refitting the ridge, and no protein passed BH. The meta-review conditioning readout
(outputs/canonical/meta_review_20261008/serum_vgf/serum_vgf_conditioning.json) instead conditioned
the published predictions, in the scoring donors, on cognition, pathology and age, and the ten
partials stayed at 0.16 to 0.26. This diagnostic reads the published sex-only predictions (the
reproduced per-donor table of R3 step 1) and computes, per protein over its scoring donors, the
partial Pearson of the serum prediction with the measured value as scored ('measured_as_scored',
the producer's sex-residualized scale) holding [age at death], [PMI] and [age at death, PMI] fixed
by least squares on an intercept plus covariates; analytic two-sided t on n - 2 - k df; BH over all
67 proteins with the producer's bh(). Complete cases. No model is fitted.

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
    scripts/audit/review_cycle_readout_r3b_20261009.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PER_DONOR = ROOT / ("outputs/canonical/review_cycle_20261009/readouts/r3_producer_rerun_sexadj/"
                    "serum_predicts_brain_proteins_sexadj_per_donor.csv")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
R3 = ROOT / "outputs/canonical/review_cycle_20261009/readouts/r3_serum_age_pmi.json"
OUT = ROOT / "outputs/canonical/review_cycle_20261009/readouts/r3b_posthoc_age_pmi_conditioning.json"
SETS = {"age": ["age_death"], "pmi": ["pmi"], "age_pmi": ["age_death", "pmi"]}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bh(ps):  # the producer's bh(), copied so this file imports nothing that runs a screen
    ps = np.asarray(ps); m = len(ps); o = np.argsort(ps); q = np.empty(m); prev = 1.0
    for rank, i in enumerate(o[::-1]):
        prev = min(prev, ps[i] * m / (m - rank)); q[i] = prev
    return q


def partial(x, y, Z):
    Z = np.column_stack([np.ones(len(x)), Z])
    ex = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ey = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 2 - (Z.shape[1] - 1)
    t = r * np.sqrt(df / (1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), df)), int(len(x))


def main() -> None:
    pdn = pd.read_csv(PER_DONOR)
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    cov = md[["age_death", "pmi"]].apply(pd.to_numeric, errors="coerce")
    r3 = json.loads(R3.read_text())
    rows = {}
    for prot, g in pdn.groupby("protein"):
        g = g.join(cov, on="individualID")
        x, y = g["serum_prediction"].to_numpy(float), g["measured_as_scored"].to_numpy(float)
        rec = {"n_scoring": int(len(g)), "r_unconditioned": float(np.corrcoef(x, y)[0, 1])}
        for name, cols in SETS.items():
            ok = np.isfinite(g[cols].to_numpy(float)).all(1)
            r, p, n = partial(x[ok], y[ok], g.loc[ok, cols].to_numpy(float))
            rec[name] = {"r": r, "p": p, "n": n}
        rows[prot] = rec
    prots = sorted(rows)
    for name in SETS:
        q = bh([rows[p][name]["p"] for p in prots])
        for p, qq in zip(prots, q):
            rows[p][name]["q_BH"] = float(qq)
    surv = {name: sorted(p for p in prots if rows[p][name]["q_BH"] < 0.05) for name in SETS}
    out = {"readout": "R3b post-hoc diagnostic (not pre-registered)",
           "estimand": "per protein, partial Pearson of the published sex-only serum prediction with the "
                       "measured value as scored, holding age at death and/or PMI fixed in the scoring "
                       "donors; BH over 67",
           "n_proteins": len(prots), "surviving_BH_0.05": surv,
           "unconditioned_check": "r_unconditioned equals the published r per protein (asserted to 1e-3)",
           "proteins": rows,
           "provenance": {"created_utc": datetime.now(timezone.utc).isoformat(),
                          "script": str(Path(__file__).resolve().relative_to(ROOT)),
                          "script_sha256": sha(Path(__file__).resolve()),
                          "inputs": {str(p.relative_to(ROOT)): sha(p) for p in (PER_DONOR, META, R3)},
                          "seed": "none (analytic tests)"}}
    stored = json.loads((PER_DONOR.parent / "serum_predicts_brain_proteins_sexadj.json").read_text())["rows"]
    for s in stored:
        if abs(rows[s["protein"]]["r_unconditioned"] - s["r"]) > 1e-3:
            raise RuntimeError(f"{s['protein']}: unconditioned r {rows[s['protein']]['r_unconditioned']} vs {s['r']}")
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for p in sorted(prots, key=lambda k: rows[k]["age_pmi"]["p"])[:14]:
        r = rows[p]
        print(f"{p:8s} n {r['n_scoring']} r {r['r_unconditioned']:+.4f} | age {r['age']['r']:+.4f} q {r['age']['q_BH']:.4f} "
              f"| pmi {r['pmi']['r']:+.4f} q {r['pmi']['q_BH']:.4f} | age+pmi {r['age_pmi']['r']:+.4f} "
              f"p {r['age_pmi']['p']:.2g} q {r['age_pmi']['q_BH']:.4f}")
    print({k: len(v) for k, v in surv.items()}, surv["age_pmi"])
    print(f"[WROTE] {OUT}")


if __name__ == "__main__":
    main()
