"""Does a cognitive trajectory carry anything the residual does not already hold?

THE IDEA AND ITS PREREQUISITE. The project predicts one number anchored at death. A donor's
cognitive trajectory has more shape than that: a rate, an acceleration, a terminal drop, a
variability around its own course. Predicting those from post-mortem tissue asks what the end state
says about the path, which is a different question and far more interpretable to a clinician.

But it is only worth modelling a parameter that is not already determined by what we predict. If
curvature is a function of the slope, and the slope of the endpoint, then the "new targets" are the
old target wearing a hat. So this measures the parameters first and asks how much of each the
resilience residual already explains. Same order that closed the per-axis profile question for
nothing.

THE DATA. `dataset_877_long_05-24-2024.xlsx`, 32,512 visits over 3,804 donors, median 7 visits and
up to 30. Donors with at least five visits carry a quadratic.

THE PARAMETRISATION, chosen so the terms mean something. Time is centred on each donor's LAST
visit, so the intercept is their final level, the linear term is the rate of change AT THE END
rather than an average over decades, and the quadratic term is the acceleration. The terminal drop
is the last observation's departure from the donor's own straight line, fitted without it, which is
the standard shape of a pre-death acceleration. Variability is the residual standard deviation
around the donor's own quadratic.

WHAT WOULD MAKE THIS WORTH PURSUING. A parameter that the residual explains little of, and that is
not itself explained by the slope, is a genuinely new target. One the residual already tracks at
0.8 is not.

RUN: .venv/bin/python scripts/audit/trajectory_parameters_beyond_the_slope.py
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import pathology_design  # noqa: E402

LONG = (Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata")
        / "dataset_877_long_05-24-2024.xlsx")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/trajectory_parameters.json"
MIN_VISITS = 5


def fit_one(t: np.ndarray, y: np.ndarray) -> dict | None:
    """Trajectory parameters for one donor, with time centred on their LAST visit."""
    o = np.argsort(t)
    t, y = t[o], y[o]
    tc = t - t[-1]
    if len(t) < MIN_VISITS or np.ptp(tc) == 0:
        return None
    X = np.column_stack([tc, tc ** 2])
    q = LinearRegression().fit(X, y)
    pred = q.predict(X)
    # terminal drop: the last point's departure from a line fitted WITHOUT it
    lin = LinearRegression().fit(tc[:-1, None], y[:-1])
    drop = float(y[-1] - lin.predict(tc[-1:, None])[0])
    return {"final_level": float(q.intercept_), "rate_at_end": float(q.coef_[0]),
            "acceleration": float(q.coef_[1]), "terminal_drop": drop,
            "variability": float(np.std(y - pred, ddof=1)) if len(t) > 3 else np.nan,
            "n_visits": int(len(t)), "span_years": float(np.ptp(t))}


def main() -> None:
    lg = pd.read_excel(LONG)
    lg = lg[lg["cogn_global"].notna() & lg["fu_year"].notna()]
    rows = {}
    for pid, g in lg.groupby("projid"):
        r = fit_one(g["fu_year"].to_numpy(float), g["cogn_global"].to_numpy(float))
        if r:
            rows[str(int(pid))] = r
    tr = pd.DataFrame(rows).T
    print(f"donors with at least {MIN_VISITS} visits and a fitted trajectory: {len(tr)}")
    print(f"  visits per donor: median {tr['n_visits'].median():.0f}, "
          f"span median {tr['span_years'].median():.1f} years")

    md = pd.read_csv(META, low_memory=False).drop_duplicates("projid")
    md["ID"] = md["projid"].astype("int64").astype(str)
    md = md.set_index("ID")
    ids = [i for i in tr.index if i in md.index]
    d = md.loc[ids]
    cog = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy(float)
    gp = pd.to_numeric(d["gpath"], errors="coerce").to_numpy(float)
    ok = np.isfinite(cog) & np.isfinite(gp)
    ids = [i for i, k in zip(ids, ok) if k]
    d, cog = d[ok], cog[ok]
    P, _ = pathology_design(d)
    resid = cog - LinearRegression().fit(P, cog).predict(P)
    T = tr.loc[ids].astype(float)
    print(f"  of those, with cognition AND gpath: {len(ids)}\n")

    params = ["final_level", "rate_at_end", "acceleration", "terminal_drop", "variability"]
    vs_resid, spread = {}, {}
    print(f"{'parameter':16s} {'r with the residual':>20s} {'CI95':>22s}  {'sd':>8s}")
    for p in params:
        v = T[p].to_numpy(float)
        m = np.isfinite(v) & np.isfinite(resid)
        r = stats.pearsonr(v[m], resid[m])
        z, se = np.arctanh(r.statistic), 1 / np.sqrt(m.sum() - 3)
        ci = [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]
        vs_resid[p] = {"n": int(m.sum()), "r": round(float(r.statistic), 4),
                       "ci95": [round(c, 4) for c in ci], "p": float(r.pvalue),
                       "r2_explained_by_residual": round(float(r.statistic ** 2), 4)}
        spread[p] = round(float(np.nanstd(v)), 4)
        print(f"{p:16s} {r.statistic:+20.4f} {f'[{ci[0]:+.4f}, {ci[1]:+.4f}]':>22s}  "
              f"{np.nanstd(v):8.4f}")

    among = {}
    print("\npairwise among the trajectory parameters:")
    for a, b in combinations(params, 2):
        u, v = T[a].to_numpy(float), T[b].to_numpy(float)
        m = np.isfinite(u) & np.isfinite(v)
        r = float(np.corrcoef(u[m], v[m])[0, 1])
        among[f"{a}|{b}"] = round(r, 4)
    for k, v in sorted(among.items(), key=lambda kv: -abs(kv[1]))[:6]:
        print(f"  {k:38s} {v:+.4f}")

    # IS THE UNEXPLAINED VARIANCE SIGNAL OR ESTIMATION NOISE? A parameter fitted from nine visits
    # is measured with error, and error is unexplainable by anything. If the residual's correlation
    # RISES when the trajectories are estimated from more visits, the ceiling at five visits was
    # noise; if it is flat, the parameter really is independent.
    deep = T["n_visits"].to_numpy(float) >= 10
    by_depth = {}
    for p in params:
        v = T[p].to_numpy(float)
        row = {}
        for label, sel in (("visits_5_plus", np.ones(len(v), bool)), ("visits_10_plus", deep)):
            m = np.isfinite(v) & np.isfinite(resid) & sel
            row[label] = {"n": int(m.sum()),
                          "r": round(float(np.corrcoef(v[m], resid[m])[0, 1]), 4)}
        row["gain_with_depth"] = round(abs(row["visits_10_plus"]["r"])
                                       - abs(row["visits_5_plus"]["r"]), 4)
        by_depth[p] = row
    print("\nsignal or estimation noise: does the correlation RISE with more visits?")
    print(f"  {'parameter':16s} {'>=5 visits':>12s} {'>=10 visits':>13s} {'gain':>8s}")
    for p in params:
        b = by_depth[p]
        print(f"  {p:16s} {b['visits_5_plus']['r']:+12.4f} "
              f"{b['visits_10_plus']['r']:+13.4f} {b['gain_with_depth']:+8.4f}")

    free = {p: round(1 - vs_resid[p]["r"] ** 2, 4) for p in params}
    print("\nvariance in each parameter the residual does NOT explain:")
    for p, f in sorted(free.items(), key=lambda kv: -kv[1]):
        print(f"  {p:16s} {f:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether a cognitive trajectory carries shape the resilience residual does not "
                    "already hold, which is the prerequisite for treating trajectory parameters as "
                    "new prediction targets.",
        "source": str(LONG), "min_visits": MIN_VISITS,
        "n_donors_with_a_trajectory": int(len(tr)),
        "n_with_cognition_and_gpath": int(len(ids)),
        "median_visits": int(tr["n_visits"].median()),
        "median_span_years": round(float(tr["span_years"].median()), 1),
        "parametrisation": "time centred on each donor's LAST visit, so the intercept is their "
                           "final level, the linear term is the rate AT THE END and the quadratic "
                           "term is acceleration. Terminal drop is the last observation's departure "
                           "from a line fitted without it.",
        "against_the_residual": vs_resid,
        "sd_of_each_parameter": spread,
        "pairwise_among_parameters": among,
        "variance_the_residual_does_not_explain": free,
        "signal_or_estimation_noise": {
            "test": "the same correlation on donors with at least 10 visits. A parameter whose "
                    "correlation RISES with depth was limited by estimation noise at 5 visits; one "
                    "that is flat is genuinely independent of the residual.",
            "by_parameter": by_depth},
        "how_to_read_it": "A parameter the residual leaves largely unexplained, and that is not "
                          "itself a function of the slope, is a genuinely new target. One the "
                          "residual already tracks closely is the old target in a new coat.",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
