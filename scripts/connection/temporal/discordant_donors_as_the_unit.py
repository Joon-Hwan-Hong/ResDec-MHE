"""Is a discordant-donor design a distinct claim, or a second analysis of the continuous result?

THE PROPOSAL. A continuous residual spends most of its power on the middle of its distribution,
where the phenotype is least clinically recognisable. The two groups a neurologist recognises are the
tails: high pathology with preserved cognition, and low pathology with impairment. A case-control
design on those tails asks a sharper question of fewer donors.

THE OBJECTION THE PROPOSAL HAS TO ANSWER, and it is the one this file measures. **Splitting a
continuous variable at its tails and running a case-control does not create information.** If the
relationship is linear and the variables are roughly Gaussian, the discrimination between tail groups
is ENTIRELY predictable from the continuous correlation, and reporting it is the same result in
clinical clothing. A tail design earns its place only if the observed separation EXCEEDS what the
continuous correlation implies, which happens when the relationship changes shape at the extremes.

THE INSTRUMENT. For each arm: the continuous correlation between the score and cognition, the OBSERVED
area under the curve separating the tail groups, and the IMPLIED area obtained by simulating data with
that same correlation, the same donor count and the same tercile selection rule, then applying the
identical group definition. **The observed value is read against the distribution of implied values.**
Inside it, the tail design is a restatement. Outside it, the tails carry shape the correlation does
not.

WHY THE COMPARISON IS NOT CIRCULAR EVEN THOUGH THE ARM IS. The model predicts cognition and the groups
differ in cognition, so a raw area under the curve is circular. The implied distribution is built from
the SAME correlation, so that circularity enters both sides equally and cancels: what is being asked
is about shape, not about whether an association exists.

PARTIAL COVERAGE IS THE SAMPLE. The quadrants are the sizes the cohort has, and the smallest is
reported with the effect its own donor count could resolve rather than dropped or waved at.

RUN: .venv/bin/python -u scripts/connection/temporal/discordant_donors_as_the_unit.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.temporal.brain_signal_in_time import oof_predictions  # noqa: E402

META = ROOT / "data/metadata_ROSMAP/metadata.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/discordant_donors_as_the_unit.json"
SEED = 42
N_SIM = 2000


def seeded(label: str) -> np.random.Generator:
    return np.random.default_rng(
        SEED ^ int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big"))


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC, by the rank identity, so no sklearn import is needed for one number."""
    a, b = score[positive], score[~positive]
    if a.size == 0 or b.size == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([a, b]))
    return float((r[:a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size))


def implied_auc(r: float, n: int, rng: np.random.Generator, n_sim: int = N_SIM) -> np.ndarray:
    """The area a tail contrast would give if the relationship were linear and Gaussian.

    Simulates a score and a cognition variable correlated at `r` over `n` donors, applies the SAME
    tercile rule the observed arm uses, and returns the resulting areas. This is the distribution
    the observed value has to leave for the tail design to be adding anything.
    """
    out = np.empty(n_sim)
    for i in range(n_sim):
        z1 = rng.standard_normal(n)
        z2 = r * z1 + np.sqrt(max(1 - r * r, 0.0)) * rng.standard_normal(n)
        q = np.quantile(z2, [1 / 3, 2 / 3])
        pos, neg = z2 > q[1], z2 <= q[0]
        keep = pos | neg
        out[i] = auc(z1[keep], pos[keep])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    args = ap.parse_args()

    pred, _fold = oof_predictions()
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    ids = [i for i in sorted(pred) if i in md.index]
    gp = pd.to_numeric(md.loc[ids, "gpath"], errors="coerce").to_numpy(float)
    cg = pd.to_numeric(md.loc[ids, "cogn_global"], errors="coerce").to_numpy(float)
    p = np.array([pred[i] for i in ids])
    ok = np.isfinite(gp) & np.isfinite(cg)
    gp, cg, p, ids = gp[ok], cg[ok], p[ok], [i for i, k in zip(ids, ok) if k]
    print(f"donors with a prediction, pathology and cognition: {len(ids)}")

    gq = np.quantile(gp, [1 / 3, 2 / 3])
    cq = np.quantile(cg, [1 / 3, 2 / 3])
    quad = {
        "resilient_high_pathology_preserved_cognition": (gp > gq[1]) & (cg > cq[1]),
        "susceptible_high_pathology_impaired_cognition": (gp > gq[1]) & (cg <= cq[0]),
        "low_pathology_impaired_cognition": (gp <= gq[0]) & (cg <= cq[0]),
        "expected_low_pathology_preserved_cognition": (gp <= gq[0]) & (cg > cq[1]),
    }
    report = {
        "question": "Whether a case-control design on the discordant tails is a distinct claim or a "
                    "restatement of the continuous correlation in clinical clothing.",
        "how_it_is_decided": "the observed area under the curve separating the tail groups against "
                             "the distribution of areas a linear Gaussian relationship of the same "
                             "correlation, donor count and tercile rule would produce",
        "n_donors": len(ids),
        "tercile_cuts": {"pathology": [round(float(v), 4) for v in gq],
                         "cognition": [round(float(v), 4) for v in cq]},
        "quadrants": {k: int(v.sum()) for k, v in quad.items()},
        "continuous_r_pathology_vs_cognition": round(float(np.corrcoef(gp, cg)[0, 1]), 4),
        "arms": {},
    }
    print("quadrant sizes:")
    for k, v in report["quadrants"].items():
        print(f"    {k:52s} {v:4d}")

    contrasts = {
        "resilient_vs_susceptible_within_high_pathology": (
            quad["resilient_high_pathology_preserved_cognition"],
            quad["susceptible_high_pathology_impaired_cognition"]),
        "preserved_vs_impaired_across_the_whole_cohort": (cg > cq[1], cg <= cq[0]),
        "resilient_vs_low_pathology_impaired": (
            quad["resilient_high_pathology_preserved_cognition"],
            quad["low_pathology_impaired_cognition"]),
    }
    for name, (pos, neg) in contrasts.items():
        keep = pos | neg
        n = int(keep.sum())
        obs = auc(p[keep], pos[keep])
        # The continuous correlation measured on the SAME donors the contrast uses, so the implied
        # distribution is built from this contrast's own relationship rather than the cohort's.
        r_here = float(np.corrcoef(p[keep], cg[keep])[0, 1])
        sim = implied_auc(r_here, n, seeded(name), args.n_sim)
        # Detectable area at 80 percent power, from the Hanley-McNeil variance at this group split.
        n1, n2 = int(pos[keep].sum()), int(neg[keep].sum())
        se0 = np.sqrt((0.25 + (n1 - 1) / 12 + (n2 - 1) / 12) / (n1 * n2))
        det = 0.5 + (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * se0
        arm = {
            "n_total": n, "n_positive": n1, "n_negative": n2,
            "observed_auc": round(obs, 4),
            "continuous_r_on_these_donors": round(r_here, 4),
            "implied_auc_mean": round(float(sim.mean()), 4),
            "implied_auc_sd": round(float(sim.std()), 4),
            "implied_auc_p05_p95": [round(float(np.percentile(sim, 5)), 4),
                                    round(float(np.percentile(sim, 95)), 4)],
            "observed_minus_implied": round(float(obs - sim.mean()), 4),
            "p_two_sided_against_implied": round(
                float(2 * min((sim >= obs).mean(), (sim <= obs).mean())), 4),
            "auc_detectable_at_80pct": round(float(det), 4),
        }
        report["arms"][name] = arm
        print(f"\n  {name}")
        print(f"    n {n} ({n1} vs {n2})  observed AUC {obs:.4f}  implied {arm['implied_auc_mean']:.4f}"
              f" +/- {arm['implied_auc_sd']:.4f}  diff {arm['observed_minus_implied']:+.4f}"
              f"  p {arm['p_two_sided_against_implied']:.4f}  detects {arm['auc_detectable_at_80pct']:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
