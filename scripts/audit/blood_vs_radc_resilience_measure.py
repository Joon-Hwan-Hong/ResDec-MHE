"""Does an ante-mortem blood score reach RADC's OWN resilience measure, or only this project's?

THE QUESTION NOBODY HAS ASKED. Every ante-mortem arm in this project is scored against a residual
this project builds: cognition at death with co-pathology regressed out. RADC ships its own
pathology-adjusted quantity for the same donors, `cogng_path_slope` in `dataset_810`, the rate of
global cognitive decline after adjusting for pathology, computed by the cohort rather than by us. It
covers 470 of the 516.

EXP-330 used the six RADC domain slopes to DESCRIBE this project's target, establishing that the
residual is AD-shaped by its profile across domains. That used them as a description. Using one as
the OUTCOME is a different question and it has never been asked. If blood reaches RADC's
construction as well as ours, the ante-mortem arc travels beyond one paper's estimand. If it reaches
only ours, that is a caveat the paper should carry rather than a defect in either quantity.

THE TWO ARE NOT THE SAME ESTIMAND AND THAT IS THE POINT. This project's target is a LEVEL, cognition
at death net of pathology. RADC's is a RATE, the slope of decline net of pathology. A blood score
fitted on the first is being asked about the second, so a weaker association is expected and the
interesting comparison is against what the MODEL reaches on the same donors, not against 1.

THE POSITIVE CONTROL DECIDES WHETHER ANY NULL HERE IS READABLE. The observed resilience residual is
itself a pathology-adjusted cognitive quantity, so it must reach `cogng_path_slope` in these donors.
EXP-330 measures it against the episodic domain slope at +0.6666. If the control fails, the join is
wrong or the two constructs are too far apart, and nothing about blood follows from the run.

AGGREGATION. The blood score is refit per fold, so every statistic is computed INSIDE a fold and
combined through Fisher's z, which is this project's standing rule. The pooled value is reported
beside it because the outcome is fixed across folds, and the two are expected to differ.

RUN: .venv/bin/python -u scripts/audit/blood_vs_radc_resilience_measure.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RADC = (Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata")
        / "dataset_810_cross-sectional_05-27-2024.xlsx")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/blood_vs_radc_resilience_measure.json"
N_PERM = 2000
SEED = 42

ARMS = {
    "metabolome_253": "blood_defined_resilience",
    "stacked_346": "blood_defined_resilience_stacked",
    "multiassay_346": "blood_defined_resilience_multiassay",
}
# Every RADC pathology-adjusted slope, so the global one is read beside the domains rather than
# alone. EXP-330 established the residual prefers episodic; whether BLOOD shares that preference is
# the same question asked of a different predictor.
SLOPES = {
    "cogng_path_slope": "global",
    "cognep_path_slope": "episodic memory",
    "cognse_path_slope": "semantic memory",
    "cognwo_path_slope": "working memory",
    "cognps_path_slope": "perceptual speed",
    "cognpo_path_slope": "perceptual orientation",
}


def fisher_combine(rs: list[float], ns: list[int]) -> tuple[float, int]:
    """Fold-wise correlations combined on the z scale, weighted by each fold's own n."""
    keep = [(r, n) for r, n in zip(rs, ns) if n > 3 and np.isfinite(r)]
    if not keep:
        return float("nan"), 0
    z = np.array([np.arctanh(np.clip(r, -0.999999, 0.999999)) for r, _ in keep])
    w = np.array([n - 3 for _, n in keep], dtype=float)
    return float(np.tanh((z * w).sum() / w.sum())), int(sum(n for _, n in keep))


def within_fold(df: pd.DataFrame, pred: str, out: str) -> dict:
    """Fold-wise Spearman, combined through Fisher z, with a within-fold permutation null.

    The null permutes the OUTCOME inside each fold, so it destroys the pairing while leaving every
    fold's size and marginal distribution where they were. A single draw at these n spans a wide
    range, so 2,000 are taken and the z is read against their spread.
    """
    rng = np.random.default_rng(SEED)
    folds = sorted(df["fold"].dropna().unique())
    rs, ns, per_fold = [], [], {}
    for f in folds:
        g = df[df["fold"] == f]
        m = g[pred].notna() & g[out].notna()
        if int(m.sum()) < 4:
            per_fold[str(int(f))] = {"n": int(m.sum()), "rho": None}
            continue
        r = float(stats.spearmanr(g.loc[m, pred], g.loc[m, out]).statistic)
        rs.append(r); ns.append(int(m.sum()))
        per_fold[str(int(f))] = {"n": int(m.sum()), "rho": round(r, 4)}
    obs, n_tot = fisher_combine(rs, ns)

    null = np.empty(N_PERM)
    for i in range(N_PERM):
        nrs, nns = [], []
        for f in folds:
            g = df[df["fold"] == f]
            m = g[pred].notna() & g[out].notna()
            if int(m.sum()) < 4:
                continue
            a = g.loc[m, pred].to_numpy()
            b = rng.permutation(g.loc[m, out].to_numpy())
            nrs.append(float(stats.spearmanr(a, b).statistic)); nns.append(int(m.sum()))
        null[i], _ = fisher_combine(nrs, nns)
    mu, sd = float(np.nanmean(null)), float(np.nanstd(null))
    z = (obs - mu) / sd if sd > 0 else float("nan")
    p = float((np.sum(np.abs(null - mu) >= abs(obs - mu)) + 1) / (N_PERM + 1))

    mm = df[pred].notna() & df[out].notna()
    pooled = (float(stats.spearmanr(df.loc[mm, pred], df.loc[mm, out]).statistic)
              if int(mm.sum()) > 3 else float("nan"))
    # the smallest |rho| this n could separate from the null at alpha 0.05, two-sided
    detectable = float(np.abs(mu) + 1.96 * sd) if sd > 0 else float("nan")
    return {"fold_wise_rho": round(obs, 4), "pooled_rho": round(pooled, 4), "n": n_tot,
            "null_mean": round(mu, 4), "null_sd": round(sd, 4), "z": round(z, 2),
            "p_perm": round(p, 5), "detectable_rho": round(detectable, 4),
            "folds_positive": int(sum(1 for r in rs if r > 0)), "n_folds": len(rs),
            "per_fold": per_fold}


def domain_difference(df: pd.DataFrame, pred: str, best: str, other: str,
                      n_boot: int = 2000) -> dict:
    """Interval on the DIFFERENCE between two domains' fold-wise correlations.

    Each domain against its own null answers a different question from whether the two DIFFER, and
    reading "one cleared and the other did not" as a difference is an error this project has made
    before. Donors are resampled WITHIN fold, both domains recomputed on the same resample, and the
    difference taken per draw, so the two sides stay paired on the donors that carry them.
    """
    rng = np.random.default_rng(SEED)
    folds = sorted(df["fold"].dropna().unique())
    idx = {f: df.index[df["fold"] == f].to_numpy() for f in folds}

    def combined(frame: pd.DataFrame, out: str) -> float:
        rs, ns = [], []
        for f in folds:
            g = frame[frame["fold"] == f]
            m = g[pred].notna() & g[out].notna()
            if int(m.sum()) < 4:
                continue
            rs.append(float(stats.spearmanr(g.loc[m, pred], g.loc[m, out]).statistic))
            ns.append(int(m.sum()))
        r, _ = fisher_combine(rs, ns)
        return r

    obs = combined(df, best) - combined(df, other)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        take = np.concatenate([rng.choice(idx[f], size=len(idx[f]), replace=True) for f in folds])
        d = df.loc[take]
        draws[i] = combined(d, best) - combined(d, other)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"difference": round(float(obs), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "excludes_zero": bool(lo > 0 or hi < 0), "n_boot": n_boot}


def main() -> int:
    radc = pd.read_excel(RADC)
    radc["pid"] = pd.to_numeric(radc["projid"], errors="coerce")
    meta = pd.read_csv(META, low_memory=False)
    meta["pid"] = pd.to_numeric(meta["projid"], errors="coerce")
    id2pid = dict(zip(meta["ROSMAP_IndividualID"], meta["pid"]))

    cols = ["pid"] + list(SLOPES)
    radc = radc[cols].dropna(subset=["pid"]).drop_duplicates("pid")

    report: dict = {"n_perm": N_PERM, "seed": SEED, "radc_source": str(RADC), "arms": {}}
    print(f"RADC dataset_810: {len(radc)} donors carry a projid\n")

    for arm, subdir in ARMS.items():
        p = ROOT / "outputs/canonical" / subdir / "blood_defined_residual_per_subject.csv"
        if not p.exists():
            print(f"{arm}: ABSENT at {p}"); continue
        df = pd.read_csv(p)
        df["pid"] = df["ROSMAP_IndividualID"].map(id2pid)
        df = df.merge(radc, on="pid", how="left")
        cov = {s: int(df[s].notna().sum()) for s in SLOPES}
        print(f"== {arm}: {len(df)} donors, RADC slope coverage {cov['cogng_path_slope']}")
        report["arms"][arm] = {"n_donors": len(df), "radc_coverage": cov, "readouts": {}}

        for pred, label in (("observed_resilience_residual", "POSITIVE CONTROL, the observed residual"),
                            ("model_residual", "the deep model's prediction"),
                            ("blood_score", "the blood score")):
            if pred not in df.columns:
                continue
            r = within_fold(df, pred, "cogng_path_slope")
            report["arms"][arm]["readouts"][pred] = {"global": r}
            print(f"   {label:42s} fold-wise {r['fold_wise_rho']:+.4f}  pooled {r['pooled_rho']:+.4f}"
                  f"  n {r['n']:3d}  z {r['z']:+5.2f}  p {r['p_perm']:.5f}"
                  f"  detects {r['detectable_rho']:.4f}  folds+ {r['folds_positive']}/{r['n_folds']}")

        # the domain profile, asked of blood the way EXP-330 asked it of the target
        prof = {}
        for s, name in SLOPES.items():
            if s == "cogng_path_slope":
                continue
            prof[name] = within_fold(df, "blood_score", s)
        report["arms"][arm]["blood_domain_profile"] = prof
        best = max(prof.items(), key=lambda kv: kv[1]["fold_wise_rho"]
                   if np.isfinite(kv[1]["fold_wise_rho"]) else -9)
        print(f"   blood's strongest domain: {best[0]} at {best[1]['fold_wise_rho']:+.4f} "
              f"(z {best[1]['z']:+.2f}, n {best[1]['n']})")

        # A preference is a claim about a DIFFERENCE, so the difference gets the interval.
        name2col = {v: k for k, v in SLOPES.items()}
        diffs = {}
        for other in prof:
            if other == best[0]:
                continue
            d = domain_difference(df, "blood_score", name2col[best[0]], name2col[other])
            diffs[f"{best[0]} minus {other}"] = d
            flag = "EXCLUDES ZERO" if d["excludes_zero"] else "covers zero"
            print(f"      vs {other:24s} {d['difference']:+.4f} "
                  f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]  {flag}")
        report["arms"][arm]["blood_domain_differences"] = diffs
        n_excl = sum(1 for d in diffs.values() if d["excludes_zero"])
        print(f"      {n_excl} of {len(diffs)} domain differences exclude zero")
        print()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
