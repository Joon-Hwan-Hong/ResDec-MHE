"""Readout R5 (review cycle 9 October 2026): does the level-trained blood score reach RADC's
pathology-adjusted decline measure beyond the level target it was trained on?

Manuscript [66] reports the within-fold Spearman of the level-trained blood score with RADC
`cogng_path_slope` (serum metabolome 0.2083, n 248, p 0.0015; five-platform 0.1632, n 321,
p 0.0045). Producer: scripts/audit/blood_vs_radc_resilience_measure.py, artifact
outputs/canonical/blood_vs_radc_resilience_measure.json. The level target, the co-pathology
resilience residual (`observed_resilience_residual`, cogn_global residualized on the co-pathology
design, fitted once over each arm's donors), itself ranks the decline measure at about 0.78, so the
raw correspondence can run through the shared level.

WHAT IS COMPUTED. The producer's estimator with the level target held fixed: inside each of the
model's five folds, on donors carrying the score, the decline measure and the level target, the
three are rank-transformed, the score ranks and the decline ranks are each residualized by OLS on
[1, level-target ranks], and the Pearson correlation of the two residuals is the fold's partial
Spearman. Folds are combined by the producer's `fisher_combine` (Fisher z weighted by n - 3).
  * p, producer scheme: the producer's within-fold permutation of the OUTCOME (2,000 draws, seed 42,
    its two-sided centred rule), recomputing the partial each draw.
  * p, Freedman-Lane: within fold, permute the decline ranks' residual on the level ranks (2,000,
    seed 42), which keeps the level-decline relationship under the null; reported as a sensitivity
    because a permuted outcome also breaks that relationship.
  * Interval: the producer's within-fold donor bootstrap (`domain_difference` scheme: resample
    donors inside each fold, 2,000 draws, seed 42, percentile), recomputing raw and partial on the
    same resample, which also gives the interval of raw minus partial. Fisher-z interval beside it.
Stored raw values are reproduced through the producer's own `within_fold` first and asserted.

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
         scripts/audit/review_cycle_readout_r5_20261009.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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

from scripts.audit import blood_vs_radc_resilience_measure as prod  # noqa: E402  main() guarded

OUT_DIR = ROOT / "outputs/canonical/review_cycle_20261009/readouts"
OUT_JSON = OUT_DIR / "r5_blood_decline_partial.json"
STORED = ROOT / "outputs/canonical/blood_vs_radc_resilience_measure.json"
ARMS = {"metabolome_253": "blood_defined_resilience",
        "stacked_346": "blood_defined_resilience_stacked"}
SCORE, LEVEL, DECLINE = "blood_score", "observed_resilience_residual", "cogng_path_slope"
N_PERM, N_BOOT, SEED = prod.N_PERM, 2000, prod.SEED


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def load_arm(subdir: str) -> pd.DataFrame:
    """The producer's own join: per-subject CSV, projid via metadata.csv, RADC slopes left-merged."""
    radc = pd.read_excel(prod.RADC)
    radc["pid"] = pd.to_numeric(radc["projid"], errors="coerce")
    meta = pd.read_csv(prod.META, low_memory=False)
    meta["pid"] = pd.to_numeric(meta["projid"], errors="coerce")
    id2pid = dict(zip(meta["ROSMAP_IndividualID"], meta["pid"]))
    radc = radc[["pid"] + list(prod.SLOPES)].dropna(subset=["pid"]).drop_duplicates("pid")
    df = pd.read_csv(ROOT / "outputs/canonical" / subdir / "blood_defined_residual_per_subject.csv")
    df["pid"] = df["ROSMAP_IndividualID"].map(id2pid)
    return df.merge(radc, on="pid", how="left")


def resid(v: np.ndarray, z: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ beta


def fold_parts(x, y, z):
    """Ranks within the fold; residuals of x-ranks and y-ranks on [1, z-ranks]."""
    rx, ry, rz = (stats.rankdata(a) for a in (x, y, z))
    return resid(rx, rz), resid(ry, rz)


def pearson(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def combine(rs, ns) -> float:
    return prod.fisher_combine(list(rs), list(ns))[0]


def readout(df: pd.DataFrame) -> dict:
    m = df[[SCORE, LEVEL, DECLINE, "fold"]].notna().all(axis=1)
    d = df[m]
    folds = sorted(d["fold"].unique())
    data = {f: tuple(d.loc[d["fold"] == f, c].to_numpy(float) for c in (SCORE, DECLINE, LEVEL))
            for f in folds}
    ns = [len(data[f][0]) for f in folds]

    def stat(fd: dict) -> tuple[float, float, float, list, list]:
        raw, part, lev, prs, pps = [], [], [], [], []
        for f in folds:
            x, y, z = fd[f]
            raw.append(float(stats.spearmanr(x, y).statistic))
            lev.append(float(stats.spearmanr(z, y).statistic))
            ex, ey = fold_parts(x, y, z)
            part.append(pearson(ex, ey))
        return combine(raw, ns), combine(part, ns), combine(lev, ns), raw, part

    raw, part, lev, raw_f, part_f = stat(data)
    blood_level = combine([float(stats.spearmanr(data[f][0], data[f][2]).statistic) for f in folds], ns)

    # permutation, producer scheme: permute the outcome within fold
    rng = np.random.default_rng(SEED)
    null_p = np.empty(N_PERM)
    for i in range(N_PERM):
        rs = []
        for f in folds:
            x, y, z = data[f]
            ex, ey = fold_parts(x, rng.permutation(y), z)
            rs.append(pearson(ex, ey))
        null_p[i] = combine(rs, ns)
    # Freedman-Lane: permute the outcome-rank residual on the level ranks within fold
    rng = np.random.default_rng(SEED)
    parts = {f: fold_parts(*data[f]) for f in folds}
    null_fl = np.empty(N_PERM)
    for i in range(N_PERM):
        null_fl[i] = combine([pearson(parts[f][0], rng.permutation(parts[f][1])) for f in folds], ns)

    def pz(obs, null):
        mu, sd = float(np.nanmean(null)), float(np.nanstd(null))
        p = float((np.sum(np.abs(null - mu) >= abs(obs - mu)) + 1) / (len(null) + 1))
        return {"null_mean": mu, "null_sd": sd, "z": (obs - mu) / sd, "p_perm": p,
                "detectable": abs(mu) + 1.96 * sd}

    # within-fold donor bootstrap, producer's domain_difference scheme
    rng = np.random.default_rng(SEED)
    b_raw, b_part = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        fd = {}
        for f in folds:
            n = len(data[f][0])
            k = rng.choice(n, size=n, replace=True)
            fd[f] = tuple(a[k] for a in data[f])
        b_raw[i], b_part[i], *_ = stat(fd)

    def q(v):
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        return [float(lo), float(hi)]

    # Fisher-z interval of the combined partial: se of the weighted mean of z with weights n-3,
    # each fold's partial z having variance 1/(n_f - 4) (one controlled variable)
    w = np.array([n - 3 for n in ns], float)
    se = float(np.sqrt(np.sum(w ** 2 / (np.array(ns) - 4.0))) / w.sum())
    zc = np.arctanh(part)
    return {
        "n": int(sum(ns)), "n_per_fold": {str(int(f)): n for f, n in zip(folds, ns)},
        "raw_fold_wise_spearman": raw,
        "raw_per_fold": {str(int(f)): r for f, r in zip(folds, raw_f)},
        "raw_boot95": q(b_raw),
        "partial_fold_wise_spearman_holding_level_target": part,
        "partial_per_fold": {str(int(f)): r for f, r in zip(folds, part_f)},
        "partial_folds_positive": int(sum(r > 0 for r in part_f)),
        "partial_boot95": q(b_part),
        "partial_fisher_z95": [float(np.tanh(zc - 1.96 * se)), float(np.tanh(zc + 1.96 * se))],
        "partial_perm_producer_scheme_outcome_permuted": pz(part, null_p),
        "partial_perm_freedman_lane": pz(part, null_fl),
        "raw_minus_partial": raw - part, "raw_minus_partial_boot95": q(b_raw - b_part),
        "context_level_target_vs_decline_fold_wise_spearman": lev,
        "context_blood_score_vs_level_target_fold_wise_spearman": blood_level,
        "bootstrap_draws_undefined": int(np.isnan(b_part).sum()),
    }


def main() -> None:
    stored = json.loads(STORED.read_text())
    inputs = {rel(p): sha(p) for p in (STORED, prod.RADC, prod.META,
                                       ROOT / "scripts/audit/blood_vs_radc_resilience_measure.py")}
    res = {"definition": {
        "claim_served": "[66] blood scores vs RADC pathology-adjusted decline (cogng_path_slope)",
        "level_target": f"{LEVEL}: cogn_global residualized on the co-pathology design, fitted once "
                        "over each arm's donors; the quantity the blood ridge was trained to predict",
        "decline_measure": f"{DECLINE} from {prod.RADC.name} (RADC rate of global decline net of "
                           "pathology)",
        "folds": "the per-subject CSV 'fold' column (the model's own five folds)",
        "partial": "within fold: ranks of score, decline, level; residualize score and decline ranks "
                   "by OLS on [1, level rank]; Pearson of residuals; producer fisher_combine "
                   "(Fisher z weighted n-3)",
        "permutation": {"draws": N_PERM, "seed": SEED,
                        "producer_scheme": "outcome permuted within fold, p two-sided around the "
                                           "null mean, (count+1)/(N+1)",
                        "freedman_lane": "decline-rank residual on level rank permuted within fold"},
        "bootstrap": {"draws": N_BOOT, "seed": SEED,
                      "scheme": "donors resampled within each fold (producer domain_difference), "
                                "raw and partial recomputed on the same resample, percentile 2.5/97.5"},
        "fisher_z_interval": "se = sqrt(sum w_f^2/(n_f-4))/sum w_f with w_f = n_f-3"},
        "arms": {}}
    for arm, subdir in ARMS.items():
        df = load_arm(subdir)
        csv = ROOT / "outputs/canonical" / subdir / "blood_defined_residual_per_subject.csv"
        inputs[rel(csv)] = sha(csv)
        # reproduce the stored raw readout through the producer's own estimator and null
        r = prod.within_fold(df, SCORE, DECLINE)
        s = stored["arms"][arm]["readouts"][SCORE]["global"]
        for k in ("fold_wise_rho", "pooled_rho", "n", "null_mean", "null_sd", "z", "p_perm"):
            assert r[k] == s[k], f"{arm} {k}: recomputed {r[k]} vs stored {s[k]}"
        out = readout(df)
        out["reproduced_stored_raw"] = {k: s[k] for k in ("fold_wise_rho", "n", "p_perm", "z")}
        out["n_rows_in_csv"] = len(df)
        res["arms"][arm] = out
        print(f"[r5] {arm} n {out['n']} raw {out['raw_fold_wise_spearman']:+.4f} "
              f"partial {out['partial_fold_wise_spearman_holding_level_target']:+.4f} "
              f"{[round(x, 4) for x in out['partial_boot95']]} "
              f"p {out['partial_perm_producer_scheme_outcome_permuted']['p_perm']:.4f} "
              f"FL p {out['partial_perm_freedman_lane']['p_perm']:.4f} "
              f"level-decline {out['context_level_target_vs_decline_fold_wise_spearman']:+.4f}")
    res["provenance"] = {"script": rel(Path(__file__).resolve()),
                         "script_sha256": sha(Path(__file__).resolve()),
                         "created_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[WROTE] {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
