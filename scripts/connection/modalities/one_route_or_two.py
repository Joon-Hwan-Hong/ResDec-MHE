"""Do blood and the brain model carry the SAME information about resilience, or different information?

THE INFERENCE THIS EXISTS TO STOP. Two predictors of one target that agree with each other only weakly
look independent, and both this project's notes and the manuscript have read them that way: Results
paragraph 72 offers "the two scores agreeing at a Spearman of only 0.2800" in support of "what serum
adds is information the model does not have". That step does not follow. Two noisy measurements of ONE
underlying quantity agree with each other at the PRODUCT of their individual correlations with it,
which is low by construction, and each then carries error the other lacks, so a likelihood-ratio test
comparing a fit on one score against a fit on both improves. Weak agreement and an improving
likelihood ratio are BOTH what a single shared route predicts.

WHAT IS ACTUALLY TESTED HERE. Under one shared route with independent errors,
`r(blood, model) = r(blood, target) x r(model, target)`. So the quantity that carries information is
the GAP between the observed cross-correlation and that product. This bootstraps donors and recomputes
all three correlations on every draw, so the interval is on the gap rather than on two values read
against each other, which is the failure this project has recorded twice.

A GAP ABOVE ZERO means the two agree MORE than one route explains, which is shared method or shared
confounding rather than complementary information. A gap BELOW zero means they agree LESS than one
route predicts, which is the direction complementary information lies in. A gap whose interval spans
zero decides nothing, and that is a real answer at this sample size rather than a failure.

THE TARGET IS THE OBSERVED RESIDUAL, not either instrument's own prediction, because the question is
about two routes to one phenotype and the phenotype is the residual.

RUN: .venv/bin/python -u scripts/connection/modalities/one_route_or_two.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

SRC = _ROOT / "outputs/canonical/blood_defined_resilience/blood_defined_residual_per_subject.csv"
OUT = _ROOT / "outputs/canonical/one_route_or_two.json"
N_BOOT = 4000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--method", choices=["pearson", "spearman"], default="pearson")
    args = ap.parse_args()
    args.out = args.out.resolve()

    d = pd.read_csv(args.src)
    for c in ("blood_score", "model_residual", "observed_resilience_residual"):
        if c not in d.columns:
            raise KeyError(f"{args.src} lacks {c!r}; it carries {sorted(d.columns)}")
    d = d.dropna(subset=["blood_score", "model_residual", "observed_resilience_residual"])
    b = d["blood_score"].to_numpy(float)
    m = d["model_residual"].to_numpy(float)
    t = d["observed_resilience_residual"].to_numpy(float)
    n = len(d)

    corr = (lambda x, y: stats.pearsonr(x, y).statistic) if args.method == "pearson" else \
           (lambda x, y: stats.spearmanr(x, y).statistic)

    def triple(i):
        bb, mm, tt = b[i], m[i], t[i]
        r_bt, r_mt, r_bm = corr(bb, tt), corr(mm, tt), corr(bb, mm)
        return r_bt, r_mt, r_bm, r_bm - r_bt * r_mt

    idx = np.arange(n)
    r_bt, r_mt, r_bm, gap = triple(idx)

    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(b"one_route_or_two").digest()[:8], "big"))
    draws = []
    for _ in range(N_BOOT):
        j = rng.integers(0, n, n)
        if len(set(j.tolist())) > 3:
            g = triple(j)[3]
            if np.isfinite(g):
                draws.append(g)
    lo, hi = np.percentile(draws, [2.5, 97.5])

    verdict = ("the two agree MORE than one shared route explains, which points at shared method or "
               "shared confounding rather than at complementary information") if lo > 0 else \
              ("the two agree LESS than one shared route predicts, which is the direction "
               "complementary information lies in") if hi < 0 else \
              ("UNRESOLVED: the gap's interval spans zero, so these donors cannot separate one "
               "shared route from two. This is a statement about power, not a demonstration that "
               "the routes are the same")

    report = {
        "question": "do blood and the brain model carry the same information about the resilience "
                    "residual, or different information",
        "why_weak_agreement_is_not_evidence": "under one shared route with independent errors the "
                                              "cross-correlation IS the product of each "
                                              "instrument's own correlation with the target, so a "
                                              "low value is what one route predicts; a "
                                              "likelihood-ratio test showing blood adds to the "
                                              "model is also what one route predicts",
        "n_donors": int(n), "method": args.method, "n_boot_usable": len(draws),
        "r_blood_target": round(float(r_bt), 4),
        "r_model_target": round(float(r_mt), 4),
        "r_blood_model_observed": round(float(r_bm), 4),
        "one_route_prediction": round(float(r_bt * r_mt), 4),
        "gap_observed_minus_predicted": round(float(gap), 4),
        "gap_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "verdict": verdict,
        "bears_on": "Results paragraph 72, which offers the two scores' weak agreement in support of "
                    "'what serum adds is information the model does not have'",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"n {n} donors, {args.method}")
    print(f"  blood vs target            {r_bt:+.4f}")
    print(f"  model vs target            {r_mt:+.4f}")
    print(f"  ONE ROUTE predicts         {r_bt*r_mt:+.4f}")
    print(f"  blood vs model, OBSERVED   {r_bm:+.4f}")
    print(f"  gap                        {gap:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  "
          f"excludes zero: {report['excludes_zero']}")
    print(f"\n{verdict}")
    print(f"\n[WROTE] {args.out}")


if __name__ == "__main__":
    main()
