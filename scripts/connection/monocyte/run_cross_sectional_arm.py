"""The monocyte CROSS-SECTIONAL arm: does blood expression track cognition measured at the same visit?

WHAT IT IS FOR. This is the weakest of the three monocyte designs in what it can claim and the
strongest in sample size, and it exists to bound the other two rather than to stand alone. Blood and
cognition are measured at the SAME visit, median gap 0.000 years, so it is purely contemporaneous: it
cannot speak to prediction, only to association. Its job is to say how much of any prognostic signal
is simply "blood reflects current cognitive state".

WHY THAT MATTERS FOR THE PROGNOSTIC ARM. If expression tracks cognition-at-draw strongly and
cognition-at-draw already predicts the subsequent slope at r +0.2013, then a prognostic association
could be entirely mediated by present state with nothing forward-looking in it. Running this arm gives
the prognostic arm's increment a number to be compared against instead of an assumption.

DONOR SET, MEASURED NOT ASSUMED. Batch A, `external_repl` role, cognition present at the draw:
**291 donors**. The recorded figure of 293 reproduces neither this filter nor its obvious variants
(all batch A with cognition gives 296; the 5 batch-A in-cohort donors account for the difference).
291 is the fully OUT-OF-COHORT count and is the one used here, so the arm shares no donor with the
model's 516.

SINGLE PLATFORM, like every monocyte design, because batch is confounded with cohort membership at
Fisher p < 1e-16.

WHAT IS CONTROLLED. Age at the draw and sex, both of which predict cognition directly. Depth-flagged
libraries are dropped explicitly, because read depth and not mapping rate is what separates a failed
library here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
DEFAULT_MATRIX = ROOT / "outputs/monocyte_quant/_matrix"
OUT = ROOT / "outputs/monocyte_quant/cross_sectional_arm.json"

ALPHAS = np.logspace(-1, 6, 29)
N_FOLDS = 5
MIN_TPM, MIN_FRAC = 1.0, 0.25


def load_sex(individual_ids: list[str]) -> dict[str, float]:
    """{individualID -> msex}. The manifest carries no sex column; substituting a constant would
    report an adjustment that never happened, so this joins it and the caller refuses if it fails."""
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md[md["ID"].notna()]
    want = set(individual_ids)
    return {r.ID: float(r.msex) for r in md.itertuples()
            if r.ID in want and pd.notna(getattr(r, "msex", None))}


def ridge_cv(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    a, b = (Xtr - mu) / sd, (Xte - mu) / sd
    ymu = ytr.mean()
    inner = list(KFold(5, shuffle=True, random_state=42).split(a))
    best_a, best_s = ALPHAS[0], np.inf
    for al in ALPHAS:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(a[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(a[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if s < best_s:
            best_s, best_a = s, al
    return Ridge(alpha=best_a).fit(a, ytr - ymu).predict(b) + ymu


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--min-donors", type=int, default=150,
                    help="refuse a partial matrix; the arm is specified at 291 donors")
    args = ap.parse_args()

    man = pd.read_csv(MANIFEST)
    tpm = pd.read_parquet(args.matrix / "gene_tpm.parquet")
    qc = pd.read_csv(args.matrix / "sample_qc.csv", index_col=0)

    arm = man[(man["batch"] == "A_novaseq_50bp")
              & (man["analysis_role"] == "external_repl")
              & man["cogn_at_draw"].notna()].copy()
    arm = arm[arm["sample"].isin(tpm.columns)]
    dropped = 0
    if "depth_flag" in qc.columns:
        bad = set(qc.index[qc["depth_flag"].astype(bool)])
        dropped = int(arm["sample"].isin(bad).sum())
        arm = arm[~arm["sample"].isin(bad)]
    arm = arm.join(qc[["num_processed"]], on="sample")
    arm = arm.sort_values("num_processed", ascending=False).drop_duplicates("individualID")

    n = arm["individualID"].nunique()
    gap = arm["gap_draw_to_visit"].abs().max()
    print(f"cross-sectional arm: {n} donors, batch A external_repl, depth-flagged dropped {dropped}")
    print(f"  max |gap| draw to cognition visit: {gap:.4f} y (contemporaneous by construction)")
    if n < args.min_donors:
        raise SystemExit(f"only {n} donors; the arm is specified at 291 and this matrix is partial "
                         f"({tpm.shape[1]} samples). Re-run when quantification completes.")

    sex = load_sex(arm["individualID"].tolist())
    missing = [i for i in arm["individualID"] if i not in sex]
    if missing:
        raise SystemExit(f"sex unavailable for {len(missing)} donors (e.g. {missing[:3]}); refusing "
                         "to substitute a constant and report an adjustment that did not happen.")

    X = tpm[arm["sample"]].T
    keep = ((X >= MIN_TPM).mean(0) >= MIN_FRAC)   # unsupervised; never touches y
    X = np.log2(X.loc[:, keep] + 1.0).to_numpy()
    y = arm["cogn_at_draw"].to_numpy(float)
    cov = np.column_stack([arm["draw_age"].to_numpy(float),
                           np.array([sex[i] for i in arm["individualID"]], float)])
    if not np.isfinite(cov).all():
        raise SystemExit("age at draw is missing for some donors; refusing to impute a covariate here")
    groups = arm["individualID"].to_numpy()
    print(f"  genes retained: {X.shape[1]} of {tpm.shape[0]}")

    gkf = GroupKFold(n_splits=N_FOLDS)
    p_expr = np.full(n, np.nan); p_cov = np.full(n, np.nan)
    for tr, te in gkf.split(X, y, groups):
        p_expr[te] = ridge_cv(np.column_stack([X[tr], cov[tr]]), y[tr],
                              np.column_stack([X[te], cov[te]]))
        p_cov[te] = ridge_cv(cov[tr], y[tr], cov[te])
    r = stats.pearsonr(p_expr, y)
    r_cov = stats.pearsonr(p_cov, y)
    r_inc = stats.pearsonr(p_expr, y - p_cov)
    det = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)))

    print(f"\n  expression + covariates -> cognition at draw : r {r.statistic:+.4f}  p {r.pvalue:.4g}")
    print(f"  covariates alone (age, sex)                  : r {r_cov.statistic:+.4f}  p {r_cov.pvalue:.4g}")
    print(f"  expression beyond covariates                 : r {r_inc.statistic:+.4f}  p {r_inc.pvalue:.4g}")
    print(f"  detectable |r| at n={n}, 80% power            : {det:.4f}")

    args.out.write_text(json.dumps({
        "n_donors": int(n), "n_genes": int(X.shape[1]), "n_depth_flagged_dropped": dropped,
        "max_abs_gap_years": float(gap), "batch": "A_novaseq_50bp external_repl only",
        "expression_vs_cognition": {"r": float(r.statistic), "p": float(r.pvalue)},
        "covariates_only": {"r": float(r_cov.statistic), "p": float(r_cov.pvalue)},
        "expression_beyond_covariates": {"r": float(r_inc.statistic), "p": float(r_inc.pvalue)},
        "detectable_r_80pct": det,
        "purpose": ("Bounds the prognostic arm. Contemporaneous by construction, so it cannot speak "
                    "to prediction; it says how much of any prognostic signal is 'blood reflects "
                    "current cognitive state'."),
        "donor_count_note": ("291 is the out-of-cohort count measured from the manifest. The recorded "
                             "293 reproduces neither this nor the all-batch-A figure of 296."),
    }, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
