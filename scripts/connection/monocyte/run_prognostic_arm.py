"""The monocyte PROGNOSTIC arm: does ante-mortem blood expression predict FUTURE cognitive decline?

WHY THIS ARM AND NOT THE RESILIENCE ONE FIRST. This is the strongest clinical design the project has.
Everything in it is ante-mortem and forward-looking: blood drawn at a visit, cognition measured over
the following 8.5 years (median), slope fitted STRICTLY on post-draw visits so the D530 circularity
cannot apply. n = 270 donors, batch A only, single platform. It answers a screening question a clinic
could actually ask, rather than a question that requires the patient to have died.

THE BAR IS THE INCREMENT, NOT THE CORRELATION. Cognition measured AT the draw already predicts the
subsequent slope at r +0.2013, p 0.016. A molecular arm that reaches +0.20 has added NOTHING. So the
reported quantity is what the expression adds ON TOP of the contemporaneous cognitive score, tested
the same leak-free way the clinical-increment analysis uses: fit the clinical predictor on TRAIN
donors only, take the held-out residual, and correlate it with the expression prediction. That step
needs no fitting on the expression side and cannot leak.

WHY BATCH DOES NOT APPEAR AS A COVARIATE HERE. It cannot: this arm is batch A alone, by structure. Only
7 of 135 batch-B samples have any post-draw visit, because batch B's blood was drawn near death. Batch
is confounded with cohort membership at Fisher p < 1e-16, so a mixed-batch design would train on one
platform and test on the other. Single-platform is the design, not an omission.

WHAT IS CONTROLLED INSTEAD. Read depth, because a failed library detects a fraction of the genes and
that is measurable rather than biological: `Sample_053` has a normal 47.4 percent mapping rate and
50,064 reads. Depth-flagged samples are dropped explicitly here rather than silently upstream. Age at
draw and sex enter as covariates because both predict cognitive slope directly.

HELD-OUT BY DONOR, AND THE SPLIT IS ON DONORS NOT SAMPLES. One donor can contribute more than one
sample; splitting on samples would put the same donor on both sides and inflate everything.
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
MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
DEFAULT_MATRIX = ROOT / "outputs/monocyte_quant/_matrix"
OUT = ROOT / "outputs/monocyte_quant/prognostic_arm.json"

ALPHAS = np.logspace(-1, 6, 29)
N_FOLDS = 5
MIN_TPM, MIN_FRAC = 1.0, 0.25   # a gene must reach 1 TPM in at least a quarter of samples



def load_sex(individual_ids: list[str]) -> dict[str, float]:
    """{individualID -> msex} from metadata.csv, joined through the ROSMAP clinical crosswalk.

    metadata.csv is keyed by `projid`; the manifest and every model artifact use the `R...`
    individualID. `ROSMAP_clinical.csv` carries both.
    """
    B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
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
    """Ridge with alpha chosen by inner CV on the TRAINING rows only."""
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
    ap.add_argument("--min-donors", type=int, default=100,
                    help="refuse to run on a partial matrix; the arm is specified at n=270")
    args = ap.parse_args()

    man = pd.read_csv(MANIFEST)
    tpm = pd.read_parquet(args.matrix / "gene_tpm.parquet")
    qc = pd.read_csv(args.matrix / "sample_qc.csv", index_col=0)

    arm = man[(man["batch"] == "A_novaseq_50bp")
              & man["cogn_slope_after_draw"].notna()
              & man["n_visits_after_draw"].fillna(0).ge(3)].copy()
    arm = arm[arm["sample"].isin(tpm.columns)]
    dropped_depth = 0
    if "depth_flag" in qc.columns:
        bad = set(qc.index[qc["depth_flag"].astype(bool)])
        dropped_depth = int(arm["sample"].isin(bad).sum())
        arm = arm[~arm["sample"].isin(bad)]
    # One donor, one sample: keep the deepest, because depth drives gene detection.
    arm = arm.join(qc[["num_processed"]], on="sample")
    arm = arm.sort_values("num_processed", ascending=False).drop_duplicates("individualID")

    n_donors = arm["individualID"].nunique()
    print(f"prognostic arm: {len(arm)} samples / {n_donors} donors "
          f"(depth-flagged dropped: {dropped_depth})")
    if n_donors < args.min_donors:
        raise SystemExit(
            f"only {n_donors} donors available; the arm is specified at 270 and this matrix is "
            f"partial ({tpm.shape[1]} samples quantified). Re-run when quantification completes."
        )

    # UNSUPERVISED prevalence filter, applied once to the full matrix. It uses only expression, never
    # the outcome, so it does not leak; a filter that ranked genes by association with `y` would have
    # to move inside the fold.
    X_all = tpm[arm["sample"]].T
    keep = ((X_all >= MIN_TPM).mean(0) >= MIN_FRAC)
    X_all = np.log2(X_all.loc[:, keep] + 1.0)
    print(f"genes retained (>= {MIN_TPM} TPM in >= {MIN_FRAC:.0%} of samples): {X_all.shape[1]} "
          f"of {tpm.shape[0]}")

    y = arm["cogn_slope_after_draw"].to_numpy(float)
    clin = arm["cogn_at_draw"].to_numpy(float)
    # SEX IS JOINED HERE, NOT ASSUMED. The manifest does not carry `msex`, and the first version of
    # this script fell back to a column of zeros when it was absent, which silently DELETES the
    # covariate while the analysis still reports "adjusted for age and sex". A covariate quietly
    # replaced by a constant is worse than a crash, so this joins it from metadata.csv through the
    # projid crosswalk and refuses to continue if it cannot.
    sex = load_sex(arm["individualID"].tolist())
    missing_sex = [i for i in arm["individualID"] if i not in sex]
    if missing_sex:
        raise SystemExit(
            f"sex is unavailable for {len(missing_sex)} of {len(arm)} donors (e.g. {missing_sex[:3]}). "
            "Refusing to run: substituting a constant would report a sex adjustment that did not happen."
        )
    cov = np.column_stack([arm["draw_age"].to_numpy(float),
                           np.array([sex[i] for i in arm["individualID"]], float)])
    groups = arm["individualID"].to_numpy()

    gkf = GroupKFold(n_splits=N_FOLDS)
    p_expr = np.full(len(arm), np.nan)
    p_clin = np.full(len(arm), np.nan)
    for tr, te in gkf.split(X_all, y, groups):
        # STANDARDISATION happens inside the fold (in ridge_cv, on the training rows only). GENE
        # SELECTION does NOT: the prevalence filter above runs on the full matrix. That is deliberate
        # and defensible because the filter is UNSUPERVISED, it never touches `y`, so it cannot leak
        # outcome information. Saying it happens inside the fold, as an earlier comment here did,
        # would be describing code that does not exist.
        p_expr[te] = ridge_cv(np.column_stack([X_all.to_numpy()[tr], cov[tr]]), y[tr],
                              np.column_stack([X_all.to_numpy()[te], cov[te]]))
        p_clin[te] = ridge_cv(np.column_stack([clin[tr], cov[tr]]), y[tr],
                              np.column_stack([clin[te], cov[te]]))

    r_expr = stats.pearsonr(p_expr, y)
    r_clin = stats.pearsonr(p_clin, y)
    resid = y - p_clin
    r_inc = stats.pearsonr(p_expr, resid)
    det = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(len(y) - 3)))

    print(f"\n{'quantity':<44}{'r':>9}{'p':>11}")
    print(f"{'expression -> future slope':<44}{r_expr.statistic:>+9.4f}{r_expr.pvalue:>11.4g}")
    print(f"{'cognition at draw -> future slope (the BAR)':<44}{r_clin.statistic:>+9.4f}{r_clin.pvalue:>11.4g}")
    print(f"{'expression -> what the clinical bar LEFT':<44}{r_inc.statistic:>+9.4f}{r_inc.pvalue:>11.4g}")
    print(f"\ndetectable |r| at n={len(y)}, 80% power: {det:.4f}"
          f"   the increment is {'ABOVE' if abs(r_inc.statistic) > det else 'BELOW'} it")

    args.out.write_text(json.dumps({
        "n_samples": len(arm), "n_donors": int(n_donors),
        "n_genes": int(X_all.shape[1]), "n_depth_flagged_dropped": dropped_depth,
        "batch": "A_novaseq_50bp only (single platform by structure)",
        "expression_vs_slope": {"r": float(r_expr.statistic), "p": float(r_expr.pvalue)},
        "clinical_bar_vs_slope": {"r": float(r_clin.statistic), "p": float(r_clin.pvalue)},
        "increment_over_clinical": {"r": float(r_inc.statistic), "p": float(r_inc.pvalue)},
        "detectable_r_80pct": det,
        "note": ("The reported quantity is the INCREMENT over cognition measured at the draw, which "
                 "already predicts the slope at about r +0.20. A molecular arm reaching +0.20 has "
                 "added nothing."),
    }, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
