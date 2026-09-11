"""The monocyte RESILIENCE arm: does ante-mortem blood expression predict the resilience residual?

WHAT MAKES THIS THE ARM THAT CONNECTS TO THE MODEL. Every other blood modality in this project answers
"does blood track cognition". This one is scored against the SAME residual construct the snRNA model
predicts, so its number is directly comparable to the composite's, and it is the only ante-mortem
modality in the model's own measurement class (RNA-seq).

BATCH B ALONE, AND THAT IS THE DESIGN RATHER THAN AN OMISSION. Sequencing batch is confounded with
cohort membership at Fisher p < 1e-16: batch A holds 310 donors of whom only 5 are in the 516, batch B
holds 249 of whom 136 are. A conventional held-out split would therefore train on 76 bp HiSeq and test
on 50 bp NovaSeq, and no null would be interpretable. So the split is **136 in-cohort TRAIN against 109
out-of-cohort TEST, all batch B, one platform**, which is a genuine out-of-cohort generalisation test
with the platform held fixed. Counts verified against the manifest, not assumed.

THE TARGET IS BUILT HERE, AND ITS COEFFICIENTS ARE FIT ON TRAIN DONORS ONLY. `has_resilience_target`
in the manifest means the donor has the pathology and cognition needed to COMPUTE the residual, not
that one exists precomputed. The construction matches the deployed target exactly, read from the
`residual_target_fold0.npz` betas rather than from a design document: 7 continuous pathology axes, the
2 sparse axes as PRESENT/ABSENT indicators, and a missingness indicator for every axis that has one.

    target = cogn_global - (alpha + sum_k beta_k * pathology_k)

Fitting alpha and beta on the TRAINING donors and applying them to the test donors mirrors how the
deployed per-fold target is built, and is what keeps the test donors out of their own target. Fitting
on all 245 would leak the test donors' cognition into the quantity being predicted.

WHAT IS CONTROLLED. Age at death and sex, because both predict cognition directly. Read depth is
handled by dropping depth-flagged libraries explicitly: `Sample_053` has a normal 47.4 percent mapping
rate and 50,064 reads, so a mapping-rate filter would pass it.

WHAT IS NOT CLAIMED. A positive result here says an ante-mortem blood measurement carries resilience
information. It does NOT say blood beats brain: the paired comparison on shared donors did not separate
the two for the earlier blood arms (Williams t +1.275, p 0.2070), and this arm has no such comparison
built in.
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
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
DEFAULT_MATRIX = ROOT / "outputs/monocyte_quant/_matrix"
OUT = ROOT / "outputs/monocyte_quant/resilience_arm.json"

CONT = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4", "ci_num2_gct", "ci_num2_mct"]
SPARSE = ["dlbdx", "hspath_typ"]
ALPHAS = np.logspace(-1, 6, 29)
MIN_TPM, MIN_FRAC = 1.0, 0.25


def load_metadata(individual_ids: list[str]) -> pd.DataFrame:
    """metadata.csv indexed by individualID, via the ROSMAP clinical projid crosswalk."""
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md[md["ID"].notna()].drop_duplicates("ID").set_index("ID")
    return md.reindex([i for i in individual_ids if i in md.index])


def pathology_design(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """The deployed target's design matrix: 7 continuous axes, 2 binarised sparse, missingness flags."""
    X, names = [], []
    for c in CONT:
        v = pd.to_numeric(d[c], errors="coerce")
        X.append(v.fillna(v.mean()).to_numpy()); names.append(c)
        if v.isna().any():
            X.append(v.isna().astype(float).to_numpy()); names.append(c + "_missing")
    for c in SPARSE:
        v = pd.to_numeric(d[c], errors="coerce")
        b = (v > 0).astype(float); b[v.isna()] = 0.0
        X.append(np.asarray(b, float)); names.append(c + "_bin")
        if v.isna().any():
            X.append(v.isna().astype(float).to_numpy()); names.append(c + "_missing")
    return np.column_stack(X), names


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
    ap.add_argument("--min-test", type=int, default=60,
                    help="refuse a partial matrix; the arm is specified at 136 train / 109 test")
    args = ap.parse_args()

    man = pd.read_csv(MANIFEST)
    tpm = pd.read_parquet(args.matrix / "gene_tpm.parquet")
    qc = pd.read_csv(args.matrix / "sample_qc.csv", index_col=0)

    arm = man[(man["batch"] == "B_hiseq_76bp")
              & man["analysis_role"].isin(["primary_train", "primary_test"])
              & man["has_resilience_target"].astype(str).isin(["True", "1"])].copy()
    arm = arm[arm["sample"].isin(tpm.columns)]
    dropped = 0
    if "depth_flag" in qc.columns:
        bad = set(qc.index[qc["depth_flag"].astype(bool)])
        dropped = int(arm["sample"].isin(bad).sum())
        arm = arm[~arm["sample"].isin(bad)]
    arm = arm.join(qc[["num_processed"]], on="sample")
    arm = arm.sort_values("num_processed", ascending=False).drop_duplicates("individualID")

    md = load_metadata(arm["individualID"].tolist())
    have = set(md.index)
    missing = [i for i in arm["individualID"] if i not in have]
    if missing:
        raise SystemExit(f"metadata missing for {len(missing)} donors (e.g. {missing[:3]}); "
                         "the resilience target cannot be built for them.")
    arm = arm[arm["individualID"].isin(have)]
    md = md.reindex(arm["individualID"])

    is_train = (arm["analysis_role"] == "primary_train").to_numpy()
    n_tr, n_te = int(is_train.sum()), int((~is_train).sum())
    print(f"resilience arm: {n_tr} train (in-cohort) / {n_te} test (out-of-cohort), batch B, "
          f"depth-flagged dropped {dropped}")
    if n_te < args.min_test:
        raise SystemExit(f"only {n_te} test donors; the arm is specified at 109 and this matrix is "
                         f"partial ({tpm.shape[1]} samples). Re-run when quantification completes.")

    # TARGET, with alpha and beta fit on TRAIN donors ONLY.
    P, pnames = pathology_design(md)
    cog = pd.to_numeric(md["cogn_global"], errors="coerce").to_numpy(float)
    if not np.isfinite(cog).all():
        raise SystemExit("cogn_global is missing for some donors with has_resilience_target set")
    ols = LinearRegression().fit(P[is_train], cog[is_train])
    y = cog - ols.predict(P)
    print(f"  target: {len(pnames)} design columns; pathology explains "
          f"{ols.score(P[is_train], cog[is_train]):.4f} of TRAIN cognition variance")
    print(f"  residual mean {y.mean():+.4f}, sd {y.std():.4f} "
          f"(train {y[is_train].mean():+.4f}, test {y[~is_train].mean():+.4f})")

    X = tpm[arm["sample"]].T
    keep = ((X >= MIN_TPM).mean(0) >= MIN_FRAC)      # unsupervised, never touches y
    X = np.log2(X.loc[:, keep] + 1.0).to_numpy()
    print(f"  genes retained: {X.shape[1]} of {tpm.shape[0]}")

    sex = pd.to_numeric(md["msex"], errors="coerce").to_numpy(float)
    age = pd.to_numeric(md["age_death"], errors="coerce").to_numpy(float)
    if not (np.isfinite(sex).all() and np.isfinite(age).all()):
        raise SystemExit("age_death or msex missing for some donors; refusing to substitute a constant")
    cov = np.column_stack([age, sex])

    pred = ridge_cv(np.column_stack([X[is_train], cov[is_train]]), y[is_train],
                    np.column_stack([X[~is_train], cov[~is_train]]))
    yte = y[~is_train]
    r = stats.pearsonr(pred, yte)
    r2 = float(1 - ((yte - pred) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())
    cov_only = ridge_cv(cov[is_train], y[is_train], cov[~is_train])
    r_cov = stats.pearsonr(cov_only, yte)
    det = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n_te - 3)))

    print(f"\n  expression + covariates -> resilience residual : r {r.statistic:+.4f}  p {r.pvalue:.4g}  R2 {r2:+.4f}")
    print(f"  covariates alone (age, sex)                    : r {r_cov.statistic:+.4f}  p {r_cov.pvalue:.4g}")
    print(f"  detectable |r| at n={n_te}, 80% power           : {det:.4f}"
          f"   observed is {'ABOVE' if abs(r.statistic) > det else 'BELOW'} it")

    args.out.write_text(json.dumps({
        "n_train": n_tr, "n_test": n_te, "n_genes": int(X.shape[1]),
        "n_depth_flagged_dropped": dropped, "batch": "B_hiseq_76bp only",
        "target_design_columns": pnames,
        "train_pathology_r2_on_cognition": float(ols.score(P[is_train], cog[is_train])),
        "expression_vs_residual": {"r": float(r.statistic), "p": float(r.pvalue), "r2": r2},
        "covariates_only": {"r": float(r_cov.statistic), "p": float(r_cov.pvalue)},
        "detectable_r_80pct": det,
        "design_note": ("136 in-cohort train / 109 out-of-cohort test, batch B only. Batch is "
                        "confounded with cohort at Fisher p<1e-16, so a mixed-batch split would train "
                        "on 76bp and test on 50bp."),
        "not_claimed": ("A positive result says ante-mortem blood carries resilience information. It "
                        "does NOT say blood beats brain; no paired brain comparison is built in."),
    }, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
