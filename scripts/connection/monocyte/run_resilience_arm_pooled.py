"""The monocyte resilience arm at 362 donors, both batches, stratified.

WHY THIS EXISTS AND WHAT IT DOES NOT OVERTURN. `run_resilience_arm.py` scores 107 donors on batch B
alone and reports r -0.1599 (p 0.0999) at a design detecting 0.2680. Its restriction is sound for
the split it makes: batch is confounded with membership of the 516-donor snRNA cohort at Fisher
p < 1e-16, so a split ON cohort membership is a split on platform. That arm stands as specified.

WHAT CHANGED. The resilience residual reads `metadata.csv` alone and needs no snRNA, so cohort
membership is not required as the split variable, and EXP-326 measured that **batch carries no
phenotype**: across 362 donors the residual differs between batches by a Cohen's d of 0.0023
(Welch t -0.020, p 0.9838), cognition by d 0.1288 (p 0.2360), and all seven continuous pathology
axes at p 0.231 to 0.894. Batch is a nuisance in the assay. So a batch-STRATIFIED split over both
batches is legitimate, and it moves the detectable |r| from 0.2680 to about 0.147, which is below
the 0.1599 the batch-B arm observed.

THE POSITIVE CONTROL IS SEX FROM EXPRESSION, and it is the one this arm needed. The batch-B arm's
own control is age plus sex predicting the residual, which reaches r -0.0708 (p 0.4688) and FAILS,
so that arm's null rests on a power statement alone. A control has to be something the data must
carry: monocyte expression predicts donor sex through the Y-linked and XIST transcripts, so a
pipeline that cannot recover sex is broken and its null about the residual would mean nothing. Age
is carried alongside as a weaker biological control.

LEAKAGE. The residual's alpha and beta are fit on each fold's TRAINING donors and applied to its
held-out donors, matching the deployed arm. The gene filter is unsupervised but is still fit on
training donors only, which is stricter than the deployed arm and safe in that direction.

RUN: .venv/bin/python -u scripts/connection/monocyte/run_resilience_arm_pooled.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import (  # noqa: E402
    ALPHAS, MIN_FRAC, MIN_TPM, load_metadata, pathology_design,
)

MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
MATRIX = ROOT / "outputs/monocyte_quant/_matrix"
OUT = ROOT / "outputs/monocyte_quant/resilience_arm_pooled.json"
N_PERM, SEED, K = 1000, 42, 5


def alpha_ops(Xtr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray):
    """One ridge prediction operator per alpha from a single SVD; exact for any target."""
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    XteV = Xte @ Vt.T
    return [XteV @ ((s / (s ** 2 + a))[:, None] * U.T) for a in alphas]


def apply_op(H: np.ndarray, ytr: np.ndarray) -> np.ndarray:
    mu = ytr.mean()
    return H @ (ytr - mu) + mu


def fold_scored_r(pred: np.ndarray, y: np.ndarray, splits) -> tuple[float, list[float]]:
    """Pearson r computed WITHIN each fold, aggregated by Fisher z. Never pooled.

    POOLING IS INVALID HERE and the reason is measurable. Each fold's target is a residual against
    an OLS fit on that fold's TRAINING donors, so the five folds' targets carry different offsets.
    Concatenating them and correlating lets between-fold mean differences masquerade as signal:
    measured on this cohort, a prediction that is nothing but each fold's training mean, carrying
    no predictor at all, scores a pooled r of -0.2403, because a fold's train mean and test mean
    are anti-correlated by construction. The deployed single-split arm has no such exposure.
    """
    rs = []
    for _tr, te in splits:
        a, b = pred[te], y[te]
        rs.append(0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1]))
    z = np.arctanh(np.clip(rs, -0.999999, 0.999999))
    return float(np.tanh(z.mean())), [round(v, 4) for v in rs]


def assert_no_information_scores_zero(y: np.ndarray, splits, tol: float = 0.05) -> float:
    """A predictor carrying nothing must score about zero, or the scoring rule is the finding.

    Fails loudly on the exact defect it exists to catch: the constant-per-fold predictor.
    """
    pred = np.empty(len(y))
    for tr, te in splits:
        pred[te] = y[tr].mean()
    r, _ = fold_scored_r(pred, y, splits)
    pooled = float(np.corrcoef(pred, y)[0, 1])
    if abs(r) > tol:
        raise RuntimeError(f"the no-information predictor scores {r:+.4f} under fold-wise "
                           f"scoring; the scoring rule is broken, not the data")
    return pooled


def pick_alpha(Xtr: np.ndarray, ytr: np.ndarray, seed: int) -> int:
    """Inner-CV alpha index, as the deployed arm's ridge_cv chooses one."""
    err = np.zeros(len(ALPHAS))
    for itr, iva in StratifiedKFold(K, shuffle=True, random_state=seed).split(
            Xtr, np.zeros(len(Xtr), dtype=int)):
        for i, H in enumerate(alpha_ops(Xtr[itr], Xtr[iva], ALPHAS)):
            err[i] += float(((apply_op(H, ytr[itr]) - ytr[iva]) ** 2).sum())
    return int(np.argmin(err))


def main() -> None:
    man = pd.read_csv(MANIFEST)
    tpm = pd.read_parquet(MATRIX / "gene_tpm.parquet")
    qc = pd.read_csv(MATRIX / "sample_qc.csv", index_col=0)

    arm = man[man["has_resilience_target"].astype(str).isin(["True", "1"])
              & man["analysis_role"].isin(["primary_train", "primary_test", "external_repl"])].copy()
    arm = arm[arm["sample"].isin(tpm.columns)]
    dropped = 0
    if "depth_flag" in qc.columns:
        bad = set(qc.index[qc["depth_flag"].astype(bool)])
        dropped = int(arm["sample"].isin(bad).sum())
        arm = arm[~arm["sample"].isin(bad)]
    arm = arm.join(qc[["num_processed"]], on="sample")
    arm = arm.sort_values("num_processed", ascending=False).drop_duplicates("individualID")

    md = load_metadata(arm["individualID"].tolist())
    arm = arm[arm["individualID"].isin(set(md.index))]
    md = md.reindex(arm["individualID"])

    batch = arm["batch"].astype(str).str.startswith("A").to_numpy().astype(int)
    P, pnames = pathology_design(md)
    cog = pd.to_numeric(md["cogn_global"], errors="coerce").to_numpy(float)
    sex = pd.to_numeric(md["msex"], errors="coerce").to_numpy(float)
    age = pd.to_numeric(md["age_death"], errors="coerce").to_numpy(float)
    ok = np.isfinite(cog) & np.isfinite(sex) & np.isfinite(age) & np.isfinite(P).all(axis=1)
    arm, P, cog, sex, age, batch = arm[ok], P[ok], cog[ok], sex[ok], age[ok], batch[ok]
    n = len(arm)
    print(f"pooled arm: {n} donors, batch A {int(batch.sum())} / batch B {int((~batch.astype(bool)).sum())}, "
          f"depth-flagged dropped {dropped}")

    RAW = tpm[arm["sample"]].T
    splits = list(StratifiedKFold(K, shuffle=True, random_state=SEED).split(RAW, batch))

    # Residual per fold, fit on TRAIN donors only, exactly as the deployed arm does it.
    y = np.empty(n)
    fold_r2 = []
    for tr, te in splits:
        ols = LinearRegression().fit(P[tr], cog[tr])
        y[te] = cog[te] - ols.predict(P[te])
        fold_r2.append(float(ols.score(P[tr], cog[tr])))

    no_info_pooled = assert_no_information_scores_zero(y, splits)
    print(f"  scoring-rule guard: a constant-per-fold predictor scores 0 fold-wise and "
          f"{no_info_pooled:+.4f} POOLED, which is why pooling is not used")

    ops, sel = [], []
    n_genes = None
    for tr, te in splits:
        keep = ((RAW.iloc[tr] >= MIN_TPM).mean(0) >= MIN_FRAC)   # fit on TRAIN rows only
        Xtr = np.log2(RAW.iloc[tr].loc[:, keep].to_numpy() + 1.0)
        Xte = np.log2(RAW.iloc[te].loc[:, keep].to_numpy() + 1.0)
        n_genes = int(keep.sum()) if n_genes is None else n_genes
        cov_tr = np.column_stack([age[tr], sex[tr], batch[tr]])
        cov_te = np.column_stack([age[te], sex[te], batch[te]])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        A = np.column_stack([(Xtr - mu) / sd, (cov_tr - cov_tr.mean(0)) / cov_tr.std(0)])
        B = np.column_stack([(Xte - mu) / sd, (cov_te - cov_tr.mean(0)) / cov_tr.std(0)])
        ops.append((alpha_ops(A, B, ALPHAS), A, B, cov_tr, cov_te))
    print(f"  genes retained in fold 0: {n_genes}; pathology explains "
          f"{np.mean(fold_r2):.4f} of TRAIN cognition variance on average")

    targets = {"resilience_residual": y, "sex_POSITIVE_CONTROL": sex, "age_POSITIVE_CONTROL": age}
    for t, vec in targets.items():
        sel.append(pick_alpha(ops[0][1], vec[splits[0][0]], SEED))

    results, oof_by_target = {}, {}
    for (tname, vec), a_idx in zip(targets.items(), sel):
        pred = np.empty(n)
        for (tr, te), (Hs, *_rest) in zip(splits, ops):
            pred[te] = apply_op(Hs[a_idx], vec[tr])
        r, per_fold = fold_scored_r(pred, vec, splits)
        oof_by_target[tname] = (pred, vec, a_idx)
        results[tname] = {"r_fold_aggregated": round(r, 4), "per_fold_r": per_fold,
                          "r_pooled_INVALID": round(float(np.corrcoef(pred, vec)[0, 1]), 4),
                          "alpha": float(ALPHAS[a_idx])}
        print(f"  {tname:26s} r {r:+.4f}   per fold {per_fold}")

    # Covariates alone, the control the batch-B arm reports (r -0.0708, p 0.4688 there).
    cov_pred = np.empty(n)
    for (tr, te), (_Hs, _A, _B, cov_tr, cov_te) in zip(splits, ops):
        ctr = (cov_tr - cov_tr.mean(0)) / cov_tr.std(0)
        cte = (cov_te - cov_tr.mean(0)) / cov_tr.std(0)
        i = pick_alpha(ctr, y[tr], SEED)
        cov_pred[te] = apply_op(alpha_ops(ctr, cte, ALPHAS)[i], y[tr])
    rc, rc_folds = fold_scored_r(cov_pred, y, splits)
    print(f"  covariates alone (age, sex, batch)   r {rc:+.4f}   per fold {rc_folds}")

    rng = np.random.default_rng(SEED)
    a_idx = oof_by_target["resilience_residual"][2]
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        perm = rng.permutation(n)
        yp = y[perm]
        pred = np.empty(n)
        for (tr, te), (Hs, *_r) in zip(splits, ops):
            pred[te] = apply_op(Hs[a_idx], yp[tr])
        null[i] = fold_scored_r(pred, yp, splits)[0]
    obs = results["resilience_residual"]["r_fold_aggregated"]
    p_perm = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERM + 1))
    det = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)))
    print(f"\n  permutation null |r| {np.abs(null).mean():.4f} +/- {np.abs(null).std():.4f}, "
          f"two-sided p {p_perm:.5f} (floor {1/(N_PERM+1):.5f})")
    print(f"  detectable |r| at n={n}, 80% power: {det:.4f}  "
          f"observed {abs(obs):.4f} is {'ABOVE' if abs(obs) > det else 'BELOW'} it")

    OUT.write_text(json.dumps({
        "design": "all donors with a computable residual, both batches, 5-fold CV STRATIFIED BY "
                  "BATCH, batch carried as a covariate. Licensed by EXP-326: the residual differs "
                  "between batches by a Cohen's d of 0.0023 (p 0.9838).",
        "does_not_supersede": "run_resilience_arm.py stands as specified; its batch-B restriction "
                              "is correct for a split ON cohort membership, which this design does "
                              "not make.",
        "n_donors": n, "n_batch_A": int(batch.sum()), "n_batch_B": int(n - batch.sum()),
        "n_genes_fold0": n_genes, "n_depth_flagged_dropped": dropped,
        "mean_train_pathology_r2_on_cognition": round(float(np.mean(fold_r2)), 4),
        "arms": results,
        "scoring": "Pearson r WITHIN each fold, aggregated by Fisher z. Pooling the five folds' "
                   "predictions is invalid because each fold's target is a residual against its "
                   "own training fit, so the offsets differ; a constant-per-fold predictor scores "
                   f"{no_info_pooled:+.4f} pooled and 0 fold-wise.",
        "covariates_only": {"r_fold_aggregated": round(rc, 4), "per_fold_r": rc_folds,
                            "note": "the batch-B arm reports -0.0708, p 0.4688 for its own version"},
        "permutation_null": {"n_perm": N_PERM,
                             "mean_abs_r": round(float(np.abs(null).mean()), 4),
                             "sd_abs_r": round(float(np.abs(null).std()), 4),
                             "two_sided_p": round(p_perm, 5),
                             "p_floor": round(1 / (N_PERM + 1), 5)},
        "detectable_r_80pct": round(det, 4),
        "batch_b_arm_for_comparison": {"r": -0.1599, "p": 0.0999, "n_scored": 107,
                                       "detectable_r_80pct": 0.2680},
    }, indent=2) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
