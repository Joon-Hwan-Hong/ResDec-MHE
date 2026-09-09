"""Build the blood-defined resilience score the tissue interpretability suite can split donors on.

WHAT THIS IS FOR. The interpretability producers take `--residual-csv` and split donors on a
`residual` column; they read nothing else about the model. That seam lets the same tissue
instruments that characterise the model's own resilient/vulnerable contrast be pointed at a
contrast defined entirely OUTSIDE the tissue, by serum. This producer writes the CSVs.

THREE SPLITS ARE WRITTEN, over the SAME donors, so their orderings are comparable:

  blood     the out-of-fold serum ridge prediction of the co-pathology resilience residual,
            which is what "blood calls this donor resilient" means;
  model     the deployed model residual (target minus prediction) restricted to those donors;
  observed  the co-pathology resilience residual itself, the quantity blood is predicting.

The third is not decoration. Blood and the model differ in TWO ways at once, the modality and the
estimand: the model's residual is its signed error against raw cognition, the blood score predicts
cognition beyond pathology. Without the observed residual in the same donors there is no way to say
whether a disagreement between the first two is about blood or about the estimand.

THE SCORE IS OUT OF FOLD, on the model's own folds. A donor's serum prediction comes from a ridge
fitted on the training donors of the fold that holds them out, with below-detection filling, log,
detection and variance QC, standardisation and the alpha search all fitted on training donors only.
The pipeline is imported from the deployed serum arm rather than retyped, so the score is the same
object behind the published metabolome arm.

THE TARGET IS FIXED, NOT REFIT PER FOLD, and that is what makes one pooled quantile split legal.
A target refit inside each fold carries a different offset per fold, and pooling predictions against
it lets between-fold mean differences read as signal. Here the co-pathology residual is fitted once
over the serum donors and every fold predicts the same quantity, so the five folds' predictions live
on one scale and a single quartile cut is well defined. The producer asserts it: a predictor that is
nothing but each fold's training mean is scored both pooled and fold-wise, and both must sit at zero.

COVERAGE IS PARTIAL AND THAT IS THE DATA. 253 of the 516 model-cohort donors carry a serum
metabolome. Every number here is computed on those 253, and the model comparison is restricted to
the same 253 rather than read against the full cohort.

RUN: .venv/bin/python -u scripts/connection/modalities/build_blood_defined_resilience_score.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import (  # noqa: E402
    AXES, N_NULL, SEED, fitpred, load,
)
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)
from src.data.splits import load_splits  # noqa: E402

SPLITS = ROOT / "outputs/splits.json"
PRECOMPUTED = ROOT / "data/precomputed"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
MODEL_RESIDUAL = ROOT / "outputs/canonical/interpretability/residual_per_subject.csv"
OUT_DIR = ROOT / "outputs/canonical/blood_defined_resilience"

ASSAY = "metabolon"
TARGET = "cogn_global"
SPARSE = ["dlbdx", "hspath_typ"]


def _fixed_resilience_target(ids: list[str]) -> tuple[np.ndarray, list[str], int]:
    """The co-pathology resilience residual for `ids`, fitted ONCE over them.

    The design is the deployed serum arm's: seven continuous axes, two sparse axes as
    present/absent, and a missingness indicator for every axis that has one. Returns the residual
    aligned to `ids`, the design column names, and the number of donors the OLS was fitted on.
    """
    md = pd.read_csv(META, low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    d = md.loc[ids].reset_index()
    d2, ind_names = missingness_indicators(
        binarize_axes(d, SPARSE, missing="nan"),
        AXES + [f"{c}_bin" for c in SPARSE], fill=0.0, return_names=True,
    )
    design = AXES + [f"{c}_bin" for c in SPARSE] + ind_names
    fit = fit_pathology_residual(d2, target=TARGET, axes=design)
    return apply_residual(d2, target=TARGET, fit=fit), design, int(fit["n_train"])


def _fold_wise_r(pred: np.ndarray, y: np.ndarray, folds: list[np.ndarray]) -> tuple[float, list[float]]:
    """Pearson r inside each fold, aggregated by Fisher z."""
    rs = []
    for te in folds:
        a, b = pred[te], y[te]
        rs.append(0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1]))
    return float(np.tanh(np.arctanh(np.clip(rs, -0.999999, 0.999999)).mean())), [round(v, 4) for v in rs]


def main() -> None:
    frame, feat, dolog = load(ASSAY)
    splits = load_splits(str(SPLITS))
    cohort = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    have = set(frame.index.astype(str))
    ids = [d for d in cohort if d in have]
    n = len(ids)
    pos = {d: i for i, d in enumerate(ids)}
    print(f"model cohort {len(cohort)} donors; {n} carry a {ASSAY} serum metabolome "
          f"({frame.shape[1]} raw columns, {len(feat)} numeric analytes)")

    y, design, n_target_fit = _fixed_resilience_target(ids)
    finite = np.isfinite(y)
    if not finite.all():
        raise RuntimeError(f"{int((~finite).sum())} of {n} donors have no computable residual; the "
                           f"deployed criterion is cognition AND gpath and both were present")
    print(f"co-pathology resilience residual: fitted once over {n_target_fit} donors, "
          f"{len(design)} design columns, sd {y.std():.4f}")

    score = np.full(n, np.nan)      # the deployed ridge's prediction, training-mean offset removed
    raw_score = np.full(n, np.nan)  # the same prediction with the offset still on it
    fold_of = np.full(n, -1, dtype=int)
    folds: list[np.ndarray] = []
    n_feat_kept = []
    alphas = []
    offsets = []
    for f, fold in enumerate(splits["folds"]):
        tr = [d for d in fold["train"] if d in pos]
        te = [d for d in fold["val"] if d in pos]
        Ltr, Lte, mask = prepared(frame, feat, dolog, tr, te)
        ytr = y[[pos[d] for d in tr]]
        # `fitpred` standardises on its own training block, exactly as the deployed arm calls it,
        # and returns the ridge's prediction of `y - ytr.mean()` with `ytr.mean()` added back.
        pred, alpha = fitpred(Ltr, ytr, Lte)
        te_idx = np.array([pos[d] for d in te])
        raw_score[te_idx] = pred
        # THE FOLD OFFSET IS REMOVED, and it is not a cosmetic choice. `ytr.mean()` is a location
        # constant that differs per fold, and under leave-fold-out it is a decreasing function of
        # the held-out donors' own mean, so it carries ANTI-information about them: measured on
        # this cohort a predictor that is nothing but each fold's training mean scores a pooled r
        # of -0.1517 against the target. Carrying it into one pooled quantile split would let that
        # between-fold structure decide quartile membership. Subtracting a training-only constant
        # uses no held-out information, and the five folds then share a centre.
        score[te_idx] = pred - ytr.mean()
        fold_of[te_idx] = f
        folds.append(te_idx)
        n_feat_kept.append(int(mask.sum()))
        alphas.append(float(alpha))
        offsets.append(float(ytr.mean()))
        print(f"  fold {f}: {len(tr)} train / {len(te)} held out with serum, "
              f"{int(mask.sum())} analytes survive the training QC, alpha {alpha:g}, "
              f"training-mean offset {ytr.mean():+.4f}")
    if not np.isfinite(score).all():
        raise RuntimeError("a donor with serum was never held out; the folds do not cover the cohort")

    # THE SCORING GUARD. A predictor carrying nothing about the individual donor must not be able
    # to rank donors. Built as the pipeline builds a score and passed through the SAME centring,
    # the constant-per-fold predictor collapses to exactly zero and ranks nobody; without the
    # centring it does not, and the value it reaches is printed so the reason is visible rather
    # than asserted.
    noinfo_raw = np.empty(n)
    for f, te in enumerate(folds):
        noinfo_raw[te] = offsets[f]
    noinfo_pooled_raw = float(np.corrcoef(noinfo_raw, y)[0, 1])
    noinfo_fold_raw, _ = _fold_wise_r(noinfo_raw, y, folds)
    noinfo = noinfo_raw - np.array([offsets[f] for f in fold_of])
    print(f"  scoring guard: a constant-per-fold predictor scores {noinfo_pooled_raw:+.4f} pooled "
          f"and {noinfo_fold_raw:+.4f} fold-wise BEFORE the offset is removed; after it, its "
          f"spread is {noinfo.std():.2e} and it ranks nobody")
    if noinfo.std() > 1e-9:
        raise RuntimeError(f"the no-information predictor still varies by {noinfo.std():.3e} after "
                           f"centring; a pooled quantile split would inherit that structure")

    def eta2_fold(v: np.ndarray) -> float:
        """Fraction of a score's variance that sits BETWEEN folds rather than within them."""
        gm = v.mean()
        between = sum(int((fold_of == f).sum()) * (v[fold_of == f].mean() - gm) ** 2 for f in range(len(folds)))
        return float(between / ((v - gm) ** 2).sum())

    r_pooled = float(stats.pearsonr(y, score)[0])
    r_pooled_raw = float(stats.pearsonr(y, raw_score)[0])
    r_fold, per_fold = _fold_wise_r(score, y, folds)
    print(f"  between-fold share of score variance: {eta2_fold(raw_score):.4f} before centring, "
          f"{eta2_fold(score):.4f} after; pooled r vs the target moves "
          f"{r_pooled_raw:+.4f} -> {r_pooled:+.4f}")
    rng = np.random.default_rng(SEED)
    null = np.array([float(stats.pearsonr(rng.permutation(y), score)[0]) for _ in range(N_NULL)])
    z = float((r_pooled - null.mean()) / null.std(ddof=1))
    det = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)))
    print(f"blood out-of-fold score vs the residual it predicts: pooled r {r_pooled:+.4f} "
          f"(z {z:+.2f} over {N_NULL} permutations), fold-wise r {r_fold:+.4f} {per_fold}, "
          f"detectable r at n={n} is {det:.4f}")

    model = pd.read_csv(MODEL_RESIDUAL)
    model["ROSMAP_IndividualID"] = model["ROSMAP_IndividualID"].astype(str)
    model = model.set_index("ROSMAP_IndividualID")
    missing = [d for d in ids if d not in model.index]
    if missing:
        raise RuntimeError(f"{len(missing)} serum donors are absent from the deployed model "
                           f"residual, which should cover the whole cohort")
    m = model.loc[ids]
    model_resid = m["residual"].to_numpy(float)
    r_blood_model = float(stats.pearsonr(score, model_resid)[0])
    rho_blood_model = float(stats.spearmanr(score, model_resid).statistic)
    r_obs_model = float(stats.pearsonr(y, model_resid)[0])
    print(f"donor-level agreement on the same {n}: blood score vs model residual Pearson "
          f"{r_blood_model:+.4f} (Spearman {rho_blood_model:+.4f}); observed residual vs model "
          f"residual Pearson {r_obs_model:+.4f}")

    # NUCLEI RECOVERY IS A SHARED AXIS AND HAS TO BE TAKEN OUT OF ALL THREE ARMS, NOT ONE. Measured
    # on these donors the blood score runs with how many nuclei a donor's tissue yielded (Spearman
    # +0.12 against the total, +0.13 to +0.18 against individual cell types) where the model
    # residual does not. Fifteen of the 31 cell types sit at a median of zero cells, so for those a
    # split that tracks recovery contrasts donors who HAVE the cell type against donors who do not,
    # and every gene in the row separates at once. Each arm therefore also gets a yield-adjusted
    # version, built by the same regression on log total nuclei, so the adjusted arms differ from
    # each other in exactly what the raw arms differ in and nothing else.
    counts = load_pseudobulk_matrix(PRECOMPUTED, ids, field="cell_counts", log_every=0)
    total_nuclei = counts.sum(axis=1)
    covariate = np.column_stack([np.ones(n), np.log1p(total_nuclei)])
    yield_r = {}

    def yield_adjust(v: np.ndarray) -> np.ndarray:
        beta, *_ = np.linalg.lstsq(covariate, v, rcond=None)
        return v - covariate @ beta

    for name, vec in (("blood", score), ("model", model_resid), ("observed", y)):
        yield_r[name] = round(float(stats.spearmanr(vec, total_nuclei).statistic), 4)
    print(f"nuclei recovery: median {np.median(total_nuclei):.0f} per donor; Spearman against the "
          f"score is " + ", ".join(f"{k} {v:+.4f}" for k, v in yield_r.items()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = {
        "blood": ("blood_defined_residual_per_subject.csv", score,
                  "out-of-fold serum ridge prediction of the co-pathology resilience residual"),
        "model": ("model_residual_same_donors.csv", model_resid,
                  "the deployed model residual, target minus prediction, restricted to these donors"),
        "observed": ("observed_resilience_residual_same_donors.csv", y,
                     "the co-pathology resilience residual itself, the quantity blood predicts"),
        "blood_adj": ("blood_defined_residual_yield_adjusted.csv", yield_adjust(score),
                      "the blood score with log total nuclei regressed out"),
        "model_adj": ("model_residual_yield_adjusted.csv", yield_adjust(model_resid),
                      "the model residual with log total nuclei regressed out"),
        "observed_adj": ("observed_resilience_residual_yield_adjusted.csv", yield_adjust(y),
                         "the observed resilience residual with log total nuclei regressed out"),
    }
    q = 0.25
    quartiles = {}
    for arm, (fname, vec, _what) in arms.items():
        out = pd.DataFrame({
            "ROSMAP_IndividualID": ids,
            "fold": fold_of,
            "residual": vec,
            "blood_score": score,
            "observed_resilience_residual": y,
            "model_residual": model_resid,
        })
        out.to_csv(OUT_DIR / fname, index=False)
        lo, hi = np.quantile(vec, q), np.quantile(vec, 1 - q)
        quartiles[arm] = {"n_resilient": int((vec >= hi).sum()), "n_vulnerable": int((vec <= lo).sum())}
        print(f"[WROTE] {(OUT_DIR / fname).relative_to(ROOT)}  n={len(out)}  "
              f"resilient {quartiles[arm]['n_resilient']} / vulnerable {quartiles[arm]['n_vulnerable']}")

    top = {a: set(np.flatnonzero(arms[a][1] >= np.quantile(arms[a][1], 1 - q))) for a in arms}
    bot = {a: set(np.flatnonzero(arms[a][1] <= np.quantile(arms[a][1], q))) for a in arms}
    expected = round(len(top["blood"]) * len(top["model"]) / n, 1)
    overlap = {f"{a}_vs_{b}": {
        "resilient_shared": len(top[a] & top[b]), "vulnerable_shared": len(bot[a] & bot[b]),
        "expected_if_unrelated": expected,
    } for a, b in (("blood", "model"), ("blood", "observed"), ("observed", "model"),
                   ("blood_adj", "model_adj"), ("blood_adj", "observed_adj"),
                   ("observed_adj", "model_adj"), ("blood", "blood_adj"))}
    for k, v in overlap.items():
        print(f"  quartile overlap {k}: {v['resilient_shared']} resilient, "
              f"{v['vulnerable_shared']} vulnerable donors in common")

    sidecar = {
        "what": "blood-defined, model-defined and observed resilience splits over the same donors, "
                "written in the schema the interpretability producers read",
        "assay": ASSAY,
        "n_donors": n,
        "n_model_cohort": len(cohort),
        "n_donors_on_the_assay": int(frame.shape[0]),
        "coverage_note": f"{n} of the {len(cohort)} model-cohort donors carry a serum metabolome; "
                         f"every number here is computed on those {n} and the model comparison is "
                         f"restricted to the same donors",
        "target": {
            "quantity": "cogn_global residualized on the co-pathology design",
            "design_columns": design,
            "n_fitted_on": n_target_fit,
            "fixed_not_refit_per_fold": True,
            "why_that_matters": "a single pooled quantile split is only defined when every fold "
                                "predicts the same quantity",
        },
        "out_of_fold": {
            "folds": "the model's own outputs/splits.json partition",
            "n_train_with_serum": [int(len([d for d in f["train"] if d in pos])) for f in splits["folds"]],
            "n_heldout_with_serum": [int(len([d for d in f["val"] if d in pos])) for f in splits["folds"]],
            "n_analytes_after_training_qc": n_feat_kept,
            "ridge_alpha_per_fold": alphas,
        },
        "scoring_guard": {
            "constant_per_fold_predictor_pooled_r_before_centring": round(noinfo_pooled_raw, 4),
            "constant_per_fold_predictor_fold_wise_r_before_centring": round(noinfo_fold_raw, 4),
            "constant_per_fold_predictor_spread_after_centring": float(noinfo.std()),
            "why": "the fold's training mean is a decreasing function of the held-out donors' own "
                   "mean under leave-fold-out, so it carries anti-information; removing it uses "
                   "only training data and lets the five folds share one centre",
        },
        "fold_offset_removal": {
            "training_mean_offset_per_fold": [round(o, 4) for o in offsets],
            "between_fold_share_of_score_variance_before": round(eta2_fold(raw_score), 4),
            "between_fold_share_of_score_variance_after": round(eta2_fold(score), 4),
            "between_fold_share_model_residual": round(eta2_fold(model_resid), 4),
            "between_fold_share_observed_residual": round(eta2_fold(y), 4),
            "pooled_r_vs_target_before": round(r_pooled_raw, 4),
        },
        "blood_score_vs_its_target": {
            "pooled_pearson_r": round(r_pooled, 4),
            "fold_wise_pearson_r": round(r_fold, 4),
            "per_fold_r": per_fold,
            "z_over_permutation_null": round(z, 2),
            "n_permutations": N_NULL,
            "detectable_r_80pct": round(det, 4),
        },
        "donor_level_agreement": {
            "blood_vs_model_pearson": round(r_blood_model, 4),
            "blood_vs_model_spearman": round(rho_blood_model, 4),
            "observed_vs_model_pearson": round(r_obs_model, 4),
        },
        "nuclei_recovery": {
            "median_nuclei_per_donor": float(np.median(total_nuclei)),
            "spearman_score_vs_total_nuclei": yield_r,
            "adjustment": "each arm is also written with log total nuclei regressed out, the same "
                          "regression on every arm, because 15 of the 31 cell types sit at a median "
                          "of zero cells and a split that tracks recovery separates donors who have "
                          "such a cell type from donors who do not",
        },
        "quartile_split": {"fraction": q, "per_arm": quartiles, "overlap": overlap},
        "arms": {a: {"csv": arms[a][0], "residual_column_is": arms[a][2]} for a in arms},
    }
    (OUT_DIR / "blood_defined_resilience_score.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"[WROTE] {(OUT_DIR / 'blood_defined_resilience_score.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
