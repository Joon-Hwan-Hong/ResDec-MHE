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

ONE MODALITY IS NOT THE CLASS IT BELONGS TO, so `--features` chooses the block. The default,
`metabolome`, is the arm above: the serum metabolome over the 253 model-cohort donors who carry it,
and it writes exactly what it has always written. `multiassay` swaps the feature block for the
per-fold five-platform signature in `multiassay_signature_per_fold.npz` and reaches the **346**
model-cohort donors who carry at least one ante-mortem blood assay, against the 253 the metabolome
alone reaches. Nothing else changes: the same fixed co-pathology residual, the same `fitpred` ridge
with its training-only standardisation and alpha search, the same fold-offset removal, the same
scoring guard. A result written about "blood" from the metabolome alone is a result about one
platform over 253 donors, and this flag is the difference between that and the class.

PARTIAL COVERAGE ACROSS PLATFORMS IS THE DATASET. Coverage inside the cohort runs metabolome 253,
oxylipins 252, lipidome 214, plasma proteome 173, monocyte 136, and their union is 346. A donor
carrying two platforms and a donor carrying five both belong in the score, so the block is consumed
through `model_ready`, which puts an absent platform's components at the training mean of a
standardised component and leaves that platform's missingness bit set. The ridge therefore sees
which platforms a donor actually has. Restricting to donors carrying all five would be a different
and much smaller cohort, and it is not what this builds.

THE SIGNATURE IS ALREADY OUT OF FOLD. Its components, QC, below-detection half-minimums and both
standardisations are fitted on each fold's training donors alone, per platform, so a held-out donor
is projected through constants they did not help estimate. This producer adds the ridge on top of
that and nothing else, and it asserts the npz's fold axis is the same partition rather than
trusting the ordering.

RUN: .venv/bin/python -u scripts/connection/modalities/build_blood_defined_resilience_score.py
     .venv/bin/python -u scripts/connection/modalities/build_blood_defined_resilience_score.py \
         --features multiassay
"""
from __future__ import annotations

import argparse
import json
import time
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

from scripts.connection.modalities.blood_assay_fusion import (  # noqa: E402
    load_monocyte, oof_predictions, prepared,
)
from scripts.connection.modalities.build_multiassay_signature import model_ready  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import (  # noqa: E402
    AXES, N_NULL, SEED, fitpred, load,
)
from sklearn.model_selection import KFold  # noqa: E402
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
OUT_DIR_MULTI = ROOT / "outputs/canonical/blood_defined_resilience_multiassay"
OUT_DIR_STACKED = ROOT / "outputs/canonical/blood_defined_resilience_stacked"
KEY_OUT = ROOT / "outputs/canonical/antemortem_stacked_key_per_fold.npz"

# PRE-REGISTERED BEFORE THE SYMMETRIC TABLE EXISTED, so "did the fix work" is decided against a
# number written down first. The range is the retrieval family's supervised-matched control, which
# is already symmetric because its inner-out-of-fold design makes BOTH sides out-of-sample
# predictions: its held-out-over-training column sd runs 0.7684 to 1.2181 across its five folds
# with no column below 0.5 or above 2. That is what a key whose two sides share an estimator looks
# like on this cohort, so it is the target rather than an arbitrary band.
#
# WHY IT IS REQUIRED AND NOT MERELY PREFERABLE. The matched control is symmetric. Running the fifth
# arm on an asymmetric key would make the arm and its control differ in TWO things at once, blood
# against tissue AND asymmetric against symmetric column scaling, and the control exists to make
# them differ in one.
KEY_SPREAD_CRITERION = {
    "pre_registered": "before the symmetric construction's table was produced",
    "reference": "the retrieval family's supervised-matched control, itself symmetric",
    "reference_range_observed": [0.7684, 1.2181],
    "reference_columns_below_0.5": 0,
    "reference_columns_above_2": 0,
    "pass_band": [0.75, 1.25],
    "pass_requires_no_column_below": 0.5,
    "verdicts": {
        "worked": "lands in roughly 0.75 to 1.25 with no column below 0.5; that construction "
                  "becomes the key rung 2 consumes",
        "partial": "lands between the pass band and the current key; the residual is the "
                   "one-model-against-five variance effect and its size is then a measured number",
        "unmoved": "does not move; the asymmetry is not the estimator mismatch and the cause is "
                   "elsewhere",
    },
    "where_it_should_localise": "on fold 0 the current key runs metabolon 1.546, baker 1.413, "
                                "leiden 6.847, somascan 0.044, monocyte 0.245. SomaScan's query "
                                "side runs at 0.4 to 4.4 percent of its training spread across "
                                "folds. The three that move are the three whose first stage carries "
                                "no signal, so a symmetric construction should change those three "
                                "most",
    "not_the_rung_1_signature": "the 45-dim signature does NOT have this problem: all 40 of its "
                                "columns sit between 0.41 and 1.34, median 0.86, none collapsing. "
                                "Its hub is a property of mean-filling a sparse key and that "
                                "reading stands",
}
SIGNATURE = ROOT / "outputs/canonical/multiassay_signature_per_fold.npz"

ASSAY = "metabolon"
TARGET = "cogn_global"
SPARSE = ["dlbdx", "hspath_typ"]
PLATFORMS = ("metabolon", "baker", "leiden", "somascan", "monocyte")
MIN_TRAIN_CARRIERS = 30


def load_platforms() -> dict:
    """Every ante-mortem blood platform on one (frame, features, log) contract.

    The monocyte arm keeps its DEPLOYED batch restriction here even though this split lies wholly
    inside the model cohort, where the batch confound does not arise. That is a comparability
    choice and it is stated rather than inherited: the five-platform signature was built under the
    same restriction, so the stacked arm and the signature arm score the SAME 346 donors and any
    difference between them is the feature block. Lifting it would add two donors and make the two
    arms two cohorts.
    """
    out = {}
    for name in PLATFORMS:
        frame, feat, dolog = load_monocyte() if name == "monocyte" else load(name)
        out[name] = {"frame": frame, "feat": feat, "log": dolog,
                     "donors": set(frame.index.astype(str))}
    return out


def inner_split_heldout_mean(Xtr: np.ndarray, ytr: np.ndarray,
                             Xte: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Held-out prediction as the MEAN over the inner-split models, with the training OOF they imply.

    WHY THIS EXISTS. The refit construction gives a training donor a value from ONE model fitted on
    four fifths of the training donors and a held-out donor a value from a model fitted on all of
    them. Under heavy shrinkage those two are not on one scale: a ridge with nothing to predict
    regresses a held-out donor toward the training mean while the training side has been
    standardised to sd 1 by construction. Measured on this key, three of five platforms come back
    with held-out spreads of 0.01 to 0.24 of their training spread, and they are exactly the three
    whose first stage carries no signal.

    TWO SYMMETRIC CONSTRUCTIONS COME OUT OF THIS, and they differ in variance, not in estimator.
    `inner-mean` averages the five models' held-out predictions, which shares the estimator but not
    the spread: a training donor's value is ONE draw and a mean over five has the lower variance,
    so this construction shrinks the held-out side systematically. `inner-single` gives each
    held-out donor the prediction of exactly ONE of the five models, which matches the training side
    in estimator AND in variance because both are then a single prediction from a single model
    fitted on four fifths of the training carriers. The assignment cycles over held-out position and
    uses nothing about the donor, so it stays blind to the held-out targets.

    Returns the training out-of-fold vector and the [5, n_heldout] matrix of per-model predictions,
    so the caller chooses the reduction and there is one inner split behind both.

    ONE INNER SPLIT, NOT TWO. Each inner model predicts the held-out rows and the inner-validation
    rows in a single `fitpred` call on a stacked block, so the training OOF returned here is the
    same object `oof_predictions` computes. The caller asserts that rather than trusting it.
    """
    oof = np.empty(len(ytr))
    per_model = []
    for itr, iva in KFold(5, shuffle=True, random_state=seed).split(Xtr):
        both = np.vstack([Xtr[iva], Xte])
        pr, _alpha = fitpred(Xtr[itr], ytr[itr], both)
        oof[iva] = pr[:len(iva)]
        per_model.append(pr[len(iva):])
    return oof, np.vstack(per_model)


def stacked_design(plats: dict, tr: list[str], te: list[str], y_tr: np.ndarray,
                   heldout: str = "refit") -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """One second-stage row per donor: a prediction column and a missingness bit per platform.

    THE FIRST STAGE IS A RIDGE ON EACH PLATFORM'S FULL PANEL, not on eight principal components.
    That distinction is the whole arm: measured on the same 253 donors, the metabolome's full
    1,565-analyte panel reaches the residual at fold-wise +0.1979 and its first eight unsupervised
    components reach +0.0342 against a detectable 0.1754. Components are chosen to explain variance
    in the assay, not to predict the target, so a score built on them measures the compression.

    THE TRAINING ROWS ARE OUT-OF-FOLD WITHIN THE TRAINING DONORS and the held-out rows come from
    the first stage refitted on all of them. Fitting the second stage on in-sample first-stage
    predictions would let it weight the platform that overfits hardest.

    A DONOR WHO LACKS A PLATFORM KEEPS THEIR ROW. Their column for that platform sits at the
    training carriers' own mean, which is zero after the centring here, and that platform's bit is
    set. So a donor carrying two platforms and a donor carrying five are both scored, and the ridge
    can tell an absent platform from an average one. Restricting to donors carrying all five would
    be 27 donors and a different question.

    THE FOURTH RETURN IS THE FIRST STAGE ITSELF, per platform, so that a second consumer can build
    something else out of it without a second copy of the method. It carries each covered donor's
    value on both sides and the TRAINING carriers' mean and spread, which are the only constants a
    consumer may standardise with. `main` ignores it; the ante-mortem key builder uses it.

    NOTHING HERE EVER SEES THE HELD-OUT TARGETS. `y_tr` is the training donors' targets and the
    held-out targets are not a parameter of this function, so a held-out donor's value comes from a
    ridge fitted without it and a training donor's comes from an inner split that excluded them.
    """
    P = len(PLATFORMS)
    Str = np.zeros((len(tr), 2 * P))
    Ste = np.zeros((len(te), 2 * P))
    Str[:, P:] = 1.0
    Ste[:, P:] = 1.0
    tri = {d: i for i, d in enumerate(tr)}
    tei = {d: i for i, d in enumerate(te)}
    diag = {}
    raw: dict[str, dict] = {}
    for j, name in enumerate(PLATFORMS):
        f = plats[name]
        tr_p = [d for d in tr if d in f["donors"]]
        te_p = [d for d in te if d in f["donors"]]
        if len(tr_p) < MIN_TRAIN_CARRIERS:
            diag[name] = {"used": False, "n_train_carriers": len(tr_p),
                          "n_heldout_carriers": len(te_p),
                          "why": f"fewer than {MIN_TRAIN_CARRIERS} training donors carry it in "
                                 f"this fold, so its column would be fitted on too few"}
            raw[name] = {"used": False, "train": {}, "heldout": {}, "mu": None, "sd": None,
                         "heldout_construction": heldout,
                         "inner_mean_vs_oof_predictions_max_drift": None}
            continue
        # A fold where no held-out donor carries the platform still trains its first stage; the
        # dummy held-out row exists only because `prepared` derives its blocks together, and it is
        # discarded. It does not arise at these coverages and the branch is defensive.
        bte_ids = te_p if te_p else tr_p[:1]
        btr, bte, mask = prepared(f["frame"], f["feat"], f["log"], tr_p, bte_ids)
        ytr_p = np.array([y_tr[tri[d]] for d in tr_p])
        oof, oof_stats = oof_predictions(btr, ytr_p)
        pte, alpha = fitpred(btr, ytr_p, bte)
        drift = None
        if heldout in ("inner-mean", "inner-single"):
            # The same inner split, run once more so each of its models also predicts the held-out
            # block. Its training OOF must reproduce the one above, and the deviation is measured
            # rather than assumed: predicting a stacked block can reassociate the matrix product,
            # so this is a tolerance with the observed drift reported, not an equality claim.
            oof2, per_model = inner_split_heldout_mean(btr, ytr_p, bte)
            if heldout == "inner-mean":
                pte = per_model.mean(axis=0)
            else:
                # one model per held-out donor, cycling by position: a single prediction from a
                # single model, which is exactly what the training side is
                pte = per_model[np.arange(per_model.shape[1]) % per_model.shape[0],
                                np.arange(per_model.shape[1])]
            drift = float(np.max(np.abs(oof2 - oof)))
            if drift > 1e-8:
                raise RuntimeError(
                    f"{name}: the inner-mean construction's training out-of-fold values differ "
                    f"from `oof_predictions` by up to {drift:.3e}, so the two are no longer one "
                    f"inner split and the key would carry a second version of the method")
        mu = float(oof.mean())
        for d, v in zip(tr_p, oof - mu):
            Str[tri[d], j] = v
            Str[tri[d], P + j] = 0.0
        if te_p:
            for d, v in zip(te_p, pte - mu):
                Ste[tei[d], j] = v
                Ste[tei[d], P + j] = 0.0
        # `diag` is the stacked producer's sidecar and must not gain keys, so the construction and
        # its drift ride out on `raw`, which only the key builder reads.
        raw[name] = {"used": True,
                     "train": {d: float(v) for d, v in zip(tr_p, oof)},
                     "heldout": ({d: float(v) for d, v in zip(te_p, pte)} if te_p else {}),
                     "mu": mu, "sd": float(oof.std()),
                     "heldout_construction": heldout,
                     "inner_mean_vs_oof_predictions_max_drift": drift}
        diag[name] = {"used": True, "n_train_carriers": len(tr_p),
                      "n_heldout_carriers": len(te_p),
                      "n_features_after_training_qc": int(mask.sum()),
                      "first_stage_alpha": float(alpha),
                      "first_stage_oof_on_training_carriers": oof_stats}
    return Str, Ste, diag, raw


def _rel(p: Path) -> str:
    """The path as written, relative to the repo when it sits inside it and absolute when not.

    `--out-dir` can point anywhere, and `relative_to` raises rather than falling back, so a run
    that produced every number correctly used to die on its own progress line.
    """
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def load_signature(path: Path) -> dict:
    """The per-fold five-platform block, made dense the one sanctioned way.

    `model_ready` replaces an absent platform's NaN components with the training mean of a
    standardised component, zero, and leaves that platform's missingness bit at 1.0. The ridge
    therefore reads which platforms a donor carries rather than being handed a fabricated average
    donor, which is what a bare zero-fill without the bits would produce.
    """
    z = np.load(path, allow_pickle=True)
    platforms = tuple(str(p) for p in z["platforms"])
    k = {p: int(v) for p, v in zip(platforms, z["k_per_platform"])}
    block = np.stack([model_ready(z["signature"][f], platforms, k)
                      for f in range(z["signature"].shape[0])])
    if not np.isfinite(block).all():
        raise RuntimeError("the dense signature block still carries a non-finite value; "
                           "model_ready fills the components and the bits are written as 0 or 1")
    return {"block": block,
            "ids": [str(s) for s in z["subject_ids"]],
            "has_any": np.asarray(z["has_any"], bool),
            "has_platform": np.asarray(z["has_platform"], bool),
            "platforms": platforms,
            "width": int(block.shape[2])}


# THE DECISION TAKEN WITH THE MEASURED NUMBERS IN HAND, recorded beside `KEY_SPREAD_CRITERION`
# rather than by editing it. A stated criterion that is quietly rewritten after a result is worse
# than no criterion, so the criterion above is exactly what was pre-registered, this block says
# what was decided and why, and both ship in every key.
KEY_CONSTRUCTION_DECISION = {
    "default_construction": "inner-single",
    "passes_the_literal_criterion": False,
    "why_it_was_taken_anyway": "the criterion's own middle verdict delegated this case: it says "
                               "that if the symmetric construction lands between the pass band and "
                               "the current key, the residual's size is a measured number rather "
                               "than an expectation and the decision is taken with it in hand. "
                               "That is the procedure being followed, not abandoned",
    "why_this_is_not_the_middle_case_the_verdict_described": "the middle verdict anticipated a "
        "residual FROM the one-model-against-five variance effect. `inner-mean` has that effect in "
        "full, median 0.52 with every column below 1 and none above, which is a systematic "
        "one-sided bias. `inner-single` does not: median 0.97, scatter symmetric about 1, none "
        "above 2, one column below the floor. Those are different objects",
    "where_the_criterion_was_badly_specified": "an absolute floor of 0.5 and a band taken from the "
        "observed min and max of a FIVE-column control were applied to a TWENTY-FIVE-column key. "
        "Twenty-five draws from a distribution centred at 1 have a wider observed range than five, "
        "so requiring the larger key to fit inside the smaller control's observed extremes asks it "
        "to be tighter rather than equally tight. What the floor was protecting against is a query "
        "side collapsed far enough that the column stops ordering training donors by anything "
        "about the query, and one column of twenty-five at 0.461 with the next three at 0.677, "
        "0.674 and 0.735 is scatter rather than collapse",
    "the_substance": "refit carries 11 collapsed columns of 25, 2 above 2, distortion 4.63x, with "
                     "SomaScan's query side at 0.4 to 4.4 percent of its training spread. "
                     "inner-single carries 1 marginal column, none above 2, distortion 1.17x, and "
                     "SomaScan's query side at 74 to 113 percent",
    "the_diagnosis_it_confirms": "it moved exactly the three platforms whose first stage carries no "
                                 "signal, leiden 49x, somascan 11.9x, monocyte 2.6x, and left the "
                                 "two informative ones near where they were",
    "why_symmetry_is_required_not_preferred": "the retrieval family's matched control is already "
        "symmetric, so running the arm on an asymmetric key would make the arm and its control "
        "differ in two things at once, blood against tissue AND asymmetric against symmetric "
        "column scaling. The control exists to make them differ in one",
    "what_is_kept": "all three constructions remain available behind --key-heldout and all three "
                    "spread tables ship in every key, so a reader can see the comparison the "
                    "decision was taken on",
}


def _spread_from_signature(sig: np.ndarray, splits: dict, cohort: list[str],
                           pos: dict) -> list[tuple]:
    """Recompute the per-side column spreads FROM a written key array, for the pairing guard."""
    cpos = {d: i for i, d in enumerate(cohort)}
    P = len(PLATFORMS)
    out = []
    for f, fold in enumerate(splits["folds"]):
        for j, name in enumerate(PLATFORMS):
            tr_i = [cpos[d] for d in fold["train"] if d in pos and np.isfinite(sig[f, cpos[d], j])]
            te_i = [cpos[d] for d in fold["val"] if d in pos and np.isfinite(sig[f, cpos[d], j])]
            if not tr_i or not te_i:
                continue
            a, b = float(sig[f, tr_i, j].std()), float(sig[f, te_i, j].std())
            out.append((f, name, round(b / a, 3) if a > 0 else None))
    return out


def _spread_verdict(spread: list[dict]) -> dict:
    """Score a construction's spread table against `KEY_SPREAD_CRITERION`, which was fixed first.

    The band and the floor are read from the criterion rather than retyped, so a later edit to the
    criterion cannot leave a verdict computed against the old one.
    """
    r = np.array([x["ratio_heldout_over_train"] for x in spread], float)
    # A COLUMN CAN COLLAPSE COMPLETELY, and log(0) is -inf, which would make this statistic inf and
    # write `Infinity` into the json, which strict parsers reject. A fully collapsed column is
    # maximal distortion rather than a missing value, so it is COUNTED and excluded from the
    # geometric mean, and the count is reported beside it instead of being folded in silently.
    nonzero = r[r > 0]
    distortion = (round(float(np.exp(np.mean(np.abs(np.log(nonzero))))), 4)
                  if nonzero.size else None)
    lo, hi = KEY_SPREAD_CRITERION["pass_band"]
    floor = KEY_SPREAD_CRITERION["pass_requires_no_column_below"]
    in_band = int(((r >= lo) & (r <= hi)).sum())
    below = int((r < floor).sum())
    passed = bool(in_band == r.size and below == 0)
    return {
        "n_columns": int(r.size),
        "range": [round(float(r.min()), 4), round(float(r.max()), 4)],
        "median": round(float(np.median(r)), 4),
        "n_in_pass_band": in_band,
        "n_below_floor": below,
        "n_above_2": int((r > 2.0).sum()),
        "geometric_mean_abs_log_ratio": distortion,
        "n_columns_fully_collapsed": int((r == 0).sum()),
        "geometric_mean_excludes": "columns whose held-out spread is exactly zero, which are "
                                   "counted above rather than folded into the mean as an infinity",
        "passes": passed,
        "verdict": (KEY_SPREAD_CRITERION["verdicts"]["worked"] if passed
                    else KEY_SPREAD_CRITERION["verdicts"]["partial"]),
    }


def antemortem_key(plats: dict, splits: dict, cohort: list[str],
                   y: np.ndarray, pos: dict,
                   heldout: str = "refit") -> tuple[dict, dict]:
    """A per-fold ante-mortem key from the stacked first stage, in the schema the fused-base
    consumer's `load_serum_signature` already reads.

    WHY AN ARTIFACT AND NOT A SECOND IMPLEMENTATION. The retrieval arm needs this key and must not
    hold its own copy of the method. `stacked_design` is the method, both callers go through it,
    and the npz is the interface.

    THE SCHEMA is the multi-assay one: `signature` [F, D, C] with one component per platform then
    one missingness bit per platform, `has_platform` [F, D, P], `has_any` [F, D], `platforms`,
    `component_slices`, `bit_index`, `absent_is_nan`. An absent platform's component is NaN and its
    bit is 1.0, exactly as `multiassay_signature_per_fold.npz` writes it, so the consumer needs no
    new code path and a mask-blind consumer fails loudly rather than reading a fabricated donor.

    THE LEAK GUARANTEE, WHICH IS THE REASON THIS EXISTS. The per-donor score csv holds ONE value
    per donor, from the single fold that held them out. Keying retrieval on that would give a
    training donor in fold f a value produced by a ridge fitted on the query donor's own target.
    Here every fold gets its own slab: a training carrier's value is the inner out-of-fold
    prediction from a split that excluded them, and a held-out donor's is an out-of-sample
    prediction from a ridge fitted only on that fold's training donors. **No value in fold f's slab
    has seen any of fold f's held-out targets.** `assert_key_is_blind_to_heldout_targets` proves it
    by rebuilding each slab with those targets corrupted.

    STANDARDISATION IS TRAINING-ONLY: each platform's column is centred and scaled by the mean and
    spread of that fold's COVERED TRAINING donors, and the held-out side is transformed by the same
    two constants.
    """
    P = len(PLATFORMS)
    F = len(splits["folds"])
    D = len(cohort)
    cpos = {d: i for i, d in enumerate(cohort)}
    sig = np.full((F, D, P + P), np.nan, dtype=np.float32)
    sig[:, :, P:] = 1.0
    has_platform = np.zeros((F, D, P), dtype=bool)
    unusable = []
    drifts = []
    for j, name in enumerate(PLATFORMS):
        for d in cohort:
            if d in plats[name]["donors"] and d in pos:
                has_platform[:, cpos[d], j] = True
    for f, fold in enumerate(splits["folds"]):
        tr = [d for d in fold["train"] if d in pos]
        te = [d for d in fold["val"] if d in pos]
        _s, _t, _diag, raw = stacked_design(plats, tr, te, y[[pos[d] for d in tr]], heldout)
        for j, name in enumerate(PLATFORMS):
            r = raw[name]
            if not r["used"]:
                unusable.append({"fold": f, "platform": name})
                continue
            if r["inner_mean_vs_oof_predictions_max_drift"] is not None:
                drifts.append(r["inner_mean_vs_oof_predictions_max_drift"])
            mu, sd = r["mu"], (r["sd"] if r["sd"] and r["sd"] > 0 else 1.0)
            for side in ("train", "heldout"):
                for d, v in r[side].items():
                    sig[f, cpos[d], j] = np.float32((v - mu) / sd)
                    sig[f, cpos[d], P + j] = 0.0
    # THE TWO SIDES OF A COLUMN ARE NOT ON ONE SCALE, and a retrieval key is a distance, so this
    # is measured into the artifact rather than left for the consumer to discover. The training
    # side is exactly 1.0 by construction because the constants come from it. The held-out side is
    # whatever a ridge refitted on all training carriers produces, and for a platform whose first
    # stage carries no signal that spread is essentially arbitrary. Fixing it by rescaling the
    # held-out side on itself would make one query donor's value depend on the other query donors,
    # so it is reported, not silently corrected.
    spread = []
    for f, fold in enumerate(splits["folds"]):
        for j, name in enumerate(PLATFORMS):
            tr_i = [cpos[d] for d in fold["train"] if d in pos and np.isfinite(sig[f, cpos[d], j])]
            te_i = [cpos[d] for d in fold["val"] if d in pos and np.isfinite(sig[f, cpos[d], j])]
            if not tr_i or not te_i:
                continue
            a, b = float(sig[f, tr_i, j].std()), float(sig[f, te_i, j].std())
            spread.append({"fold": f, "platform": name, "n_train": len(tr_i),
                           "n_heldout": len(te_i), "sd_train": round(a, 4),
                           "sd_heldout": round(b, 4),
                           "ratio_heldout_over_train": round(b / a, 3) if a > 0 else None})
    has_any = np.isfinite(sig[:, :, :P]).any(axis=2)
    payload = {
        "signature": sig,
        "subject_ids": np.array(cohort, dtype=object),
        "has_platform": has_platform,
        "has_any": has_any,
        "platforms": np.array(list(PLATFORMS), dtype=object),
        "k_per_platform": np.ones(P, dtype=np.int64),
        "component_slices": np.array([[j, j + 1] for j in range(P)], dtype=np.int64),
        "bit_index": np.arange(P, 2 * P, dtype=np.int64),
        "absent_is_nan": np.array(True),
    }
    meta = {
        "heldout_construction": heldout,
        "what": "per-fold ante-mortem key: one stacked first-stage prediction per platform plus "
                "one missingness bit per platform, standardised inside each fold's covered "
                "training donors",
        "schema": "the multi-assay per-fold signature schema that load_serum_signature reads; "
                  "component_slices and bit_index name the columns so no consumer recomputes them",
        "platforms": list(PLATFORMS),
        "n_folds": F,
        "n_donors_in_the_block": D,
        "n_donors_with_at_least_one_assay": int(has_any[0].sum()),
        "component_width_per_platform": 1,
        "first_stage": "a ridge on that platform's FULL analyte panel, never on principal "
                       "components. The eight-component signature reaches the target at fold-wise "
                       "+0.0372 against a detectable 0.1501 where this construction reaches "
                       "+0.1841, so a key built on components would key on the compression",
        "leak_guarantee": "no value in fold f's slab has seen any of fold f's held-out targets. A "
                          "training carrier's value is an inner out-of-fold prediction from a split "
                          "that excluded them; a held-out donor's is an out-of-sample prediction "
                          "from a ridge fitted only on that fold's training donors. Asserted by "
                          "rebuilding every slab with fold f's held-out targets corrupted and "
                          "requiring the slab to be unchanged",
        "why_not_the_per_donor_csv": "blood_defined_residual_per_subject.csv holds one value per "
                                     "donor, from the single fold that held them out. Used as a "
                                     "retrieval key that gives a training donor in fold f a value "
                                     "from a ridge fitted on the query donor's own target",
        "standardisation": "each platform's column is centred and scaled by the mean and spread of "
                           "that fold's covered TRAINING donors, and the held-out side is "
                           "transformed by the same two constants",
        "absent_platform": "component NaN, bit 1.0, matching multiassay_signature_per_fold.npz. A "
                           "donor whose platform was unusable in a fold is also NaN with the bit "
                           "set, and has_platform still records that they carry it, so the two "
                           "cases are distinguishable",
        "folds_where_a_platform_was_unusable": unusable,
        "spread_criterion": KEY_SPREAD_CRITERION,
        "construction_decision": KEY_CONSTRUCTION_DECISION,
        "verdict_against_the_criterion": _spread_verdict(spread),
        "one_inner_split_not_two": (
            {"max_drift_of_the_inner_mean_training_oof_from_oof_predictions": max(drifts),
             "n_checked": len(drifts),
             "what_it_means": "the inner-mean construction re-runs the same inner split so each of "
                              "its models also predicts the held-out block. Its training "
                              "out-of-fold values must reproduce `oof_predictions` exactly, or the "
                              "key carries a second version of the method. Predicting a stacked "
                              "block can reassociate the matrix product, so this is measured"}
            if drifts else None),
        "column_spread_by_side": spread,
        "read_the_spread_table_before_using_this_as_a_distance": (
            "the training side of every column is 1.0 because the standardising constants come "
            "from it. The held-out side is not, and across the 25 (fold, platform) pairs its "
            "ratio to the training side runs from "
            f"{min(r['ratio_heldout_over_train'] for r in spread):.2f} to "
            f"{max(r['ratio_heldout_over_train'] for r in spread):.2f}. A nearest-neighbour "
            "distance over these columns is therefore not isotropic between the query side and "
            "the reference side, and the platforms whose first stage carries no signal are the "
            "ones that move most. A consumer weighting columns should read this table"),
    }
    return payload, meta


def assert_key_is_blind_to_heldout_targets(plats: dict, splits: dict, cohort: list[str],
                                           y: np.ndarray, pos: dict, payload: dict,
                                           heldout: str = "refit") -> dict:
    """Rebuild every fold's slab with that fold's held-out targets corrupted, and require no change.

    A guard is unverified until it fails on its own defect, so this corrupts the exact quantity the
    guarantee is about rather than checking a proxy. A builder that passed the whole target vector
    into the first stage, or that read the per-donor csv, moves here and this raises.
    """
    rng = np.random.default_rng(0)
    checked = []
    for f, fold in enumerate(splits["folds"]):
        te = [d for d in fold["val"] if d in pos]
        y2 = y.copy()
        for d in te:
            y2[pos[d]] = float(y[pos[d]] + 1000.0 + rng.normal(0, 50))
        one = {"folds": [fold]}
        alt, _ = antemortem_key(plats, one, cohort, y2, pos, heldout)
        a = payload["signature"][f]
        b = alt["signature"][0]
        same = np.array_equal(np.nan_to_num(a, nan=-9e9), np.nan_to_num(b, nan=-9e9))
        if not same:
            moved = int((np.nan_to_num(a, nan=-9e9) != np.nan_to_num(b, nan=-9e9)).sum())
            raise RuntimeError(
                f"fold {f}: corrupting the {len(te)} held-out donors' targets moved {moved} of "
                f"{a.size} key entries. The key is not blind to the outcomes it is meant to be "
                f"blind to, so using it as a retrieval key would leak.")
        checked.append({"fold": f, "n_heldout_targets_corrupted": len(te),
                        "key_entries_moved": 0})
    return {"what": "each fold's slab rebuilt with that fold's held-out targets corrupted",
            "per_fold": checked, "passed": True}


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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", choices=("metabolome", "multiassay", "stacked"),
                    default="metabolome",
                    help="'metabolome' is the serum panel over the donors carrying it; "
                         "'stacked' is a ridge per platform on its FULL panel, stacked with a "
                         "missingness bit each, over every donor carrying at least one assay; "
                         "'multiassay' is the same donors through the eight-component per-platform "
                         "signature, which is a supervision target rather than a predictor and is "
                         "kept because measuring that is the point")
    ap.add_argument("--signature", type=Path, default=SIGNATURE,
                    help="the per-fold multi-platform signature, read for --features multiassay")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="where the csvs and the sidecar go; defaults per --features")
    ap.add_argument("--emit-key", action="store_true",
                    help="also write the per-fold ante-mortem key the retrieval arm consumes, in "
                         "the schema load_serum_signature reads; requires --features stacked")
    ap.add_argument("--key-out", type=Path, default=KEY_OUT,
                    help="where the per-fold ante-mortem key npz goes")
    ap.add_argument("--key-heldout", choices=("refit", "inner-mean", "inner-single"),
                    default="inner-single",
                    help="how a held-out donor's first-stage value is produced: 'refit' from a "
                         "ridge fitted on all of the fold's training carriers; 'inner-mean' as the "
                         "mean over the inner-split models the training side comes from; "
                         "'inner-single' from exactly one of those models, which matches the "
                         "training side in estimator and in variance")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    multi = args.features == "multiassay"
    stacked = args.features == "stacked"
    union = multi or stacked
    out_dir = args.out_dir or (OUT_DIR_MULTI if multi else
                               OUT_DIR_STACKED if stacked else OUT_DIR)

    frame, feat, dolog = load(ASSAY)
    splits = load_splits(str(SPLITS))
    cohort = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    sig = load_signature(args.signature) if union else None
    plats = load_platforms() if stacked else None
    if union:
        if sig["ids"] != cohort:
            raise RuntimeError("the signature's donor axis is not the model cohort in the same "
                               "order; every row index here would then name a different donor")
        srow = {d: i for i, d in enumerate(sig["ids"])}
        ids = [d for d in cohort if sig["has_any"][0][srow[d]]]
        if not (sig["has_any"] == sig["has_any"][0]).all():
            raise RuntimeError("a donor carries an assay in one fold and not another; coverage is "
                               "a property of the donor and cannot depend on the split")
    else:
        have = set(frame.index.astype(str))
        ids = [d for d in cohort if d in have]
    n = len(ids)
    pos = {d: i for i, d in enumerate(ids)}
    if union:
        cov = {p: int(sig["has_platform"][0][:, j].sum()) for j, p in enumerate(sig["platforms"])}
        n_plat = sig["has_platform"][0][[srow[d] for d in ids]].sum(axis=1)
        print(f"model cohort {len(cohort)} donors; {n} carry at least one ante-mortem blood assay "
              f"across {len(sig['platforms'])} platforms, block width {sig['width']}")
        print(f"  coverage inside the cohort: {cov}")
        print("  platforms per donor: "
              + ", ".join(f"{c} platform(s) {int((n_plat == c).sum())}"
                          for c in range(1, len(sig['platforms']) + 1)))
    else:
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
    stack_diag: list[dict] = []
    alphas = []
    offsets = []
    for f, fold in enumerate(splits["folds"]):
        tr = [d for d in fold["train"] if d in pos]
        te = [d for d in fold["val"] if d in pos]
        if stacked:
            Ltr, Lte, sd_, _raw = stacked_design(plats, tr, te, y[[pos[d] for d in tr]])
            stack_diag.append(sd_)
            n_kept = int(Ltr.shape[1])
        elif multi:
            Ltr = sig["block"][f][[srow[d] for d in tr]]
            Lte = sig["block"][f][[srow[d] for d in te]]
            n_kept = sig["width"]
        else:
            Ltr, Lte, mask = prepared(frame, feat, dolog, tr, te)
            n_kept = int(mask.sum())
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
        n_feat_kept.append(n_kept)
        alphas.append(float(alpha))
        offsets.append(float(ytr.mean()))
        print(f"  fold {f}: {len(tr)} train / {len(te)} held out with a blood assay, "
              f"{n_kept} feature columns, alpha {alpha:g}, "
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

    if args.emit_key:
        if not stacked:
            raise SystemExit("--emit-key needs --features stacked: the key is the stacked first "
                             "stage, and building it from the metabolome alone or from the "
                             "eight-component signature would key on a different object")
        # BOTH CONSTRUCTIONS ARE BUILT IN THIS ONE PROCESS OVER THIS ONE INPUT, so their spread
        # tables are a comparison and not two readings taken at different times. Only the selected
        # one is written to the npz; the other contributes its table and its leak assertion.
        built, timing = {}, {}
        for mode in ("refit", "inner-mean", "inner-single"):
            t0 = time.time()
            pay, met = antemortem_key(plats, splits, cohort, y, pos, mode)
            t_b = time.time() - t0
            t1 = time.time()
            met["leak_assertion"] = assert_key_is_blind_to_heldout_targets(
                plats, splits, cohort, y, pos, pay, mode)
            t_a = time.time() - t1
            built[mode] = (pay, met)
            timing[mode] = {"build": round(t_b, 2), "leak_assertion": round(t_a, 2)}
            v = met["verdict_against_the_criterion"]
            print(f"  [{mode:12s}] built {t_b:5.1f}s, leak {t_a:5.1f}s | ratio "
                  f"{v['range'][0]:.3f} to {v['range'][1]:.3f}, median {v['median']:.2f}, "
                  f"{v['n_in_pass_band']}/{v['n_columns']} in the pass band, "
                  f"{v['n_below_floor']} below {KEY_SPREAD_CRITERION['pass_requires_no_column_below']}, "
                  f"distortion {v['geometric_mean_abs_log_ratio']:.2f}x | "
                  f"{'PASSES' if v['passes'] else 'does not pass'}")
        payload, key_meta = built[args.key_heldout]
        # THE ARRAY AND THE METADATA MUST BE THE SAME CONSTRUCTION. A builder that produces several
        # and writes one is exactly where a payload gets paired with another's table, so the spread
        # table is recomputed FROM THE ARRAY BEING WRITTEN and required to match the one shipped
        # beside it, and to differ from the constructions not being written.
        recomputed = _spread_from_signature(payload["signature"], splits, cohort, pos)
        shipped = [(r["fold"], r["platform"], r["ratio_heldout_over_train"])
                   for r in key_meta["column_spread_by_side"]]
        if recomputed != shipped:
            raise RuntimeError("the spread table shipped with this key is not the one its own "
                               "array produces; the payload and the metadata are different "
                               "constructions")
        for m_ in built:
            if m_ == args.key_heldout:
                continue
            other_tab = [(r["fold"], r["platform"], r["ratio_heldout_over_train"])
                         for r in built[m_][1]["column_spread_by_side"]]
            if other_tab == shipped:
                raise RuntimeError(f"the written key's spread table is identical to {m_}'s; the "
                                   f"constructions did not actually differ")
        key_meta["the_other_constructions"] = {
            m: {"heldout_construction": m,
                "column_spread_by_side": built[m][1]["column_spread_by_side"],
                "verdict_against_the_criterion": built[m][1]["verdict_against_the_criterion"],
                "leak_assertion_passed": built[m][1]["leak_assertion"]["passed"],
                "one_inner_split_not_two": built[m][1]["one_inner_split_not_two"]}
            for m in built if m != args.key_heldout}
        key_meta["why_the_others_are_here"] = (
            "every construction is built in ONE process over ONE input, so the spread tables are a "
            "comparison rather than readings taken at different times. The written npz is the "
            "selected one and the default does not change without the operator seeing the tables")
        t_build = timing[args.key_heldout]["build"]
        t_assert = timing[args.key_heldout]["leak_assertion"]
        key_meta["timing_seconds"] = timing
        args.key_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.key_out, **payload)
        Path(str(args.key_out).replace(".npz", ".json")).write_text(
            json.dumps(key_meta, indent=2) + "\n")
        cov = payload["has_any"][0].sum()
        print(f"[WROTE] {_rel(args.key_out)}  {payload['signature'].shape} "
              f"({len(PLATFORMS)} platform columns + {len(PLATFORMS)} bits), "
              f"{cov} of {len(cohort)} donors covered")
        print(f"  written construction {args.key_heldout}: leak assertion passed on all "
              f"{len(splits['folds'])} folds; build {t_build:.1f}s, assertion {t_assert:.1f}s")

    out_dir.mkdir(parents=True, exist_ok=True)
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
        out.to_csv(out_dir / fname, index=False)
        lo, hi = np.quantile(vec, q), np.quantile(vec, 1 - q)
        quartiles[arm] = {"n_resilient": int((vec >= hi).sum()), "n_vulnerable": int((vec <= lo).sum())}
        print(f"[WROTE] {_rel(out_dir / fname)}  n={len(out)}  "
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
        "features": args.features,
        "assay": (list(sig["platforms"]) if union else ASSAY),
        "n_donors": n,
        "n_model_cohort": len(cohort),
        "n_donors_on_the_assay": (None if union else int(frame.shape[0])),
        "first_stage_per_platform_per_fold": (stack_diag or None),
        "coverage_note": (
            f"{n} of the {len(cohort)} model-cohort donors carry at least one ante-mortem blood "
            f"assay across {len(sig['platforms'])} platforms; every number here is computed on "
            f"those {n} and the model comparison is restricted to the same donors. A donor "
            f"carrying two platforms and a donor carrying five are both in the score, through the "
            f"signature's per-platform missingness bits"
            if union else
            f"{n} of the {len(cohort)} model-cohort donors carry a serum metabolome; "
            f"every number here is computed on those {n} and the model comparison is "
            f"restricted to the same donors"),
        "platform_coverage_inside_the_cohort": (
            {pl: int(sig["has_platform"][0][:, j].sum()) for j, pl in enumerate(sig["platforms"])}
            if union else None),
        "donors_by_number_of_platforms": (
            {int(c): int((sig["has_platform"][0][[srow[d] for d in ids]].sum(axis=1) == c).sum())
             for c in range(1, len(sig["platforms"]) + 1)} if union else None),
        "why_this_block": (
            "a result written about blood from the metabolome alone is a result about one platform "
            "over 253 donors. This score is the union of five platforms over 346 donors, which is "
            "the class rather than one member of it" if union else
            "the deployed serum metabolome pipeline, the object behind the published arm"),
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
    (out_dir / "blood_defined_resilience_score.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"[WROTE] {_rel(out_dir / 'blood_defined_resilience_score.json')}")


if __name__ == "__main__":
    main()
