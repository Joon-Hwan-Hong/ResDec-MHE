"""Do the ante-mortem blood assays carry partly independent information about resilience?

THE QUESTION. Four blood assays have each been run alone against the resilience residual and the
serum metabolome leads at r +0.3897. Nothing has ever combined them. If the lipidome, the oxylipins
and the plasma proteome carry anything the metabolome does not, their union beats it, and the
project reports a blood signature rather than a metabolite panel. If it does not, the metabolome is
the assay and the others are redundant with it, which is equally worth knowing and is what the
single arms cannot tell apart.

THE COMPARISON HAS TO BE ON ONE DONOR SET AND ONE TARGET, or it is not a comparison. The published
single arms each score their own held-out donors, 194 for the metabolome and 155 for the lipidome,
and each fits its own residual on its own training donors. Reading a union against those numbers
would confound the fusion with a change of denominator and a change of target. So every arm here,
union and single alike, is refitted on the SAME complete-case donors against a residual fitted once
on that combination's training donors. The published values are carried alongside for orientation
and are never the comparator.

TWO WAYS TO FUSE, because they fail differently and the answer should not depend on the choice.
  * CONCATENATION gives one ridge every feature from every assay. Feature count then decides
    influence: the plasma proteome brings 4,876 features against the oxylipins' 137, so the block
    with the most columns carries the most prior mass whatever it knows.
  * STACKING fits one ridge per assay, takes out-of-fold predictions on the training donors, and
    fits a second ridge on those. Each assay gets one degree of freedom regardless of its width,
    and the second-stage coefficients say which assay the union is actually using.

THE SPLIT IS THE ONE THE SINGLE ARMS USE: train on donors inside the 516-donor model cohort, score
donors outside it. The residual target is fitted on the training donors alone, so nothing about the
held-out donors enters the target, the QC, the imputation or the alpha.

CONTROLS, all on the same donors as the arm they qualify.
  * THE REFERENCE THAT MUST CARRY SIGNAL is the serum metabolome arm itself, refitted on this
    combination's donors. Sex and age are run too and are not that reference: this project has
    already measured them against the resilience residual at -0.0708 in the monocyte arm, so a
    target built by residualising cognition on pathology is not expected to be reachable from
    demography, and using them as the gate would fail every arm including ones that work.
  * A no-information null, not a single draw of one. Permuting the training target once and reading
    the resulting correlation confuses a design leak with the ordinary sampling spread of a
    correlation at this n, which is about 0.15 at 42 held-out donors. It is run N_NULL times and
    reported as a mean and a spread.
  * A permutation null over 200 draws of the held-out target, giving each r its own reference.
  * The r this combination could DETECT at 80 percent power, printed beside every arm. Every
    combination that can be computed is computed and reported with that bound. None is filtered out
    for being small and none carries a pass or fail verdict, because the size of the intersection
    between two independently collected sub-cohorts is a property of the sample rather than a
    defect in it.
  * A PAIRED BOOTSTRAP over held-out donors for every gain. The union and the single are scored on
    the same donors, so their difference has a much tighter distribution than either r does, and a
    gain has to be read against that and not against the detectable r of a single correlation.

EVERY STOCHASTIC HELPER IS SEEDED FROM A LABEL, never from one shared generator. A shared generator
makes each draw depend on how many draws preceded it, so adding an assay to the run moves the
reported intervals of arms whose data did not change. That happened here: baker+leiden's gain
interval read [-0.0137, +0.0353] before the monocyte joined the run and [-0.0123, +0.0361] after, on
identical donors and identical predictions.

THE BEST SINGLE ASSAY IS NAMED TWICE, on purpose. Picking the strongest single arm by its held-out
correlation is a selection on the test set, which flatters the comparator and understates the gain.
Every gain is therefore reported both against that post-hoc best and against the serum metabolome,
which was the leading assay before this run and is the pre-specified comparator.

RUN: .venv/bin/python -u scripts/connection/modalities/blood_assay_fusion.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.serum_heldout_corrected import (  # noqa: E402
    AXES, MIN_DETECT, MIN_SD, N_NULL, SEED, fitpred, load,
)
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/blood_assay_fusion.json"
ASSAYS = ("metabolon", "baker", "leiden", "somascan", "monocyte")
# A correlation needs both sides non-degenerate and its bound statable, which is what 10 buys.
# It is NOT a viability threshold. An earlier version set it at 40 and refused 7 combinations, which
# treats partial coverage as disqualifying rather than as the normal condition of a sample; every
# combination that CAN be computed is now computed and reported beside the r it could detect, and no
# combination carries a pass or fail verdict here.
MIN_HELDOUT = 10
PUBLISHED = {"metabolon": 0.3897, "baker": 0.2393, "leiden": 0.1916, "somascan": 0.1242,
             "monocyte": -0.1599}
MONO_MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
MONO_MATRIX = ROOT / "outputs/monocyte_quant/_matrix"
MONO_MIN_TPM, MONO_MIN_FRAC = 1.0, 0.25


def load_monocyte(batches: tuple[str, ...] | None = ("B_hiseq_76bp",),
                  ) -> tuple[pd.DataFrame, list[str], bool]:
    """The monocyte transcriptome on the same (frame, features, log) contract as `load`.

    BATCH B BY DEFAULT, which is the deployed arm's own restriction and not a narrowing made here.
    Sequencing batch is confounded with model-cohort membership at Fisher p < 1e-16, so a
    mixed-batch split would train on 76 bp HiSeq and score on 50 bp NovaSeq. Depth-flagged samples
    are dropped and a donor with several libraries keeps the deepest, matching the deployed arm.

    `batches=None` keeps every sequencing batch. That confound is a property of the split this
    producer uses, training inside the model cohort and scoring outside it, so a caller whose split
    lies entirely inside the cohort does not inherit it and should not inherit the restriction
    either. The default is unchanged, so this arm's numbers are unaffected.

    Returns TPM on its raw scale with `log=False`, because the caller's below-detection step would
    otherwise impute a half-min into values that are already zero-inflated by design; the deployed
    arm uses log2(TPM+1) and that transform is applied here for the same reason.
    """
    man = pd.read_csv(MONO_MANIFEST)
    tpm = pd.read_parquet(MONO_MATRIX / "gene_tpm.parquet")
    qc = pd.read_csv(MONO_MATRIX / "sample_qc.csv", index_col=0)
    in_batch = (pd.Series(True, index=man.index) if batches is None
                else man["batch"].isin(list(batches)))
    arm = man[in_batch & man["sample"].isin(tpm.columns)].copy()
    if "depth_flag" in qc.columns:
        arm = arm[~arm["sample"].isin(set(qc.index[qc["depth_flag"].astype(bool)]))]
    arm = arm.join(qc[["num_processed"]], on="sample")
    arm = arm.sort_values("num_processed", ascending=False).drop_duplicates("individualID")
    X = tpm[arm["sample"]].T
    keep = ((X >= MONO_MIN_TPM).mean(0) >= MONO_MIN_FRAC)   # unsupervised, never touches y
    X = np.log2(X.loc[:, keep] + 1.0)
    X.index = arm["individualID"].astype(str).to_numpy()
    X = X[~X.index.duplicated()]
    return X, list(X.columns), False


def prepared(frame: pd.DataFrame, feat: list[str], dolog: bool,
             tr: list[str], te: list[str],
             floor_nonpositive: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The EXP-151 pipeline: below-detection to half-min from TRAINING donors, log, training QC.

    Returns the training block, the held-out block, and the BOOLEAN MASK over `feat` saying which
    columns survived. The mask is returned rather than left for the caller to re-derive: a caller
    that needs to know which features a column is (to group them by pathway, say) would otherwise
    reimplement the detection, half-min and variance thresholds, and the two copies would drift.

    `floor_nonpositive` says whether a value at or below zero means below detection. It does for an
    abundance, raw or logged from a positive scale, which is every platform this was written for. It
    does not for a panel already centred on a log scale, where a negative number is a legitimate low
    reading: flooring those to a half-minimum overwrites the lower half of the panel and then drops
    the columns for failing a detection rate computed the same way. With it False the detection rate
    is the finite fraction and no value is substituted.
    """
    RAWtr = frame.loc[tr, feat].to_numpy(float)
    RAWte = frame.loc[te, feat].to_numpy(float)
    below = (lambda A: (~np.isfinite(A)) | (A <= 0)) if floor_nonpositive else \
        (lambda A: ~np.isfinite(A))
    detect = np.array([np.mean(~below(RAWtr[:, j])) for j in range(RAWtr.shape[1])])
    # What a below-detection cell becomes. Half the training minimum stands for "under the assay's
    # floor", which is what a non-positive abundance means. On a centred log panel the only cells
    # this touches are non-finite ones, where the reading is absent rather than low, so the training
    # median is the fill and the standardisation below carries it to the centre.
    halfmin = np.empty(RAWtr.shape[1])
    for j in range(RAWtr.shape[1]):
        g = RAWtr[:, j][~below(RAWtr[:, j])]
        if not g.size:
            halfmin[j] = 1.0
        else:
            halfmin[j] = (g.min() / 2.0) if floor_nonpositive else float(np.median(g))

    def prep(X: np.ndarray) -> np.ndarray:
        X = X.copy()
        for j in range(X.shape[1]):
            bad = below(X[:, j])
            if bad.any():
                X[bad, j] = halfmin[j]
        return np.log(X) if dolog else X

    Ltr, Lte = prep(RAWtr), prep(RAWte)
    mask = np.isfinite(Ltr).all(0) & (detect >= MIN_DETECT) & (Ltr.std(0) >= MIN_SD)
    return Ltr[:, mask], Lte[:, mask], mask


def zblock(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardise on the training donors, so concatenated blocks enter on one scale."""
    mu, sd = tr.mean(0), tr.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (tr - mu) / sd, (te - mu) / sd


def seeded(label: str) -> np.random.Generator:
    """A generator determined by `label` alone, so no result depends on run order.

    One shared generator makes every draw depend on how many draws preceded it, so adding an arm to
    the run moves the intervals of arms whose data did not change. Measured: baker+leiden's gain
    interval went from [-0.0137, +0.0353] to [-0.0123, +0.0361] on identical data when a fifth assay
    joined the run. `hash()` cannot be used for this, since Python randomises string hashing per
    process unless PYTHONHASHSEED is set.
    """
    return np.random.default_rng(
        SEED ^ int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big"))


def score(yte: np.ndarray, pred: np.ndarray, label: str) -> dict:
    rng = seeded("score|" + label)
    r = float(stats.pearsonr(yte, pred)[0])
    nr = np.array([float(stats.pearsonr(rng.permutation(yte), pred)[0]) for _ in range(N_NULL)])
    return {"n": len(yte), "r": round(r, 4),
            "z_over_null": round(float((r - nr.mean()) / nr.std(ddof=1)), 2),
            "p": round((int((nr >= r).sum()) + 1) / (N_NULL + 1), 4),
            "detectable_r_80pct": round(float(np.tanh(
                (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(len(yte) - 3))), 4)}


def paired_gain(yte: np.ndarray, a: np.ndarray, b: np.ndarray,
                label: str, n_boot: int = 2000) -> dict:
    """Bootstrap the difference r(yte, a) - r(yte, b) over held-out donors.

    Both predictions are scored on the same donors, so resampling donors keeps the pairing and the
    difference's spread is far tighter than either correlation's own. This is the reference a gain
    is read against; the detectable r of a single correlation is not.

    THE GENERATOR IS SEEDED FROM `label`, not drawn from a shared one. A shared generator makes each
    interval depend on how many comparisons ran before it, so adding an unrelated assay to the run
    moved two published intervals: baker+leiden's went from [-0.0137, +0.0353] to [-0.0123, +0.0361]
    on identical data. An interval that moves when a different arm is added is not an interval.
    """
    rng = seeded("gain|" + label)
    obs = float(stats.pearsonr(yte, a)[0] - stats.pearsonr(yte, b)[0])
    n = len(yte)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, n, n)
        if np.std(yte[j]) == 0 or np.std(a[j]) == 0 or np.std(b[j]) == 0:
            draws[i] = np.nan
            continue
        draws[i] = float(stats.pearsonr(yte[j], a[j])[0] - stats.pearsonr(yte[j], b[j])[0])
    d = draws[np.isfinite(draws)]
    return {"gain": round(obs, 4), "n_boot": int(d.size),
            "ci95": [round(float(np.percentile(d, 2.5)), 4),
                     round(float(np.percentile(d, 97.5)), 4)],
            "sd": round(float(d.std()), 4),
            "p_two_sided": round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4)}


def oof_predictions(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, dict]:
    """Out-of-fold predictions of the TRAINING donors, the stacker's second-stage features.

    The residual target is fitted once on these donors and is not refitted per fold, so a fold's
    prediction is comparable with any other fold's and the second stage can use the pooled column.

    A pooled CORRELATION over those same predictions is a different matter and is reported here as
    a fold mean beside it. The folds' predictions differ in spread by more than twice, from 0.146 to
    0.333 for the serum metabolome, so pooling them costs the correlation: +0.1480 pooled against
    +0.1787 as a Fisher-z mean of the five folds.
    """
    oof = np.empty(len(y))
    fold_r = []
    for itr, iva in KFold(5, shuffle=True, random_state=seed).split(X):
        oof[iva] = fitpred(X[itr], y[itr], X[iva])[0]
        fold_r.append(float(stats.pearsonr(y[iva], oof[iva])[0]))
    return oof, {"pooled_r": round(float(stats.pearsonr(y, oof)[0]), 4),
                 "fold_r": [round(v, 4) for v in fold_r],
                 "fold_mean_r_fisher_z": round(float(np.tanh(np.mean(np.arctanh(fold_r)))), 4)}


def main() -> None:
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID")
    coh = {str(s) for s in np.load(CACHE / "residual_target_fold0.npz",
                                   allow_pickle=True)["subject_ids"]}

    frames = {}
    for name in ASSAYS:
        frame, feat, dolog = load_monocyte() if name == "monocyte" else load(name)
        frames[name] = {"frame": frame, "feat": feat, "log": dolog,
                        "donors": set(frame.index.astype(str))}
        print(f"{name:10s} {len(frames[name]['donors']):5d} donors, {len(feat):5d} raw features",
              flush=True)

    # --- the co-occurrence, measured rather than inherited ---
    every = sorted(set().union(*(frames[a]["donors"] for a in ASSAYS)))
    per_donor = {d: [a for a in ASSAYS if d in frames[a]["donors"]] for d in every}
    n_by_count = {k: int(sum(len(v) == k for v in per_donor.values())) for k in range(1, len(ASSAYS) + 1)}
    inside_any = [d for d in every if d in coh]
    survey = {
        "assays": list(ASSAYS),
        "donors_with_at_least_one_assay": len(every),
        "assay_donor_pairs": int(sum(len(v) for v in per_donor.values())),
        "donors_by_number_of_assays": n_by_count,
        "inside_the_516_model_cohort": len(inside_any),
        "inside_by_number_of_assays": {
            k: int(sum(len(v) == k for d, v in per_donor.items() if d in coh)) for k in range(1, len(ASSAYS) + 1)},
        "per_assay_donors": {a: len(frames[a]["donors"]) for a in ASSAYS},
        "assay_donor_pairs_inside_the_516": int(sum(len(v) for d, v in per_donor.items()
                                                    if d in coh)),
        "per_assay_donors_inside_the_516": {a: len(frames[a]["donors"] & coh) for a in ASSAYS},
    }
    for k in ("donors_by_number_of_assays", "inside_by_number_of_assays"):
        if sum(survey[k].values()) != (len(every) if "inside" not in k else len(inside_any)):
            raise RuntimeError(f"{k} sums to {sum(survey[k].values())} against a total of "
                               f"{len(every) if 'inside' not in k else len(inside_any)}; the bins "
                               f"do not cover every donor")
    print("\nCO-OCCURRENCE")
    for k, v in survey.items():
        print(f"  {k}: {v}", flush=True)

    combos: list[tuple[str, ...]] = []
    for k in (2, 3, 4):
        combos += [c for c in itertools.combinations(ASSAYS, k)]

    results = {}
    for combo in combos:
        tag = "+".join(combo)
        shared = sorted(set.intersection(*(frames[a]["donors"] for a in combo)))
        inside = [d for d in shared if d in coh]
        outside = [d for d in shared if d not in coh]
        if len(outside) < MIN_HELDOUT or len(inside) < MIN_HELDOUT:
            print(f"\n{tag}: {len(inside)} train / {len(outside)} held out, under {MIN_HELDOUT} on "
                  f"one side, which is below what a correlation is defined on; not computed",
                  flush=True)
            results[tag] = {"n_shared": len(shared), "n_train": len(inside),
                            "n_heldout": len(outside), "run": False,
                            "why": f"under {MIN_HELDOUT} donors on one side, which is fewer than a "
                                   f"correlation and its bound are defined on. This is the size of "
                                   f"the intersection between two independently collected "
                                   f"sub-cohorts and is reported as such."}
            continue

        # --- one target for every arm of this combination, fitted on its training donors ---
        keep = inside + outside
        df = md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
        df = df.loc[[d for d in keep if d in df.index]].reset_index()
        d2, names = missingness_indicators(
            binarize_axes(df, ["dlbdx", "hspath_typ"], missing="nan"),
            AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0, return_names=True)
        design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + names
        fit = fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],
                                     target="cogn_global", axes=design)
        tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                        apply_residual(d2, target="cogn_global", fit=fit)))
        tr = [d for d in inside if d in tmap and np.isfinite(tmap[d])]
        te = [d for d in outside if d in tmap and np.isfinite(tmap[d])]
        if len(te) < MIN_HELDOUT:
            results[tag] = {"n_shared": len(shared), "n_train": len(tr), "n_heldout": len(te),
                            "run": False,
                            "why": f"under {MIN_HELDOUT} donors carry the residual's inputs on the "
                                   f"held-out side"}
            continue
        ytr = np.array([tmap[d] for d in tr])
        yte = np.array([tmap[d] for d in te])

        blocks = {}
        for a in combo:
            f = frames[a]
            btr, bte, _ = prepared(f["frame"], f["feat"], f["log"], tr, te)
            blocks[a] = zblock(btr, bte)

        arm = {"n_shared": len(shared), "n_train": len(tr), "n_heldout": len(te), "run": True,
               "n_features_per_assay": {a: int(blocks[a][0].shape[1]) for a in combo},
               "target": {
                   "sd_train": round(float(ytr.std()), 4), "sd_heldout": round(float(yte.std()), 4),
                   "why_the_two_sides_differ": "the residual is fitted on the training donors, so "
                                               "on that side it is a within-sample residual and "
                                               "carries none of the fit's own error, while the "
                                               "held-out side carries it"},
               "singles": {}, "published_single_on_its_own_donors": {a: PUBLISHED[a] for a in combo}}

        pred = {}
        for a in combo:
            pred[a], alpha = fitpred(blocks[a][0], ytr, blocks[a][1])
            arm["singles"][a] = score(yte, pred[a], f"{tag}|single|{a}") | {"alpha": float(alpha)}

        Ctr = np.hstack([blocks[a][0] for a in combo])
        Cte = np.hstack([blocks[a][1] for a in combo])
        pred["union_concatenated"], alpha = fitpred(Ctr, ytr, Cte)
        arm["union_concatenated"] = score(yte, pred["union_concatenated"], f"{tag}|concat") | {
            "alpha": float(alpha), "n_features": int(Ctr.shape[1])}

        oof = {a: oof_predictions(blocks[a][0], ytr) for a in combo}
        Str = np.column_stack([oof[a][0] for a in combo])
        Ste = np.column_stack([pred[a] for a in combo])
        pred["union_stacked"], alpha = fitpred(Str, ytr, Ste)
        mu, sd = Str.mean(0), Str.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        second = Ridge(alpha=alpha).fit((Str - mu) / sd, ytr - ytr.mean())
        arm["union_stacked"] = score(yte, pred["union_stacked"], f"{tag}|stacked") | {
            "alpha": float(alpha),
            "second_stage_weights": {a: round(float(w), 4)
                                     for a, w in zip(combo, second.coef_)},
            "oof_r_per_assay": {a: oof[a][1] for a in combo},
            "heldout_r_per_assay": {a: arm["singles"][a]["r"] for a in combo},
            "why_the_second_stage_may_not_transfer":
                "its weights are fitted on the out-of-fold correlations above, taken on the "
                "training donors, and applied where the held-out correlations are. Those two "
                "columns are the same assay measured on the two sides of the split, so where they "
                "disagree the stacked arm is learning a weighting that does not hold where it is "
                "used, and the concatenated arm is the instrument to read."}

        # --- why the two sides of the split disagree, tested rather than asserted ---
        # The training-side target is a residual of a fit made on those same donors, so it is
        # orthogonal to the pathology design there by construction. Refitting that residual on the
        # HELD-OUT donors and applying it to the training donors removes that property and changes
        # nothing else. No held-out donor is scored here, so this is a diagnostic and not an arm.
        fit_te = fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(te))],
                                        target="cogn_global", axes=design)
        tmap_te = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                           apply_residual(d2, target="cogn_global", fit=fit_te)))
        ytr_alt = np.array([tmap_te[d] for d in tr])
        ok_alt = np.isfinite(ytr_alt)
        arm["in_sample_attenuation"] = {
            "oof_r_on_training_donors": {
                a: oof[a][1]["fold_mean_r_fisher_z"] for a in combo},
            "same_but_target_fitted_on_the_held_out_donors": {
                a: (oof_predictions(blocks[a][0][ok_alt], ytr_alt[ok_alt])[1]["fold_mean_r_fisher_z"]
                    if ok_alt.sum() > 30 else None) for a in combo},
            "heldout_r": {a: arm["singles"][a]["r"] for a in combo},
            "sd_ratio_train_over_heldout": round(float(ytr.std() / yte.std()), 4),
            "what_it_separates": "if the middle column rises toward the third, the attenuation is "
                                 "the within-sample residual construction. If it stays at the "
                                 "first, the two sides of the split are different populations and "
                                 "the target construction is not what separates them."}

        # --- the same estimator with the split reversed, which is the decisive comparison ---
        # The in-sample figure above is cross-validated and the held-out one is a single fit, so
        # they differ in evaluation shape as well as in population. Training on the donors outside
        # the model cohort and scoring those inside it matches the shape exactly and flips only the
        # direction, so a weak result here is the population and not the estimator.
        rev = {}
        for a in combo:
            btr_r, bte_r, _ = prepared(frames[a]["frame"], frames[a]["feat"],
                                       frames[a]["log"], te, tr)
            ztr_r, zte_r = zblock(btr_r, bte_r)
            p_r, _ = fitpred(ztr_r, yte, zte_r)
            rev[a] = score(ytr, p_r, f"{tag}|reversed|{a}")
        arm["reversed_split"] = {
            "direction": "train on the donors OUTSIDE the 516-donor model cohort, score those "
                         "inside it. Same estimator, same evaluation shape, opposite direction.",
            "n_train": len(te), "n_heldout": len(tr), "per_assay": rev,
            "forward_for_comparison": {a: arm["singles"][a]["r"] for a in combo}}

        best = max(combo, key=lambda a: arm["singles"][a]["r"])
        arm["best_single_post_hoc"] = {
            "assay": best, "r": arm["singles"][best]["r"],
            "why_it_flatters_the_comparator": "chosen by its held-out correlation, so it is "
                                              "selected on the data the gain is measured on"}
        arm["prespecified_single"] = (
            {"assay": "metabolon", "r": arm["singles"]["metabolon"]["r"]}
            if "metabolon" in combo else
            {"assay": None, "why": "the serum metabolome is not in this combination"})
        for kind in ("union_concatenated", "union_stacked"):
            arm[kind]["gain_over_each_single"] = {
                a: paired_gain(yte, pred[kind], pred[a], f"{tag}|{kind}|{a}") for a in combo}
            arm[kind]["gain_over_best_single_post_hoc"] = arm[kind]["gain_over_each_single"][best]
            if "metabolon" in combo:
                arm[kind]["gain_over_prespecified_metabolome"] = (
                    arm[kind]["gain_over_each_single"]["metabolon"])
        arm["union_stacked_over_concatenated"] = paired_gain(
            yte, pred["union_stacked"], pred["union_concatenated"], f"{tag}|stacked_vs_concat")

        # --- controls, on these donors ---
        cov = ["msex", "age_death"]
        M = d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
        ctr = M.loc[tr, cov].to_numpy(float)
        cte = M.loc[te, cov].to_numpy(float)
        ok = np.isfinite(ctr).all(1)
        if ok.sum() > 30 and np.isfinite(cte).all():
            p, _ = fitpred(ctr[ok], ytr[ok], cte)
            arm["sex_and_age"] = score(yte, p, f"{tag}|sex_age") | {
                "not_the_positive_control": "measured at -0.0708 against this target in the "
                                            "monocyte arm, so demography is not expected to reach "
                                            "a residual of cognition on pathology"}
        a_union = arm["union_concatenated"]["alpha"]
        mu, sd = Ctr.mean(0), Ctr.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        Ztr, Zte = (Ctr - mu) / sd, (Cte - mu) / sd
        nulls = np.empty(N_NULL)
        nrng = seeded(f"{tag}|no_information")
        for i in range(N_NULL):
            yp = nrng.permutation(ytr)
            q = Ridge(alpha=a_union).fit(Ztr, yp - yp.mean()).predict(Zte) + yp.mean()
            nulls[i] = float(stats.pearsonr(yte, q)[0])
        arm["no_information_null"] = {
            "n_draws": N_NULL, "mean": round(float(nulls.mean()), 4),
            "sd": round(float(nulls.std()), 4),
            "max_abs": round(float(np.abs(nulls).max()), 4),
            "alpha_held_at_the_arms_value": float(a_union),
            "why_alpha_is_held": "refitting alpha on a permuted target selects a very large one, "
                                 "which predicts a near-constant and returns zero by construction. "
                                 "Holding the arm's own alpha keeps the prediction as variable as "
                                 "the arm's and makes this the harder test.",
            "what_it_shows": "the training target is permuted, so any structure left is the split "
                             "and not the blood. A mean away from zero is a design leak; the spread "
                             "is the ordinary sampling variability of a correlation at this "
                             "held-out n and bounds what a gain has to clear."}

        results[tag] = arm
        print(f"\n{tag}: {len(tr)} train / {len(te)} held out, "
              f"{arm['union_concatenated']['n_features']} features", flush=True)
        for a in combo:
            print(f"    single {a:10s} r {arm['singles'][a]['r']:+.4f} "
                  f"(published alone {PUBLISHED[a]:+.4f})", flush=True)
        for kind in ("union_concatenated", "union_stacked"):
            g = arm[kind]["gain_over_best_single_post_hoc"]
            print(f"    {kind:19s} r {arm[kind]['r']:+.4f} | gain on {best} "
                  f"{g['gain']:+.4f} CI [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] "
                  f"p {g['p_two_sided']:.4f}", flush=True)
        n0 = arm["no_information_null"]
        print(f"    no-information null {n0['mean']:+.4f} +/- {n0['sd']:.4f} "
              f"(max abs {n0['max_abs']:.4f})", flush=True)
        if "sex_and_age" in arm:
            print(f"    sex and age     r {arm['sex_and_age']['r']:+.4f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether the four ante-mortem blood assays carry partly independent information "
                    "about the resilience residual, so that their union beats the best of them.",
        "why_the_published_values_are_not_the_comparator":
            "each published single arm scores its own held-out donors against a residual fitted on "
            "its own training donors. Every arm here is refitted on one combination's donors "
            "against one target, so the union and the singles differ only in which assays enter.",
        "split": "train inside the 516-donor model cohort, score outside it, matching the single "
                 "arms. The residual, the below-detection imputation, the QC and the ridge alpha "
                 "are all fitted on the training donors alone.",
        "two_fusions": {
            "concatenated": "one ridge over every feature; influence follows feature count",
            "stacked": "one ridge per assay, out-of-fold on the training donors, then a second "
                       "ridge on those predictions; each assay gets one degree of freedom",
        },
        "survey": survey,
        "combinations": results,
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
