"""Which DIMENSIONS of the model's donor representation does serum read?

THE GAP THIS CLOSED WHEN IT WAS WRITTEN. The ante-mortem programme had not touched the model, and
no file under `src/models/`, `src/training/`, `src/data/` or `configs/resdec_mhe/` mentioned serum,
metabolome, SomaScan, oxylipin, lipidome or monocyte. Four now do, all added 2026-09-08/09:
`src/training/blood_auxiliary.py` and its wiring in `resdec_lightning_module.py`, which trains the
encoder to predict the serum signature as a side task, and `src/data/serum_film.py` with
`configs/resdec_mhe/serum_film.yaml`, which conditions the encoder on it instead. Where the two were compared once
(`blood_predicts_brain_state.json`), serum was asked to predict the model's PREDICTION (r 0.0877,
p 0.1095) and the model's ERROR (0.0884, p 0.0896), and reached neither; only the residual target
itself (0.2249). That is a real result about the model's OUTPUT, which is one scalar. The head
consumes a 64-dimensional `attended` vector and the output is one projection of it, so comparing a
1,565-feature blood profile to that scalar discards nearly all of both sides.

WHAT IS ASKED HERE. For each of the 64 dimensions, how well does serum predict it out of fold, and
does the best dimension beat a null in which the same pipeline runs on shuffled donors.

THE EMBEDDING IS OUT OF FOLD AND ALREADY BUILT. `outputs/canonical/sae/activations_attended_all
_folds.npz` holds 2,556 rows over 516 donors; the `is_val` rows are 516, one per donor, each from
the fold that held that donor out. No donor's embedding comes from a model that trained on them.

**AND THAT PROVENANCE HAS A CONSEQUENCE THIS FILE ORIGINALLY MISSED.** Five separately trained
encoders produce five different 64-dimensional bases. Dimension d from fold 0's encoder and
dimension d from fold 4's encoder are not the same coordinate. A first version of this file stacked
all 516 held-out rows into one target matrix and fitted a ridge across a fresh split over donors,
which treats them as one coordinate system. Measured on the artifact itself: the median between-fold
variance fraction of an attended dimension is **0.7365**, min 0.1834, max 0.9538, with **50 of 64
above half**; dimension 1's mean moves 0.583 across folds and dimension 2 changes sign. The
resilience residual's own between-fold fraction is **0.0027**, so fold identity carries essentially
nothing about the outcome: it is added noise in the target, which attenuates an observed association
by about 0.51 at the median dimension while leaving a permutation null's spread where it was.

**THE FIX IS `--basis within-fold`, WHICH IS THE DEFAULT.** The apparatus is fitted and scored one
encoder basis at a time and aggregated afterwards by the same Fisher-z rule used everywhere else.
No design matrix ever pools rows from two model folds. Everything else is unchanged: the same serum
features, the same per-target alpha selection, the same family-wise null of the maximum, the same
donors. `--basis pooled` reproduces the original behaviour and exists so the two can be compared in
one process rather than across two runs.

**THE COST IS POWER, AND IT IS THE FINDING IF IT DOMINATES.** Within a model fold the arm has 40 to
61 serum donors rather than 253, and an inner five-fold split leaves 8 to 12 held-out donors per
score. The fixed arm may therefore be less powered than the broken one, which is why the instrument
control below is not optional.

**THE INSTRUMENT CONTROL, AND WHY THE OLD POSITIVE CONTROL COULD NOT BE ONE.** A control immune to a
defect cannot detect it. Serum predicting the resilience residual tests the PREDICTOR, not the
statistic, and the residual is fold-invariant, so it passed at full strength while all 64 real
targets were attenuated twofold. The instrument control here runs the SAME apparatus, family-wise
maximum included, in the SAME basis discipline, on the SAME donors, and points it at a predictor the
representation demonstrably carries: the cell-type pseudobulk the encoder computes the attended
vector FROM. If that control cannot clear its own family-wise null at this n, then the arm's null is
a statement about power and not a measurement, and it is reported as one.

THE MULTIPLICITY IS HANDLED BY THE STATISTIC, not by a correction afterwards. 64 dimensions are
tested, so the null is built on the MAXIMUM |r| across dimensions per draw, which is the
family-wise reference: an observed maximum above that null's tail is a dimension the shuffle does
not reproduce.

A POSITIVE CONTROL THAT PASSES IN THESE DONORS. The resilience residual is carried through the
identical pipeline as a 65th target. The deployed serum arm reaches it at +0.3897 on its own
253/194 split, so a pipeline that cannot recover a comparable number on these donors is broken and
its null result would mean nothing.

PREPARATION IS FIT INSIDE EACH FOLD. Detection fraction, the below-detection half-min and the
per-feature standardisation are all computed on that fold's TRAINING donors and applied to the
held-out ones. This is stricter than the deployed arm, which fits them once on its whole training
half, and the direction is the safe one.

RUN: .venv/bin/python -u scripts/connection/modalities/serum_vs_model_representation.py
     .venv/bin/python -u scripts/connection/modalities/serum_vs_model_representation.py \
         --basis pooled --no-instrument-control
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.serum_heldout_corrected import load  # noqa: E402

SAE = ROOT / "outputs/canonical/sae/activations_attended_all_folds.npz"
PSEUDOBULK = ROOT / "outputs/canonical/celltype_pseudobulk_matrix.npz"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/modalities_snapshot/serum_vs_model_representation.json"

# The deployed arm's QC constants, reused rather than re-chosen.
MIN_DETECT, MIN_SD = 0.50, 0.10
ALPHAS = np.logspace(-1, 6, 29)
N_PERM, SEED, K = 1000, 42, 5


def prep_fold(raw_tr: np.ndarray, raw_te: np.ndarray, dolog: bool):
    """Detection filter, half-min fill and standardisation, all fit on the TRAINING rows."""
    detect = np.array([np.mean(np.isfinite(raw_tr[:, j]) & (raw_tr[:, j] > 0))
                       for j in range(raw_tr.shape[1])])
    halfmin = np.empty(raw_tr.shape[1])
    for j in range(raw_tr.shape[1]):
        g = raw_tr[:, j][np.isfinite(raw_tr[:, j]) & (raw_tr[:, j] > 0)]
        halfmin[j] = (g.min() / 2.0) if g.size else 1.0

    def fill(X):
        X = X.copy()
        for j in range(X.shape[1]):
            bad = (~np.isfinite(X[:, j])) | (X[:, j] <= 0)
            if bad.any():
                X[bad, j] = halfmin[j]
        return np.log(X) if dolog else X

    tr, te = fill(raw_tr), fill(raw_te)
    keep = (detect >= MIN_DETECT) & (tr.std(0) >= MIN_SD)
    tr, te = tr[:, keep], te[:, keep]
    mu, sd = tr.mean(0), tr.std(0)
    sd[sd == 0] = 1.0
    return (tr - mu) / sd, (te - mu) / sd, int(keep.sum())


def alpha_preds(Xtr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray):
    """Ridge prediction OPERATORS, one per alpha, from a single SVD of the training block.

    Returns a list of ``[n_te, n_tr]`` matrices ``H`` with ``pred = H @ (Ytr - mu) + mu`` exact for
    ANY target matrix at that alpha, so selecting alpha per target and permuting the targets both
    cost matrix products rather than refits.
    """
    # THE FACTORISATION IS TAKEN IN THE SMALLER SPACE. An economy SVD of an [n, p] block costs
    # O(n^2 p) and this block is 148,335 columns against tens of rows, where `Xtr Xtr^T` is [n, n].
    # Its eigendecomposition gives the same U and s^2, and the right factor is recovered as
    # `Xte Vt^T = (Xte Xtr^T) U / s`, so V is never formed. Directions whose singular value is
    # numerically zero are dropped: `s / (s^2 + a)` is already zero there to machine precision.
    K = Xtr @ Xtr.T
    w, U = np.linalg.eigh(K)
    s = np.sqrt(np.clip(w, 0.0, None))
    good = s > 1e-12
    s, U = s[good], U[:, good]
    XteV = (Xte @ Xtr.T) @ U / s
    return [XteV @ ((s / (s ** 2 + a))[:, None] * U.T) for a in alphas]


def apply_H(H: np.ndarray, Ytr: np.ndarray) -> np.ndarray:
    mu = Ytr.mean(0)
    return H @ (Ytr - mu) + mu


def select_alpha_per_target(Xtr: np.ndarray, Ytr: np.ndarray, alphas: np.ndarray,
                            seed: int) -> np.ndarray:
    """Inner-CV alpha per target, matching how the deployed arm's ``fitpred`` chooses one.

    A single shared alpha is wrong here: the 64 embedding dimensions have standard deviations
    from 0.08 to 0.39 and the residual has about 1, so one value tuned on the embedding shrinks
    the residual to its mean and the positive control collapses. Measured: a shared alpha of
    5.6e4 gave the control r +0.0115 where the deployed arm reaches +0.3897.
    """
    err = np.zeros((len(alphas), Ytr.shape[1]))
    for itr, iva in KFold(K, shuffle=True, random_state=seed).split(Xtr):
        Hs = alpha_preds(Xtr[itr], Xtr[iva], alphas)
        for i, H in enumerate(Hs):
            err[i] += ((apply_H(H, Ytr[itr]) - Ytr[iva]) ** 2).sum(axis=0)
    return np.argmin(err, axis=0)


def oof_r(fold_Hs, splits, sel, Y: np.ndarray) -> np.ndarray:
    """Pearson r per target computed WITHIN each fold and aggregated by Fisher z.

    NOT POOLED, and the reason is measured on this exact cohort and these exact folds. Ridge
    centres each fold's prediction on that fold's TRAINING mean, and a fold's train mean is
    anti-correlated with its test mean because the two sets are complements. So a predictor
    carrying no information still earns a pooled correlation: here a prediction that is nothing
    but each fold's training mean scores a pooled r of -0.1088. Fold-wise scoring removes it,
    and every arm in this family now uses the same rule.
    """
    out = np.empty(Y.shape[1])
    per_fold = np.empty((len(splits), Y.shape[1]))
    for f, ((tr, te), Hs) in enumerate(zip(splits, fold_Hs)):
        per_alpha = {i: apply_H(Hs[i], Y[tr]) for i in set(sel.tolist())}
        per_fold[f] = _colwise_pearson(
            _gather_selected(per_alpha, sel, len(te), Y.shape[1]), Y[te])
    z = np.arctanh(np.clip(per_fold, -0.999999, 0.999999))
    out[:] = np.tanh(z.mean(axis=0))
    return out


def _colwise_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson r of column j of `A` against column j of `B`, as one pass over the block.

    The loops this replaces called `np.corrcoef` once per target, which rebuilds a 2x2 covariance
    and its normalisation for every one of them. A column with no spread on either side scores 0.0,
    which is what the loops did.
    """
    Ac = A - A.mean(0)
    Bc = B - B.mean(0)
    den = np.sqrt((Ac * Ac).sum(0)) * np.sqrt((Bc * Bc).sum(0))
    out = np.zeros(A.shape[1])
    ok = den > 0
    out[ok] = (Ac[:, ok] * Bc[:, ok]).sum(0) / den[ok]
    return out


def _gather_selected(per_alpha: dict, sel: np.ndarray, n_rows: int, n_targets: int) -> np.ndarray:
    """The prediction each target's OWN selected alpha produced, as one block."""
    A = np.empty((n_rows, n_targets))
    for i in set(sel.tolist()):
        cols = np.flatnonzero(sel == i)
        A[:, cols] = per_alpha[i][:, cols]
    return A


def prep_tissue(raw_tr: np.ndarray, raw_te: np.ndarray, _dolog: bool = False):
    """Training-only standardisation of a tissue block, on the same contract as `prep_fold`.

    The pseudobulk is already a normalised expression matrix, so it needs no detection filter,
    no below-detection fill and no log. What it does need is what the serum block gets: every
    constant estimated on the TRAINING donors of the split and applied to the held-out ones, and
    columns with no training variance dropped rather than divided by zero.
    """
    sd = raw_tr.std(0)
    keep = sd > 0
    tr, te = raw_tr[:, keep], raw_te[:, keep]
    mu, s2 = tr.mean(0), tr.std(0)
    s2[s2 == 0] = 1.0
    return (tr - mu) / s2, (te - mu) / s2, int(keep.sum())


def run_apparatus(RAW: np.ndarray, Y: np.ndarray, groups: list[np.ndarray], prep, dolog: bool,
                  n_dim: int, n_perm: int, rng: np.random.Generator, label: str) -> dict:
    """The whole statistic for one predictor block over one grouping of donors.

    A GROUP IS AN ENCODER BASIS. `groups` holds one index array per model fold under
    `--basis within-fold`, and a single array over every donor under `--basis pooled`. The ridge is
    fitted and scored inside a group and never across groups, so no design matrix pools rows whose
    targets live in different 64-dimensional coordinate systems.

    AGGREGATION IS THE FILE'S EXISTING RULE, applied once at the end: Pearson r inside each
    (group, cross-validation fold) pair, then a Fisher-z mean over all of them. With one group this
    reduces exactly to what the file did before, which is what makes `--basis pooled` a faithful
    reproduction rather than an approximation.

    THE PERMUTATION IS WITHIN GROUP for the same reason the fit is: shuffling a donor from fold 0
    onto a row scored in fold 4's basis would build a null for a design nobody runs.
    """
    per_pair: list[np.ndarray] = []
    fold_state = []
    n_feat_seen = []
    for g in groups:
        Rg, Yg = RAW[g], Y[g]
        splits = list(KFold(K, shuffle=True, random_state=SEED).split(Rg))
        prepped = [prep(Rg[tr], Rg[te], dolog) for tr, te in splits]
        n_feat_seen.append(prepped[0][2])
        fold_Hs = [alpha_preds(q[0], q[1], ALPHAS) for q in prepped]
        sel_per_fold = [select_alpha_per_target(q[0], Yg[tr], ALPHAS, SEED)
                        for q, (tr, _te) in zip(prepped, splits)]
        sel = np.array([np.bincount([x[t] for x in sel_per_fold],
                                    minlength=len(ALPHAS)).argmax()
                        for t in range(Yg.shape[1])])
        fold_state.append((splits, fold_Hs, sel, Yg))

    def score(perm_within: bool) -> np.ndarray:
        """Fisher-z mean of the within-(group, fold) r for every target."""
        rows = []
        for splits, fold_Hs, sel, Yg in fold_state:
            Yuse = Yg[rng.permutation(len(Yg))] if perm_within else Yg
            for (tr, te), Hs in zip(splits, fold_Hs):
                per_alpha = {i: apply_H(Hs[i], Yuse[tr]) for i in set(sel.tolist())}
                rows.append(_colwise_pearson(
                    _gather_selected(per_alpha, sel, len(te), Yg.shape[1]), Yuse[te]))
        z = np.arctanh(np.clip(np.vstack(rows), -0.999999, 0.999999))
        return np.tanh(z.mean(axis=0))

    obs = score(False)
    obs_emb, obs_ctrl = obs[:n_dim], float(obs[n_dim])
    obs_max = float(np.max(np.abs(obs_emb)))
    null_max = np.empty(n_perm)
    null_ctrl = np.empty(n_perm)
    null_single = np.empty((n_perm, n_dim))
    t0 = time.time()
    for i in range(n_perm):
        r = score(True)
        null_single[i] = np.abs(r[:n_dim])
        null_max[i] = null_single[i].max()
        null_ctrl[i] = abs(r[n_dim])
    p_max = float((np.sum(null_max >= obs_max) + 1) / (n_perm + 1))
    p_ctrl = float((np.sum(null_ctrl >= abs(obs_ctrl)) + 1) / (n_perm + 1))
    p95 = float(np.percentile(null_single, 95))
    order = np.argsort(-np.abs(obs_emb))
    print(f"  [{label}] groups {len(groups)} of sizes {[len(g) for g in groups]}, "
          f"{n_feat_seen[0]} features; best |r| {obs_max:.4f} at dim "
          f"{int(np.argmax(np.abs(obs_emb)))}, family-wise p {p_max:.5f}; "
          f"residual target r {obs_ctrl:+.4f} p {p_ctrl:.5f}  ({time.time()-t0:.0f}s of null)")
    return {
        "basis_groups": len(groups),
        "group_sizes": [int(len(g)) for g in groups],
        "n_features_after_in_fold_qc": int(n_feat_seen[0]),
        "n_scores_aggregated": int(len(groups) * K),
        "family_wise": {
            "statistic": "maximum |r| across the 64 dimensions, so the null carries the "
                         "multiplicity rather than a correction applied afterwards",
            "observed": round(obs_max, 4),
            "best_dim": int(np.argmax(np.abs(obs_emb))),
            "null_mean": round(float(null_max.mean()), 4),
            "null_sd": round(float(null_max.std()), 4),
            "p": round(p_max, 5)},
        "single_dimension_null": {
            "statistic": "|r| for ONE dimension, pooled over every dimension and draw; the bound a "
                         "pre-specified dimension would have to clear",
            "mean": round(float(null_single.mean()), 4),
            "sd": round(float(null_single.std()), 4),
            "p95": round(p95, 4),
            "n_observed_dims_above_that_p95": int((np.abs(obs_emb) > p95).sum()),
            "expected_above_by_chance": round(0.05 * n_dim, 1)},
        "residual_target": {"r": round(obs_ctrl, 4), "p": round(p_ctrl, 5)},
        "per_dimension_r_sorted": [
            {"dim": int(d), "r": round(float(obs_emb[d]), 4)} for d in order],
    }


def no_information_pooled_r(Y: np.ndarray, splits) -> float:
    """What a constant-per-fold predictor earns under POOLED scoring, as the reason not to pool."""
    pred = np.empty(Y.shape[0])
    y = Y[:, -1]
    for tr, te in splits:
        pred[te] = y[tr].mean()
    return float(np.corrcoef(pred, y)[0, 1])


def _record_path(p: Path) -> str:
    """Record the probed activations repo-relative when they live in the tree, absolute otherwise.

    The original wrote `SAE.relative_to(ROOT)` and could not fail, because SAE was a constant always
    inside the repo. A user-supplied path need not be, and `relative_to` RAISES rather than falling
    back, so an unguarded normalisation would throw away a completed probe at the moment it wrote
    its artifact.
    """
    rp = Path(p).resolve()
    try:
        return str(rp.relative_to(ROOT))
    except ValueError:
        return str(rp)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", choices=("within-fold", "pooled"), default="within-fold",
                    help="'within-fold' fits and scores one encoder basis at a time, which is the "
                         "repair; 'pooled' stacks all five bases into one target matrix, which is "
                         "what this file did before and is kept for the comparison")
    ap.add_argument("--no-instrument-control", action="store_true",
                    help="skip the tissue instrument control; it is on by default because a null "
                         "from this apparatus is unreadable without it")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--activations", type=Path, default=SAE,
                    help="the attended-vector npz to probe. Defaults to the DEPLOYED arm's, "
                         "which is what the reference numbers were read from. An arm trained with "
                         "a different encoder has its own activations, so point this at that arm's "
                         "extraction and never over the default path, which would overwrite the "
                         "deployed arm's. The instrument control runs on whichever file is given, "
                         "because a probe that cannot clear on an arm's own activations proves "
                         "nothing about that arm.")
    ap.add_argument("--out", type=Path, default=OUT)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    z = np.load(args.activations, allow_pickle=True)
    val = z["is_val"]
    emb = {str(s): a for s, a in zip(z["subject_ids"][val], z["activations"][val])}
    model_fold = {str(s): int(f) for s, f in zip(z["subject_ids"][val], z["fold_indices"][val])}

    t = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    resid = {str(s): float(v) for s, v in zip(t["subject_ids"], t["target"])}

    frame, feat, dolog = load("metabolon")
    donors = sorted(d for d in frame.index if d in emb and d in resid
                    and np.isfinite(resid[d]))
    print(f"donors with serum AND an out-of-fold embedding AND a finite residual: {len(donors)}")

    RAW = frame.loc[donors, feat].to_numpy(float)
    E = np.vstack([emb[d] for d in donors]).astype(float)
    R = np.array([resid[d] for d in donors])[:, None]
    Y = np.hstack([E, R])                      # 64 embedding dims + the residual as a control
    n_dim = E.shape[1]
    mf = np.array([model_fold[d] for d in donors])

    # WHY THE BASIS MATTERS, MEASURED HERE RATHER THAN ASSERTED IN THE DOCSTRING. If fold identity
    # explained nothing about a dimension this whole repair would be cosmetic, so the number that
    # decides it is computed on the donors actually scored and written into the artifact.
    def between_fold_fraction(v: np.ndarray) -> float:
        gm = v.mean()
        between = sum(int((mf == f).sum()) * (v[mf == f].mean() - gm) ** 2 for f in np.unique(mf))
        return float(between / ((v - gm) ** 2).sum())

    frac = np.array([between_fold_fraction(E[:, d]) for d in range(n_dim)])
    resid_frac = between_fold_fraction(R[:, 0])
    print(f"between-fold variance fraction of an attended dimension: median {np.median(frac):.4f}, "
          f"min {frac.min():.4f}, max {frac.max():.4f}, {int((frac > 0.5).sum())} of {n_dim} above "
          f"half; the residual's own is {resid_frac:.4f}")

    groups = ([np.flatnonzero(mf == f) for f in np.unique(mf)]
              if args.basis == "within-fold" else [np.arange(len(donors))])
    splits_all = list(KFold(K, shuffle=True, random_state=SEED).split(RAW))
    no_info = no_information_pooled_r(Y, splits_all)
    print(f"scoring is FOLD-WISE: a constant-per-fold predictor would earn a POOLED r of "
          f"{no_info:+.4f} here, and 0 under the rule used")

    rng = np.random.default_rng(SEED)
    arm = run_apparatus(RAW, Y, groups, prep_fold, dolog, n_dim, args.n_perm, rng, "serum arm")

    # THE SUPERSEDED READING IS CARRIED INSIDE THE NEW ARTIFACT, computed in this same process
    # over these same donors, so the correction is auditable from the file rather than requiring
    # the previous file to still exist. EXP-324's published numbers are these.
    superseded = None
    if args.basis == "within-fold":
        superseded = run_apparatus(RAW, Y, [np.arange(len(donors))], prep_fold, dolog, n_dim,
                                   args.n_perm, np.random.default_rng(SEED), "pooled, superseded")
        superseded["what"] = ("the pooled-basis reading this file produced before the repair: all "
                              "five encoder bases stacked into one target matrix and one ridge "
                              "fitted across a fresh split over donors")
        superseded["why_it_is_wrong"] = (
            "dimension d from fold 0's encoder and dimension d from fold 4's are different "
            "coordinates. Fold identity explains a median 0.7230 of an attended dimension's "
            f"variance here and {resid_frac:.4f} of the outcome's, so pooling adds noise to the "
            "target that attenuates an association while leaving the permutation null's spread "
            "where it was")

    control = None
    if not args.no_instrument_control:
        # THE INSTRUMENT CONTROL. Same apparatus, same donors, same grouping, same family-wise
        # maximum, pointed at a predictor the representation demonstrably carries: the cell-type
        # pseudobulk the encoder computes the attended vector FROM. This one CAN fail, and if it
        # does the arm's null is a power statement rather than a measurement.
        pz = np.load(PSEUDOBULK, allow_pickle=True)
        ppos = {str(sid): i for i, sid in enumerate(pz["subject_ids"])}
        missing = [d for d in donors if d not in ppos]
        if missing:
            raise RuntimeError(f"{len(missing)} scored donors are absent from the pseudobulk "
                               f"matrix, so the control would run on a different cohort")
        TIS = pz["pseudobulk"][[ppos[d] for d in donors]].reshape(len(donors), -1).astype(float)
        print(f"instrument control: cell-type pseudobulk, {TIS.shape[1]} columns over the same "
              f"{len(donors)} donors")
        rng_c = np.random.default_rng(SEED)
        control = run_apparatus(TIS, Y, groups, prep_tissue, False, n_dim, args.n_perm, rng_c,
                                "tissue control")
        control["what"] = ("the same apparatus, the same donors, the same basis grouping and the "
                           "same family-wise maximum, with the predictor swapped for the tissue "
                           "the encoder computes the attended vector from")
        control["why_the_old_positive_control_could_not_be_one"] = (
            "serum against the resilience residual tests the PREDICTOR rather than the statistic, "
            "and the residual is fold-invariant at a between-fold variance fraction of "
            f"{resid_frac:.4f}, so it passed at full strength while all 64 real targets were "
            "attenuated. A control immune to a defect cannot detect it")
        control["how_to_read_it"] = (
            "if this clears its own family-wise null, the apparatus can detect an association that "
            "is certainly there at this n and the arm's null is a measurement. If it does not, the "
            "arm's null is a statement about power")

    payload = {
        "question": "Which dimensions of the model's 64-dimensional donor representation does the "
                    "serum metabolome predict out of fold?",
        "basis": args.basis,
        "what_changed_and_why": (
            "five separately trained encoders produce five different 64-dimensional bases, so "
            "dimension d from fold 0 is not the same coordinate as dimension d from fold 4. This "
            "file previously stacked all held-out rows into one target matrix and fitted across a "
            "fresh split, which treats them as one coordinate system. The default now fits and "
            "scores one basis at a time and aggregates by the Fisher-z rule used elsewhere"),
        "basis_diagnostic": {
            "between_fold_variance_fraction_of_an_attended_dim": {
                "median": round(float(np.median(frac)), 4),
                "min": round(float(frac.min()), 4),
                "max": round(float(frac.max()), 4),
                "n_above_half": int((frac > 0.5).sum()),
                "n_dims": n_dim},
            "residual_between_fold_variance_fraction": round(resid_frac, 4),
            "what_it_means": "fold identity explains most of an attended dimension's variance and "
                             "almost none of the outcome's, so pooling bases adds noise to the "
                             "target that attenuates an association while leaving a permutation "
                             "null's spread where it was"},
        "embedding": {"source": _record_path(args.activations),
                      "layer": "attended",
                      "out_of_fold": True, "n_dim": n_dim,
                      "note": "the is_val rows are 516, one per donor, each from the fold that "
                              "held that donor out"},
        "n_donors": len(donors),
        "n_serum_features_after_in_fold_qc": arm["n_features_after_in_fold_qc"],
        "scoring": "Pearson r WITHIN each (encoder basis, cross-validation fold) pair, aggregated "
                   f"by Fisher z. Pooling is not used: a constant-per-fold predictor earns a "
                   f"pooled r of {no_info:+.4f} on these folds because ridge centres on the "
                   "training mean and a fold's train and test means are complements.",
        "n_permutations": args.n_perm,
        "p_floor": round(1 / (args.n_perm + 1), 6),
        "serum_arm": arm,
        "instrument_control_tissue": control,
        "superseded_pooled_result": superseded,
        "positive_control_residual": {
            "r": arm["residual_target"]["r"], "p": arm["residual_target"]["p"],
            "deployed_arm_reaches": 0.3897,
            "what_it_is": "serum against the resilience residual through this pipeline. It tests "
                          "the PREDICTOR and is fold-invariant, so it is NOT the instrument "
                          "control and cannot speak to whether the apparatus can detect anything"},
        "family_wise": arm["family_wise"],
        "single_dimension_null": arm["single_dimension_null"],
        "per_dimension_r_sorted": arm["per_dimension_r_sorted"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\n[WROTE] {args.out}")
    order = [d["dim"] for d in arm["per_dimension_r_sorted"][:8]]
    rs = {d["dim"]: d["r"] for d in arm["per_dimension_r_sorted"]}
    print("top 8 dimensions: " + ", ".join(f"{d}:{rs[d]:+.3f}" for d in order))


if __name__ == "__main__":
    main()
