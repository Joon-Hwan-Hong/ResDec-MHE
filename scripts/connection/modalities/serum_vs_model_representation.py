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
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.serum_heldout_corrected import load  # noqa: E402

SAE = ROOT / "outputs/canonical/sae/activations_attended_all_folds.npz"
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
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    XteV = Xte @ Vt.T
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
        for t in range(Y.shape[1]):
            a, b = per_alpha[sel[t]][:, t], Y[te, t]
            per_fold[f, t] = (0.0 if a.std() == 0 or b.std() == 0
                              else float(np.corrcoef(a, b)[0, 1]))
    z = np.arctanh(np.clip(per_fold, -0.999999, 0.999999))
    out[:] = np.tanh(z.mean(axis=0))
    return out


def no_information_pooled_r(Y: np.ndarray, splits) -> float:
    """What a constant-per-fold predictor earns under POOLED scoring, as the reason not to pool."""
    pred = np.empty(Y.shape[0])
    y = Y[:, -1]
    for tr, te in splits:
        pred[te] = y[tr].mean()
    return float(np.corrcoef(pred, y)[0, 1])


def main() -> None:
    z = np.load(SAE, allow_pickle=True)
    val = z["is_val"]
    emb = {str(s): a for s, a in zip(z["subject_ids"][val], z["activations"][val])}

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

    splits = list(KFold(K, shuffle=True, random_state=SEED).split(RAW))
    prepped = [prep_fold(RAW[tr], RAW[te], dolog) for tr, te in splits]
    n_feat = prepped[0][2]

    # Alpha per target, by inner CV inside each outer fold's training block, then held fixed for
    # the null. A permuted target prefers MORE shrinkage than a real one, so reusing the observed
    # selection gives the null extra freedom to fit noise, which is conservative in our direction.
    fold_Hs = [alpha_preds(p[0], p[1], ALPHAS) for p in prepped]
    sel_per_fold = [select_alpha_per_target(p[0], Y[tr], ALPHAS, SEED)
                    for p, (tr, _te) in zip(prepped, splits)]
    sel = np.array([np.bincount([s[t] for s in sel_per_fold],
                                minlength=len(ALPHAS)).argmax()
                    for t in range(Y.shape[1])])
    print(f"{n_feat} features surviving QC inside the folds; alpha per target ranges "
          f"{ALPHAS[sel.min()]:.3g} to {ALPHAS[sel.max()]:.3g}, "
          f"residual target alpha {ALPHAS[sel[n_dim]]:.3g}")

    no_info = no_information_pooled_r(Y, splits)
    print(f"scoring is FOLD-WISE: a constant-per-fold predictor would earn a POOLED r of "
          f"{no_info:+.4f} here, and 0 under the rule used")
    obs = oof_r(fold_Hs, splits, sel, Y)
    obs_emb, obs_ctrl = obs[:n_dim], float(obs[n_dim])
    obs_max = float(np.max(np.abs(obs_emb)))
    print(f"POSITIVE CONTROL, serum against the residual in these donors: r {obs_ctrl:+.4f} "
          f"(the deployed arm reaches +0.3897 on its own 253/194 split)")
    print(f"best embedding dimension: |r| {obs_max:.4f} at dim {int(np.argmax(np.abs(obs_emb)))}")

    rng = np.random.default_rng(SEED)
    null_max = np.empty(N_PERM)
    null_ctrl = np.empty(N_PERM)
    # The per-dimension null as well as the max. The max is the family-wise test and is known to
    # be low-powered against diffuse signal, so the single-dimension distribution is kept beside
    # it to state the detection bound a reader needs: what one pre-specified dimension would have
    # to reach. Both are declared here, before the result, not chosen after seeing it.
    null_single = np.empty((N_PERM, n_dim))
    for i in range(N_PERM):
        perm = rng.permutation(len(donors))
        r = oof_r(fold_Hs, splits, sel, Y[perm])
        null_single[i] = np.abs(r[:n_dim])
        null_max[i] = null_single[i].max()
        null_ctrl[i] = abs(r[n_dim])
    p_max = float((np.sum(null_max >= obs_max) + 1) / (N_PERM + 1))
    p_ctrl = float((np.sum(null_ctrl >= abs(obs_ctrl)) + 1) / (N_PERM + 1))
    p95 = float(np.percentile(null_single, 95))
    n_above = int((np.abs(obs_emb) > p95).sum())
    print(f"max |r| {obs_max:.4f} vs null-of-the-max {null_max.mean():.4f} "
          f"+/- {null_max.std():.4f}, p {p_max:.5f}   (control p {p_ctrl:.5f})")
    print(f"single-dimension null: mean {null_single.mean():.4f}, p95 {p95:.4f}; "
          f"{n_above} of {n_dim} observed dims exceed it, {0.05 * n_dim:.1f} expected by chance")

    order = np.argsort(-np.abs(obs_emb))
    payload = {
        "question": "Which dimensions of the model's 64-dimensional donor representation does the "
                    "serum metabolome predict out of fold?",
        "why_not_the_model_output": "The one existing comparison used the model's SCALAR "
                                    "prediction (r 0.0877, p 0.1095) and its error (0.0884, "
                                    "p 0.0896). The head consumes a 64-dimensional attended "
                                    "vector and the output is one projection of it.",
        "embedding": {"source": str(SAE.relative_to(ROOT)), "layer": "attended",
                      "out_of_fold": True, "n_dim": n_dim,
                      "note": "the is_val rows are 516, one per donor, each from the fold that "
                              "held that donor out"},
        "n_donors": len(donors),
        "n_serum_features_after_in_fold_qc": n_feat,
        "ridge_alpha_per_target": {"embedding_dims": sorted(
            {float(ALPHAS[a]) for a in sel[:n_dim]}),
            "residual_control": float(ALPHAS[sel[n_dim]])},
        "scoring": "Pearson r WITHIN each fold, aggregated by Fisher z. Pooling is not used: a "
                   f"constant-per-fold predictor earns a pooled r of {no_info:+.4f} on these folds "
                   "because ridge centres on the training mean and a fold's train and test means "
                   "are complements.",
        "n_permutations": N_PERM,
        "p_floor": round(1 / (N_PERM + 1), 6),
        "positive_control_residual": {
            "r": round(obs_ctrl, 4), "p": round(p_ctrl, 5),
            "deployed_arm_reaches": 0.3897,
            "note": "the same pipeline on the same donors, with the resilience residual as the "
                    "target; a broken pipeline fails here and its null would mean nothing"},
        "family_wise": {
            "statistic": "maximum |r| across the 64 dimensions, so the null carries the "
                         "multiplicity rather than a correction applied afterwards",
            "observed": round(obs_max, 4),
            "null_mean": round(float(null_max.mean()), 4),
            "null_sd": round(float(null_max.std()), 4),
            "p": round(p_max, 5)},
        "single_dimension_null": {
            "statistic": "|r| for ONE dimension, pooled over every dimension and draw; the bound a "
                         "pre-specified dimension would have to clear",
            "mean": round(float(null_single.mean()), 4),
            "sd": round(float(null_single.std()), 4),
            "p95": round(float(np.percentile(null_single, 95)), 4),
            "n_observed_dims_above_that_p95": int((np.abs(obs_emb) >
                                                   np.percentile(null_single, 95)).sum()),
            "expected_above_by_chance": round(0.05 * n_dim, 1)},
        "per_dimension_r_sorted": [
            {"dim": int(d), "r": round(float(obs_emb[d]), 4)} for d in order],
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")
    print("top 8 dimensions: " + ", ".join(
        f"{int(d)}:{obs_emb[d]:+.3f}" for d in order[:8]))


if __name__ == "__main__":
    main()
