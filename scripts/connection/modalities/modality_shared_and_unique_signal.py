"""What each modality carries of cognitive resilience that the others do not, in the same donors.

WHY THIS EXISTS. ROSMAP assayed these donors on many layers at once, and this project has read each
layer against the residual SEPARATELY: the serum metabolome at 0.3897, the lipidome at 0.2393,
oxylipins at 0.1916, the plasma proteome at 0.1242, the brain SRM panel at 0.3106, the tissue model
at 0.4266. Six numbers in a row say nothing about whether they are six readings of one thing or six
readings of six. The same-subject design is what makes that answerable, and nothing in the project
has asked it.

THE TARGET IS FITTED ONCE, over the modelling cohort, and every modality predicts that same quantity.
Fitting it per modality would put each arm's predictions on its own scale and make a correlation
between two arms partly a correlation between two targets.

PARTIAL COVERAGE IS THE DESIGN. Every pair is computed on the donors carrying BOTH, and that count is
printed beside the number with the correlation it resolves. No pair is forced onto a common
intersection and no arm is judged against the full-cohort denominator.

WHAT IS REPORTED FOR EVERY PAIR. The agreement between the two out-of-fold predictions, which is how
much the two layers say the same thing, and each one's partial correlation with the residual holding
the other fixed, which is what it carries alone. A layer that is a re-reading of another has a high
agreement and a partial near zero; a layer carrying something of its own keeps its partial.

RUN: .venv/bin/python -u scripts/connection/modalities/modality_shared_and_unique_signal.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared  # noqa: E402
from scripts.connection.modalities.build_blood_defined_resilience_score import (  # noqa: E402
    _fixed_resilience_target,
)
from scripts.connection.modalities.build_multiassay_signature import (  # noqa: E402
    PLATFORM_DESCRIPTION,
    PLATFORM_FLOORS_NONPOSITIVE,
    load_platform,
)
from scripts.connection.modalities.serum_heldout_corrected import fitpred  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

SAE = ROOT / "outputs/canonical/p5_canonical_seed42"
OUT = ROOT / "outputs/canonical/modality_shared_and_unique_signal.json"
LAYERS = ("metabolon", "baker", "leiden", "somascan", "monocyte", "srm")
N_PERM = 2000


def detectable_r(n: int, power: float = 0.80, alpha: float = 0.05) -> float:
    if n < 10:
        return float("nan")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3)))


def partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Correlation of x and y with z regressed out of both."""
    Z = np.column_stack([np.ones(len(z)), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def model_predictions(fold_of: dict) -> dict:
    """The deployed model's own out-of-fold prediction per donor, read from its fold dumps."""
    out = {}
    for f in sorted(set(fold_of.values())):
        p = SAE / f"fold{f}" / "val_predictions_best.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        for s, v in zip(d["subject_ids"], np.asarray(d["predictions"], float).ravel()):
            out[str(s)] = float(v)
    return out


def layer_oof(name: str, cohort: list, tmap: dict, fold_of: dict) -> dict:
    """One layer's out-of-fold prediction of the shared target, on its own donors."""
    frame, feat, dolog = load_platform(name)
    ids = [s for s in cohort if s in set(frame.index.astype(str)) and s in tmap]
    if len(ids) < 40:
        print(f"{name:<11} only {len(ids)} donors in the cohort, skipped", flush=True)
        return {}
    y = np.array([tmap[s] for s in ids], float)
    folds = np.array([fold_of[s] for s in ids])
    pred = np.full(len(ids), np.nan)
    for f in sorted(set(folds.tolist())):
        te = folds == f
        tr = ~te
        if te.sum() < 3 or tr.sum() < 10:
            continue
        Xtr, Xte, _ = prepared(frame, feat, dolog,
                              [ids[i] for i in np.flatnonzero(tr)],
                              [ids[i] for i in np.flatnonzero(te)],
                              PLATFORM_FLOORS_NONPOSITIVE.get(name, True))
        pred[te] = fitpred(Xtr, y[tr], Xte)[0]
    ok = np.isfinite(pred)
    r = float(np.corrcoef(pred[ok], y[ok])[0, 1]) if ok.sum() > 10 else float("nan")
    print(f"{name:<11} {int(ok.sum()):>4} donors, r {r:+.4f}, resolves "
          f"{detectable_r(int(ok.sum())):.4f}", flush=True)
    return {s: float(v) for s, v, k in zip(ids, pred, ok) if k}


def fused(scores: dict, tmap: dict, fold_of: dict, names: tuple, rng) -> dict:
    """A combiner over several layers' out-of-fold predictions, fitted out of fold itself.

    WHY THIS IS LEGAL. Each layer's prediction for a donor already comes from a fit that never saw
    that donor. The combiner is then fitted on the TRAINING donors' predictions within each fold and
    applied to the held-out ones, so no donor's own prediction contributes to the weights applied to
    it. A combiner fitted on all donors at once would be a second fit on the scored donors and its
    increment would be optimism.

    THE BAR IS THE BEST SINGLE LAYER ON THE SAME DONORS, not each layer's own headline, since the
    donors carrying all of a set are fewer than those carrying any one of it.
    """
    common = sorted(set.intersection(*[set(scores[n]) for n in names]) & set(tmap))
    if len(common) < 40:
        return {"layers": list(names), "n": len(common),
                "note": "fewer than 40 donors carry every layer, so no reading is taken"}
    X = np.column_stack([[scores[n][s] for s in common] for n in names])
    y = np.array([tmap[s] for s in common], float)
    folds = np.array([fold_of[s] for s in common])
    pred = np.full(len(common), np.nan)
    for f in sorted(set(folds.tolist())):
        te = folds == f
        tr = ~te
        if te.sum() < 3 or tr.sum() < 10:
            continue
        A = np.column_stack([np.ones(int(tr.sum())), X[tr]])
        w = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred[te] = np.column_stack([np.ones(int(te.sum())), X[te]]) @ w
    ok = np.isfinite(pred)
    r_fused = float(np.corrcoef(pred[ok], y[ok])[0, 1])
    singles = {n: float(np.corrcoef(X[ok, i], y[ok])[0, 1]) for i, n in enumerate(names)}
    best = max(singles, key=lambda k: singles[k])
    delta = r_fused - singles[best]
    boot = []
    idx = np.flatnonzero(ok)
    for _ in range(N_PERM):
        b = rng.integers(0, len(idx), len(idx))
        j = idx[b]
        boot.append(float(np.corrcoef(pred[j], y[j])[0, 1])
                    - float(np.corrcoef(X[j, names.index(best)], y[j])[0, 1]))
    return {
        "layers": list(names),
        "n": int(ok.sum()),
        "detectable_r_80pct": round(detectable_r(int(ok.sum())), 4),
        "fused_r": round(r_fused, 4),
        "each_layer_on_these_donors": {k: round(v, 4) for k, v in singles.items()},
        "best_single": best,
        "gain_over_the_best_single": round(delta, 4),
        "gain_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                      round(float(np.percentile(boot, 97.5)), 4)],
        "gain_excludes_zero": bool(np.percentile(boot, 2.5) > 0 or np.percentile(boot, 97.5) < 0),
    }


def joint_latent(scores: dict, tmap: dict, fold_of: dict, names: tuple, rng,
                 n_iter: int = 200) -> dict:
    """One latent per donor over the layers, fitted on whatever each donor actually carries.

    WHY THIS IS NOT THE COMBINER AGAIN. `fused()` needs complete cases, so four layers leave 212 of
    the 516 donors. A one-factor model with missing entries uses every donor's available
    measurements: a donor with only a metabolome contributes through it, and a donor with five
    layers contributes through five. That is what partial coverage calls for, and it is the one
    thing the combiner could not do.

    THE MODEL. `x_ij = mu_j + w_j * z_i + noise`, one factor. EM over the OBSERVED entries only:
    the E step infers each donor's `z` from the layers they carry, weighted by each layer's own
    noise, and the M step refits the loadings and noises on the donors carrying that layer. Fitted
    on the training donors of each fold; a held-out donor's `z` is then inferred from their own
    measurements through loadings they did not help estimate.

    SIGNS ARE NOT FIXED BY THE MODEL, so the factor is oriented on the TRAINING donors to correlate
    positively with the target and that orientation is applied to the held-out ones. Choosing the
    sign on the scored donors would manufacture a positive result from a null.
    """
    ids = sorted({s for n in names for s in scores[n]} & set(tmap))
    X = np.full((len(ids), len(names)), np.nan)
    for j, n in enumerate(names):
        for i, s in enumerate(ids):
            if s in scores[n]:
                X[i, j] = scores[n][s]
    obs = np.isfinite(X)
    per_donor = obs.sum(1)
    y = np.array([tmap[s] for s in ids], float)
    folds = np.array([fold_of[s] for s in ids])

    def fit(Xtr):
        o = np.isfinite(Xtr)
        mu = np.array([np.nanmean(Xtr[:, j]) if o[:, j].any() else 0.0
                       for j in range(Xtr.shape[1])])
        sd = np.array([np.nanstd(Xtr[:, j]) if o[:, j].any() else 1.0
                       for j in range(Xtr.shape[1])])
        sd[sd == 0] = 1.0
        C = (Xtr - mu) / sd
        w = np.ones(Xtr.shape[1]) * 0.5
        psi = np.ones(Xtr.shape[1])
        for _ in range(n_iter):
            num = np.nansum(np.where(o, C * (w / psi), 0.0), axis=1)
            den = 1.0 + np.sum(np.where(o, (w ** 2) / psi, 0.0), axis=1)
            z = num / den
            vz = 1.0 / den
            for j in range(Xtr.shape[1]):
                m = o[:, j]
                if m.sum() < 5:
                    continue
                ez2 = (z[m] ** 2 + vz[m]).sum()
                w[j] = float((C[m, j] * z[m]).sum() / ez2) if ez2 > 0 else 0.0
                psi[j] = max(float(np.mean(C[m, j] ** 2 - 2 * w[j] * C[m, j] * z[m]
                                           + (w[j] ** 2) * (z[m] ** 2 + vz[m]))), 1e-6)
        return mu, sd, w, psi

    def infer(Xte, mu, sd, w, psi):
        o = np.isfinite(Xte)
        C = (Xte - mu) / sd
        num = np.nansum(np.where(o, C * (w / psi), 0.0), axis=1)
        den = 1.0 + np.sum(np.where(o, (w ** 2) / psi, 0.0), axis=1)
        return num / den

    z_all = np.full(len(ids), np.nan)
    for f in sorted(set(folds.tolist())):
        te = folds == f
        tr = ~te
        if te.sum() < 3 or tr.sum() < 20:
            continue
        mu, sd, w, psi = fit(X[tr])
        z_tr = infer(X[tr], mu, sd, w, psi)
        sign = 1.0
        if np.isfinite(z_tr).any() and z_tr.std() > 0:
            sign = np.sign(np.corrcoef(z_tr, y[tr])[0, 1]) or 1.0
        z_all[te] = sign * infer(X[te], mu, sd, w, psi)

    ok = np.isfinite(z_all) & (per_donor > 0)
    if ok.sum() < 40:
        return {"layers": list(names), "n": int(ok.sum()), "note": "too few donors scored"}
    r = float(np.corrcoef(z_all[ok], y[ok])[0, 1])
    singles = {}
    for j, n in enumerate(names):
        m = ok & obs[:, j]
        if m.sum() >= 40:
            singles[n] = float(np.corrcoef(X[m, j], y[m])[0, 1])
    best = max(singles, key=lambda k: singles[k]) if singles else None
    bm = ok & obs[:, list(names).index(best)] if best else ok
    boot = []
    idx = np.flatnonzero(bm)
    for _ in range(N_PERM):
        b = idx[rng.integers(0, len(idx), len(idx))]
        boot.append(float(np.corrcoef(z_all[b], y[b])[0, 1])
                    - float(np.corrcoef(X[b, list(names).index(best)], y[b])[0, 1]))
    return {
        "layers": list(names),
        "n_scored": int(ok.sum()),
        "donors_by_how_many_layers_they_carry": {
            str(k): int((per_donor[ok] == k).sum()) for k in sorted(set(per_donor[ok].tolist()))},
        "latent_r": round(r, 4),
        "detectable_r_80pct": round(detectable_r(int(ok.sum())), 4),
        "best_single": best,
        "best_single_r_on_its_own_donors": round(singles[best], 4) if best else None,
        "n_on_the_best_single": int(bm.sum()),
        "gain_over_the_best_single_where_both_are_defined": round(
            float(np.corrcoef(z_all[bm], y[bm])[0, 1] - singles[best]), 4) if best else None,
        "gain_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                      round(float(np.percentile(boot, 97.5)), 4)] if boot else None,
    }


BLOOD_LAYERS = ("metabolon", "baker", "leiden", "somascan", "monocyte")
LAMBDA_GRID = tuple(np.round(np.linspace(0.0, 0.40, 21), 3))


def temporal_latent(scores: dict, tmap: dict, fold_of: dict, names: tuple, lag: dict, rng,
                    n_iter: int = 120) -> dict:
    """The same latent, with each blood layer's loading allowed to decay in that donor's draw lag.

    WHY THIS IS A DIFFERENT QUESTION FROM `joint_latent`. That one shares a factor across MODALITIES
    at one time and treats a draw taken twelve years before death like one taken the year before.
    This lets the loading carry `exp(-lambda * lag_i)`, so a distant draw is a weaker read of the
    same donor property rather than a different one. The manuscript already reports that the serum
    association weakens with that interval, at -0.1198 with p 0.0104, so a decay is there to model.

    WHAT IS DELIBERATELY NOT AN INPUT. Cognition at earlier visits. The outcome is cognition at
    death minus what pathology predicts, so a latent built partly from cognition would be reading
    its own target. Only the molecular layers enter, and only the TIMING is temporal.

    LAMBDA IS FITTED ON TRAINING DONORS by a grid search on their own correlation with the target,
    then applied to the held-out donors. Choosing it on the scored donors would be fitting the
    answer. The brain layers carry lag 0 by construction and are unaffected by any lambda, so the
    grid only ever reweights blood.
    """
    ids = sorted({s for n in names for s in scores[n]} & set(tmap) & set(lag))
    X = np.full((len(ids), len(names)), np.nan)
    for j, n in enumerate(names):
        for i, s in enumerate(ids):
            if s in scores[n]:
                X[i, j] = scores[n][s]
    is_blood = np.array([n in BLOOD_LAYERS for n in names])
    L = np.array([lag[s] for s in ids], float)
    y = np.array([tmap[s] for s in ids], float)
    folds = np.array([fold_of[s] for s in ids])

    def em(Xtr, Ltr, lam):
        o = np.isfinite(Xtr)
        mu = np.array([np.nanmean(Xtr[:, j]) if o[:, j].any() else 0.0 for j in range(Xtr.shape[1])])
        sd = np.array([np.nanstd(Xtr[:, j]) if o[:, j].any() else 1.0 for j in range(Xtr.shape[1])])
        sd[sd == 0] = 1.0
        C = (Xtr - mu) / sd
        # the per-donor, per-layer attenuation: blood decays in that donor's lag, brain does not
        A = np.where(is_blood[None, :], np.exp(-lam * Ltr)[:, None], 1.0)
        w = np.ones(Xtr.shape[1]) * 0.5
        psi = np.ones(Xtr.shape[1])
        for _ in range(n_iter):
            WA = A * w[None, :]
            num = np.nansum(np.where(o, C * WA / psi[None, :], 0.0), axis=1)
            den = 1.0 + np.sum(np.where(o, (WA ** 2) / psi[None, :], 0.0), axis=1)
            z = num / den
            vz = 1.0 / den
            for j in range(Xtr.shape[1]):
                m = o[:, j]
                if m.sum() < 5:
                    continue
                a = A[m, j]
                ez2 = ((a ** 2) * (z[m] ** 2 + vz[m])).sum()
                w[j] = float((C[m, j] * a * z[m]).sum() / ez2) if ez2 > 0 else 0.0
                psi[j] = max(float(np.mean(C[m, j] ** 2 - 2 * w[j] * a * C[m, j] * z[m]
                                           + (w[j] ** 2) * (a ** 2) * (z[m] ** 2 + vz[m]))), 1e-6)
        return mu, sd, w, psi

    def infer(Xte, Lte, mu, sd, w, psi, lam):
        o = np.isfinite(Xte)
        C = (Xte - mu) / sd
        A = np.where(is_blood[None, :], np.exp(-lam * Lte)[:, None], 1.0)
        WA = A * w[None, :]
        num = np.nansum(np.where(o, C * WA / psi[None, :], 0.0), axis=1)
        den = 1.0 + np.sum(np.where(o, (WA ** 2) / psi[None, :], 0.0), axis=1)
        return num / den

    # THE CONTROL THIS ARM CANNOT BE READ WITHOUT. `lambda` scales the BLOOD layers only, so a grid
    # search on it can raise the correlation simply by discovering that blood should be downweighted,
    # with no temporal content whatever. Permuting the lags among donors keeps that freedom exactly
    # and destroys the timing. If the gain survives the permutation it is downweighting, not decay.
    L_perm = rng.permutation(L)

    out = {}
    for label, grid, lags in (("lambda_fitted", LAMBDA_GRID, L),
                              ("lambda_zero", (0.0,), L),
                              ("lambda_on_permuted_lags", LAMBDA_GRID, L_perm)):
        z_all = np.full(len(ids), np.nan)
        chosen = []
        for f in sorted(set(folds.tolist())):
            te = folds == f
            tr = ~te
            if te.sum() < 3 or tr.sum() < 20:
                continue
            best_lam, best_r, best_fit = grid[0], -np.inf, None
            for lam in grid:
                fitted = em(X[tr], lags[tr], lam)
                z_tr = infer(X[tr], lags[tr], *fitted, lam)
                if not np.isfinite(z_tr).all() or z_tr.std() == 0:
                    continue
                r_tr = abs(float(np.corrcoef(z_tr, y[tr])[0, 1]))
                if r_tr > best_r:
                    best_lam, best_r, best_fit = lam, r_tr, fitted
            if best_fit is None:
                continue
            z_tr = infer(X[tr], lags[tr], *best_fit, best_lam)
            sign = np.sign(np.corrcoef(z_tr, y[tr])[0, 1]) or 1.0
            z_all[te] = sign * infer(X[te], lags[te], *best_fit, best_lam)
            chosen.append(best_lam)
        ok = np.isfinite(z_all)
        out[label] = {
            "n_scored": int(ok.sum()),
            "r": round(float(np.corrcoef(z_all[ok], y[ok])[0, 1]), 4) if ok.sum() > 10 else None,
            "lambda_per_fold": chosen,
            "z": z_all,
        }
    a, b = out["lambda_fitted"], out["lambda_zero"]
    both = np.isfinite(a["z"]) & np.isfinite(b["z"])
    boot = []
    idx = np.flatnonzero(both)
    for _ in range(N_PERM):
        j = idx[rng.integers(0, len(idx), len(idx))]
        boot.append(float(np.corrcoef(a["z"][j], y[j])[0, 1])
                    - float(np.corrcoef(b["z"][j], y[j])[0, 1]))
    return {
        "layers": list(names),
        "n_with_a_draw_lag": len(ids),
        "lag_years": {"median": round(float(np.median(L)), 2),
                      "min": round(float(L.min()), 2), "max": round(float(L.max()), 2)},
        "with_a_fitted_decay": {k: v for k, v in a.items() if k != "z"},
        "with_no_decay": {k: v for k, v in b.items() if k != "z"},
        "gain_from_modelling_the_lag": round(
            float(np.corrcoef(a["z"][both], y[both])[0, 1]
                  - np.corrcoef(b["z"][both], y[both])[0, 1]), 4),
        "gain_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                      round(float(np.percentile(boot, 97.5)), 4)],
        "detectable_r_80pct": round(detectable_r(int(both.sum())), 4),
        "control_on_permuted_lags": {
            "why": ("lambda scales the blood layers only, so the grid can raise the correlation by "
                    "discovering blood should be downweighted, with no temporal content. Permuting "
                    "the lags keeps that freedom and destroys the timing."),
            **{k: v for k, v in out["lambda_on_permuted_lags"].items() if k != "z"},
            "gain_over_no_decay": round(
                float(np.corrcoef(out["lambda_on_permuted_lags"]["z"][both], y[both])[0, 1]
                      - np.corrcoef(b["z"][both], y[both])[0, 1]), 4),
        },
        "lambda_hit_the_grid_ceiling": bool(
            max(a["lambda_per_fold"], default=0) >= max(LAMBDA_GRID) - 1e-9),
    }


def main(args) -> None:
    rng = np.random.default_rng(42)
    splits = load_splits(str(ROOT / "outputs/splits.json"))
    fold_of = {}
    for i, f in enumerate(splits["folds"]):
        for s in f["val"]:
            fold_of[str(s)] = i
    cohort = sorted(fold_of)
    y_all, design, n_ols = _fixed_resilience_target(cohort)
    y_all = np.asarray(y_all, float)
    tmap = {s: float(v) for s, v in zip(cohort, y_all) if np.isfinite(v)}
    print(f"target fitted ONCE over {n_ols} of {len(cohort)} cohort donors, "
          f"{len(design)} design columns\n", flush=True)

    scores = {n: layer_oof(n, cohort, tmap, fold_of) for n in LAYERS}
    scores = {k: v for k, v in scores.items() if v}
    scores["tissue_model"] = {s: v for s, v in model_predictions(fold_of).items() if s in tmap}
    print(f"{'tissue_model':<11} {len(scores['tissue_model']):>4} donors, read from its fold dumps",
          flush=True)

    alone = {}
    for name, d in scores.items():
        ids = sorted(d)
        p = np.array([d[s] for s in ids]); t = np.array([tmap[s] for s in ids])
        alone[name] = {
            "n": len(ids),
            "r": round(float(np.corrcoef(p, t)[0, 1]), 4),
            "detectable_r_80pct": round(detectable_r(len(ids)), 4),
        }

    pairs = []
    for a, b in combinations(sorted(scores), 2):
        common = sorted(set(scores[a]) & set(scores[b]))
        if len(common) < 40:
            pairs.append({"a": a, "b": b, "n_both": len(common),
                          "note": "fewer than 40 donors carry both, so no reading is taken"})
            continue
        pa = np.array([scores[a][s] for s in common])
        pb = np.array([scores[b][s] for s in common])
        t = np.array([tmap[s] for s in common])
        agree = float(np.corrcoef(pa, pb)[0, 1])
        null = np.array([np.corrcoef(rng.permutation(pa), pb)[0, 1] for _ in range(N_PERM)])
        pairs.append({
            "a": a, "b": b, "n_both": len(common),
            "detectable_r_80pct": round(detectable_r(len(common)), 4),
            "agreement_between_the_two_predictions": round(agree, 4),
            "agreement_permutation_p": round(float((np.abs(null) >= abs(agree)).mean()), 4),
            "a_alone_on_these_donors": round(float(np.corrcoef(pa, t)[0, 1]), 4),
            "b_alone_on_these_donors": round(float(np.corrcoef(pb, t)[0, 1]), 4),
            "a_holding_b_fixed": round(partial(pa, t, pb), 4),
            "b_holding_a_fixed": round(partial(pb, t, pa), 4),
        })

    # ---- does combining them buy anything the best of them does not already give? ------------ #
    carriers = tuple(n for n in scores if alone[n]["r"] > 0)
    print(f"\nlayers carrying a positive reading alone: {carriers}", flush=True)
    combos = [c for c in (("tissue_model", "srm"), ("tissue_model", "metabolon"),
                          ("tissue_model", "srm", "metabolon"),
                          ("tissue_model", "srm", "metabolon", "baker"))
              if all(n in scores for n in c)]
    fusions = [fused(scores, tmap, fold_of, c, rng) for c in combos]

    # ---- a joint latent, which unlike the combiner keeps every donor's partial coverage ------- #
    all_layers = tuple(sorted(scores))
    latents = [joint_latent(scores, tmap, fold_of, all_layers, rng),
               joint_latent(scores, tmap, fold_of, carriers, rng)]

    # ---- the same latent, with WHEN each measurement was taken allowed to matter -------------- #
    from scripts.connection.modalities.serum_signal_vs_draw_interval import draw_intervals
    lag, _why = draw_intervals()
    print(f"\ndraw-to-death lag resolved for {len(lag)} donors", flush=True)
    temporal = temporal_latent(scores, tmap, fold_of, carriers, lag, rng)

    report = {
        "question": ("whether these layers are several readings of one signal or readings of "
                     "several, asked in the donors who carry more than one"),
        "target": ("the co-pathology resilience residual, fitted ONCE over the modelling cohort so "
                   "every layer predicts the same quantity and a correlation between two layers is "
                   "not partly a correlation between two targets"),
        "how_to_read": ("a layer that re-reads another has a high agreement and a partial near "
                        "zero; a layer carrying something of its own keeps its partial. Every pair "
                        "is computed on the donors carrying BOTH and quoted beside the correlation "
                        "that many donors resolve."),
        "layers": {n: PLATFORM_DESCRIPTION.get(n, "the deployed single-nucleus model")
                   for n in scores},
        "each_layer_alone": alone,
        "pairs": pairs,
        "fusion": {
            "what": ("a combiner over several layers' out-of-fold predictions, fitted out of fold "
                     "itself so no donor's own prediction sets the weights applied to it, read "
                     "against the BEST SINGLE layer on the same donors"),
            "only_carriers_are_combined": list(carriers),
            "arms": fusions,
        },
        "joint_latent": {
            "what": ("one factor per donor over the layers, fitted by EM on the OBSERVED entries "
                     "only, so a donor contributes through whatever they carry. The combiner above "
                     "needs complete cases and drops to 212 donors on four layers; this keeps "
                     "every donor with at least one measurement."),
            "sign": ("the factor's sign is not identified by the model and is oriented on the "
                     "TRAINING donors, never on the scored ones"),
            "arms": latents,
        },
        "temporal_latent": {
            "what": ("the same latent with each BLOOD layer's loading scaled by exp(-lambda * lag) "
                     "in that donor's own draw-to-death interval, so a distant draw is a weaker "
                     "read of the same property. Lambda is fitted on training donors and applied "
                     "to held-out ones; the brain layers carry lag 0 and no lambda touches them."),
            "not_an_input": ("cognition at earlier visits, since the outcome is cognition at death "
                             "minus what pathology predicts and a latent built from cognition "
                             "would be reading its own target"),
            "arm": temporal,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n{'pair':<28}{'n':>5}{'agree':>8}{'a|b':>8}{'b|a':>8}{'det':>8}")
    for p in pairs:
        if "agreement_between_the_two_predictions" not in p:
            continue
        print(f"{p['a'][:12]+' / '+p['b'][:12]:<28}{p['n_both']:>5}"
              f"{p['agreement_between_the_two_predictions']:>+8.4f}"
              f"{p['a_holding_b_fixed']:>+8.4f}{p['b_holding_a_fixed']:>+8.4f}"
              f"{p['detectable_r_80pct']:>8.3f}")
    print(f"\n{'fusion':<44}{'n':>5}{'fused':>8}{'best':>8}{'gain':>8}  interval")
    for f_ in fusions:
        if "fused_r" not in f_:
            print(f"{'+'.join(f_['layers'])[:44]:<44}{f_['n']:>5}   {f_.get('note','')}")
            continue
        print(f"{'+'.join(f_['layers'])[:44]:<44}{f_['n']:>5}{f_['fused_r']:>+8.4f}"
              f"{f_['each_layer_on_these_donors'][f_['best_single']]:>+8.4f}"
              f"{f_['gain_over_the_best_single']:>+8.4f}  {f_['gain_ci95']}")
    print(f"\n{'joint latent':<34}{'scored':>8}{'r':>9}{'best':>9}{'gain':>9}  interval")
    for l_ in latents:
        if "latent_r" not in l_:
            print(f"{'+'.join(l_['layers'])[:34]:<34}{l_.get('n', 0):>8}   {l_.get('note','')}")
            continue
        print(f"{str(len(l_['layers'])) + ' layers':<34}{l_['n_scored']:>8}{l_['latent_r']:>+9.4f}"
              f"{l_['best_single_r_on_its_own_donors']:>+9.4f}"
              f"{l_['gain_over_the_best_single_where_both_are_defined']:>+9.4f}  {l_['gain_ci95']}")
        print(f"{'  donors by layers carried':<34}{l_['donors_by_how_many_layers_they_carry']}")
    t = temporal
    print(f"\ntemporal latent over {len(t['layers'])} layers, {t['n_with_a_draw_lag']} donors "
          f"with a draw lag, median {t['lag_years']['median']} y "
          f"({t['lag_years']['min']} to {t['lag_years']['max']})")
    print(f"  with a fitted decay   r {t['with_a_fitted_decay']['r']:+.4f}  "
          f"lambda per fold {t['with_a_fitted_decay']['lambda_per_fold']}")
    print(f"  with no decay         r {t['with_no_decay']['r']:+.4f}")
    print(f"  gain from the lag     {t['gain_from_modelling_the_lag']:+.4f}  {t['gain_ci95']}"
          f"   resolves {t['detectable_r_80pct']:.4f}")
    print(f"\n[WROTE] {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    main(ap.parse_args())
