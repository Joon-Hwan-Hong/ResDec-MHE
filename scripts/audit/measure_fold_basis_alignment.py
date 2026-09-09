#!/usr/bin/env python
"""Decide whether the five fold encoders differ by per-dimension affine maps or by rotation.

The pooled out-of-fold activation matrix
``outputs/canonical/sae/activations_attended_all_folds.npz`` carries 516 rows, one
per donor, each produced by the fold that held that donor out. Five separately
trained encoders produced those rows, so a coordinate index does not obviously
name the same quantity in all five. The between-fold variance fraction of a
coordinate has a median of 0.7365 over the 64 dimensions.

This producer asks the question that decides the remedy: are the five bases the
same coordinates under different offsets and scales, or different coordinates
spanning a shared space, or unrelated coordinates.

The design exploits a structural fact about the input file that no summary of the
pooled matrix uses. Every fold's model was forwarded over its train AND val
loaders, so the file holds each donor's activation under up to five encoders,
with 494 of 516 donors present under all five. The inputs come from
``PrecomputedDataset`` (fixed cached per-donor tensors, no cell resampling) under
``model.eval()`` and ``torch.no_grad()``, so a donor's activation under a given
fold is a deterministic function of that donor. Matched-donor comparisons across
folds therefore carry no measurement noise, and any departure from a perfect
match is a real difference between the encoders.

Written to ``outputs/canonical/sae/fold_basis_alignment/fold_basis_alignment.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

PROJECT_ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
ACTS = PROJECT_ROOT / "outputs/canonical/sae/activations_attended_all_folds.npz"
OUT_DIR = PROJECT_ROOT / "outputs/canonical/sae/fold_basis_alignment"

K_VALUES = (2, 4, 8, 16, 32)
N_REPEATS = 200
SEED = 20260909

# ─────────────────────────────────────────────────────────────────────────────
# Pre-stated reading. Fixed before any number below was computed; the verdict at
# the end of this file is evaluated against these rules and nothing else.
# ─────────────────────────────────────────────────────────────────────────────

PRE_STATED_READING = {
    "question": (
        "Do the five fold encoders place donors in one 64-dimensional coordinate "
        "system under per-dimension offsets and scales, or in coordinate systems "
        "related by a rotation, or in coordinate systems not linearly related at all"
    ),
    "hypothesis_offsets_and_scales": {
        "statement": (
            "Coordinate j means the same thing in every fold up to a shift and a "
            "stretch, so within-fold centring and scaling leaves one shared basis"
        ),
        "predicts": [
            "matched-donor correlation between fold f coordinate j and fold g "
            "coordinate j is near 1 for most j, since correlation is invariant to "
            "any within-fold per-dimension affine map",
            "a fitted per-dimension diagonal affine map recovers nearly all of the "
            "held-out variance that a full 64x64 linear map recovers",
            "principal angles between fold subspaces sit at the same-basis control",
        ],
        "decision_rule": (
            "median over pairs of the per-dimension median held-out R2 of the "
            "diagonal map is at least 0.90 of the same quantity for the full "
            "linear map, and the linear map is far above its permuted floor"
        ),
    },
    "hypothesis_rotations": {
        "statement": (
            "The five encoders span close to the same 64-dimensional space but "
            "assign different coordinates to it, so no per-dimension map aligns them"
        ),
        "predicts": [
            "matched-donor same-index correlations are well below 1 while a full "
            "linear map still recovers most of the held-out variance",
            "the fitted map carries large off-diagonal mass",
            "principal angles between top-k fold subspaces stay near the same-basis "
            "control, because the space is shared even where the coordinates are not",
        ],
        "decision_rule": (
            "the full linear map's per-dimension median held-out R2 is at least "
            "0.50, and the diagonal map recovers at most 0.50 of it"
        ),
    },
    "hypothesis_unshared": {
        "statement": (
            "The five encoders represent different things, so neither remedy is a "
            "normalisation question"
        ),
        "predicts": [
            "the full linear map's held-out R2 is near its permuted floor",
            "principal angles between fold subspaces approach the random-subspace floor",
        ],
        "decision_rule": "the full linear map's per-dimension median held-out R2 is below 0.20",
    },
    "unresolved_if": (
        "the diagonal map recovers between 0.50 and 0.90 of the linear map, or the "
        "cross-fold principal angles overlap the same-basis control's spread without "
        "separating from the random-subspace floor"
    ),
    "index_carries_nothing_null": (
        "A same-index correlation of 0.3 is only low if two coordinates picked "
        "without regard to index correlate less than that. The null shuffles fold "
        "g's coordinate labels, which destroys any correspondence between indices "
        "while leaving the geometry of both representations untouched, and is "
        "applied to the same-index correlation and to the fitted linear map's "
        "diagonal mass. If the observed values sit inside that null, the coordinate "
        "index carries no cross-fold meaning at all"
    ),
    "permutation_remedy_is_a_separate_possibility": (
        "Coordinates could be the same set under a different ordering, which a "
        "permutation with signs and scales would fix at a fraction of the cost of a "
        "rotation. The optimal one-to-one assignment between fold f's and fold g's "
        "coordinates by absolute correlation separates that case: a high assignment "
        "correlation means reordering suffices, a low one means each coordinate is a "
        "genuine mixture"
    ),
    "instrument_notes": {
        "measurement_1_as_literally_specified_is_degenerate": (
            "Centring each dimension inside each fold sets every fold mean to zero, "
            "so the between-fold variance fraction of the pooled rows becomes "
            "identically zero for all 64 dimensions by construction. That number "
            "cannot distinguish offsets from rotations and is reported only to close "
            "the question. Two non-degenerate forms replace it: normalising each "
            "fold's out-of-fold rows with constants estimated from that fold's own "
            "full activation set rather than from the 103 held-out rows themselves, "
            "and the matched-donor same-index correlation, which is invariant to "
            "every within-fold per-dimension affine map and so measures exactly what "
            "such a map cannot fix"
        ),
        "control_must_be_matched_in_n": (
            "Splitting one fold's donors in half gives about 247 donors per side "
            "against 511 for a whole fold, so the split-half control is only "
            "readable against a cross-fold comparison computed on two disjoint "
            "halves of the same size. Both designs are run"
        ),
        "alignment_maps_are_cross_validated": (
            "A 64x64 linear map has 4096 free parameters and a diagonal map has 128, "
            "so an in-sample comparison would favour the linear map by construction. "
            "Every map is fitted on one half of the matched donors and scored on the "
            "other half, over 200 random splits, and a donor-permuted refit gives the "
            "value each instrument returns with no relationship at all"
        ),
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _summary(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "min": float(v.min()),
        "max": float(v.max()),
        "p05": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
    }


def between_fold_variance_fraction(Z: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """One-way eta squared of the fold factor, per dimension."""
    out = np.empty(Z.shape[1], dtype=float)
    groups = np.unique(folds)
    for j in range(Z.shape[1]):
        x = Z[:, j]
        gm = x.mean()
        ssb = 0.0
        for g in groups:
            m = folds == g
            ssb += m.sum() * (x[m].mean() - gm) ** 2
        sst = ((x - gm) ** 2).sum()
        out[j] = ssb / sst if sst > 0 else np.nan
    return out


def principal_angles(A: np.ndarray, B: np.ndarray, k: int) -> np.ndarray:
    """Principal angles in degrees between the top-k PC subspaces of A and of B.

    Each input is centred on its own rows before the singular value decomposition,
    so the subspace is the span of the leading k principal directions.
    """
    Ua = np.linalg.svd(A - A.mean(0, keepdims=True), full_matrices=False)[2][:k].T
    Ub = np.linalg.svd(B - B.mean(0, keepdims=True), full_matrices=False)[2][:k].T
    s = np.linalg.svd(Ua.T @ Ub, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def _fit_diag(Xf: np.ndarray, Yf: np.ndarray):
    xm, ym = Xf.mean(0), Yf.mean(0)
    xc, yc = Xf - xm, Yf - ym
    var = (xc * xc).sum(0)
    a = np.where(var > 0, (xc * yc).sum(0) / np.where(var > 0, var, 1.0), 0.0)
    return a, ym - a * xm


def _fit_procrustes(Xf: np.ndarray, Yf: np.ndarray):
    """Orthogonal map with one global scale: Y ~ s (X - xm) Q + ym."""
    xm, ym = Xf.mean(0), Yf.mean(0)
    xc, yc = Xf - xm, Yf - ym
    U, S, Vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    Q = U @ Vt
    denom = float((xc * xc).sum())
    s = float(S.sum()) / denom if denom > 0 else 0.0
    return xm, ym, Q, s


def _fit_linear(Xf: np.ndarray, Yf: np.ndarray):
    xm, ym = Xf.mean(0), Yf.mean(0)
    W, *_ = np.linalg.lstsq(Xf - xm, Yf - ym, rcond=None)
    return xm, ym, W


def _r2_per_dim(Ye: np.ndarray, Yhat: np.ndarray, base: np.ndarray) -> np.ndarray:
    sse = ((Ye - Yhat) ** 2).sum(0)
    sst = ((Ye - base[None, :]) ** 2).sum(0)
    return 1.0 - sse / np.where(sst > 0, sst, np.nan)


def _r2_total(Ye: np.ndarray, Yhat: np.ndarray, base: np.ndarray) -> float:
    sse = float(((Ye - Yhat) ** 2).sum())
    sst = float(((Ye - base[None, :]) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


def alignment_scores(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator,
                     n_repeats: int, permute: bool = False) -> dict:
    """Held-out R2 of a diagonal, an orthogonal-plus-scale, and a full linear map.

    The intercept-only model fitted on the same half is the baseline for every
    R2, so all three maps and the permuted floor are read on one scale.
    """
    n = X.shape[0]
    acc = {m: {"per_dim_median": [], "total": []} for m in ("diag", "procrustes", "linear")}
    diag_slopes, offdiag_frac, offdiag_frac_null = [], [], []
    for _ in range(n_repeats):
        perm = rng.permutation(n)
        fit, ev = perm[: n // 2], perm[n // 2:]
        Xf, Xe = X[fit], X[ev]
        if permute:
            Yp = Y[rng.permutation(n)]
            Yf, Ye = Yp[fit], Yp[ev]
        else:
            Yf, Ye = Y[fit], Y[ev]
        base = Yf.mean(0)

        a, b = _fit_diag(Xf, Yf)
        preds = {"diag": Xe * a[None, :] + b[None, :]}

        xm, ym, Q, s = _fit_procrustes(Xf, Yf)
        preds["procrustes"] = s * ((Xe - xm) @ Q) + ym

        xm2, ym2, W = _fit_linear(Xf, Yf)
        preds["linear"] = (Xe - xm2) @ W + ym2

        for m, P in preds.items():
            acc[m]["per_dim_median"].append(float(np.nanmedian(_r2_per_dim(Ye, P, base))))
            acc[m]["total"].append(_r2_total(Ye, P, base))

        diag_slopes.append(a.copy())
        col_sq = (W * W).sum(0)
        cols = np.arange(W.shape[1])
        offdiag_frac.append(
            float(np.nanmedian(np.diag(W) ** 2 / np.where(col_sq > 0, col_sq, np.nan)))
        )
        # Coordinate-label permutation null for the same statistic: the mass the
        # map puts on a row chosen without regard to the index.
        offdiag_frac_null.append(
            float(np.nanmedian(
                W[rng.permutation(W.shape[0]), cols] ** 2
                / np.where(col_sq > 0, col_sq, np.nan)
            ))
        )

    out = {m: {kk: _summary(np.array(vv)) for kk, vv in d.items()} for m, d in acc.items()}
    slopes = np.array(diag_slopes)
    out["diag_slope_sign_negative_fraction"] = float((slopes.mean(0) < 0).mean())
    out["linear_map_diagonal_mass_fraction"] = _summary(np.array(offdiag_frac))
    out["linear_map_diagonal_mass_fraction_label_permuted_null"] = _summary(
        np.array(offdiag_frac_null)
    )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    rng = np.random.default_rng(SEED)
    d = np.load(ACTS, allow_pickle=True)
    A = d["activations"].astype(np.float64)
    sids = np.asarray(d["subject_ids"], dtype=object)
    folds = np.asarray(d["fold_indices"])
    is_val = np.asarray(d["is_val"], dtype=bool)
    n_folds = int(folds.max()) + 1
    n_dim = A.shape[1]

    result: dict = {
        "produced_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "producer": "scripts/audit/measure_fold_basis_alignment.py",
        "git": {},
        "input": {
            "path": str(ACTS),
            "bytes": ACTS.stat().st_size,
            "mtime_utc": datetime.fromtimestamp(
                ACTS.stat().st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds"),
            "rows": int(A.shape[0]),
            "dims": n_dim,
            "layer": str(d["layer"]),
        },
        "pre_stated_reading": PRE_STATED_READING,
    }
    try:
        result["git"] = {
            "sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parents[2]),
                text=True,
            ).strip(),
            "branch": subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(Path(__file__).resolve().parents[2]), text=True,
            ).strip(),
        }
    except Exception as exc:  # provenance is recorded, never fatal
        result["git"] = {"error": str(exc)}

    # ── cohort structure ────────────────────────────────────────────────────
    per_fold_rows = {int(f): int((folds == f).sum()) for f in range(n_folds)}
    donors_all = sorted(set(sids.tolist()))
    appearances = {s: 0 for s in donors_all}
    for s in sids.tolist():
        appearances[s] += 1
    matched = sorted(s for s, c in appearances.items() if c == n_folds)
    result["cohort_structure"] = {
        "unique_donors": len(donors_all),
        "rows_per_fold": per_fold_rows,
        "out_of_fold_rows": int(is_val.sum()),
        "out_of_fold_rows_per_fold": {
            int(f): int(((folds == f) & is_val).sum()) for f in range(n_folds)
        },
        "donors_present_under_all_five_encoders": len(matched),
        "appearance_count_histogram": {
            str(k): int(v) for k, v in sorted(
                {c: sum(1 for x in appearances.values() if x == c)
                 for c in set(appearances.values())}.items()
            )
        },
        "note": (
            "Each fold's model was forwarded over its train and val loaders, so a "
            "donor carries one activation per encoder. The train loader sets "
            "drop_last, which discards a random tail of up to one batch per fold; "
            "that is why a fold holds 511 or 512 rows rather than 516 and why 22 "
            "donors are missing from at least one fold"
        ),
    }

    # matched-donor tensor: [n_folds, n_matched, n_dim]
    idx = {s: i for i, s in enumerate(matched)}
    M = np.full((n_folds, len(matched), n_dim), np.nan)
    Mval = np.zeros((n_folds, len(matched)), dtype=bool)
    for r in range(A.shape[0]):
        s = sids[r]
        if s in idx:
            M[folds[r], idx[s]] = A[r]
            Mval[folds[r], idx[s]] = is_val[r]
    assert np.isfinite(M).all(), "matched-donor tensor has holes"

    # ── baseline: the stored reading, recomputed ────────────────────────────
    Z = A[is_val]
    Fz = folds[is_val]
    eta_raw = between_fold_variance_fraction(Z, Fz)
    fold_means = np.stack([Z[Fz == g].mean(0) for g in range(n_folds)])
    result["baseline_pooled_out_of_fold"] = {
        "estimand": (
            "one-way eta squared of the fold factor on each of the 64 dimensions of "
            "the 516 pooled out-of-fold rows"
        ),
        "median": float(np.median(eta_raw)),
        "min": float(eta_raw.min()),
        "max": float(eta_raw.max()),
        "n_above_half": int((eta_raw > 0.5).sum()),
        "n_dims": n_dim,
        "per_dim": [float(x) for x in eta_raw],
        "fold_mean_range_per_dim": [float(x) for x in (fold_means.max(0) - fold_means.min(0))],
        "n_dims_whose_fold_means_change_sign": int(
            ((fold_means.max(0) > 0) & (fold_means.min(0) < 0)).sum()
        ),
    }

    # Reference: the same statistic on the quantity the model predicts. The folds
    # are random with respect to the target, so this is what the fold factor buys
    # on a coordinate that carries no encoder identity.
    tgt_sids, tgt_vals, tgt_folds = [], [], []
    for g in range(n_folds):
        vp = (PROJECT_ROOT / "outputs/canonical/p5_canonical_seed42"
              / f"fold{g}" / "val_predictions_best.npz")
        if not vp.exists():
            continue
        vd = np.load(vp, allow_pickle=True)
        tgt_sids.extend(list(vd["subject_ids"]))
        tgt_vals.extend(list(vd["targets"].astype(np.float64)))
        tgt_folds.extend([g] * len(vd["subject_ids"]))
    if tgt_vals:
        tv = np.asarray(tgt_vals)[:, None]
        eta_target = between_fold_variance_fraction(tv, np.asarray(tgt_folds))
        result["reference_target_between_fold_variance_fraction"] = {
            "estimand": (
                "one-way eta squared of the fold factor on the resilience residual "
                "that the model predicts, over the same out-of-fold donors"
            ),
            "value": float(eta_target[0]),
            "n_donors": int(tv.shape[0]),
            "source": "outputs/canonical/p5_canonical_seed42/fold*/val_predictions_best.npz",
            "note": (
                "The brief that commissioned this measurement quotes 0.0027 for the "
                "same reference. That exact value does not come back from this "
                "source: the out-of-fold targets give 0.001753 from both "
                "val_predictions_best.npz and val_predictions_final.npz, the best "
                "checkpoint's predictions give 0.001273 and the final checkpoint's "
                "give 0.026186. Every one of them is two orders of magnitude below "
                "the 0.7365 it is being contrasted with, so the contrast holds "
                "whichever is meant"
            ),
        }

    # ── measurement 1 ───────────────────────────────────────────────────────
    Zs = Z.copy()
    for g in range(n_folds):
        m = Fz == g
        mu, sd = Zs[m].mean(0), Zs[m].std(0)
        Zs[m] = (Zs[m] - mu) / np.where(sd > 0, sd, 1.0)
    eta_self = between_fold_variance_fraction(Zs, Fz)

    Zo = Z.copy()
    for g in range(n_folds):
        ref = A[folds == g]
        mu, sd = ref.mean(0), ref.std(0)
        m = Fz == g
        Zo[m] = (Zo[m] - mu) / np.where(sd > 0, sd, 1.0)
    eta_out = between_fold_variance_fraction(Zo, Fz)

    pairs = [(f, g) for f in range(n_folds) for g in range(f + 1, n_folds)]
    same_index_r, xcorr = {}, {}
    for f, g in pairs:
        X, Y = M[f], M[g]
        Xc = X - X.mean(0)
        Yc = Y - Y.mean(0)
        sx = np.sqrt((Xc * Xc).sum(0))
        sy = np.sqrt((Yc * Yc).sum(0))
        R = (Xc.T @ Yc) / np.outer(np.where(sx > 0, sx, np.nan), np.where(sy > 0, sy, np.nan))
        xcorr[f"{f}-{g}"] = R
        same_index_r[f"{f}-{g}"] = np.diag(R)
    all_r = np.concatenate(list(same_index_r.values()))

    # Null for the same-index correlation: shuffle fold g's coordinate labels.
    idx_rng = np.random.default_rng(SEED + 3)
    null_same_index, null_medians = [], []
    for _ in range(200):
        draw = []
        for key, R in xcorr.items():
            draw.append(np.abs(R[np.arange(n_dim), idx_rng.permutation(n_dim)]))
        draw = np.concatenate(draw)
        null_same_index.append(draw)
        null_medians.append(float(np.nanmedian(draw)))
    null_same_index = np.concatenate(null_same_index)
    null_medians = np.array(null_medians)

    # Is a coordinate of fold g mostly one coordinate of fold f, under some ordering?
    from scipy.optimize import linear_sum_assignment

    best_match, assign_match, argmax_is_same = {}, {}, {}
    for key, R in xcorr.items():
        Ra = np.abs(np.nan_to_num(R))
        best_match[key] = Ra.max(1)
        argmax_is_same[key] = float((Ra.argmax(1) == np.arange(n_dim)).mean())
        ri, ci = linear_sum_assignment(-Ra)
        assign_match[key] = Ra[ri, ci]

    result["measurement_1_within_fold_standardisation"] = {
        "m1a_constants_from_the_held_out_rows_themselves": {
            "note": (
                "Degenerate by construction: centring inside each fold sets every "
                "fold mean to zero, so the between-fold variance fraction is "
                "analytically zero for every dimension. Reported to close the "
                "question, not to answer it"
            ),
            "median": float(np.median(eta_self)),
            "min": float(eta_self.min()),
            "max": float(eta_self.max()),
            "n_above_half": int((eta_self > 0.5).sum()),
        },
        "m1b_constants_from_each_folds_own_full_activation_set": {
            "note": (
                "The deployable form of the normalisation: the shift and stretch for "
                "fold g come from all rows that encoder produced, not from the 103 "
                "held-out rows being corrected, so the residual is not zero by "
                "construction"
            ),
            "median": float(np.median(eta_out)),
            "min": float(eta_out.min()),
            "max": float(eta_out.max()),
            "n_above_half": int((eta_out > 0.5).sum()),
            "per_dim": [float(x) for x in eta_out],
        },
        "m1c_matched_donor_same_index_correlation": {
            "estimand": (
                "Pearson correlation across the 494 donors present under all five "
                "encoders between fold f's coordinate j and fold g's coordinate j, "
                "for all 64 coordinates and all 10 fold pairs. Invariant to every "
                "within-fold per-dimension affine map, so it measures the part of "
                "the disagreement that centring and scaling cannot reach. The "
                "encoders are deterministic over fixed cached inputs, so a value "
                "below 1 is a real difference and not sampling noise"
            ),
            "overall": _summary(all_r),
            "overall_absolute_value": _summary(np.abs(all_r)),
            "fraction_of_dim_by_pair_cells_above_0p9_in_absolute_value": float(
                (np.abs(all_r) > 0.9).mean()
            ),
            "fraction_above_0p5_in_absolute_value": float((np.abs(all_r) > 0.5).mean()),
            "per_pair_median_absolute": {
                k: float(np.nanmedian(np.abs(v))) for k, v in same_index_r.items()
            },
            "per_pair_median_signed": {
                k: float(np.nanmedian(v)) for k, v in same_index_r.items()
            },
            "coordinate_label_permuted_null_absolute": {
                "note": (
                    "fold g's 64 coordinate labels shuffled, 200 draws over all 10 "
                    "pairs: what the same-index correlation returns when the index "
                    "carries no cross-fold meaning and the geometry is unchanged"
                ),
                **_summary(null_same_index),
            },
            "observed_median_read_against_the_label_permuted_null_of_the_median": {
                "observed": float(np.nanmedian(np.abs(all_r))),
                "null_median": float(np.median(null_medians)),
                "null_p05": float(np.percentile(null_medians, 5)),
                "null_p95": float(np.percentile(null_medians, 95)),
                "null_sd": float(null_medians.std(ddof=1)),
                "gap_in_null_sd_units": float(
                    (np.nanmedian(np.abs(all_r)) - null_medians.mean()) / null_medians.std(ddof=1)
                ),
                "n_null_draws": int(null_medians.size),
            },
        },
        "m1d_best_match_under_any_reordering": {
            "estimand": (
                "for each of fold f's 64 coordinates, the largest absolute "
                "correlation with any of fold g's 64 coordinates, and the same "
                "quantity under the optimal one-to-one assignment. Separates a "
                "reordering, which a permutation with signs and scales would fix, "
                "from a genuine mixture, which it would not"
            ),
            "best_single_match_overall": _summary(
                np.concatenate(list(best_match.values()))
            ),
            "optimal_assignment_overall": _summary(
                np.concatenate(list(assign_match.values()))
            ),
            "per_pair_median_optimal_assignment": {
                k: float(np.median(v)) for k, v in assign_match.items()
            },
            "fraction_of_coordinates_whose_best_match_is_the_same_index": argmax_is_same,
        },
    }

    # ── measurement 2: principal angles ─────────────────────────────────────
    m2_specified = {}
    for f, g in pairs:
        Af, Ag = A[folds == f], A[folds == g]
        m2_specified[f"{f}-{g}"] = {
            str(k): {
                "angles_deg": [round(float(x), 3) for x in principal_angles(Af, Ag, k)],
            }
            for k in K_VALUES
        }
    for key, blk in m2_specified.items():
        for k, v in blk.items():
            arr = np.array(v["angles_deg"])
            v["mean_deg"] = float(arr.mean())
            v["max_deg"] = float(arr.max())

    m2_matched = {}
    for f, g in pairs:
        m2_matched[f"{f}-{g}"] = {}
        for k in K_VALUES:
            arr = principal_angles(M[f], M[g], k)
            m2_matched[f"{f}-{g}"][str(k)] = {
                "angles_deg": [round(float(x), 3) for x in arr],
                "mean_deg": float(arr.mean()),
                "max_deg": float(arr.max()),
            }

    spectra = {}
    for f in range(n_folds):
        s = np.linalg.svd(M[f] - M[f].mean(0), compute_uv=False) ** 2
        s = s / s.sum()
        spectra[str(f)] = {
            "variance_fraction_top1": float(s[0]),
            "variance_fraction_top8": float(s[:8].sum()),
            "variance_fraction_top16": float(s[:16].sum()),
            "participation_ratio": float((s.sum() ** 2) / (s * s).sum()),
        }

    result["measurement_2_principal_angles"] = {
        "estimand": (
            "principal angles in degrees between the span of the leading k principal "
            "components of two folds' activations, for k in " + str(list(K_VALUES))
        ),
        "as_specified_each_fold_over_its_own_rows": m2_specified,
        "over_the_494_donors_common_to_all_folds": m2_matched,
        "per_fold_spectrum_on_matched_donors": spectra,
        "note": (
            "Angles over the full 64 dimensions are identically zero because both "
            "sides span the whole space, so the comparison has to be made at k below "
            "64. The matched-donor version removes donor sampling as a source of "
            "angle entirely"
        ),
    }

    # ── measurement 3: controls, matched in n ───────────────────────────────
    n_m = len(matched)
    half = n_m // 2
    cross_disjoint = {f"{f}-{g}": {str(k): [] for k in K_VALUES} for f, g in pairs}
    same_basis = {str(f): {str(k): [] for k in K_VALUES} for f in range(n_folds)}
    ctrl_rng = np.random.default_rng(SEED + 1)
    n_ctrl = 100
    for _ in range(n_ctrl):
        perm = ctrl_rng.permutation(n_m)
        Aidx, Bidx = perm[:half], perm[half: 2 * half]
        for k in K_VALUES:
            for f in range(n_folds):
                same_basis[str(f)][str(k)].append(
                    float(principal_angles(M[f][Aidx], M[f][Bidx], k).mean())
                )
            for f, g in pairs:
                cross_disjoint[f"{f}-{g}"][str(k)].append(
                    float(principal_angles(M[f][Aidx], M[g][Bidx], k).mean())
                )

    rand_rng = np.random.default_rng(SEED + 2)
    random_floor = {}
    for k in K_VALUES:
        vals = []
        for _ in range(200):
            Ua = np.linalg.qr(rand_rng.standard_normal((n_dim, k)))[0]
            Ub = np.linalg.qr(rand_rng.standard_normal((n_dim, k)))[0]
            s = np.linalg.svd(Ua.T @ Ub, compute_uv=False)
            vals.append(float(np.degrees(np.arccos(np.clip(s, -1, 1))).mean()))
        random_floor[str(k)] = _summary(np.array(vals))

    result["measurement_3_control"] = {
        "design": (
            "The 494 matched donors are split at random into two disjoint halves of "
            f"{half}. The same-basis control takes one fold's principal components "
            "on each half, which is two samples of one encoder and therefore the "
            "value the instrument returns when there is no rotation at all. The "
            "cross-fold arm takes fold f on the first half and fold g on the second, "
            "so it is matched to the control in sample size, in donor disjointness "
            f"and in instrument. Repeated {n_ctrl} times"
        ),
        "same_basis_control_mean_angle_deg": {
            f: {k: _summary(np.array(v)) for k, v in blk.items()}
            for f, blk in same_basis.items()
        },
        "cross_fold_disjoint_halves_mean_angle_deg": {
            p: {k: _summary(np.array(v)) for k, v in blk.items()}
            for p, blk in cross_disjoint.items()
        },
        "random_subspace_floor_mean_angle_deg": {
            "note": (
                "two independent uniformly random k-dimensional subspaces of R^64, "
                "200 draws: what unrelated coordinates look like"
            ),
            **random_floor,
        },
        "readout": {
            k: {
                "same_basis_control_median": float(np.median(
                    [np.median(same_basis[str(f)][k]) for f in range(n_folds)]
                )),
                "cross_fold_median": float(np.median(
                    [np.median(cross_disjoint[p][k]) for p in cross_disjoint]
                )),
                "random_floor_median": random_floor[k]["median"],
            }
            for k in map(str, K_VALUES)
        },
    }

    # ── measurement 4: the map that decides the remedy ──────────────────────
    # Both directions: predicting fold g's coordinates from fold f's is not the
    # same problem as the reverse, and the two disagree by a wide margin on the
    # pairs involving fold 2.
    ordered = [(f, g) for f in range(n_folds) for g in range(n_folds) if f != g]
    align, align_perm, align_trainonly = {}, {}, {}
    for f, g in ordered:
        key = f"{f}->{g}"
        align[key] = alignment_scores(M[f], M[g], np.random.default_rng(SEED + 10),
                                      N_REPEATS)
        align_perm[key] = alignment_scores(M[f], M[g],
                                           np.random.default_rng(SEED + 11),
                                           N_REPEATS, permute=True)
        keep = ~(Mval[f] | Mval[g])
        align_trainonly[key] = {
            "n_donors": int(keep.sum()),
            **alignment_scores(M[f][keep], M[g][keep],
                               np.random.default_rng(SEED + 12), N_REPEATS),
        }

    def _collect(block, model, field="per_dim_median"):
        return np.array([block[p][model][field]["median"] for p in block])

    r_diag = _collect(align, "diag")
    r_proc = _collect(align, "procrustes")
    r_lin = _collect(align, "linear")
    r_diag_p = _collect(align_perm, "diag")
    r_lin_p = _collect(align_perm, "linear")

    result["measurement_4_alignment_map"] = {
        "estimand": (
            "held-out R2 of three maps taking fold f's 64 coordinates to fold g's, "
            "fitted on a random half of the 494 matched donors and scored on the "
            f"other half over {N_REPEATS} splits, with the intercept-only model "
            "fitted on the same half as the baseline for every R2. The diagonal map "
            "is a per-dimension shift and stretch and is exactly the within-fold "
            "centring and scaling remedy, allowing a sign flip. The orthogonal map "
            "is a rotation with one global scale. The linear map is unrestricted"
        ),
        "direction_note": (
            "Keys read source->target. The two directions of a pair are different "
            "problems and the pairs involving fold 2 disagree between them, so no "
            "per-pair number here is symmetric"
        ),
        "per_ordered_pair": align,
        "per_ordered_pair_donor_permuted_floor": align_perm,
        "per_ordered_pair_restricted_to_donors_in_neither_folds_val_split": align_trainonly,
        "direction_asymmetry_linear_map": {
            f"{f}-{g}": {
                "forward": align[f"{f}->{g}"]["linear"]["per_dim_median"]["median"],
                "reverse": align[f"{g}->{f}"]["linear"]["per_dim_median"]["median"],
            }
            for f, g in pairs
        },
        "headline": {
            "diagonal_map_per_dim_median_R2_over_pairs": _summary(r_diag),
            "orthogonal_map_per_dim_median_R2_over_pairs": _summary(r_proc),
            "linear_map_per_dim_median_R2_over_pairs": _summary(r_lin),
            "diagonal_map_permuted_floor": _summary(r_diag_p),
            "linear_map_permuted_floor": _summary(r_lin_p),
            "diagonal_as_fraction_of_linear": float(np.median(r_diag) / np.median(r_lin)),
            "orthogonal_as_fraction_of_linear": float(np.median(r_proc) / np.median(r_lin)),
            "linear_map_median_diagonal_mass_fraction": float(np.median(
                [align[p]["linear_map_diagonal_mass_fraction"]["median"] for p in align]
            )),
            "linear_map_median_diagonal_mass_fraction_label_permuted_null": float(np.median(
                [align[p]["linear_map_diagonal_mass_fraction_label_permuted_null"]["median"]
                 for p in align]
            )),
        },
    }

    # ── how many directions the cross-fold relationship needs ───────────────
    q_values = (1, 2, 3, 4, 8, 16, 32, 64)
    rank_rng = np.random.default_rng(SEED + 20)
    rank_curve = {f"{f}->{g}": {str(q): [] for q in q_values} for f, g in ordered}
    for f, g in ordered:
        X, Y = M[f], M[g]
        for _ in range(50):
            perm = rank_rng.permutation(n_m)
            fit, ev = perm[: n_m // 2], perm[n_m // 2:]
            Xf, Xe, Yf, Ye = X[fit], X[ev], Y[fit], Y[ev]
            xm, ym = Xf.mean(0), Yf.mean(0)
            V = np.linalg.svd(Xf - xm, full_matrices=False)[2]
            for q in q_values:
                P = V[:q].T
                Cf, Ce = (Xf - xm) @ P, (Xe - xm) @ P
                B, *_ = np.linalg.lstsq(Cf, Yf - ym, rcond=None)
                rank_curve[f"{f}->{g}"][str(q)].append(
                    float(np.nanmedian(_r2_per_dim(Ye, Ce @ B + ym, ym)))
                )
    result["measurement_5_rank_of_the_cross_fold_relationship"] = {
        "estimand": (
            "held-out per-dimension median R2 of a linear map restricted to fold f's "
            "top q principal directions, fitted on half the matched donors and scored "
            "on the other half over 50 splits. Says how many directions the shared "
            "structure actually occupies, which sets what a common basis would have "
            "to be"
        ),
        "per_ordered_pair": {
            p: {q: _summary(np.array(v)) for q, v in blk.items()}
            for p, blk in rank_curve.items()
        },
        "median_over_pairs_by_rank": {
            str(q): float(np.median([np.median(rank_curve[p][str(q)]) for p in rank_curve]))
            for q in q_values
        },
    }

    # ── verdict, evaluated against the pre-stated rules only ────────────────
    med_diag, med_lin = float(np.median(r_diag)), float(np.median(r_lin))
    frac = med_diag / med_lin if med_lin != 0 else float("nan")
    if med_lin < 0.20:
        verdict = "unshared"
    elif frac >= 0.90:
        verdict = "offsets_and_scales"
    elif med_lin >= 0.50 and frac <= 0.50:
        verdict = "rotations"
    else:
        verdict = "unresolved"
    result["verdict"] = {
        "label": verdict,
        "diagonal_map_per_dim_median_R2": med_diag,
        "linear_map_per_dim_median_R2": med_lin,
        "diagonal_as_fraction_of_linear": frac,
        "rule_applied": PRE_STATED_READING,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fold_basis_alignment.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")
    print(f"verdict: {verdict}  diag {med_diag:.4f}  linear {med_lin:.4f}  ratio {frac:.4f}")


if __name__ == "__main__":
    main()
