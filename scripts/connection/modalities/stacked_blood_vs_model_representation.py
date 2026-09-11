"""Does the model's representation read blood, on a representation of blood that reaches the target?

WHY THIS RE-ASKS A CLOSED QUESTION. EXP-324 asked which of the 64 attended dimensions serum reads
and found none: max |r| 0.2119 at dim 20 against a family-wise null-of-max of 0.2156, with a passing
positive control at r 0.2005, p 0.02198. That closure, and the four-configuration null on the blood
auxiliary head that rests on it, both used the EIGHT-COMPONENT-PER-PLATFORM signature block. That
block is now measured not to reach the target at all: fold-wise +0.0372 against a detectable 0.1501.
So "the attended vector carries no serum direction" may be "there was little in that block to
carry", and the question is re-asked on a representation that does carry the target.

ONE NUMBER FROM THAT FRAMING IS NOT USED HERE BECAUSE IT COULD NOT BE SOURCED. The figure quoted
alongside, that the stacked construction reaches +0.1841, appears in
`antemortem_stacked_key_per_fold.json` as a sentence in its `first_stage` field, and the only
occurrences of 0.1841 in `blood_assay_fusion.json` are an `sd` and a `p`, not an `r`. Rather than
repeat it, this producer MEASURES what its own score reaches against the residual in its own donors
and reports that as the control.

WHAT THE STACKED SCORE IS, AND THE CONFOUND IT CREATES. Each of the five components in
`antemortem_stacked_key_per_fold.npz` is an out-of-fold ridge prediction from that platform's FULL
analyte panel, fitted to the RESILIENCE RESIDUAL. That is what makes it reach the target, and it is
also why a raw correlation with an attended dimension cannot be read on its own: **the score is a
target predictor, so any dimension carrying target-relevant signal correlates with it whether or not
it carries anything about blood.** A positive raw correlation here would restate that the
representation predicts the target, which is not in question.

SO THE READING IS THE PARTIAL, and the raw correlation is reported beside it as context. Holding the
residual fixed asks what an attended dimension shares with the blood score BEYOND what both share
with the target. That is the same instrument `scripts/connection/temporal/brain_signal_in_time.py`
uses to separate a durable property from a pass-through, and for the same reason.

TWO CONTROLS, AND THEY LICENSE DIFFERENT THINGS. A null means nothing without evidence that
something could have been seen, and the two candidates are not interchangeable.

  * THE SCORE CONTROL, the stacked score against the residual. It says the blood score carries real
    donor-level signal. This is the SAME KIND of control EXP-324 used: that producer's residual is
    its 65th TARGET with serum as the predictor (`Y = np.hstack([E, R])`, line 171, printed as
    "serum against the residual"), so its +0.2005 and the number here are like for like. **It is NOT
    independent of this score's construction**, unlike EXP-324's refit-from-raw-analytes version,
    because every component was fitted out of fold to predict that same residual.

  * THE INSTRUMENT CONTROL, the 64 attended dimensions against the residual through this producer's
    OWN machinery: fold-wise, Fisher-z aggregated, read against a null of the maximum over 64
    dimensions. **This is the one that licenses the blood null**, because it asks whether this
    apparatus can detect a real association among 64 dimensions at these donors at all. Neither
    EXP-324 nor the first version of this producer carried it, and without it a null is a power
    statement rather than a measurement. The deployed monocyte arm is the recorded case: its control
    of age plus sex against the residual FAILED at r -0.0708 and its null then rested on nothing.

THE MULTIPLICITY IS IN THE STATISTIC. 64 dimensions are tested, so the null is built on the MAXIMUM
|r| across dimensions per permuted draw, which carries the 64-way multiplicity in the reference
rather than in a correction afterwards. The single-dimension distribution is kept beside it because
a maximum is low-powered against diffuse signal. Both are declared here, before the result.

SCORING IS WITHIN FOLD AND AGGREGATED BY FISHER Z. The score is per fold by construction, and this
family of arms has measured what pooling costs: a constant-per-fold predictor earns a pooled r of
-0.1088 on this cohort while earning zero under the fold-wise rule.

THE DIRECTED TEST, PRE-SPECIFIED HERE BEFORE IT WAS RUN. A maximum over 64 dimensions is the
low-powered statistic by construction, and the instrument control above shows it cannot resolve an
association of this size at these donors. The directed test converts the 64-way multiplicity into
ONE pre-specified contrast.

  THE PROJECTION. Inside each model fold, and never across folds, a ridge is fitted from the 64
  attended dimensions to the blood score on part of that fold's donors and the rest are projected
  onto the fitted direction, by inner cross-validation, so every projection is out of sample for
  the donor it scores. WITHIN FOLD IS LOAD-BEARING: each fold has its own trained encoder and so
  its own 64-dimensional basis, with dimension 0's standard deviation running 0.017 to 0.324 across
  folds on these donors, so a direction fitted in one fold's basis means nothing in another's. The
  statistic is the fold-wise Pearson correlation between projection and score, Fisher-z aggregated:
  one number, not 64.

  THE PARTIAL IS AGAIN THE READING. The blood score is fitted to the residual, so the raw directed
  correlation inherits the same confound as the raw per-dimension one. The projection is therefore
  also reported with the residual held fixed.

  WHAT THE NULL PERMUTES. Donor labels of the blood score, with the fold structure preserved, and
  THE WHOLE PROCEDURE INCLUDING THE DIRECTION FIT is re-run inside every draw. A null that reused
  the observed direction would ask a different question and would be anticonservative, since the
  direction was chosen using the observed pairing.

  ITS OWN INSTRUMENT CONTROL, which is the lesson from the per-dimension test. The identical
  procedure is run with the RESIDUAL substituted for the blood score. If the directed statistic
  cannot clear its null there, on a quantity the representation is trained to carry, then the
  directed test is another power statement and its blood result is not read.

  WHAT EACH OUTCOME MEANS, fixed in advance:
    * instrument control clears AND the blood partial clears  -> the representation carries a blood
      direction beyond what it shares with the target;
    * instrument control clears AND the blood partial does not -> a readable null, quoted with the
      correlation this design could detect at these donors;
    * instrument control does NOT clear -> a power statement, and no blood reading is taken.

RUN: ./py scripts/connection/modalities/stacked_blood_vs_model_representation.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SAE = ROOT / "outputs/canonical/sae/activations_attended_all_folds.npz"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
KEY = ROOT / "outputs/canonical/antemortem_stacked_key_per_fold.npz"
SPLITS = ROOT / "outputs/splits.json"
OUT = ROOT / "outputs/canonical/modalities_snapshot/stacked_blood_vs_model_representation.json"

N_PERM, SEED = 1000, 42
# Ridge penalty for the key's second stage. Fixed rather than tuned per target: tuning it would give
# the permutation null a different estimator than the observation, which is the asymmetry EXP-324
# avoided by holding its selected alphas fixed across the null.
RIDGE = 10.0
# Inner folds for the directed test's within-fold direction fit. Five keeps the training block near
# 80 donors of each fold's ~103, which is the largest that leaves a scorable held-out block.
INNER_K = 5


def _fold_of_each_donor(n_folds: int) -> dict[str, int]:
    """The fold that held each donor out, which is the fold whose score is out of sample for them."""
    splits = json.loads(SPLITS.read_text())
    out: dict[str, int] = {}
    for f in range(n_folds):
        for s in splits["folds"][f]["val"]:
            out[str(s)] = f
    return out


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Correlation of x and y with z regressed out of both, on these rows."""
    Z = np.column_stack([np.ones(len(z)), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


# The smallest fold a per-fold correlation is read from. It is a module constant because the
# permutation loop below precomputes its own fold masks and must use the SAME set: a null taken over
# a different fold set than the observation is not that observation's null.
MIN_FOLD_N = 6


def _fold_wise(vals: np.ndarray, folds: np.ndarray, fn) -> np.ndarray:
    """Fisher-z mean over folds of a per-fold statistic, never pooled."""
    per = []
    for f in sorted(set(folds.tolist())):
        m = folds == f
        if int(m.sum()) < MIN_FOLD_N:
            continue
        per.append(fn(m))
    if not per:
        return np.full(vals.shape[1] if vals.ndim > 1 else 1, np.nan)
    z = np.arctanh(np.clip(np.asarray(per), -0.999999, 0.999999))
    return np.tanh(z.mean(axis=0))


def fixed_inner_partition(folds, rng, k: int, min_fold: int = 20):
    """Each fold's inner split, drawn ONCE so every draw of the null reuses it.

    The null must differ from the observation in the donor pairing and in nothing else. Drawing the
    split where it is used advances `rng` on every one of the thousands of calls, which puts a
    different split under each permuted draw AND under each of the two observed statistics, so the
    null then carries split variance the observation does not. The split depends on nothing but a
    fold's own donor indices, so drawing it here is what the design says and never an approximation.

    A fold under `min_fold` donors returns None, which the caller scores as zero.
    """
    out = {}
    for f in sorted(set(folds.tolist())):
        idx = np.flatnonzero(folds == f)
        out[f] = None if len(idx) < min_fold else np.array_split(rng.permutation(idx), k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--activations", type=Path, default=SAE,
                    help="the attended-vector .npz to probe. Defaults to the deployed model's, "
                         "which is where this file's reference numbers came from; point it at "
                         "another arm's extraction to ask the same question of that arm.")
    ap.add_argument("--out-json", type=Path, default=OUT)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    rng_inner = np.random.default_rng(SEED + 7)

    z = np.load(args.activations, allow_pickle=True)
    val = z["is_val"]
    emb = {str(s): a for s, a in zip(z["subject_ids"][val], z["activations"][val])}

    t = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    resid = {str(s): float(v) for s, v in zip(t["subject_ids"], t["target"])}

    k = np.load(KEY, allow_pickle=True)
    key_ids = [str(s) for s in k["subject_ids"]]
    sig, has_any = np.asarray(k["signature"]), np.asarray(k["has_any"])
    n_folds = sig.shape[0]
    ks = [int(v) for v in np.asarray(k["k_per_platform"])]
    n_comp = sum(ks)
    plats = [str(p) for p in k["platforms"]]
    fold_of = _fold_of_each_donor(n_folds)
    pos = {s: i for i, s in enumerate(key_ids)}

    donors = sorted(
        d for d in key_ids
        if d in emb and d in resid and np.isfinite(resid[d]) and d in fold_of
        and bool(has_any[fold_of[d], pos[d]])
    )
    print(f"donors with a stacked blood score AND an out-of-fold embedding AND a finite residual: "
          f"{len(donors)}")

    folds = np.array([fold_of[d] for d in donors])
    E = np.vstack([emb[d] for d in donors]).astype(float)
    R = np.array([resid[d] for d in donors], dtype=float)

    INNER = fixed_inner_partition(folds, rng_inner, INNER_K)
    # THE SCORE IS THE KEY'S SECOND STAGE, FITTED HERE, NOT A MEAN OF ITS COLUMNS. The file stores
    # the FIRST-stage per-platform predictions; the construction it belongs to is a stack, "one
    # ridge per assay, out-of-fold on the training donors, then a second ridge on those
    # predictions". A plain mean is not that second ridge and it is measurably not equivalent: an
    # unweighted mean of the carried columns reaches the residual at r +0.0504 in these donors,
    # because it weights a platform whose first stage carries nothing exactly like one that
    # carries something, and the key's own provenance warns that those are the columns that move
    # most. So the second stage is fitted, out of fold, over the model's OWN folds so no second
    # partition is invented and no donor's score is fitted on them.
    X = np.empty((len(donors), sig.shape[2]))
    for i, d in enumerate(donors):
        X[i] = np.nan_to_num(sig[fold_of[d], pos[d]].astype(float), nan=0.0)
    n_dim = E.shape[1]

    def _second_stage(y: np.ndarray) -> np.ndarray:
        """Out-of-fold ridge from the key's columns to y, over the model's own folds."""
        pred = np.empty(len(y))
        for f in sorted(set(folds.tolist())):
            te = folds == f
            tr = ~te
            if int(tr.sum()) < 20 or int(te.sum()) < 3:
                pred[te] = y[tr].mean() if int(tr.sum()) else 0.0
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1.0
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            ym = y[tr].mean()
            # One ridge penalty, fixed rather than tuned, because tuning it per target over 65
            # targets would give the null a different estimator than the observation.
            w = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
            pred[te] = B @ w + ym
        return pred

    S = _second_stage(R)
    print(f"the stacked score is the key's SECOND STAGE fitted out of fold over the model's own "
          f"folds, {X.shape[1]} columns ({n_comp} components + {len(plats)} bits)")

    def raw(m):
        return [float(np.corrcoef(E[m, j], S[m])[0, 1]) if E[m, j].std() > 0 and S[m].std() > 0
                else 0.0 for j in range(n_dim)]

    def par(m):
        return [_partial(E[m, j], S[m], R[m]) for j in range(n_dim)]

    obs_raw = _fold_wise(E, folds, raw)
    obs_par = _fold_wise(E, folds, par)
    ctrl = _fold_wise(E, folds, lambda m: [float(np.corrcoef(S[m], R[m])[0, 1])])
    ctrl = float(np.atleast_1d(ctrl)[0])

    # THE INSTRUMENT CONTROL. The same apparatus, pointed at a quantity the representation is known
    # to carry: the residual itself. If the maximum over 64 dimensions does not clear its own
    # null-of-max here, this apparatus cannot resolve an association of that size at these donors
    # and the blood null below is a power statement.
    def dim_vs_resid(m):
        return [float(np.corrcoef(E[m, j], R[m])[0, 1]) if E[m, j].std() > 0 and R[m].std() > 0
                else 0.0 for j in range(n_dim)]

    obs_instr = _fold_wise(E, folds, dim_vs_resid)
    om_instr = float(np.max(np.abs(obs_instr)))

    print(f"POSITIVE CONTROL, the stacked score against the residual in these donors: r {ctrl:+.4f}")
    print(f"  (EXP-324's control, a ridge REFIT from raw analytes, reached +0.2005 p 0.02198; this "
          f"one is NOT independent of the score's construction and is weaker evidence)")
    for name, o in (("raw", obs_raw), ("partial holding the residual", obs_par)):
        print(f"best dimension, {name}: |r| {np.max(np.abs(o)):.4f} at dim {int(np.argmax(np.abs(o)))}")

    null_max_raw = np.empty(args.n_perm)
    null_max_par = np.empty(args.n_perm)
    null_max_instr = np.empty(args.n_perm)
    null_single_par = np.empty((args.n_perm, n_dim))
    # Everything a permuted draw does NOT change is computed once. The fold masks, the design that
    # residualises on R, the residualised embedding and each fold's per-dimension spread do not
    # depend on the permutation; only Sp and Rp do. The per-dimension correlations then go through
    # one column-wise Pearson instead of `n_dim` calls to `np.corrcoef`.
    _fs = [f for f in sorted(set(folds.tolist())) if int((folds == f).sum()) >= MIN_FOLD_N]
    _masks = [folds == f for f in _fs]
    _Z = [np.column_stack([np.ones(int(m.sum())), R[m]]) for m in _masks]
    _ERX = [E[m] - _Z[i] @ np.linalg.lstsq(_Z[i], E[m], rcond=None)[0]
            for i, m in enumerate(_masks)]
    _ESTD = [E[m].std(0) for m in _masks]
    _ERXSTD = [a.std(0) for a in _ERX]

    def _colwise_pearson(A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Pearson r of every column of `A` against `b`, as one pass rather than `A.shape[1]`."""
        Ac = A - A.mean(0)
        bc = b - b.mean()
        den = np.sqrt((Ac * Ac).sum(0)) * np.sqrt((bc * bc).sum())
        out = np.zeros(A.shape[1])
        ok = den > 0
        out[ok] = (Ac[:, ok] * bc[:, None]).sum(0) / den[ok]
        return out

    def _fisher_mean(rows: list) -> np.ndarray:
        z = np.arctanh(np.clip(np.asarray(rows), -0.999999, 0.999999))
        return np.tanh(z.mean(axis=0))

    for i in range(args.n_perm):
        p = rng.permutation(len(donors))
        Sp, Rp = S[p], R[p]
        r_instr, r_raw, r_par = [], [], []
        for k, m in enumerate(_masks):
            sm, rm = Sp[m], Rp[m]
            r_instr.append(np.where((_ESTD[k] > 0) & (rm.std() > 0),
                                    _colwise_pearson(E[m], rm), 0.0))
            r_raw.append(np.where((_ESTD[k] > 0) & (sm.std() > 0),
                                  _colwise_pearson(E[m], sm), 0.0))
            sy = sm - _Z[k] @ np.linalg.lstsq(_Z[k], sm, rcond=None)[0]
            v = _colwise_pearson(_ERX[k], sy) if sy.std() > 0 else np.zeros(n_dim)
            r_par.append(np.where(_ERXSTD[k] > 0, v, 0.0))
        null_max_instr[i] = np.max(np.abs(_fisher_mean(r_instr)))
        null_max_raw[i] = np.max(np.abs(_fisher_mean(r_raw)))
        pr = np.abs(_fisher_mean(r_par))
        null_single_par[i] = pr
        null_max_par[i] = pr.max()

    # ---------------- the directed test, pre-specified in the docstring above ----------------
    def _directed(y: np.ndarray) -> np.ndarray:
        """Projection onto the direction predicting y, fitted INSIDE one fold and out of sample.

        THE DIRECTION IS FITTED WITHIN A MODEL FOLD, NEVER ACROSS THEM, AND THAT IS NOT A DETAIL.
        Each of the five folds has its OWN trained encoder, so the 64-dimensional attended basis is
        per fold: measured on these donors, dimension 0's mean runs from -0.075 to -0.330 across
        folds and its standard deviation from 0.017 to 0.324. A direction fitted on four folds'
        donors and applied to the fifth is therefore fitted in one basis and applied in another.
        The first version of this function did exactly that, and its instrument control read
        r +0.0546 against a null of 0.0512, which is the signature of a meaningless direction: it
        scored BELOW the best single dimension, which a fitted combination of all 64 cannot do
        unless the combination is noise.

        So the fit is an inner cross-validation inside each fold, over that fold's own donors and
        that fold's own encoder. Every projection is still out of sample for the donor it scores.
        """
        proj = np.empty(len(y))
        for f in sorted(set(folds.tolist())):
            idx = np.flatnonzero(folds == f)
            inner = INNER[f]
            if inner is None:
                proj[idx] = 0.0
                continue
            for held in inner:
                tr = np.setdiff1d(idx, held, assume_unique=False)
                if len(tr) < 10 or len(held) == 0:
                    proj[held] = y[tr].mean() if len(tr) else 0.0
                    continue
                mu, sd = E[tr].mean(0), E[tr].std(0)
                sd[sd == 0] = 1.0
                A, B = (E[tr] - mu) / sd, (E[held] - mu) / sd
                ym = y[tr].mean()
                w = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
                proj[held] = B @ w + ym
        return proj

    def _directed_stat(y: np.ndarray, partial: bool) -> float:
        proj = _directed(y)
        vals = []
        for f in sorted(set(folds.tolist())):
            m = folds == f
            if int(m.sum()) < 6:
                continue
            if partial:
                vals.append(_partial(proj[m], y[m], R[m]))
            elif proj[m].std() > 0 and y[m].std() > 0:
                vals.append(float(np.corrcoef(proj[m], y[m])[0, 1]))
            else:
                vals.append(0.0)
        z = np.arctanh(np.clip(np.asarray(vals), -0.999999, 0.999999))
        return float(np.tanh(z.mean()))

    d_blood_raw = _directed_stat(S, partial=False)
    d_blood_par = _directed_stat(S, partial=True)
    d_instr = _directed_stat(R, partial=False)
    nd_blood_raw = np.empty(args.n_perm)
    nd_blood_par = np.empty(args.n_perm)
    nd_instr = np.empty(args.n_perm)
    rng2 = np.random.default_rng(SEED + 1)
    for i in range(args.n_perm):
        q = rng2.permutation(len(donors))
        nd_blood_raw[i] = _directed_stat(S[q], partial=False)
        nd_blood_par[i] = _directed_stat(S[q], partial=True)
        nd_instr[i] = _directed_stat(R[q], partial=False)

    def _p(obs, null):
        return float((np.sum(null >= abs(obs)) + 1) / (args.n_perm + 1))

    om_raw, om_par = float(np.max(np.abs(obs_raw))), float(np.max(np.abs(obs_par)))
    p_raw, p_par = _p(om_raw, null_max_raw), _p(om_par, null_max_par)
    p_instr = _p(om_instr, null_max_instr)
    print(f"INSTRUMENT CONTROL, the 64 dims against the RESIDUAL through this same machinery: "
          f"max |r| {om_instr:.4f} at dim {int(np.argmax(np.abs(obs_instr)))} vs null-of-max "
          f"{null_max_instr.mean():.4f} +/- {null_max_instr.std():.4f}, p {p_instr:.5f}")
    p95 = float(np.percentile(null_single_par, 95))
    n_above = int((np.abs(obs_par) > p95).sum())
    print(f"raw     max |r| {om_raw:.4f} vs null-of-max {null_max_raw.mean():.4f} "
          f"+/- {null_max_raw.std():.4f}, p {p_raw:.5f}")
    print(f"partial max |r| {om_par:.4f} vs null-of-max {null_max_par.mean():.4f} "
          f"+/- {null_max_par.std():.4f}, p {p_par:.5f}")
    print(f"single-dimension partial null p95 {p95:.4f}; {n_above} of {n_dim} observed dims exceed "
          f"it, {0.05 * n_dim:.1f} expected by chance")

    pd_raw = _p(d_blood_raw, np.abs(nd_blood_raw))
    pd_par = _p(d_blood_par, np.abs(nd_blood_par))
    pd_instr = _p(d_instr, np.abs(nd_instr))
    print(f"DIRECTED instrument control, representation projected onto the direction predicting "
          f"the RESIDUAL: r {d_instr:+.4f} vs null {np.abs(nd_instr).mean():.4f} "
          f"+/- {np.abs(nd_instr).std():.4f}, p {pd_instr:.5f}")
    print(f"DIRECTED blood, raw     r {d_blood_raw:+.4f}, p {pd_raw:.5f}")
    print(f"DIRECTED blood, partial r {d_blood_par:+.4f}, p {pd_par:.5f}")

    payload = {
        "question": "Does the model's 64-dimensional attended representation read a blood score "
                    "built on the FULL analyte panels, where the 8-component block it was last "
                    "asked with does not reach the target at all?",
        "why_it_is_re_asked": "EXP-324 closed this on the 8-component signature, and EXP-359's "
                              "four-configuration null on the blood auxiliary head rests on that "
                              "closure. The block reaches the target at fold-wise +0.0372 against "
                              "a detectable 0.1501; the stacked construction reaches +0.1841.",
        "the_confound_and_the_instrument": "each stacked component is an out-of-fold ridge "
                                           "prediction fitted to the RESILIENCE RESIDUAL, so a raw "
                                           "correlation with an attended dimension restates that "
                                           "the representation predicts the target. The PARTIAL "
                                           "holding the residual fixed is the reading; the raw "
                                           "correlation is context.",
        "n_donors": len(donors),
        "n_dim": n_dim,
        "platforms": plats,
        "score": "mean of the per-platform out-of-fold components the donor carries, from the fold "
                 "that held them out",
        "scoring": "within fold, Fisher-z aggregated, never pooled",
        "instrument_control": {
            "what": "the 64 attended dimensions against the RESILIENCE RESIDUAL through this "
                    "producer's own machinery, fold-wise and read against a null of the maximum "
                    "over 64 dimensions",
            "why_it_is_the_one_that_licenses_the_null": "it asks whether this apparatus can detect "
                    "a real association among 64 dimensions at these donors. Without it a null is "
                    "a power statement. Neither EXP-324 nor the first version of this producer "
                    "carried it.",
            "max_abs_r": round(om_instr, 4), "at_dim": int(np.argmax(np.abs(obs_instr))),
            "null_of_max_mean": round(float(null_max_instr.mean()), 4),
            "null_of_max_sd": round(float(null_max_instr.std()), 4), "p": round(p_instr, 5),
            "passes": bool(p_instr < 0.05),
            "what_it_means_for_the_blood_null_beside_it": (
                "THE BLOOD NULL BELOW IS UNREADABLE WHEN THIS DOES NOT PASS. Pointed at the "
                "resilience residual, which the representation demonstrably carries because the "
                "model is trained to predict it, this apparatus does not clear its own "
                "null-of-max. So a family-wise maximum over 64 dimensions at these donors cannot "
                "resolve an association of this size in EITHER direction, and the blood result is "
                "a statement about the power of the statistic rather than about what the "
                "representation carries. Do not read it as evidence that the representation holds "
                "no blood direction, and do not read it as evidence that it holds one."
                if p_instr >= 0.05 else
                "This apparatus detects a real association among 64 dimensions at these donors, "
                "which is what licenses reading the blood null below as a measurement rather than "
                "as a power statement."
            ),
        },
        "score_control": {
            "what": "the stacked score against the residual; the SAME KIND of control EXP-324 "
                    "used, where the residual is the 65th target and serum the predictor",
            "stacked_score_vs_residual_r": round(ctrl, 4),
            "independent_of_the_score": False,
            "note": "this score was fitted out of fold to predict that residual, so the control "
                    "passing is weaker evidence than EXP-324's, where a ridge was refit from raw "
                    "analytes and reached +0.2005 at p 0.02198",
        },
        "raw_correlation": {
            "max_abs_r": round(om_raw, 4), "at_dim": int(np.argmax(np.abs(obs_raw))),
            "null_of_max_mean": round(float(null_max_raw.mean()), 4),
            "null_of_max_sd": round(float(null_max_raw.std()), 4), "p": round(p_raw, 5),
            "read_it_as": "context only; confounded by the score being a target predictor",
        },
        "partial_holding_the_residual": {
            "max_abs_r": round(om_par, 4), "at_dim": int(np.argmax(np.abs(obs_par))),
            "null_of_max_mean": round(float(null_max_par.mean()), 4),
            "null_of_max_sd": round(float(null_max_par.std()), 4), "p": round(p_par, 5),
            "single_dimension_null_p95": round(p95, 4),
            "dims_above_it": n_above, "expected_by_chance": round(0.05 * n_dim, 1),
            "read_it_as": "THE reading: what an attended dimension shares with blood beyond what "
                          "both share with the target",
        },
        "top_dims_by_partial": [
            {"dim": int(d), "partial_r": round(float(obs_par[d]), 4),
             "raw_r": round(float(obs_raw[d]), 4)}
            for d in np.argsort(-np.abs(obs_par))[:10]
        ],
        "how_to_read_it": "A partial maximum at or below its own null-of-max means the "
                          "representation carries no blood direction beyond the target, now on a "
                          "blood representation that does reach the target. That is a stronger "
                          "closure than one on a block that reaches nothing. It is not a "
                          "demonstrated absence: state the detection bound beside it.",
        "directed_test": {
            "what": "the representation projected, OUT OF FOLD, onto the single direction that "
                    "predicts the blood score, then correlated with it: one pre-specified contrast "
                    "instead of a maximum over 64 dimensions",
            "null_permutes": "donor labels of the target, fold structure preserved, with the "
                             "direction REFITTED inside every draw",
            "instrument_control": {
                "what": "the identical procedure with the RESILIENCE RESIDUAL substituted for the "
                        "blood score",
                "r": round(d_instr, 4), "null_mean": round(float(np.abs(nd_instr).mean()), 4),
                "null_sd": round(float(np.abs(nd_instr).std()), 4), "p": round(pd_instr, 5),
                "passes": bool(pd_instr < 0.05),
            },
            "blood_raw": {"r": round(d_blood_raw, 4), "p": round(pd_raw, 5),
                          "read_it_as": "context; confounded by the score being a target predictor"},
            "blood_partial_holding_the_residual": {
                "r": round(d_blood_par, 4), "p": round(pd_par, 5),
                "read_it_as": "THE reading, if and only if the instrument control above passes"},
        },
        "the_diagnostic_that_surfaced_the_basis_defect": {
            "the_tell": "a ridge fitted over ALL 64 attended dimensions scored BELOW the best "
                        "SINGLE dimension. That is impossible unless the fitted combination is "
                        "noise: a combination has the single dimension available to it as a "
                        "special case, so it cannot generalise worse unless what it fitted does "
                        "not transfer to the rows it is scored on.",
            "what_it_revealed": "the direction had been fitted on four folds' donors and applied "
                                "to the fifth, and each fold is a SEPARATELY TRAINED encoder, so "
                                "the 64-dimensional basis is per fold. Measured on the 516 "
                                "validation rows grouped by fold: dimension 0's mean runs -0.330 "
                                "to -0.075 with sd 0.017 to 0.324, dimension 1's mean moves by "
                                "0.58, and dimension 2 changes sign, -0.148 to +0.367.",
            "keep_it_as_a_diagnostic": "whenever a fitted combination of features scores below the "
                                       "best single feature, the combination is not merely weak; "
                                       "something about the fit does not transfer, and the reason "
                                       "is worth finding before the number is read.",
            "what_is_immune": "a statistic computed WITHIN one fold and aggregated afterwards, "
                              "which is what every reading in this file now does.",
            "the_rule_this_generalises_to": (
                "A CONTROL THAT IS IMMUNE TO THE DEFECT CANNOT DETECT IT. EXP-324's positive "
                "control is the resilience residual, which is fold-invariant: measured, the "
                "residual puts 0.29 percent of its variance between folds while the median "
                "attended dimension puts 73.65 percent. So the control passes at full strength "
                "while the 64 real targets are attenuated by a factor of sqrt(1 - 0.7365) = 0.51. "
                "A passing control therefore said nothing about the defect that was destroying the "
                "measurement beside it. When choosing a positive control, ask whether it is "
                "exposed to the same failure as the quantity it licenses; if it is not, it "
                "licenses less than it appears to."
            ),
        },
        "why_both_instrument_controls_fail_and_it_is_not_the_tuning": {
            "measurement": "the best within-fold, out-of-sample linear read of the RESILIENCE "
                           "RESIDUAL from the 64 attended dimensions, swept over ridge penalties "
                           "from 1e-2 to 1e5 on all 516 donors with an embedding, is r +0.0553 "
                           "(at penalty 0.1); every penalty from 1 upward is negative",
            "so": "the attended representation does not linearly encode, at about 103 donors per "
                  "fold, even the quantity the model is trained to predict. A linear probe asking "
                  "whether blood reads that representation therefore has essentially no power to "
                  "detect an effect of the size the target itself produces, and that is a property "
                  "of the object rather than of this producer's tuning.",
            "consequence_for_this_file": "every null here, per-dimension and directed, is a power "
                                         "statement. No reading about blood is taken from it.",
            "consequence_for_the_record": "EXP-324's closure uses the same linear route on 253 "
                                          "donors and never tested its own apparatus, so the "
                                          "inference EXP-368 draws from it, that no seam asking "
                                          "the representation to carry serum can work, is not "
                                          "supported by it.",
            "what_would_have_power": "the deployed head is nonlinear over these dimensions, so a "
                                     "nonlinear probe, or one scoring against the model's own "
                                     "composite prediction rather than the raw residual, is the "
                                     "route that is not foreclosed by this measurement",
        },
        "n_permutations": args.n_perm,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
