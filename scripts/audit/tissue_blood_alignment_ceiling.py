"""How much linear alignment between the attended vector and blood is available at all, at this n.

WHY THIS EXISTS. The alignment arm asked whether an InfoNCE objective can make the 64-dimensional
attended vector readable by blood, and its answer was about the OBJECTIVE: the projections trained to
a drift of 0.2375 on real pairings and 0.2348 on permuted ones, and held-out retrieval sat at chance.
That says the objective memorises whatever pairing it is given. **It says nothing about how much
alignment was there to find.**

This measures the ceiling instead. Canonical correlation analysis finds the linear combinations of
the attended dimensions and of the blood block that correlate most strongly, which is the best any
LINEAR alignment could achieve. Fitted on a fold's training donors and evaluated on its held-out
ones, it is an out-of-sample ceiling rather than an in-sample one, and an in-sample CCA over 64
against 10 dimensions at these n would be near 1.0 by construction and mean nothing.

**A CEILING IS NOT A NULL AND MUST NOT BE READ AS ONE.** A low out-of-sample canonical correlation
bounds what a linear objective can reach on THIS representation with THIS block at THIS n. It says
nothing about a nonlinear alignment, a wider blood representation, or the out-of-cohort donors, each
of which is a task with a price.

THE BASIS DISCIPLINE IS THE SAME ONE EXP-388 ESTABLISHED. Dimension d of fold 0's encoder and
dimension d of fold 4's are different coordinates, so the fit and the evaluation happen inside one
fold and never across folds.

**WHICH REPRESENTATION IS A PARAMETER, AND READING THE WRONG ONE MAKES THE CEILING ANSWER A
DIFFERENT QUESTION.** The alignment term is added to the training loss with no detach, so gradients
reach the encoder and the arm reshapes the attended vector it is scored on. A ceiling measured on
the DEPLOYED vector therefore bounds what a linear objective could have found in a representation
the arm was free to leave, which is not the same statement as bounding the arm. `--activations`
takes the arm's own extraction; the default is the deployed file, so the recorded reading is
reproduced by running this with no arguments.

THE CONTROL. The same computation with donors permuted within the fold's held-out set, which
destroys the pairing and leaves every marginal in place. A held-out canonical correlation is a
maximum over directions and is therefore biased upward, so it must be read against this null and
never against zero.

**THE NULL REUSES THE TRAINING FIT.** `Wx` and `Wy` come from the fold's training donors and no
permutation of the held-out rows touches them, and `transform` is row-wise, so permuting the block's
rows and transforming equals transforming and permuting the rows of the result. The projection is
therefore computed once per fold and the null permutes its rows.

RUN: .venv/bin/python -u scripts/audit/tissue_blood_alignment_ceiling.py [--activations PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import CCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ACTS = ROOT / "outputs/canonical/sae/activations_attended_all_folds.npz"
KEY = ROOT / "outputs/canonical/antemortem_stacked_key_per_fold.npz"
OUT = ROOT / "outputs/canonical/tissue_blood_alignment_ceiling.json"
N_PERM = 500
SEED = 42
N_COMP = 3


def _standardise(tr: np.ndarray, te: np.ndarray):
    """Columns centred and scaled on TRAINING donors only."""
    mu, sd = tr.mean(0), tr.std(0)
    keep = sd > 0
    return (tr[:, keep] - mu[keep]) / sd[keep], (te[:, keep] - mu[keep]) / sd[keep]


def fit_canonical(Xtr, Ytr, n_comp: int) -> CCA:
    """The projection pair, fitted on TRAINING donors alone."""
    k = min(n_comp, Xtr.shape[1], Ytr.shape[1], max(1, Xtr.shape[0] - 2))
    cca = CCA(n_components=k, max_iter=1000)
    cca.fit(Xtr, Ytr)
    return cca


def canonical_r(U, V) -> list[float]:
    """Correlation of each projected pair, column by column."""
    out = []
    for j in range(U.shape[1]):
        a, b = U[:, j], V[:, j]
        out.append(0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1]))
    return out


def held_out_canonical(Xtr, Ytr, Xte, Yte, n_comp: int) -> list[float]:
    """Canonical correlations of the TRAINING-fitted projections, evaluated out of sample."""
    return canonical_r(*fit_canonical(Xtr, Ytr, n_comp).transform(Xte, Yte))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--activations", type=Path, default=ACTS,
                    help="the attended-activation npz whose ceiling is measured. Defaults to the "
                         "deployed arm's. An arm trained with an alignment term reshapes its own "
                         "attended vector, so bounding THAT arm needs its own extraction here.")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    z = np.load(args.activations, allow_pickle=True)
    val = z["is_val"]
    acts = np.asarray(z["activations"])[val].astype(float)
    sids = [str(s) for s in np.asarray(z["subject_ids"])[val]]
    folds = np.asarray(z["fold_indices"])[val].astype(int)

    b = np.load(KEY, allow_pickle=True)
    sig, has = np.asarray(b["signature"]), np.asarray(b["has_platform"])
    bids = {str(s): i for i, s in enumerate(b["subject_ids"])}
    n_plat = has.shape[2]

    rng = np.random.default_rng(SEED)
    per_fold, obs_first, null_first = {}, [], []
    for f in sorted(set(folds.tolist())):
        te_mask = folds == f
        te_ids = [s for s, m in zip(sids, te_mask) if m]
        tr_ids = [s for s, m in zip(sids, te_mask) if not m]
        # covered donors only: an uncovered donor's block is zeros and its bits, which carries no
        # blood at all, so including them would dilute the ceiling with rows that cannot align.
        def cov(ids):
            return [s for s in ids if s in bids and bool(has[f, bids[s]].any())]
        tr_c, te_c = cov(tr_ids), cov(te_ids)
        if len(te_c) < 12 or len(tr_c) < 24:
            per_fold[str(f)] = {"skipped": f"too few covered donors: {len(tr_c)} train, {len(te_c)} held out"}
            continue
        idx = {s: i for i, s in enumerate(sids)}
        Xtr = acts[[idx[s] for s in tr_c]]
        Xte = acts[[idx[s] for s in te_c]]
        Btr = np.nan_to_num(sig[f, [bids[s] for s in tr_c]][:, :n_plat], nan=0.0)
        Bte = np.nan_to_num(sig[f, [bids[s] for s in te_c]][:, :n_plat], nan=0.0)
        Xtr, Xte = _standardise(Xtr, Xte)
        Btr, Bte = _standardise(Btr, Bte)

        cca = fit_canonical(Xtr, Btr, N_COMP)
        U, V = cca.transform(Xte, Bte)
        r = canonical_r(U, V)
        nulls = np.abs(np.array([canonical_r(U, V[rng.permutation(len(Bte))])[0]
                                 for _ in range(N_PERM)]))
        p = float((np.sum(nulls >= abs(r[0])) + 1) / (N_PERM + 1))
        per_fold[str(f)] = {
            "n_train_covered": len(tr_c), "n_heldout_covered": len(te_c),
            "held_out_canonical_r": [round(x, 4) for x in r],
            "null_mean_abs_first": round(float(nulls.mean()), 4),
            "null_p95_abs_first": round(float(np.percentile(nulls, 95)), 4),
            "p_perm_first": round(p, 5)}
        obs_first.append(abs(r[0])); null_first.append(float(np.percentile(nulls, 95)))
        print(f"  fold {f}: {len(tr_c):3d} train / {len(te_c):3d} held out covered, "
              f"held-out canonical r {[round(x,4) for x in r]}, "
              f"null p95 {np.percentile(nulls,95):.4f}, p {p:.5f}")

    mean_obs = float(np.mean(obs_first)) if obs_first else float("nan")
    mean_bar = float(np.mean(null_first)) if null_first else float("nan")
    print(f"\n  mean held-out |first canonical r| : {mean_obs:.4f}")
    print(f"  mean of the folds' own null p95   : {mean_bar:.4f}")
    print(f"  folds clearing their own p95      : "
          f"{sum(1 for o, n in zip(obs_first, null_first) if o > n)} of {len(obs_first)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "what": ("the out-of-sample CEILING on linear alignment between the 64-dim attended vector "
                 "and the five-platform blood block, fitted and evaluated inside one encoder basis"),
        "why": ("the alignment arm's null is about its OBJECTIVE, which trained equally hard on a "
                "permuted pairing; this bounds how much alignment was available to find"),
        "not_a_null": ("a ceiling bounds a LINEAR objective on THIS representation and THIS block at "
                       "THIS n. It says nothing about a nonlinear alignment, a wider blood "
                       "representation, or the out-of-cohort donors, each a task with a price"),
        "activations": str(args.activations),
        "n_perm": N_PERM, "n_components": N_COMP, "seed": SEED,
        "mean_heldout_first_canonical_r": round(mean_obs, 4),
        "mean_fold_null_p95": round(mean_bar, 4),
        "folds_clearing_their_own_p95": int(sum(1 for o, n in zip(obs_first, null_first) if o > n)),
        "n_folds": len(obs_first),
        "per_fold": per_fold,
    }, indent=2) + "\n")
    print(f"[WROTE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
