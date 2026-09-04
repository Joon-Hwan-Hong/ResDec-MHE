"""Which cell type's expression does the serum metabolome report on?

WHERE THIS SITS. EXP-324 asked whether serum reads any direction of the model's learned
64-dimensional representation and found none, with the positive control passing. That is a
statement about what the model built. This asks the upstream question about the tissue itself: of
the 31 cell types whose pseudobulk the model consumes, does serum predict any of their expression?
A negative there and a negative here mean different things. The model's representation is a
compression chosen to predict cognition; the pseudobulk is the measurement.

THE TARGET PER CELL TYPE is the first principal component of that cell type's 4,785-gene pseudobulk
across donors, computed once on every donor. That PCA is UNSUPERVISED and never sees serum or the
outcome, so using all donors for the direction is not leakage of the thing being tested; the sign
is fixed so the mean loading is positive, because a principal component's sign is arbitrary.

TWO POSITIVE CONTROLS, and they check different halves. Sex from serum must be recovered at about
0.7, which validates the predictor side. The resilience residual must be recovered at about 0.20,
which is EXP-324's control and validates the whole pipeline end to end on these donors.

MULTIPLICITY. 31 cell types are screened, so the reference is the distribution of the MAXIMUM
absolute correlation across them under donor permutation, with the single-cell-type distribution
kept beside it because a maximum is low-powered against diffuse signal.

SCORING IS WITHIN FOLD and the no-information guard runs, for the reason EXP-327 measured.

RUN: .venv/bin/python -u scripts/connection/modalities/serum_vs_cell_type_expression.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.biocrates_resilience_arm import prep_fold  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import load  # noqa: E402
from scripts.connection.monocyte.run_resilience_arm_pooled import (  # noqa: E402
    alpha_ops, apply_op, assert_no_information_scores_zero, fold_scored_r, pick_alpha,
)
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

PRE = ROOT / "data/precomputed"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
MATRIX = ROOT / "outputs/canonical/celltype_pseudobulk_matrix.npz"
OUT = ROOT / "outputs/canonical/modalities_snapshot/serum_vs_cell_type_expression.json"
ALPHAS = np.logspace(-1, 6, 29)
N_PERM, SEED, K = 1000, 42, 5


def build_matrix() -> tuple[np.ndarray, list[str]]:
    """[n_donors, 31, 4785] pseudobulk, cached. Read with mmap so only this field is touched."""
    if MATRIX.exists():
        z = np.load(MATRIX, allow_pickle=True)
        return z["pseudobulk"], [str(s) for s in z["subject_ids"]]
    files = sorted(PRE.glob("R*.pt"))
    sids, blocks = [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        pb = d.get("pseudobulk")
        if pb is None:
            continue
        sids.append(f.stem)
        blocks.append(np.asarray(pb, dtype=np.float32))
    arr = np.stack(blocks)
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MATRIX, pseudobulk=arr,
                        subject_ids=np.array(sids, dtype=object))
    return arr, sids


def main() -> None:
    arr, sids = build_matrix()
    print(f"per-cell-type pseudobulk: {arr.shape} over {len(sids)} donors")
    pos = {s: i for i, s in enumerate(sids)}

    frame, feat, dolog = load("metabolon")
    z = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    resid = {str(s): float(v) for s, v in zip(z["subject_ids"], z["target"])}
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))

    ids = sorted(i for i in frame.index
                 if i in pos and i in resid and np.isfinite(resid[i]) and i in md.index)
    n = len(ids)
    RAW = frame.loc[ids, feat].to_numpy(float)
    PB = arr[[pos[i] for i in ids]]
    y_res = np.array([resid[i] for i in ids])
    sex = pd.to_numeric(md.loc[ids, "msex"], errors="coerce").to_numpy(float)
    print(f"donors with serum AND pseudobulk AND a finite residual: {n}")

    # PC1 per cell type, unsupervised, sign fixed so the mean loading is positive.
    targets, names = [], []
    for c in range(PB.shape[1]):
        X = PB[:, c, :].astype(float)
        X = X - X.mean(0)
        if not np.isfinite(X).all() or X.std() == 0:
            continue
        _u, _s, vt = np.linalg.svd(X, full_matrices=False)
        v = vt[0] * (1.0 if vt[0].mean() >= 0 else -1.0)
        targets.append(X @ v)
        names.append(CELL_TYPE_ORDER[c] if c < len(CELL_TYPE_ORDER) else f"celltype_{c}")
    n_ct = len(targets)
    Y = np.column_stack(targets + [y_res, sex])
    print(f"cell types with a usable PC1: {n_ct}")

    splits = list(KFold(K, shuffle=True, random_state=SEED).split(RAW))
    assert_no_information_scores_zero(y_res, splits)
    prepped = [prep_fold(RAW[tr], RAW[te]) for tr, te in splits]
    ops = [alpha_ops(p[0], p[1], ALPHAS) for p in prepped]
    # ALPHA BY MAJORITY VOTE ACROSS ALL FIVE FOLDS, not from fold 0 alone. Selecting on one fold
    # is unstable across a wide grid: it first drove the residual positive control to +0.0575 where
    # EXP-324 reaches +0.2005 on these same 253 donors, because one fold chose heavy shrinkage.
    votes = np.stack([np.array([pick_alpha(prepped[f][0], Y[tr, t], SEED)
                                for t in range(Y.shape[1])])
                      for f, (tr, _te) in enumerate(splits)])
    sel = np.array([np.bincount(votes[:, t], minlength=len(ALPHAS)).argmax()
                    for t in range(Y.shape[1])])

    def score(M):
        out = np.empty(M.shape[1])
        for t in range(M.shape[1]):
            pred = np.empty(n)
            for (tr, te), Hs in zip(splits, ops):
                pred[te] = apply_op(Hs[sel[t]], M[tr, t])
            out[t] = fold_scored_r(pred, M[:, t], splits)[0]
        return out

    obs = score(Y)
    ct_r, r_res, r_sex = obs[:n_ct], float(obs[n_ct]), float(obs[n_ct + 1])
    print(f"\nPOSITIVE CONTROLS  residual {r_res:+.4f} (EXP-324 gives +0.2005)   "
          f"sex {r_sex:+.4f}")
    order = np.argsort(-np.abs(ct_r))
    print("top 8 cell types:")
    for i in order[:8]:
        print(f"  {names[i]:34s} {ct_r[i]:+.4f}")

    rng = np.random.default_rng(SEED)
    null_max = np.empty(N_PERM)
    null_single = np.empty((N_PERM, n_ct))
    for i in range(N_PERM):
        p = rng.permutation(n)
        r = score(Y[p][:, :n_ct])
        null_single[i] = np.abs(r)
        null_max[i] = null_single[i].max()
    obs_max = float(np.max(np.abs(ct_r)))
    p_max = float((np.sum(null_max >= obs_max) + 1) / (N_PERM + 1))
    p95 = float(np.percentile(null_single, 95))
    above = int((np.abs(ct_r) > p95).sum())
    print(f"\nmax abs r {obs_max:.4f} vs null-of-the-max {null_max.mean():.4f} "
          f"+/- {null_max.std():.4f}, p {p_max:.5f}")
    print(f"single-cell-type null p95 {p95:.4f}; {above} of {n_ct} exceed it, "
          f"{0.05*n_ct:.1f} expected by chance")

    OUT.write_text(json.dumps({
        "question": "Of the 31 cell types whose pseudobulk the model consumes, does serum predict "
                    "any of their expression?",
        "difference_from_EXP_324": "that asked about the model's LEARNED representation, a "
                                   "compression chosen to predict cognition; this asks about the "
                                   "measurement the model consumes.",
        "n_donors": n, "n_cell_types_scored": n_ct,
        "target_per_cell_type": "first principal component of that cell type's 4,785-gene "
                                "pseudobulk, computed unsupervised over all donors, sign fixed so "
                                "the mean loading is positive",
        "positive_controls": {"resilience_residual": round(r_res, 4),
                              "EXP_324_reference": 0.2005,
                              "sex": round(r_sex, 4)},
        "per_cell_type_r": {names[i]: round(float(ct_r[i]), 4) for i in order},
        "family_wise": {"statistic": "maximum abs r across cell types",
                        "observed": round(obs_max, 4),
                        "null_mean": round(float(null_max.mean()), 4),
                        "null_sd": round(float(null_max.std()), 4),
                        "p": round(p_max, 5), "n_perm": N_PERM},
        "single_cell_type_null": {"p95": round(p95, 4), "n_observed_above": above,
                                  "expected_by_chance": round(0.05 * n_ct, 1)},
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
