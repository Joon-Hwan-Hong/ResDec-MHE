"""What association would EXP-388's probe actually detect, measured by injecting one.

WHY THIS EXISTS. EXP-388 reinstates EXP-324 on the strength of an instrument control: the same
apparatus pointed at the cell-type pseudobulk the encoder computes the attended vector FROM clears at
0.7456 against a null-of-max of 0.2322 plus or minus 0.0413, so "the apparatus detects an association
that is certainly there" and the serum null is read as a measurement rather than a power statement.

**A CONTROL THAT PASSES AT THE CEILING BOUNDS NOTHING IN THE MIDDLE.** The tissue control is the
strongest predictor that exists for this target, and its passing says the apparatus works at 0.75. The
serum question lives near 0.24. Nothing on record measures whether the apparatus resolves an
association of THAT size, and this project's own rule is that a null is reported with the effect it
could have detected beside it.

WHAT THIS MEASURES. A synthetic target of known learnability is injected into one attended dimension
and the apparatus is run unchanged. Sweeping the injection strength gives the curve from ACHIEVED
out-of-fold |r| to whether the family-wise test declares, which is the probe's power curve and the
number the serum null should be quoted against.

THE APPARATUS IS NOT REIMPLEMENTED. `run_apparatus` is imported and called exactly as `main` calls it,
with the same predictor, donors, basis grouping and alphas. Only the target changes, and the target is
allowed to be anything: it is what the ridge is asked to predict, not what it predicts from.

TWO BARS, AND THEY ANSWER DIFFERENT QUESTIONS. The family-wise maximum carries the multiplicity of
searching 64 dimensions and is the honest bar for an unspecified search. The single-dimension p95 is
what a PRE-SPECIFIED dimension would have to clear. Both are reported per injection, because an
adversarial review of EXP-388 confused them and concluded the apparatus fails where it does not.

RUN: .venv/bin/python -u scripts/audit/representation_probe_power.py --n-perm 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/connection/modalities"))

import serum_vs_model_representation as P  # noqa: E402

OUT = ROOT / "outputs/canonical/representation_probe_power.json"


def injected_target(RAW: np.ndarray, w: float, dolog: bool, seed: int) -> np.ndarray:
    """A target whose learnable share from RAW is controlled by `w`.

    A fixed random projection of the standardised predictor, mixed with noise. The ridge can learn a
    projection out of fold, so the ACHIEVED out-of-fold r rises with `w` without being equal to it,
    and the achieved value is what this calibration reports against. Column statistics are taken over
    every donor, which is legitimate because this constructs the TARGET; no donor's predictor is
    touched, and the apparatus still fits and scores out of fold.
    """
    rng = np.random.default_rng(seed)
    X = np.array(RAW, dtype=float, copy=True)
    if dolog:
        X = np.log1p(np.clip(X, 0, None))
    med = np.nanmedian(X, axis=0)
    bad = ~np.isfinite(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    sd = X.std(axis=0)
    keep = sd > 0
    Xz = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
    v = rng.standard_normal(Xz.shape[1])
    s = Xz @ v
    s = (s - s.mean()) / (s.std() or 1.0)
    e = rng.standard_normal(len(s))
    e = (e - e.mean()) / (e.std() or 1.0)
    y = w * s + np.sqrt(max(0.0, 1.0 - w * w)) * e
    return (y - y.mean()) / (y.std() or 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--weights", type=float, nargs="+",
                    default=[0.0, 0.15, 0.25, 0.35, 0.50, 0.70])
    ap.add_argument("--inject-dim", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    # The same inputs `main` assembles, loaded the same way.
    z = np.load(P.SAE, allow_pickle=True)
    val = z["is_val"]
    emb = {str(s): a for s, a in zip(z["subject_ids"][val], z["activations"][val])}
    model_fold = {str(s): int(f) for s, f in zip(z["subject_ids"][val], z["fold_indices"][val])}
    t = np.load(P.CACHE / "residual_target_fold0.npz", allow_pickle=True)
    resid = {str(s): float(v) for s, v in zip(t["subject_ids"], t["target"])}
    frame, feat, dolog = P.load("metabolon")
    donors = sorted(d for d in frame.index
                    if d in emb and d in resid and np.isfinite(resid[d]))
    RAW = frame.loc[donors, feat].to_numpy(float)
    E = np.vstack([emb[d] for d in donors]).astype(float)
    R = np.array([resid[d] for d in donors])[:, None]
    Y0 = np.hstack([E, R])
    n_dim = E.shape[1]
    mf = np.array([model_fold[d] for d in donors])
    groups = [np.flatnonzero(mf == f) for f in np.unique(mf)]
    print(f"{len(donors)} donors, {n_dim} attended dimensions, {len(groups)} encoder bases of "
          f"sizes {[len(g) for g in groups]}, {args.n_perm} permutations per run\n")

    rows = []
    for w in args.weights:
        Y = Y0.copy()
        if w > 0:
            Y[:, args.inject_dim] = injected_target(RAW, w, dolog, seed=P.SEED + 1)
        rng = np.random.default_rng(P.SEED)
        a = P.run_apparatus(RAW, Y, groups, P.prep_fold, dolog, n_dim, args.n_perm, rng,
                            f"injected w={w:.2f}")
        per = {d["dim"]: d["r"] for d in a["per_dimension_r_sorted"]}
        r_inj = abs(float(per[args.inject_dim]))
        fw, sd_null = a["family_wise"], a["single_dimension_null"]
        declared_fw = fw["p"] < 0.05
        declared_single = r_inj > sd_null["p95"]
        rows.append({"injection_weight": w, "achieved_abs_r_on_injected_dim": round(r_inj, 4),
                     "family_wise_best": fw["observed"], "family_wise_best_dim": fw["best_dim"],
                     "family_wise_p": fw["p"], "family_wise_declares": bool(declared_fw),
                     "single_dimension_p95": sd_null["p95"],
                     "a_prespecified_dim_would_clear": bool(declared_single)})
        print(f"    w {w:.2f} -> injected dim |r| {r_inj:.4f}; family-wise best "
              f"{fw['observed']:.4f} at dim {fw['best_dim']}, p {fw['p']:.5f} "
              f"{'DECLARES' if declared_fw else 'does not declare'}; "
              f"pre-specified bar {sd_null['p95']:.4f} "
              f"{'cleared' if declared_single else 'not cleared'}\n")

    declaring = [r for r in rows if r["family_wise_declares"] and r["injection_weight"] > 0]
    threshold = min((r["achieved_abs_r_on_injected_dim"] for r in declaring), default=None)
    out = {
        "what_this_measures": ("the probe's power curve: an association of known learnability is "
                               "injected into one attended dimension and the unchanged apparatus is "
                               "asked whether it declares"),
        "why": ("EXP-388's instrument control passes at |r| 0.7456, which shows the apparatus works "
                "at the ceiling and bounds nothing near the 0.24 the serum question lives at"),
        "n_donors": len(donors), "n_dim": n_dim, "n_perm": args.n_perm,
        "injected_dim": args.inject_dim,
        "serum_arm_for_reference": {"best_abs_r": 0.2357, "family_wise_p": 0.59441,
                                    "source": "EXP-388, within-fold basis"},
        "smallest_achieved_r_the_family_wise_test_declared": threshold,
        "sweep": rows,
        "how_to_read": ("the family-wise column is the honest bar for an unspecified search over 64 "
                        "dimensions; the pre-specified column is what one named dimension would have "
                        "to clear. Quoting the second as if it were the first is an error an "
                        "adversarial review of EXP-388 already made."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"smallest achieved |r| the family-wise test declared: {threshold}")
    print(f"[WROTE] {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
