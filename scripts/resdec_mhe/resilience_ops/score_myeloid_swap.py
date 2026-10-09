"""Does the deployed model read a living myeloid transcriptome in place of a dead one?

THE CONTRAST. The model is unchanged and its checkpoints are the deployed ones. Only the microglia
row of the input differs:
  ref   the donor's real brain myeloid pseudobulk, restricted to the 1,722 genes the monocyte panel
        also carries, so every arm is read on one gene set
  swap  that donor's own ante-mortem monocyte expression, rescaled per gene onto the real row's mean
        and spread, so the arms differ in the donor-to-donor PATTERN alone
  ctrl  a different donor's monocytes, rotated within the cohort so nobody keeps their own

SWAP MINUS CTRL IS THE QUANTITY. A swap that beats its control is reading donor-specific peripheral
myeloid signal; a swap that only beats ref is reading the fact that the row changed. Scored on the
136 donors carrying a monocyte transcriptome, inside each fold's own held-out set, and differenced
within fold because folds differ in difficulty by more than the effect under discussion.

RUN: .venv/bin/python scripts/resdec_mhe/resilience_ops/score_myeloid_swap.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
PRED = ROOT / "outputs/canonical/p5_canonical_seed42"
DONORS = ROOT / "data/precomputed_myeloid_ref/swap_donors.json"
OUT = ROOT / "outputs/canonical/myeloid_swap_scores.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    swap_donors = set(json.loads(DONORS.read_text())["donors"])
    arms = ("ref", "swap", "ctrl")
    per_fold: dict[str, list[float]] = {k: [] for k in arms}
    covered = []

    for f in range(5):
        got = {}
        for arm in arms:
            z = np.load(PRED / f"fold{f}" / f"val_predictions_myeloid_{arm}.npz", allow_pickle=True)
            got[arm] = ({str(s): float(p) for s, p in zip(z["subject_ids"], z["predictions"])},
                        {str(s): float(t) for s, t in zip(z["subject_ids"], z["targets"])})
        keep = sorted(set(got["ref"][0]) & swap_donors)
        covered.append(len(keep))
        y = np.array([got["ref"][1][s] for s in keep])
        for arm in arms:
            p = np.array([got[arm][0][s] for s in keep])
            per_fold[arm].append(float(stats.spearmanr(p, y).statistic))

    print(f" fold   n_swapped   {'ref':>8}{'swap':>9}{'ctrl':>9}   swap-ctrl   swap-ref")
    for f in range(5):
        r, s, c = (per_fold[k][f] for k in arms)
        print(f"   {f}      {covered[f]:>3}     {r:>+8.4f}{s:>+9.4f}{c:>+9.4f}   {s-c:>+9.4f}  {s-r:>+9.4f}")

    rng = np.random.default_rng(20260912)

    def boot(d: np.ndarray) -> tuple[float, float]:
        draws = np.array([np.mean(rng.choice(d, len(d), replace=True)) for _ in range(a.n_boot)])
        return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    sc = np.array(per_fold["swap"]) - np.array(per_fold["ctrl"])
    sr = np.array(per_fold["swap"]) - np.array(per_fold["ref"])
    lo1, hi1 = boot(sc)
    lo2, hi2 = boot(sr)
    print(f"\n  mean ref {np.mean(per_fold['ref']):+.4f}   swap {np.mean(per_fold['swap']):+.4f}"
          f"   ctrl {np.mean(per_fold['ctrl']):+.4f}")
    print(f"  SWAP MINUS CTRL {sc.mean():+.4f} [{lo1:+.4f}, {hi1:+.4f}], {(sc > 0).sum()}/5 folds")
    print(f"  swap minus ref  {sr.mean():+.4f} [{lo2:+.4f}, {hi2:+.4f}], {(sr > 0).sum()}/5 folds")

    OUT.write_text(json.dumps({
        "what": "deployed model, microglia row replaced by ante-mortem monocyte expression",
        "n_donors_swapped_per_fold": covered,
        "per_fold_spearman": per_fold,
        "swap_minus_ctrl": {"mean": float(sc.mean()), "interval": [lo1, hi1],
                            "folds_positive": int((sc > 0).sum())},
        "swap_minus_ref": {"mean": float(sr.mean()), "interval": [lo2, hi2],
                           "folds_positive": int((sr > 0).sum())},
        "note": "folds resampled with replacement; five folds are the independent unit",
    }, indent=2) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
