"""Pair the blood encoder against its own permutation null, by fold and by seed.

WHY PAIRED. Two means read against each other is the comparison this project has recorded going
wrong: the arm and its null share folds, and folds differ in difficulty by more than the effect
being discussed. Fold 0's TabPFN base on this data reads Pearson +0.5580 where fold 3 reads +0.1672.
Differencing inside a fold removes that.

THE STATISTIC is the mean over fold-seeds of (arm minus null), with a bootstrap that resamples FOLDS
with replacement, because five folds and not twenty fold-seeds are the independent unit: the same
five val sets are reused by every seed.

RUN: .venv/bin/python scripts/resdec_mhe/resilience_ops/blood_encoder_vs_null.py \
        --arm <log> --null <log> --label <text>
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAT = re.compile(r"=== fold (\d) seed (\d+).*?VAL_RESULTS: \[(\{.*?\})\]", re.S)


def read(path: Path) -> dict[tuple[int, int], float]:
    return {(int(f), int(s)): ast.literal_eval(d)["val/spearman_rho"]
            for f, s, d in PAT.findall(path.read_text())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", type=Path, nargs="+", required=True)
    ap.add_argument("--null", type=Path, nargs="+", required=True)
    ap.add_argument("--label", default="blood encoder")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    arm: dict[tuple[int, int], float] = {}
    for p in a.arm:
        arm.update(read(p))
    nul: dict[tuple[int, int], float] = {}
    for p in a.null:
        nul.update(read(p))
    keys = sorted(set(arm) & set(nul))
    if not keys:
        raise SystemExit("no (fold, seed) pair appears in both logs")

    by_fold: dict[int, list[float]] = {}
    for f, s in keys:
        by_fold.setdefault(f, []).append(arm[(f, s)] - nul[(f, s)])
    folds = sorted(by_fold)
    per_fold_mean = np.array([np.mean(by_fold[f]) for f in folds])

    rng = np.random.default_rng(20260912)
    draws = np.array([np.mean(rng.choice(per_fold_mean, size=len(folds), replace=True))
                      for _ in range(a.n_boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    d = float(per_fold_mean.mean())

    print(f"{a.label}: {len(keys)} paired fold-seeds over {len(folds)} folds\n")
    print("  fold   arm-minus-null (mean over seeds)")
    for f, v in zip(folds, per_fold_mean):
        print(f"  {f:>4}        {v:+.4f}")
    print(f"\n  arm mean   {np.mean([arm[k] for k in keys]):+.4f}")
    print(f"  null mean  {np.mean([nul[k] for k in keys]):+.4f}")
    print(f"  PAIRED DIFFERENCE {d:+.4f}, interval [{lo:+.4f}, {hi:+.4f}] over {len(folds)} folds")
    print(f"  folds where the arm beats its null: {(per_fold_mean > 0).sum()}/{len(folds)}")
    summary = {"label": a.label, "n_paired_fold_seeds": len(keys), "n_folds": len(folds),
               "arm_mean": float(np.mean([arm[k] for k in keys])),
               "null_mean": float(np.mean([nul[k] for k in keys])),
               "paired_difference": d, "interval": [float(lo), float(hi)],
               "per_fold_difference": {str(f): float(v) for f, v in zip(folds, per_fold_mean)},
               "folds_arm_above_null": int((per_fold_mean > 0).sum()),
               "bootstrap": "folds resampled with replacement; five folds are the independent unit"}
    if a.out:
        out = a.out if a.out.is_absolute() else (Path.cwd() / a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n[WROTE] {out.resolve().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
