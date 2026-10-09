"""Read the blood encoder's folds and seeds into one table.

WHAT THIS ARM IS. The cross-attention encoder reading five ante-mortem assay platforms in place of
31 cell types, over the 272 donors carrying two or more platforms. Every other blood arm in this
project is a ridge, so this is the first reading of the model's own architecture on blood.

WHY SPEARMAN AND NOT R2. This arm carries no tabular base, where the deployed model is a TabPFN base
plus an encoder residual, so its R2 is uncalibrated and is not the quantity to compare against
0.4266. The rank correlation is.

RUN: .venv/bin/python scripts/resdec_mhe/resilience_ops/score_blood_encoder_arm.py --log <path>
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


def read(paths: list[Path]) -> list[tuple[int, int, dict]]:
    rows: list[tuple[int, int, dict]] = []
    for p in paths:
        for f, s, d in PAT.findall(p.read_text()):
            rows.append((int(f), int(s), ast.literal_eval(d)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, nargs="+", required=True)
    ap.add_argument("--label", default="blood encoder")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    rows = read(a.log)
    if not rows:
        raise SystemExit("no VAL_RESULTS blocks found in the logs given")

    by_seed: dict[int, list[float]] = {}
    by_seed_r2: dict[int, list[float]] = {}
    for _, s, d in rows:
        by_seed.setdefault(s, []).append(d["val/spearman_rho"])
        by_seed_r2.setdefault(s, []).append(d["val/r2"])

    print(f"{a.label}: {len(rows)} fold-seed readings over {len(by_seed)} seeds\n")
    print("  seed   mean Spearman   folds positive   mean R2")
    means = []
    for s in sorted(by_seed):
        v = np.array(by_seed[s])
        r2 = np.array(by_seed_r2[s])
        means.append(float(v.mean()))
        print(f"  {s:>5}      {v.mean():+.4f}          {(v > 0).sum()}/{len(v)}        {r2.mean():+.4f}")
    allv = np.concatenate([np.array(v) for v in by_seed.values()])
    summary = {
        "n_fold_seeds": len(rows),
        "seeds": sorted(by_seed),
        "per_seed_mean_spearman": {str(s): float(np.mean(by_seed[s])) for s in sorted(by_seed)},
        "across_seed_mean_spearman": float(np.mean(means)),
        "across_seed_sd": float(np.std(means, ddof=1)) if len(means) > 1 else None,
        "fold_seeds_positive": int((allv > 0).sum()),
        "note": "no tabular base; R2 is uncalibrated and Spearman is the comparable quantity",
    }
    print(f"\n  across-seed mean Spearman {summary['across_seed_mean_spearman']:+.4f}"
          f"   sd {summary['across_seed_sd']:.4f}"
          f"   positive in {summary['fold_seeds_positive']}/{len(allv)} fold-seeds")
    if a.out:
        # resolve() first: relative_to raises on a path that was given relative.
        out = a.out if a.out.is_absolute() else (Path.cwd() / a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n[WROTE] {out.resolve().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
