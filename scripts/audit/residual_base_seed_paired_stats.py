"""Does the stacked residual base beat TabPFN alone, paired at the (seed, fold) level?

WHY IT NEEDS REBUILDING. EXP-052 answered this across five seeds and wrote
`seed_variation_paired_stats.json`. That artifact is gone and so are the five `p5_tabpfn_base_seed*`
runs, while the five stacked runs and all three caches survived. The comparison therefore had no
artifact behind it and no way to be re-derived, which is why finding C.5 sat owed.

WHAT THIS DOES NOT DO. It reruns nothing. It reads whatever per-fold predictions are on disk for
both arms and refuses when an arm is incomplete, so it can be run against a partial rebuild and
will say so rather than combining four seeds as though they were five.

THE PAIRING IS THE POINT. Only the model-init seed differs between the arms: metadata, splits,
feature selection and all three caches are fixed, so a (seed, fold) pair differs in the residual
base and nothing else. The per-seed test is a one-sided Wilcoxon over that seed's five folds,
which cannot fall below 0.03125, and Stouffer combines the five per-seed p values.

RUN: .venv/bin/python scripts/audit/residual_base_seed_paired_stats.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
ARM = ROOT / "outputs/canonical/cogn_residual/gpath_only"
OUT = ARM / "seed_variation_paired_stats.json"
SEEDS = (42, 67, 21, 2000, 426)
N_FOLDS = 5


def fold_r2(run_dir: Path) -> list[float] | None:
    """The five per-fold R2 of one run, or None when the run is incomplete."""
    out = []
    for k in range(N_FOLDS):
        f = run_dir / f"fold{k}" / "val_predictions_best.npz"
        if not f.exists():
            return None
        out.append(float(np.load(f, allow_pickle=True)["r2"]))
    return out


def main() -> int:
    arms, missing = {}, []
    for seed in SEEDS:
        stacked = fold_r2(ARM / f"p5_seed{seed}")
        tabpfn = fold_r2(ARM / f"p5_tabpfn_base_seed{seed}")
        if stacked is None or tabpfn is None:
            missing.append((seed, stacked is None, tabpfn is None))
            continue
        arms[seed] = (stacked, tabpfn)
    if missing:
        for seed, s, t in missing:
            gone = " and ".join(n for n, m in (("stacked", s), ("tabpfn_base", t)) if m)
            print(f"  seed {seed}: {gone} incomplete")
        print(f"\n{len(missing)} of {len(SEEDS)} seeds incomplete; nothing written. Rerun the "
              f"missing arm before combining, since a Stouffer over four seeds is a different "
              f"statistic from one over five.")
        return 1

    per_seed, deltas = {}, []
    for seed, (stacked, tabpfn) in arms.items():
        d = np.array(stacked) - np.array(tabpfn)
        w = stats.wilcoxon(stacked, tabpfn, alternative="greater")
        per_seed[str(seed)] = {
            "stacked_per_fold_r2": stacked,
            "tabpfn_base_per_fold_r2": tabpfn,
            "stacked_fold_mean": float(np.mean(stacked)),
            "tabpfn_base_fold_mean": float(np.mean(tabpfn)),
            "folds_stacked_wins": int((d > 0).sum()),
            "wilcoxon_statistic": float(w.statistic),
            "p_one_sided": float(w.pvalue),
        }
        deltas.extend(d.tolist())
        print(f"  seed {seed:<5} stacked {np.mean(stacked):+.4f}  tabpfn {np.mean(tabpfn):+.4f}  "
              f"delta {d.mean():+.4f}  wins {int((d > 0).sum())}/{N_FOLDS}  p {w.pvalue:.5f}")

    ps = np.array([v["p_one_sided"] for v in per_seed.values()], float)
    z = float(np.sum(stats.norm.isf(ps)) / np.sqrt(len(ps)))
    pooled = stats.wilcoxon([a for s in arms.values() for a in s[0]],
                            [b for s in arms.values() for b in s[1]], alternative="greater")
    report = {
        "estimand": "per-fold R2 of the stacked TabPFN+RF residual base minus the TabPFN-only "
                    "base, paired at (seed, fold); only the model-init seed differs",
        "n_seeds": len(arms), "n_folds": N_FOLDS,
        "p_floor_per_seed": 1 / 2 ** N_FOLDS,
        "per_seed": per_seed,
        "delta_mean": float(np.mean(deltas)),
        "delta_sd": float(np.std(deltas, ddof=1)),
        "n_paired_wins": int(sum(d > 0 for d in deltas)),
        "n_paired": len(deltas),
        "stouffer": {"z": z, "p": float(stats.norm.sf(z)),
                     "how": "sum of per-seed one-sided z over sqrt(number of seeds)"},
        "pooled_wilcoxon": {"statistic": float(pooled.statistic),
                            "p_one_sided": float(pooled.pvalue),
                            "note": "the 25 pairs are not independent across folds within a seed, "
                                    "so this is optimistic; the Stouffer over seeds is the "
                                    "headline"},
    }
    print(f"\n  delta {report['delta_mean']:+.4f} +/- {report['delta_sd']:.4f} over "
          f"{report['n_paired']} pairs, {report['n_paired_wins']} won")
    print(f"  Stouffer Z {z:.3f}, p {report['stouffer']['p']:.6f}")
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
