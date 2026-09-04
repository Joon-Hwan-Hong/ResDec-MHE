"""Paired tests behind the cohort-size claim, which nothing wrote.

WHY THIS EXISTS. The manuscript claimed the full cohort beat every smaller subsample in all five
folds at every size, at the smallest paired p five folds can give. Both files that claim named,
`k5_paired_stats.json` and `learning_curve_paired_stats.json`, were never written by anything,
so the claim had no artifact and no gate could see that the live curves disagree with it. Three
scripts also read those files and fail: the variants learning-curve figure, the supplementary
table 4 builder, and the post-chain figure builder.

WHAT IT COMPUTES. For each subsample size, the per-fold accuracy against the full-cohort anchor,
paired by fold, one-sided Wilcoxon. Two pairings are reported because the choice changes the
answer and the manuscript must name which it quotes: the cross-seed mean per fold, which is what
the figure draws, and the single anchor seed alone.

RUN: .venv/bin/python scripts/audit/learning_curve_paired_stats.py
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/canonical/learning_curve_k5/learning_curve_results.json"
OUT = ROOT / "outputs/canonical/learning_curve_k5/k5_paired_stats.json"
ANCHOR_N = 516


def main() -> None:
    lc = json.loads(SRC.read_text())
    anchor = [r for r in lc if int(r["N"]) == ANCHOR_N]
    if len(anchor) != 1:
        raise SystemExit(f"expected one anchor at N={ANCHOR_N}, found {len(anchor)}")
    canon = np.array(anchor[0]["per_fold_r2"], float)
    anchor_seed = anchor[0]["rng_seed"]

    by: dict[int, list] = collections.defaultdict(list)
    for r in lc:
        if int(r["N"]) != ANCHOR_N:
            by[int(r["N"])].append((r["rng_seed"], np.array(r["per_fold_r2"], float)))

    res = {
        "estimand": ("Per-fold accuracy of a subsampled training cohort against the full cohort, "
                     "paired by fold and tested one-sided. The pairing is reported two ways "
                     "because it changes the answer."),
        "anchor": {"N": ANCHOR_N, "seed": anchor_seed, "per_fold_r2": canon.tolist(),
                   "mean_r2": float(canon.mean())},
        "n_folds": int(canon.size),
        "p_floor": float(2.0 ** -int(canon.size)),
        # The sizes as VALUES, not only as keys, so a size quoted in the prose traces here.
        "sizes": sorted(by),
        "by_size": {},
        "pairwise_between_sizes": {},
    }
    for N in sorted(by):
        arrs = np.vstack([a for _, a in by[N]])
        mean_fold = arrs.mean(axis=0)
        entry = {"n_seeds": len(by[N]), "seeds": sorted(s for s, _ in by[N])}
        for label, vec in (("cross_seed_mean_per_fold", mean_fold),
                           ("anchor_seed_only",
                            next((a for s, a in by[N] if s == anchor_seed), None))):
            if vec is None:
                entry[label] = None
                continue
            w = stats.wilcoxon(vec, canon, alternative="less")
            entry[label] = {
                "per_fold_r2": np.asarray(vec).tolist(),
                "mean_r2": float(np.mean(vec)),
                "folds_the_full_cohort_wins": int((canon > vec).sum()),
                "wilcoxon_statistic": float(w.statistic),
                "p_one_sided": float(w.pvalue),
            }
        res["by_size"][str(N)] = entry

    sizes = sorted(by)
    for i, a in enumerate(sizes):
        for b in sizes[i + 1:]:
            va = np.concatenate([v for _, v in sorted(by[a])])
            vb = np.concatenate([v for _, v in sorted(by[b])])
            w = stats.wilcoxon(va, vb)
            res["pairwise_between_sizes"][f"{a}_vs_{b}"] = {
                "n_pairs": int(va.size), "wilcoxon_statistic": float(w.statistic),
                "p_two_sided": float(w.pvalue)}

    res["bounds"] = (
        "Five folds cannot give a one-sided p below 1/32, so a size that wins all five reports "
        "the floor. The cross-seed pairing averages five seeds per fold before the test and is "
        "what the learning-curve figure draws; the anchor-seed pairing compares one run against "
        "one run and is noisier. Quoting one and drawing the other would be a mismatch.")
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for N, e in res["by_size"].items():
        c, s = e["cross_seed_mean_per_fold"], e["anchor_seed_only"]
        print(f"  N={N:>4}  cross-seed {c['folds_the_full_cohort_wins']}/5 p {c['p_one_sided']:.5f}"
              f"   anchor-seed {s['folds_the_full_cohort_wins']}/5 p {s['p_one_sided']:.5f}")
    ps = [v["p_two_sided"] for v in res["pairwise_between_sizes"].values()]
    print(f"  pairwise between sizes: {len(ps)} comparisons, p {min(ps):.2e} to {max(ps):.4f}")


if __name__ == "__main__":
    main()
