"""Pairwise contrasts between the five cognitive domains, which nothing wrote.

WHY THIS EXISTS. The Results say one of the ten comparisons between domains survived correction
and two more pointed the same way, and no artifact held the differences, their corrected p or
their effect size. The five domain arms persist only their per-fold accuracy, so the comparison
was computed in a session and thrown away, leaving a claim no gate could check.

WHAT IT COMPUTES. Every unordered pair of the five domains, paired by fold, with a paired t on
the five folds, Cohen's dz, and Benjamini-Hochberg across all ten pairs.

RUN: .venv/bin/python scripts/audit/domain_pairwise_contrasts.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/cogn_residual/domain_pairwise_contrasts.json"
DOMAIN = {"cogn_ep_lv": "episodic memory", "cogn_wo_lv": "working memory",
          "cogn_se_lv": "semantic memory", "cogn_ps_lv": "perceptual speed",
          "cogn_po_lv": "visuospatial ability"}


def bh(p: list[float]) -> list[float]:
    """Benjamini-Hochberg, monotone from the largest p down, which is the standard step-up."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    m = len(p)
    q = [0.0] * m
    running = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        running = min(running, p[i] * m / (m - rank + 1))
        q[i] = running
    return q


def main() -> None:
    folds = {}
    for code in DOMAIN:
        f = (ROOT / f"outputs/canonical/cogn_residual/domain_{code}"
             / "permutation_test_n20_stacked/permutation_summary.json")
        folds[code] = np.array(json.loads(f.read_text())["canonical_per_fold_r2"], float)

    pairs = list(itertools.combinations(DOMAIN, 2))
    rows = []
    for a, b in pairs:
        d = folds[a] - folds[b]
        t = stats.ttest_rel(folds[a], folds[b])
        rows.append({
            "a": DOMAIN[a], "b": DOMAIN[b],
            "mean_r2_a": float(folds[a].mean()), "mean_r2_b": float(folds[b].mean()),
            "delta": float(d.mean()),
            "t": float(t.statistic), "p": float(t.pvalue),
            "dz": float(d.mean() / d.std(ddof=1)),
        })
    for row, q in zip(rows, bh([r["p"] for r in rows])):
        row["q_bh"] = q
        row["survives_bh_005"] = bool(q < 0.05)

    res = {
        "estimand": ("Difference in held-out accuracy between two cognitive domains, paired by "
                     "fold, over the five folds each domain arm was scored on."),
        "n_folds": int(next(iter(folds.values())).size),
        "n_pairs": len(rows),
        "correction": "Benjamini-Hochberg across all ten pairs",
        "pairs": sorted(rows, key=lambda r: (r["q_bh"], r["p"])),
        "n_surviving": sum(r["survives_bh_005"] for r in rows),
        "bounds": ("Five folds are five paired observations, so a single pair cannot reach a p "
                   "below what five folds allow and the correction is over ten tests on the "
                   "same folds, which are not independent of one another."),
    }
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"{'contrast':<46}{'delta':>9}{'dz':>8}{'p':>9}{'q':>9}")
    for r in res["pairs"]:
        print(f"{r['a'] + ' vs ' + r['b']:<46}{r['delta']:>+9.4f}{r['dz']:>8.3f}"
              f"{r['p']:>9.4f}{r['q_bh']:>9.4f}")
    print(f"\n{res['n_surviving']} of {len(rows)} survive Benjamini-Hochberg at 0.05")


if __name__ == "__main__":
    main()
