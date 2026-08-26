"""All FOUR per-cell-type reductions under all three instruments, not the three EXP-125 ran.

THE MISSING ROW. EXP-103's recommendation was explicit: "replace the unbounded per-CT sum
with a bounded reduction (top-K mean, the convention the project's own P6 gradient estimand
already uses)". That reduction EXISTS. `run_counterfactuals.py:_per_ct_topk_mean` computes
the mean of the k largest |x_cf - x_init| within each cell-type block, k the same for every
cell type so block magnitude cannot enter through the term count, and it is emitted into
every counterfactuals_fold*.json beside the unbounded sum. EXP-125 then compared the sum
against Gini and median/max and never scored the one the recommendation named.

So the decision has been posed over three options when there are four, and the fourth is the
one the project already argued for and already built.

THREE INSTRUMENTS, because any one alone misleads:
  1. abundance confound   mean |rho| against each SEA-AD region's own per-cell-type
                          abundance. This is EXP-103's and EXP-125's instrument, the one
                          that parked the sweep. Lower is better ONLY if 2 also passes.
  2. identifiability      implied true between-CT variance from the n=20 subject spread.
                          A near-constant score vector is uncorrelated with everything,
                          so a low (1) is what pure noise produces.
  3. what it RANKS        the five moderation-substrate cell types' positions of 31. A
                          reduction that cannot speak about them cannot arbitrate the
                          paper's crux, whichever way it ranks them.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
WM = ROOT / "outputs/canonical/interpretability/whole_model"
PERT = WM / "counterfactuals/rosmap_topk/counterfactual_perturbations_fold0.npz"
DEPLOYED = WM / "counterfactuals/rosmap/counterfactuals_fold0.json"
PROFILE = WM / "data_profile_transport/data_profile_transport.json"

N_CT, N_GENES = 31, 4785

SUBSTRATE = [
    "Deep-layer intratelencephalic",
    "MGE interneuron",
    "Deep-layer corticothalamic and 6b",
    "Upper-layer intratelencephalic",
    "CGE interneuron",
]


def _per_subject(delta: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """``[n_subj, 31]`` scores per reduction, kept PRE-subject-average.

    The subject axis is the replicate dimension the identifiability instrument needs, so
    averaging it away first (as the producers do) makes the estimation error unmeasurable.
    """
    d = np.abs(delta.reshape(delta.shape[0], N_CT, N_GENES))
    s = np.sort(d, axis=-1)
    n = s.shape[-1]
    idx = np.arange(1, n + 1)
    gini = (2.0 * (s * idx).sum(axis=-1)) / (n * np.clip(s.sum(axis=-1), 1e-30, None)) - (n + 1) / n
    # `_per_ct_topk_mean` verbatim: mean of the k LARGEST per block, so `s` sorted ascending
    # means the last k columns. Same k for every cell type, which is the whole point.
    topk_mean = s[..., -k:].mean(axis=-1)
    return {
        "deployed SUM|d|": d.sum(axis=-1),
        f"TOPK MEAN (k={k})": topk_mean,
        "GINI within block": gini,
        "MEDIAN / MAX": np.median(d, axis=-1) / np.clip(d.max(axis=-1), 1e-30, None),
    }


def main() -> None:
    with np.load(PERT, allow_pickle=True) as z:
        delta = np.asarray(z["delta"], dtype=np.float64)
        k = int(z["per_ct_top_k"])
    cts = json.loads(DEPLOYED.read_text())["cell_types"]
    prof_doc = json.loads(PROFILE.read_text())
    prof = prof_doc["results"]["cell_abundance"]["region_profiles"]
    regions = prof_doc["regions"]

    n_subj = delta.shape[0]
    reds = _per_subject(delta, k)
    print(f"  n = {n_subj} SUBJECTS, {len(cts)} CELL TYPES, {N_GENES} genes/block, "
          f"k read from the artifact = {k}, {len(regions)} SEA-AD regions\n")

    # ANCHOR: the topk_mean computed here must reproduce the value the PRODUCER wrote into
    # the deployed json, or this is scoring a reimplementation rather than the real field
    # (the D373 failure exactly). Compared as a RANKING and as values.
    dep = json.loads(DEPLOYED.read_text())["results"]
    if dep and "per_ct_topk_mean" in dep[0]:
        prod = np.array([r["per_ct_topk_mean"] for r in dep], dtype=float).mean(axis=0)
        mine = reds[f"TOPK MEAN (k={k})"].mean(axis=0)
        print(f"  ANCHOR vs the producer's own per_ct_topk_mean field: "
              f"rho = {spearmanr(prod, mine).statistic:+.6f}, "
              f"max|diff| = {np.abs(prod - mine).max():.3e}\n")
    else:
        print("  ANCHOR UNAVAILABLE: deployed json carries no per_ct_topk_mean field "
              "(it predates the bounded companion). Scores below are this file's own "
              "computation, matching the producer's definition but not anchored to it.\n")

    hdr = (f"{'reduction':<20}{'meanAbsRho':>12}{'sprd/err':>10}{'impliedVar':>13}"
           f"{'pairs/465':>11}   substrate ranks of 31")
    print(hdr)
    for name, per_subj in reds.items():
        mean_ct = per_subj.mean(axis=0)
        se_ct = per_subj.std(axis=0, ddof=1) / np.sqrt(n_subj)

        rhos = [spearmanr(mean_ct, [prof[r][c] for c in cts]).statistic for r in regions]
        mean_abs_rho = float(np.mean(np.abs(rhos)))

        between_var = float(mean_ct.var(ddof=1))
        implied = between_var - float((se_ct ** 2).mean())
        diff = mean_ct[:, None] - mean_ct[None, :]
        pooled = np.sqrt(se_ct[:, None] ** 2 + se_ct[None, :] ** 2)
        n_pairs = int((np.abs(diff) > 1.96 * pooled)[np.triu_indices(N_CT, k=1)].sum())

        order = list(np.argsort(-mean_ct))
        ranks = [order.index(cts.index(c)) + 1 for c in SUBSTRATE]
        print(f"{name:<20}{mean_abs_rho:>12.4f}"
              f"{np.sqrt(between_var) / se_ct.mean():>10.3f}{implied:>13.3e}{n_pairs:>11}"
              f"   {', '.join(f'{r}' for r in ranks)}")

    print(f"\n  substrate order in the columns above: {', '.join(SUBSTRATE)}")
    print("  meanAbsRho: EXP-103 parked the sweep at 0.8194 for the deployed reduction.")
    print("  impliedVar > 0 => a real between-cell-type ordering exists (n=20 subjects).")


if __name__ == "__main__":
    main()
