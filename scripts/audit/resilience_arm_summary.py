"""One artifact for the cognitive-resilience arm, so the manuscript can quote it.

The manuscript reports an accuracy for predicting the global cognitive composite and none for
predicting cognitive resilience, although the resilience model exists and was trained on five
seeds. Every figure the Results would need is spread across five `best_summary.json` files per
seed plus `nested_variant_summary.json`, and two of them are means over means with no stored key.
This computes them once, into one file, so each traces.

ARM. `copath_all` is the manuscript's own resilience target, checked against the Methods: seven
continuous pathology axes, two binarised sparse axes and six missingness indicators, fifteen
columns. The other residual variants residualise against fewer axes and are not this target.

TWO ESTIMATORS, BOTH REPORTED, because they answer different questions and the project's standing
rule is to name each. The oracle-epoch figure stops at the epoch scoring best on the fold being
scored. The nested figure chooses the epoch on an inner split and scores the untouched fold, which
is what a donor outside the study would receive.

ABLATION. The residual arm only. `run_occlusion.py` recomputes a TabPFN-only base while this arm
deploys a TabPFN plus RandomForest stack, so the base and composite arms of those files are not
this arm's and are never read here.
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
ARM = ROOT / "outputs/canonical/cogn_residual/copath_all"
ABL = ROOT / "outputs/canonical/interpretability/whole_model/occlusion_resilience"
NESTED = ROOT / "outputs/canonical/cogn_residual/nested_variant_summary.json"
MOD = ROOT / "outputs/canonical/interpretability/moderation_consensus_vs_abundance.json"
OUT = ROOT / "outputs/canonical/interpretability/resilience_arm_summary.json"

SEEDS = [42, 21, 67, 426, 2000]
LEAD = "Splatter"          # the taxonomy label; the manuscript names it by what its row expresses


def oracle_per_seed() -> dict[str, float]:
    out = {}
    for s in SEEDS:
        folds = []
        for f in range(5):
            p = ARM / f"p5_seed{s}/fold{f}/best_summary.json"
            folds.append(json.loads(p.read_text())["ckpt_filename_r2"])
        assert len(folds) == 5, f"seed {s} is not a complete five-fold run"
        out[str(s)] = sum(folds) / len(folds)
    return out


def main() -> None:
    nested = json.loads(NESTED.read_text())
    ca = next(v for k, v in _walk(nested) if k.endswith("copath_all"))
    assert ca["n_folds"] == 5

    oracle = oracle_per_seed()
    oracle_mean = sum(oracle.values()) / len(oracle)

    mod = json.loads(MOD.read_text())["per_cell_type"]
    present = set(mod)
    vecs = {}
    for s in SEEDS:
        d = json.loads((ABL / f"p5_seed{s}/occlusion_per_ct_importance.json").read_text())
        vecs[s] = dict(zip(d["cell_types"], d["per_ct_importance"]["residual"]))
    shared = sorted(present & set.intersection(*[set(v) for v in vecs.values()]))
    assert len(shared) == 16, f"expected the 16 present cell types, got {len(shared)}"

    ranks = {ct: [] for ct in shared}
    for s in SEEDS:
        for r, ct in enumerate(sorted(shared, key=lambda k: -vecs[s][k]), 1):
            ranks[ct].append(r)

    cells = [mod[k]["median_cells"] for k in shared]
    coupling = {str(s): float(spearmanr([vecs[s][k] for k in shared], cells).statistic)
                for s in SEEDS}

    result = {
        "arm": "copath_all, the manuscript's fifteen-column cognitive-resilience target",
        "n_seeds": len(SEEDS),
        "seeds": SEEDS,
        "accuracy": {
            "oracle_per_seed": oracle,
            "oracle_fold_mean": oracle_mean,
            "oracle_seed_spread": max(oracle.values()) - min(oracle.values()),
            "nested_mean": ca["nested_mean"],
            "nested_n_seeds": 2,
            "base_mean": ca["base_mean"],
            "margin": ca["margin"],
            "paired_t_p": ca["paired_t_p"],
            "folds_positive": ca["folds_positive"],
            "mean_inflation": ca["mean_inflation"],
        },
        "ablation": {
            "arm": "residual",
            "ranks_by_cell_type": ranks,
            "lead_ranks": ranks[LEAD],
            "lead_top3_of_5": sum(1 for r in ranks[LEAD] if r <= 3),
            "lead_first_of_5": sum(1 for r in ranks[LEAD] if r == 1),
            "abundance_coupling_per_seed": coupling,
            "abundance_coupling_min": min(coupling.values()),
            "abundance_coupling_max": max(coupling.values()),
        },
        "reading": (
            "Resilience is predictable from expression above chance, at a lower accuracy than the "
            "cognitive composite. That is arithmetic before it is biology: the residual is built "
            "by removing the variance the pathology terms explain. The encoder shows no detectable "
            "gain over its own tabular base, which is the same result the cognition arm gives."
        ),
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")

    a, b = result["accuracy"], result["ablation"]
    print(f"oracle fold-mean, {len(SEEDS)} seeds   {a['oracle_fold_mean']:.4f}"
          f"   (spread {a['oracle_seed_spread']:.4f})")
    print(f"nested deployable, 2 seeds        {a['nested_mean']:.4f}")
    print(f"its own tabular base              {a['base_mean']:.4f}")
    print(f"margin                            {a['margin']:+.4f}   p {a['paired_t_p']:.4f}"
          f"   folds positive {a['folds_positive']} of 5")
    print(f"selection premium                 {a['mean_inflation']:.4f}")
    print(f"lead ranks across seeds           {b['lead_ranks']}"
          f"   top-3 {b['lead_top3_of_5']}/5, first {b['lead_first_of_5']}/5")
    print(f"abundance coupling                {b['abundance_coupling_min']:+.4f}"
          f" to {b['abundance_coupling_max']:+.4f}")
    print(f"wrote {OUT}")


def _walk(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield f"{pre}{k}", v
            yield from _walk(v, f"{pre}{k}.")


if __name__ == "__main__":
    main()
