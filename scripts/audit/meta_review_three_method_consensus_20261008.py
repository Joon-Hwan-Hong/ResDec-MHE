"""Consensus without the inter-quantile channel, original and covariate-adjusted.

Robust rank aggregation and Storey q exactly as run_moderation_only_consensus.build_per_gene_consensus,
over the partial-association, mediation and product-term p columns only (filled p values as stored).
Motivated by the measured understatement of the inter-quantile analytic SE against a donor bootstrap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.consensus_aggregators import rra
from src.analysis.cohort_inference.fdr import storey_q_value

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "original": ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S3_complete_gene_consensus.csv",
    "adjusted": ROOT / "outputs/canonical/meta_review_20261008/gene_covariates/per_gene_consensus_adjusted.csv",
}
METHODS = ["p_gcm_independence", "p_formal_mediation", "p_interaction_term_de"]
OUT = ROOT / "outputs/canonical/meta_review_20261008/gene_covariates/three_method_consensus"
DISPLAYED = [("SHISA6", "MGE interneuron"), ("GRM8", "CGE interneuron"), ("HES4", "Deep-layer corticothalamic and 6b")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, summary = {}, {"methods": METHODS, "inputs": {}}
    for name, path in SOURCES.items():
        tab = pd.read_csv(path, usecols=["cell_type", "gene", "rra_q_storey"] + METHODS)
        q = storey_q_value(rra(tab[METHODS].to_numpy(float)))
        out = tab[["cell_type", "gene"]].assign(rra3_q_storey=q, rra4_q_storey=tab["rra_q_storey"])
        out.to_csv(OUT / f"three_method_consensus_{name}.csv", index=False)
        frames[name] = out
        summary["inputs"][name] = {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        summary[f"n_consensus_{name}"] = int((q < 0.10).sum())
        summary[f"per_population_{name}"] = out[out.rra3_q_storey < 0.10].cell_type.value_counts().to_dict()
        summary[f"displayed_{name}"] = {f"{g}/{c}": float(out[(out.gene == g) & (out.cell_type == c)].rra3_q_storey.iloc[0])
                                        for g, c in DISPLAYED}
    a = set(map(tuple, frames["original"].loc[frames["original"].rra3_q_storey < 0.10, ["cell_type", "gene"]].to_numpy()))
    b = set(map(tuple, frames["adjusted"].loc[frames["adjusted"].rra3_q_storey < 0.10, ["cell_type", "gene"]].to_numpy()))
    f4 = set(map(tuple, frames["original"].loc[frames["original"].rra4_q_storey < 0.10, ["cell_type", "gene"]].to_numpy()))
    summary.update(overlap_original_adjusted=len(a & b), overlap_with_four_method_original=len(a & f4))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
