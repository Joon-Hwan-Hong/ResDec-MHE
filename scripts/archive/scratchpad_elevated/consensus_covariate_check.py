"""Does the 11-method consensus track the same data covariates the counterfactual did?

EXP-086 showed the counterfactual per-cell-type score is a sparsity readout (Spearman
+0.8622 with a cell type's exact-zero fraction, -0.8396 with mean expression). MASTER-INFO
line 3914 registers the same question for the CONSENSUS and marks it "testable and
untested": three of its top four cell types are a heterogeneous catch-all or
low-abundance populations.

This runs that test on artifacts already on disk. Per method, and for the consensus
vote count, correlate the per-cell-type ranking against three covariates computed from
the raw ROSMAP pseudobulk: mean expression, exact-zero fraction, and total expression.

DIRECTION MATTERS AND IS EASY TO INVERT. In `ranks`, 1 is the most important cell type,
so a POSITIVE rho against mean expression means low-expression cell types rank as MORE
important, which is the same sign the counterfactual showed. `top5_counts` runs the other
way (larger is more important), so its sign flips. Both are printed with the convention
stated inline rather than left to the reader.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "outputs/canonical/interpretability/figures/consensus_heatmap/consensus_heatmap_data.json"
PRECOMP = ROOT / "data/precomputed"
N_DONORS = 120  # deterministic prefix; the covariates are cohort-level and stable


def covariates(cell_types: list[str]) -> dict[str, np.ndarray]:
    n_ct = len(cell_types)
    mean_acc = np.zeros(n_ct)
    zero_acc = np.zeros(n_ct)
    total_acc = np.zeros(n_ct)
    used = 0
    for path in sorted(PRECOMP.glob("*.pt"))[:N_DONORS]:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        pb = obj["pseudobulk"] if isinstance(obj, dict) else obj
        pb = np.asarray(pb, dtype=np.float64).reshape(n_ct, -1)
        mean_acc += pb.mean(axis=1)
        zero_acc += (pb == 0).mean(axis=1)
        total_acc += pb.sum(axis=1)
        used += 1
    if used == 0:
        raise FileNotFoundError(f"no .pt files under {PRECOMP}")
    print(f"covariates over {used} donors")
    return {
        "mean expression": mean_acc / used,
        "exact-zero fraction": zero_acc / used,
        "total expression": total_acc / used,
    }


def main() -> int:
    d = json.loads(HEAT.read_text())
    # The heatmap artifact carries ONLY the cell types that received a vote (10 of 31),
    # so the canonical 31-cell-type order is taken from a producer summary instead. A
    # cell type absent from the artifact received zero votes, which is a real value here
    # and not a missing one: 21 of 31 cell types are never top-5 for any method.
    cf = json.loads(
        (ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals/"
                "rosmap/counterfactuals_fold0.json").read_text()
    )
    cts = cf["cell_types"]
    voting = d["rank_consensus_methods"]
    cov = covariates(cts)

    print(f"\nn_cell_types = {len(cts)}   voting methods = {len(voting)}   "
          f"displayed = {len(d['methods'])}")

    per_method = {"NOT COMPUTED": "the heatmap artifact carries ranks for the 10 voted "
                  "cell types only, so a per-method rank correlation over all 31 needs "
                  "the per-method ranking files, not this artifact"}

    print("\n=== CONSENSUS VOTE COUNT: larger = more important, so the sign FLIPS ===")
    tc = d["top5_counts"]
    counts = np.array([tc.get(ct, 0) for ct in cts], dtype=float)
    consensus = {}
    for k, v in cov.items():
        rho, p = spearmanr(counts, v)
        consensus[k] = (float(rho), float(p))
        print(f"  Spearman(top5_count, {k:<22}) = {rho:+.4f}  p={p:.3g}  n={len(cts)}")

    print("\n=== FOR SCALE, the counterfactual measured in EXP-086 ===")
    print("  per-CT SUM vs mean expression      = -0.8396")
    print("  per-CT SUM vs exact-zero fraction  = +0.8622")

    out = {
        "n_cell_types": len(cts),
        "n_donors_for_covariates": N_DONORS,
        "voting_methods": voting,
        "per_method_rank_vs_covariate": per_method,
        "consensus_top5count_vs_covariate": consensus,
        "covariates": {k: v.tolist() for k, v in cov.items()},
        "cell_types": cts,
    }
    dest = Path(__file__).resolve().parent / "consensus_covariate_check.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
