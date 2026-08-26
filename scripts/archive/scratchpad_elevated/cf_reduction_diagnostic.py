"""Is the counterfactual per-cell-type confound a property of the SUM reduction?

The deployed per-cell-type score is ``sum_g |x_cf - x_init|`` within a cell type. It
correlates with mean expression at Spearman -0.84, and the observed top-5 is five rare
cell types. Two candidate explanations, which the SUM cannot separate:

  A. THE REDUCTION. A sum over ~4785 genes inherits the magnitude of what it sums, and a
     low-expression cell type contributes many small non-zero deltas that add up.
  B. THE SEARCH. The Wachter L2 penalty leaves near-zero coordinates unconstrained, so
     the optimizer genuinely moves low-expression cell types further.

These make OPPOSITE predictions about where the LARGEST INDIVIDUAL perturbations live.
Under A the biggest single |delta| values sit in ABUNDANT cell types (which have the
large values to move) while the sum still ranks rare ones first. Under B they sit in the
same rare cell types the sum ranks first.

The producer already writes the top-50 features per subject with a flat ``feature_idx``
into the (n_ct, n_gene) PFC slice, so this separates without a re-run.

Also measured here, because the same artifact answers it: what fraction of the largest
perturbations start from exactly zero, and what fraction are driven NEGATIVE. Negative
values are off the non-negative log1p manifold the encoder was trained on, so a search
that spends its budget there is exploiting coordinates the data cannot occupy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CF = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals"
PRECOMP = ROOT / "data/precomputed"


def load_arm(kind: str) -> dict:
    d = CF / "rosmap" if kind == "none" else CF / f"rosmap_shuffle_{kind}"
    return json.loads((d / "counterfactuals_fold0.json").read_text())


def per_ct_sum(summary: dict) -> np.ndarray:
    """Mean over subjects of the deployed per-cell-type sum."""
    v = np.array([r["per_ct_abs_delta"] for r in summary["results"]], dtype=np.float64)
    return v.mean(axis=0)


def topk_decomposed(summary: dict, n_gene: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell-type COUNT and MEAN |delta| over the pooled top-50-per-subject entries.

    The count is the bounded view the sum lacks: how often a cell type owns one of the
    largest single perturbations, with no dependence on how many genes it has.
    """
    n_ct = summary["n_cell_types"]
    counts = np.zeros(n_ct, dtype=np.int64)
    totals = np.zeros(n_ct, dtype=np.float64)
    for r in summary["results"]:
        for e in r["top_k_features"]:
            ct = e["feature_idx"] // n_gene
            counts[ct] += 1
            totals[ct] += abs(e["abs_delta"])
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)
    return counts, means


def manifold_stats(summary: dict) -> dict:
    x_init, x_cf = [], []
    for r in summary["results"]:
        for e in r["top_k_features"]:
            x_init.append(e["x_init"])
            x_cf.append(e["x_cf"])
    x_init = np.array(x_init, dtype=np.float64)
    x_cf = np.array(x_cf, dtype=np.float64)
    return {
        "n_top_features": int(x_init.size),
        "frac_x_init_exactly_zero": float((x_init == 0.0).mean()),
        "frac_x_cf_negative": float((x_cf < 0.0).mean()),
        "frac_zero_start_and_negative_end": float(((x_init == 0.0) & (x_cf < 0.0)).mean()),
        "median_x_init": float(np.median(x_init)),
    }


def mean_expression_per_ct(subject_ids: list[str], n_ct: int) -> np.ndarray:
    """Mean pseudobulk value per cell type over the counterfactual's own donors."""
    acc = np.zeros(n_ct, dtype=np.float64)
    n = 0
    for sid in subject_ids:
        path = PRECOMP / f"{sid}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        obj = torch.load(path, map_location="cpu", weights_only=False)
        pb = obj["pseudobulk"] if isinstance(obj, dict) else obj
        pb = np.asarray(pb, dtype=np.float64).reshape(n_ct, -1)
        acc += pb.mean(axis=1)
        n += 1
    return acc / n


def main() -> int:
    obs = load_arm("none")
    n_gene = obs["pfc_shape"][-1]
    n_ct = obs["n_cell_types"]
    cell_types = obs["cell_types"]
    sids = [r["subject_id"] for r in obs["results"]]

    sums = per_ct_sum(obs)
    counts, topk_mean = topk_decomposed(obs, n_gene)
    expr = mean_expression_per_ct(sids, n_ct)

    print(f"n_donors={len(sids)}  n_ct={n_ct}  n_gene={n_gene}")
    print()
    print("=== THE DEPLOYED SUM, re-derived ===")
    rho, p = spearmanr(sums, expr)
    print(f"Spearman(per-CT SUM, mean expression) = {rho:+.4f}  p={p:.3g}  n={n_ct}")

    print()
    print("=== THE BOUNDED VIEW: where the LARGEST single perturbations live ===")
    covered = counts > 0
    print(f"cell types owning at least one top-50 feature: {covered.sum()} of {n_ct}")
    rho_c, p_c = spearmanr(counts, expr)
    print(f"Spearman(top-50 COUNT, mean expression) = {rho_c:+.4f}  p={p_c:.3g}  n={n_ct}")
    if covered.sum() >= 4:
        rho_m, p_m = spearmanr(topk_mean[covered], expr[covered])
        print(
            f"Spearman(top-50 MEAN |delta|, mean expression) = {rho_m:+.4f}  "
            f"p={p_m:.3g}  n={int(covered.sum())}  (covered cell types only)"
        )
    rho_sc, p_sc = spearmanr(sums, counts)
    print(f"Spearman(SUM, top-50 COUNT) = {rho_sc:+.4f}  p={p_sc:.3g}  n={n_ct}")

    print()
    print("=== TOP-5 BY EACH READOUT ===")
    for name, vec in (("SUM", sums), ("top-50 COUNT", counts.astype(float))):
        order = np.argsort(-vec)[:5]
        print(f"{name:>13}: " + ", ".join(f"{cell_types[i]} ({vec[i]:.4g})" for i in order))
    order = np.argsort(-expr)[:5]
    print("  mean expr: " + ", ".join(f"{cell_types[i]} ({expr[i]:.4g})" for i in order))

    print()
    print("=== IS THE SEARCH EXPLOITING ZERO / OFF-MANIFOLD COORDINATES? ===")
    for k, v in manifold_stats(obs).items():
        print(f"  {k}: {v}")

    out = {
        "n_donors": len(sids),
        "n_cell_types": n_ct,
        "n_genes": n_gene,
        "cell_types": cell_types,
        "per_ct_sum": sums.tolist(),
        "top50_count": counts.tolist(),
        "top50_mean_abs_delta": [None if np.isnan(x) else float(x) for x in topk_mean],
        "mean_expression": expr.tolist(),
        "spearman": {
            "sum_vs_expression": [float(rho), float(p)],
            "top50count_vs_expression": [float(rho_c), float(p_c)],
            "sum_vs_top50count": [float(rho_sc), float(p_sc)],
        },
        "manifold": manifold_stats(obs),
    }
    dest = Path(__file__).resolve().parent / "cf_reduction_diagnostic.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
