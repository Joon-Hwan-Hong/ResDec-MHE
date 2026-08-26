"""Does a BOUNDED per-cell-type counterfactual score escape the abundance confound? (#429 -> #413)

The deployed CF per-CT score is an unbounded SUM over ~4785 genes, so it inherits the
magnitude it sums: Spearman -0.8396 against ROSMAP mean expression (EXP-086) and -0.8194
against SEA-AD cell count (EXP-103). That second number is why the SEA-AD CF sweep was
resequenced: "the pattern transports" is implied by rare cell types being rare in both
cohorts, so a 90 GPU-hour sweep could not separate transported biology from a transported
artifact.

`per_ct_topk_mean` averages a FIXED number of genes per cell type instead, so block
magnitude cannot enter through the term count. **This measures whether that actually
lowers the abundance correlation.** The answer decides whether #413 is worth the hours.

Also verifies the perturbation sidecar landed, which is what makes any FUTURE reduction
free rather than another 4.5-hour search.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARM = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals/rosmap_topk"
DEPLOYED = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals/rosmap"
SEAAD = ROOT / "outputs/replication/seaad/pseudobulk"


def per_ct(d, field):
    return np.asarray([r[field] for r in d["results"]], float).mean(0)


def main() -> int:
    f = ARM / "counterfactuals_fold0.json"
    if not f.exists():
        print(f"arm not written yet: {f}")
        return 1
    d = json.load(f.open())
    ct = np.asarray(d["cell_types"])

    print(f"k behind the bounded score: {d.get('per_ct_top_k')}")
    npz = ARM / "counterfactual_perturbations_fold0.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=True)
        print(f"SIDECAR PRESENT: {npz.name}  delta{z['delta'].shape} {z['delta'].dtype}  "
              f"{npz.stat().st_size/1e6:.1f} MB  -> any future reduction is free")
    else:
        print("SIDECAR MISSING: a future reduction would cost another search")

    if "per_ct_topk_mean" not in d["results"][0]:
        print("bounded score ABSENT from the records")
        return 1
    summ = per_ct(d, "per_ct_abs_delta")
    topk = per_ct(d, "per_ct_topk_mean")

    print("\n=== fidelity: does this arm reproduce the deployed unbounded score? ===")
    dep = json.load((DEPLOYED / "counterfactuals_fold0.json").open())
    dep_sum = per_ct(dep, "per_ct_abs_delta")
    print(f"  Spearman(this run's sum, deployed sum) = {spearmanr(summ, dep_sum).statistic:+.4f}")
    print("  (a GPU search, so rank agreement is the instrument, not equality)")

    print("\n=== THE QUESTION: abundance correlation, unbounded vs bounded ===")
    regions = sorted(p.name for p in SEAAD.iterdir() if p.is_dir()) if SEAAD.exists() else []
    rows = []
    for reg in regions:
        fs = sorted((SEAAD / reg).glob("*.pt"))
        if not fs:
            continue
        C, M = [], []
        for p in fs:
            t = torch.load(p, map_location="cpu", weights_only=False)
            C.append(np.asarray(t["cell_counts"], np.float64))
            M.append(np.asarray(t["cell_type_mask"]).astype(bool))
        Cc, Mm = np.stack(C), np.stack(M)
        cellcount = (Cc * Mm).sum(0) / np.maximum(Mm.sum(0), 1)
        rows.append((reg, spearmanr(summ, cellcount).statistic,
                     spearmanr(topk, cellcount).statistic))
    if rows:
        print(f"{'region':<8}{'rho(SUM, cellcount)':>22}{'rho(TOPK, cellcount)':>24}")
        for reg, a, b in rows:
            print(f"{reg:<8}{a:>22.4f}{b:>24.4f}")
        a = np.array([r[1] for r in rows]); b = np.array([r[2] for r in rows])
        print(f"{'MEAN':<8}{a.mean():>22.4f}{b.mean():>24.4f}")
        print(f"\n  unbounded mean |rho| {np.abs(a).mean():.4f}  ->  bounded {np.abs(b).mean():.4f}")
        if np.abs(b).mean() < 0.5 * np.abs(a).mean():
            print("  -> the bounded score LARGELY ESCAPES the abundance confound.")
            print("     #413 becomes worth running ON THE BOUNDED SCORE.")
        elif np.abs(b).mean() < np.abs(a).mean():
            print("  -> partially reduced but still substantial. #413 still cannot separate")
            print("     transported biology from a transported artifact; report the residual rho.")
        else:
            print("  -> NOT reduced. A bounded reduction does not fix it, and #413 stays parked.")

    print("\n=== do the two reductions even rank the same cell types? ===")
    print(f"  Spearman(sum, topk) = {spearmanr(summ, topk).statistic:+.4f}")
    print(f"  argmax sum  = {ct[int(summ.argmax())]}")
    print(f"  argmax topk = {ct[int(topk.argmax())]}")
    t_s = {ct[i] for i in np.argsort(summ)[::-1][:5]}
    t_k = {ct[i] for i in np.argsort(topk)[::-1][:5]}
    print(f"  top-5 overlap = {len(t_s & t_k)}/5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
