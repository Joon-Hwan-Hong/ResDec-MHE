"""Re-derive the top-gene lists under each attribution baseline, and say whether they are still mitochondrial.

THIS IS THE DELIVERABLE THE GOAL ASKS FOR: "make the interpretability layer say something about GENES".
The project has had no reportable gene list because ranking gene x cell-type pairs by |attribution| was
ranking them by abundance (Spearman +0.9410 with mean expression), which is why the top genes were
mitochondrial - MT-CO3, MT-CYB, MT-ND4 - a known single-nucleus quality signature rather than biology.

THREE ARMS ARE REPORTED SIDE BY SIDE, and the middle one is exactly what the goal specified:

    zero baseline                     coupling +0.9410   the deployed artifact, kept unchanged
    donor-mean baseline               coupling +0.6402   what the goal said to build
    donor-mean + sqrt(mean) scaling   coupling +0.1551   the variance-stabilising normalisation

The third is an ADDITION, not a substitution: it is offered because the coupling is what makes a list
readable, and choosing whether to adopt it is operator decision D-3. **Every list is printed with its own
measured coupling beside it** so a reader can see how much abundance structure remains in the ranking
they are looking at.

THE TEST THAT DECIDES WHETHER ANYTHING CHANGED. Count how many of the top genes are mitochondrial
(MT- prefix) in each arm. If the donor-mean lists are still dominated by MT- genes, the baseline change
did not buy a biological list regardless of what the correlation says.
"""
from __future__ import annotations
import json, glob
from pathlib import Path
import numpy as np, torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT = ROOT / "outputs/audit_ig_baseline/gene_lists_by_baseline.json"
TOPK = 20

ARMS = {
    "zero_baseline": (ROOT / "outputs/canonical/interpretability/captum_ig", 0.0),
    "donor_mean": (ROOT / "outputs/audit_ig_baseline/captum_ig_donormean", 0.0),
    "donor_mean_sqrt": (ROOT / "outputs/audit_ig_baseline/captum_ig_donormean", 0.5),
}


def main() -> int:
    genes = [str(g) for g in np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True)]
    one = torch.load(sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))[0],
                     map_location="cpu", weights_only=False)
    cts = [str(c) for c in one["cell_type_order"]]
    X = np.stack([torch.load(f, map_location="cpu", weights_only=False)["pseudobulk"].numpy()
                  for f in sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))])
    me = X.mean(0)                                    # [n_ct, n_genes]
    med_cells = {e["cell_type"]: e["median_cells"] for e in
                 json.loads((ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json")
                            .read_text())["per_cell_type"]}
    print(f"panel: {len(genes)} genes x {len(cts)} cell types", flush=True)

    report = {"top_k": TOPK, "arms": {}}
    for name, (d, alpha) in ARMS.items():
        f = d / "composite_attributions.npz"
        if not f.exists():
            print(f"  {name}: MISSING {f}"); continue
        a = np.abs(np.asarray(np.load(f, allow_pickle=True)["attributions"], float)).mean(0)
        if alpha > 0:
            a = a / np.power(me + 1e-8, alpha)
        keep = me.ravel() > 0
        rho = float(stats.spearmanr(a.ravel()[keep], me.ravel()[keep]).statistic)

        glob_rank = np.argsort(-a.mean(0))[:TOPK]
        top_global = [genes[i] for i in glob_rank]
        n_mt = sum(1 for g in top_global if g.upper().startswith("MT-"))
        print(f"\n=== {name}  (alpha={alpha}, measured coupling {rho:+.4f}) ===")
        print(f"  top {TOPK} genes globally: {', '.join(top_global[:12])}")
        print(f"  mitochondrial among top {TOPK}: {n_mt}")

        per_ct = {}
        for k, ct in enumerate(cts):
            if med_cells.get(ct, 0) < 1:
                continue
            idx = np.argsort(-a[k])[:TOPK]
            gl = [genes[i] for i in idx]
            per_ct[ct] = {"top_genes": gl,
                          "n_mitochondrial": sum(1 for g in gl if g.upper().startswith("MT-"))}
        mt_frac = float(np.mean([v["n_mitochondrial"] / TOPK for v in per_ct.values()]))
        print(f"  across {len(per_ct)} present cell types, mean mitochondrial share of top {TOPK}: "
              f"{mt_frac:.1%}")
        for ct in list(per_ct)[:4]:
            print(f"    {ct[:34]:<36} {', '.join(per_ct[ct]['top_genes'][:6])}")
        report["arms"][name] = {"alpha": alpha, "measured_coupling": rho,
                                "top_global": top_global, "n_mito_global": n_mt,
                                "mean_mito_share_per_ct": mt_frac, "per_cell_type": per_ct}

    z = report["arms"].get("zero_baseline", {}).get("mean_mito_share_per_ct")
    for nm in ("donor_mean", "donor_mean_sqrt"):
        if nm in report["arms"] and z is not None:
            v = report["arms"][nm]["mean_mito_share_per_ct"]
            print(f"\n  mitochondrial share, zero baseline {z:.1%} -> {nm} {v:.1%}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
