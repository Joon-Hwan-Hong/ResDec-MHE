"""In which cell types does VGF expression track cognitive resilience?

WHY THIS IS A STRENGTHEN-OR-BREAK TEST AND NOT ANOTHER ROBUSTNESS CHECK. Everything done to VGF so far
lives on one side of the project: it is the most resilience-relevant protein of the 67-protein SRM
panel, it is readable in serum, it carries what mediation the design detects, and it was nominated
independently by Beckmann 2020. All of that is PROTEIN-level and none of it touches the snRNA model's
own substrate. VGF is in the 4,785-gene panel at index 4642, so its per-cell-type TRANSCRIPT can be
read for all 516 donors and asked whether it behaves like the protein does.

THREE OUTCOMES, DECLARED BEFORE LOOKING, so this cannot be read as whatever it happens to show.

  STRENGTHENS   VGF transcript tracks the residual in neuronal populations, i.e. the cell types that
                actually make a neurosecretory protein. The serum protein, the brain protein and the
                cell-type transcript would then be three views of one thing.
  BREAKS        it tracks the residual in populations that do not plausibly secrete it, or only in
                the ones the model already weights most, which would make it a readout of whatever
                the model keys on rather than a biological signal in its own right.
  UNINFORMATIVE the transcript is undetectable in the relevant cell types, which is a real
                possibility for a secreted peptide and would mean this instrument simply cannot
                address the question.

THE COMPARISON THAT MAKES IT A TEST RATHER THAN A DESCRIPTION. VGF is scored against a NEGATIVE
CONTROL GENE and against the panel background. Without that, "VGF correlates with the residual in
neurons at rho 0.15" is unreadable, because a large fraction of genes may do that in this cohort. The
background is the whole 4,785-gene panel scored the same way in the same cell type, and VGF's
percentile within it is the reportable quantity.

WHAT IS NOT CLAIMED. This is a correlation across donors, not a held-out prediction, and it uses the
fold-0 residual target for all donors so a single number exists per donor. It cannot establish
direction or mechanism, and a cell type with few cells will have a noisy pseudobulk regardless of
biology, so the per-cell-type abundance is printed beside every row.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
PRE = ROOT / "data/precomputed"
TARGET = ROOT / "outputs/canonical/cogn_residual/copath_all/cache/residual_target_fold0.npz"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/cogn_residual/vgf_celltype_resolved.json"

GENE = "VGF"
# A neurosecretory peptide precursor is the thing being tested; ACTB is a housekeeping gene and is the
# negative control. If ACTB tracks the residual as well as VGF does, the VGF result is not about VGF.
CONTROL = "ACTB"


def main() -> int:
    genes = [str(g) for g in np.load(PRE / "gene_names.npy", allow_pickle=True)]
    idx = {g.upper(): i for i, g in enumerate(genes)}
    if GENE not in idx:
        raise SystemExit(f"{GENE} is not in the {len(genes)}-gene panel")
    gi = idx[GENE]
    ci = idx.get(CONTROL)
    print(f"panel {len(genes)} genes; {GENE} at index {gi}; control {CONTROL} at "
          f"{ci if ci is not None else 'ABSENT'}")

    z = np.load(TARGET, allow_pickle=True)
    ids = [str(s) for s in z["subject_ids"]]
    y = np.asarray(z["target"], float)
    tgt = dict(zip(ids, y))
    print(f"residual target: {len(ids)} donors")

    cov = {e["cell_type"]: e for e in json.loads(COV.read_text())["per_cell_type"]}

    order = None
    rows_g, rows_c, rows_all, kept = [], [], [], []
    for sid in ids:
        p = PRE / f"{sid}.pt"
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        pb = d["pseudobulk"].numpy()                    # [31 cell types, 4785 genes]
        if order is None:
            order = list(d["cell_type_order"])
        rows_g.append(pb[:, gi])
        if ci is not None:
            rows_c.append(pb[:, ci])
        # panel background: every gene in this donor, per cell type, kept for the percentile
        rows_all.append(pb)
        kept.append(sid)

    G = np.asarray(rows_g)                              # [donors, 31]
    C = np.asarray(rows_c) if rows_c else None
    A = np.asarray(rows_all)                            # [donors, 31, 4785]
    yv = np.array([tgt[s] for s in kept], float)
    print(f"loaded {len(kept)} donors; pseudobulk {A.shape}")

    results = []
    for k, ct in enumerate(order):
        med = cov.get(ct, {}).get("median_cells", np.nan)
        gvec = G[:, k]
        if np.allclose(gvec, gvec[0]):
            continue
        r_g = stats.spearmanr(gvec, yv)
        # the whole panel in this cell type, scored identically -> VGF's percentile among 4,785 genes
        panel = A[:, k, :]
        keep = panel.std(0) > 0
        rho_panel = np.array([stats.spearmanr(panel[:, j], yv).statistic for j in np.where(keep)[0]])
        pct = float(stats.percentileofscore(np.abs(rho_panel), abs(r_g.statistic), kind="mean"))
        row = {"cell_type": ct, "median_cells": float(med),
               "vgf_rho": float(r_g.statistic), "vgf_p": float(r_g.pvalue),
               "percentile_within_panel": pct, "n_genes_scored": int(keep.sum())}
        if C is not None:
            r_c = stats.spearmanr(C[:, k], yv)
            row["control_rho"] = float(r_c.statistic)
            row["control_p"] = float(r_c.pvalue)
        results.append(row)

    ps = np.array([r["vgf_p"] for r in results])
    m = len(ps); o = np.argsort(ps); q = np.empty(m); run = 1.0
    for rank in range(m - 1, -1, -1):
        i = o[rank]; run = min(run, ps[i] * m / (rank + 1)); q[i] = run
    for r, qq in zip(results, q):
        r["q_bh"] = float(qq)

    results.sort(key=lambda r: -abs(r["vgf_rho"]))
    print(f"\n{'cell type':<36}{'median':>8}{'VGF rho':>10}{'p':>9}{'BH q':>9}"
          f"{'pctile in panel':>17}{'ACTB rho':>10}")
    for r in results[:12]:
        print(f"{r['cell_type']:<36}{r['median_cells']:>8.0f}{r['vgf_rho']:>+10.4f}{r['vgf_p']:>9.4f}"
              f"{r['q_bh']:>9.4f}{r['percentile_within_panel']:>17.1f}"
              f"{r.get('control_rho', float('nan')):>+10.4f}")

    n_sig = sum(1 for r in results if r["q_bh"] < 0.05)
    print(f"\n  cell types with VGF surviving BH across {m} tested: {n_sig}")
    print(f"  median percentile of VGF within the 4,785-gene panel: "
          f"{np.median([r['percentile_within_panel'] for r in results]):.1f}")
    if C is not None:
        print(f"  control {CONTROL}: median |rho| {np.median([abs(r['control_rho']) for r in results]):.4f} "
              f"vs VGF median |rho| {np.median([abs(r['vgf_rho']) for r in results]):.4f}")

    OUT.write_text(json.dumps({
        "gene": GENE, "control": CONTROL, "n_donors": len(kept),
        "target": str(TARGET), "n_cell_types_tested": m,
        "n_surviving_bh": n_sig, "per_cell_type": results,
        "not_claimed": ("A cross-donor correlation, not a held-out prediction. Uses the fold-0 residual "
                        "target for all donors. Cannot establish direction or mechanism. Per-cell-type "
                        "abundance is reported beside every row because a sparse cell type has a noisy "
                        "pseudobulk regardless of biology."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
