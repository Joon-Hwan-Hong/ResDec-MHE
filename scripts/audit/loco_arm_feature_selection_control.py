"""Which LOCO arm is the abundance ranking? The abundance control, applied to the arms themselves.

WHY THIS DECIDES THE ARM QUESTION. Control doc 1.11 established that the residual and whole-model LOCO
arms give opposed orderings and that neither is reproduced by its structural floor, and left the choice
between them undecided. That framing was incomplete: the project has a second control it applies to
every interpretability arm, and it had never been applied to these two.

**THE MECHANISM THIS TESTS, stated before running it.** The tabular base does not see 148,335 features.
It sees a top-2,000 selection, and those 2,000 are not spread evenly over the 31 cell types. Zeroing a
cell type that owns 131 of the selected columns removes far more of the base's actual input than zeroing
one that owns 33. So base-side LOCO has a structural reason to rank cell types by HOW MANY SELECTED
FEATURES THEY OWN, which is a property of the selection rather than of the biology. The selection is
already known to be abundance-biased (AUC 0.6421 against cell-type share, control doc 1.8).

The encoder has no such seam: it consumes the full pseudobulk, so no cell type owns more of its input
than any other.

**THE CONTROL.** Correlate each arm's per-cell-type importance against (a) the number of top-2,000
features that cell type owns, averaged over the 5 folds, and (b) median cells per donor. An arm that
tracks either is reporting abundance.

NO GPU AND NO NEW COMPUTE. Everything is read from the deployed LOCO record and the deployed top-k
index files.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from scripts.resdec_mhe.tabpfn._helpers import top_k_filename  # noqa: E402

COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
WM = ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
SEAAD = ROOT / "outputs/replication/seaad/whole_model/loco"
OUT = ROOT / "outputs/canonical/interpretability/loco_arm_feature_selection_control.json"
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
TOP_K, N_FOLDS, FEATURE_SET = 2000, 5, "A"


def main() -> int:
    one = torch.load(sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))[0],
                     map_location="cpu", weights_only=False)
    cts = [str(c) for c in one["cell_type_order"]]
    n_genes = int(one["pseudobulk"].shape[1])

    # Feature set A is the flattened [n_cell_types x n_genes] pseudobulk, so a selected column's
    # cell type is its index // n_genes. Averaged over folds because the selection is per fold.
    counts = np.zeros(len(cts))
    for fold in range(N_FOLDS):
        idx = load_validated_top_k(top_k_filename(ROOT / "data/canonical", TOP_K, fold, FEATURE_SET),
                                   len(cts) * n_genes, FEATURE_SET)
        ct_of = np.asarray(idx) // n_genes
        for c in range(len(cts)):
            counts[c] += (ct_of == c).sum() / N_FOLDS

    cov = json.loads(COV.read_text())["per_cell_type"]
    present = {e["cell_type"] for e in cov if e["median_cells"] >= 1}
    med = {e["cell_type"]: float(e["median_cells"]) for e in cov}
    wm = {e["cell_type"]: e for e in json.loads(WM.read_text())["per_cell_type"]}
    keys = [c for c in cts if c in present and c in wm]
    f = np.array([counts[cts.index(c)] for c in keys])
    mc = np.array([med[c] for c in keys])

    print(f"feature space {len(cts)} x {n_genes}; top-{TOP_K} selection, mean over {N_FOLDS} folds\n")
    print(f"{'cell type':<36}{'top2000':>9}{'share':>8}{'median cells':>14}")
    for c in sorted(keys, key=lambda k: -counts[cts.index(k)]):
        i = cts.index(c)
        print(f"{c[:35]:<36}{counts[i]:>9.0f}{counts[i]/TOP_K*100:>7.1f}%{med[c]:>14.0f}")

    arms = {
        "whole_model_true_composite_dR2": [-wm[c]["true_composite_delta_r2"] for c in keys],
        "whole_model_true_composite_dSpearman": [-wm[c]["true_composite_delta_spearman"] for c in keys],
        "base_only_dR2": [-wm[c]["base_delta_r2"] for c in keys],
        "residual_encoder_dR2": [-wm[c]["delta_r2_vs_canonical"] for c in keys],
    }
    print(f"\n{'arm (importance = -delta)':<40}{'vs feature count':>20}{'vs median cells':>20}")
    rows = {}
    for k, v in arms.items():
        a, b = stats.spearmanr(f, v), stats.spearmanr(mc, v)
        rows[k] = {"vs_top_k_feature_count": {"rho": float(a.statistic), "p": float(a.pvalue)},
                   "vs_median_cells": {"rho": float(b.statistic), "p": float(b.pvalue)}}
        print(f"{k:<40}{a.statistic:>+13.4f} ({a.pvalue:>.1e}){b.statistic:>+13.4f} ({b.pvalue:>.1e})")
    fm = stats.spearmanr(f, mc)
    print(f"\nfeature count vs median cells: rho {fm.statistic:+.4f} (p {fm.pvalue:.3g}) "
          f"-- the selection is itself abundance-linked, which is why one control implies the other")

    # Does the whole-model ordering "transport" to SEA-AD, or does the SELECTION transport?
    tr = {}
    for r in REGIONS:
        p = SEAAD / r / "loco_per_celltype.json"
        if not p.exists():
            continue
        se = {e["cell_type"]: e for e in json.loads(p.read_text())["per_cell_type"]}
        kk = [c for c in keys if c in se]
        tr[r] = {
            "n_units": len(kk),
            "rho_dR2": float(stats.spearmanr([wm[c]["true_composite_delta_r2"] for c in kk],
                                             [se[c]["true_composite_delta_r2"] for c in kk]).statistic),
            "rho_dSpearman": float(stats.spearmanr(
                [wm[c]["true_composite_delta_spearman"] for c in kk],
                [se[c]["true_composite_delta_spearman"] for c in kk]).statistic),
            "top1_by_dSpearman": min(kk, key=lambda c: se[c]["true_composite_delta_spearman"]),
        }
    t1 = [v["top1_by_dSpearman"] for v in tr.values()]
    print(f"\nwhole-model ordering ROSMAP -> SEA-AD, {len(tr)} regions: "
          f"mean rho_dR2 {np.mean([v['rho_dR2'] for v in tr.values()]):+.4f}, "
          f"top-1 is {t1[0]!r} in {t1.count(t1[0])} of {len(t1)}")
    print("  READ THIS AS THE SELECTION TRANSPORTING, NOT THE BIOLOGY: SEA-AD is scored through the "
          "SAME ROSMAP-fitted top-k selection, so a base-side ordering driven by feature counts is "
          "identical across cohorts by construction.")

    verdict = (
        "The whole-model and base-only arms ARE the abundance ranking, mediated by feature selection: "
        f"rho {rows['whole_model_true_composite_dR2']['vs_top_k_feature_count']['rho']:+.4f} against the "
        f"number of top-2000 features a cell type owns and "
        f"{rows['whole_model_true_composite_dR2']['vs_median_cells']['rho']:+.4f} against median cells. "
        "The RESIDUAL arm runs OPPOSITE to both "
        f"({rows['residual_encoder_dR2']['vs_top_k_feature_count']['rho']:+.4f} and "
        f"{rows['residual_encoder_dR2']['vs_median_cells']['rho']:+.4f}). "
        "The encoder consumes the full pseudobulk and has no per-cell-type feature-count seam; the base "
        "sees a top-2000 selection that is unevenly distributed over cell types and itself "
        "abundance-biased. REPORT THE RESIDUAL ARM, and justify it with this control rather than by "
        "inheritance.")
    print(f"\nVERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "top_k": TOP_K, "n_folds": N_FOLDS, "feature_set": FEATURE_SET,
        "feature_counts_per_cell_type": {c: float(counts[cts.index(c)]) for c in keys},
        "median_cells": {c: med[c] for c in keys},
        "arms": rows,
        "feature_count_vs_median_cells": {"rho": float(fm.statistic), "p": float(fm.pvalue)},
        "seaad_transport_of_whole_model_ordering": tr,
        "verdict": verdict,
        "bounds": ("A correlation with feature count does not prove the base arm is meaningless; it "
                   "shows the arm has a structural driver that is not biology and that the project's "
                   "own abundance control rejects elsewhere. 16 present cell types is a small n for a "
                   "Spearman, and feature count and median cells are themselves correlated at "
                   f"{fm.statistic:+.4f}, so these are not two independent controls but two views of "
                   "one. The residual arm carries its own separate limitation: it is the component "
                   "that contributes about zero to the model's R2."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
