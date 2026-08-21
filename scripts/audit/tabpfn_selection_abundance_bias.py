"""Is TabPFN's 2,000-feature selection an abundance ranking too?

WHY THIS HAS TO RUN BEFORE ANY GENE-SET TEST ON THESE FEATURES. TabPFN carries 100 percent of the
composite's out-of-fold R2 (D639), and its input is 2,000 (cell type, gene) pairs chosen per fold by
XGBoost importance from the full 148,335. That selection is the only gene-level object in this project
attached to the component that actually predicts, which makes it the natural place to ask a biological
question such as "are synaptic programs enriched".

**But every per-cell-type and per-gene ranking examined in this project so far has turned out to be an
abundance ranking**: attribution magnitude at +0.94 with expression (D631), the residual encoder's
per-cell-type ordering and the base's, both reproduced by an abundance-preserving control (D641). **If
the XGBoost selection is abundance-biased too, then ANY gene-set enrichment computed on it is an
enrichment of whatever is abundant in cortex**, and the gene set would be answering a question about
sequencing depth rather than about biology. That control belongs before the test, not after it.

WHAT IS MEASURED. Selected pairs against unselected pairs, on mean expression across donors, with three
readings that fail differently:

  1. The rank-biserial / AUC of mean expression separating selected from unselected. 0.5 is no bias.
  2. The median mean-expression of each group, so the effect has a size and not only a p.
  3. How the selection distributes over CELL TYPES against how cells distribute over cell types. A
     selection that mirrors the composition is picking cell types by size.

AND A CONTROL THAT SEPARATES "ABUNDANT" FROM "VARIABLE". XGBoost can only use a feature that VARIES
across donors, so a selection could correlate with expression simply because abundant genes are also the
ones with measurable variance. Mean expression and cross-donor standard deviation are therefore both
reported, and the selection's relationship to each is given separately.

NOTHING HERE DEPENDS ON THE ATTRIBUTION BASELINE, so it runs while that decision is open.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT = ROOT / "outputs/canonical/interpretability/tabpfn_selection_abundance_bias.json"
N_GENES = 4785
N_CT = 31


def main() -> int:
    sel_files = sorted(glob.glob(str(ROOT / "data/canonical/top_2000_features_fold?.json")))
    sel_files = [f for f in sel_files if "A+C+E" not in f]
    if not sel_files:
        raise SystemExit("no top_2000_features_fold*.json found")
    per_fold = {}
    for f in sel_files:
        d = json.loads(Path(f).read_text())
        if int(d["n_features_total"]) != N_CT * N_GENES:
            raise SystemExit(f"{f}: n_features_total {d['n_features_total']} != {N_CT*N_GENES}")
        per_fold[int(d["fold"])] = list(map(int, d["indices"]))
    print(f"selection files: {len(per_fold)} folds, {len(next(iter(per_fold.values())))} features each",
          flush=True)

    files = sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))
    rows = []
    for i, f in enumerate(files):
        rows.append(torch.load(f, map_location="cpu", weights_only=False)["pseudobulk"].numpy())
        if (i + 1) % 150 == 0:
            print(f"  loaded {i+1}/{len(files)}", flush=True)
    X = np.stack(rows)
    mean_expr = X.mean(0).ravel()
    sd_expr = X.std(0).ravel()
    # COHORT composition, not one donor's. An earlier version used files[:1], so the cell-type
    # correlation below was computed against a SINGLE donor's cell counts while being reported as
    # "the share of CELLS". Summing over every donor is the quantity the sentence claims.
    counts = np.stack([torch.load(f, map_location="cpu",
                                  weights_only=False)["cell_counts"].numpy() for f in files])
    print(f"pseudobulk {X.shape}; {int((mean_expr > 0).sum())} of {mean_expr.size} pairs non-degenerate",
          flush=True)

    res = {"n_folds": len(per_fold), "n_selected_per_fold": len(next(iter(per_fold.values()))),
            "n_pairs_total": int(mean_expr.size), "per_fold": {}}
    print(f"\n{'fold':<6}{'AUC(expr sep.)':>16}{'median expr sel':>18}{'median expr unsel':>20}"
          f"{'AUC(sd sep.)':>14}")
    for fold, idx in sorted(per_fold.items()):
        m = np.zeros(mean_expr.size, dtype=bool)
        m[idx] = True
        keep = mean_expr > 0                      # degenerate pairs cannot be selected meaningfully
        a = float(stats.mannwhitneyu(mean_expr[m & keep], mean_expr[~m & keep]).statistic
                  / (m[keep].sum() * (~m[keep]).sum()))
        asd = float(stats.mannwhitneyu(sd_expr[m & keep], sd_expr[~m & keep]).statistic
                    / (m[keep].sum() * (~m[keep]).sum()))
        ms, mu = float(np.median(mean_expr[m & keep])), float(np.median(mean_expr[~m & keep]))
        print(f"{fold:<6}{a:>16.4f}{ms:>18.5f}{mu:>20.5f}{asd:>14.4f}")
        res["per_fold"][str(fold)] = {"auc_mean_expression": a, "auc_sd_expression": asd,
                                      "median_expr_selected": ms, "median_expr_unselected": mu,
                                      "fold_change": (ms / mu) if mu > 0 else float("inf")}

    aucs = [v["auc_mean_expression"] for v in res["per_fold"].values()]
    asds = [v["auc_sd_expression"] for v in res["per_fold"].values()]
    print(f"\n  AUC of mean expression separating selected from unselected: "
          f"mean {np.mean(aucs):.4f} (0.5 = no bias)")
    print(f"  AUC of cross-donor SD doing the same:                        "
          f"mean {np.mean(asds):.4f}")

    # how does the selection spread over cell types, against how CELLS spread over cell types?
    ct_of = np.arange(mean_expr.size) // N_GENES
    sel_ct = np.zeros(N_CT)
    for idx in per_fold.values():
        for i in idx:
            sel_ct[ct_of[i]] += 1
    sel_ct /= sel_ct.sum()
    cell_share = counts.sum(0) / counts.sum()
    r_ct = stats.spearmanr(sel_ct, cell_share)
    print(f"\n  Spearman(share of selected features per cell type, share of CELLS per cell type) "
          f"= {r_ct.statistic:+.4f}  p {r_ct.pvalue:.4f}")
    top = np.argsort(-sel_ct)[:6]
    print(f"  cell types taking the most selected features: "
          f"{[(int(i), round(float(sel_ct[i]), 3)) for i in top]}")

    # THE VERDICT READS THREE NUMBERS, NOT ONE. An earlier version thresholded the pair-level AUC at
    # 0.65 alone and printed "not strongly biased" at 0.6421, ignoring both a 3.4x median fold-change
    # and a cell-type-level correlation of +0.82. A single threshold on a single statistic is how a
    # borderline value becomes a clean bill of health.
    fc = float(np.median([v["fold_change"] for v in res["per_fold"].values()]))
    pair_bias = np.mean(aucs) > 0.60 or fc > 2.0
    ct_bias = abs(r_ct.statistic) > 0.6 and r_ct.pvalue < 0.05
    var_bias = abs(np.mean(asds) - 0.5) > 0.05
    parts = []
    parts.append(f"PAIR LEVEL: {'BIASED' if pair_bias else 'not biased'} "
                 f"(AUC {np.mean(aucs):.4f}, median fold-change {fc:.2f}x)")
    parts.append(f"CELL-TYPE LEVEL: {'BIASED' if ct_bias else 'not biased'} "
                 f"(Spearman {r_ct.statistic:+.4f} against the share of CELLS)")
    parts.append(f"VARIABILITY: {'biased' if var_bias else 'NOT biased'} (AUC {np.mean(asds):.4f})")
    if pair_bias or ct_bias:
        parts.append("=> a gene-set test on these features REQUIRES an expression-matched AND "
                     "cell-type-matched background. Synaptic genes are neuronal and neurons are "
                     "abundant, so an unmatched enrichment could not tell those apart.")
    else:
        parts.append("=> a gene-set test on these features is interpretable without matching.")
    verdict = " | ".join(parts)
    print(f"\n  VERDICT: {verdict}")
    res.update({"auc_mean_expression_avg": float(np.mean(aucs)),
                "auc_sd_expression_avg": float(np.mean(asds)),
                "spearman_selection_vs_cell_share": float(r_ct.statistic),
                "spearman_p": float(r_ct.pvalue), "verdict": verdict,
                "note": ("Runs independently of the attribution-baseline decision. XGBoost can only use "
                         "a feature that VARIES, so the SD column separates 'abundant' from 'variable'; "
                         "the two AUCs should be read together.")})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
