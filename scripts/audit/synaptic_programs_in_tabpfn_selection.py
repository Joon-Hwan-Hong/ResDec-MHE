"""Does the tabular model's feature selection favour SYNAPTIC gene programs, above an abundance-matched null?

WHY THIS OBJECT AND NOT THE ATTRIBUTIONS. Priority 1 established that no gene list from the IG pipeline
is reportable: every arm's top genes are mitochondrial-dominated and the donor-mean baseline introduces
a sex artifact. An enrichment computed on them would inherit both. TabPFN's own 2,000-feature selection
is a different object, chosen per fold by XGBoost importance from the full 148,335 (cell type, gene)
pairs, and it is attached to the component that carries 100 percent of the composite's out-of-fold R2.

WHY THE BACKGROUND MUST BE MATCHED, AND ON TWO THINGS. The selection was MEASURED to be abundance-biased
(AUC 0.6421 on mean expression, median fold-change 3.57x, and Spearman +0.9282 between the share of
selected features per cell type and the share of CELLS per cell type). **Synaptic genes are neuronal and
neurons are abundant.** An unmatched hypergeometric test on this selection therefore cannot separate
"the model selects synaptic programs" from "the model selects what is abundant in cortex", and would
return a confidently significant answer to the wrong question.

So the null resamples control pairs matched on BOTH:
  * **cell type**, exactly, so a selection concentrated in neurons is not scored against a background of
    glia; and
  * **mean expression**, by quantile bin within that cell type, so a selection of highly expressed genes
    is not scored against a background of lowly expressed ones.

THE STATISTIC is the synaptic SHARE of selected pairs, read against the distribution of that share over
matched resamples. An empirical p and a ratio are reported together, because a share that is
significantly above a null it exceeds by two percent is not a biological finding.

TWO RESOURCES, both named and versioned before running (decision log D656): `SynGO_2024` and, as an
independent reading, `GO_Cellular_Component_2025` restricted to terms containing "synap". Agreement in
DIRECTION across the two is part of the pre-declared success criterion; a result in only one is
reported as such.

VALIDITY GATES, checked before any p-value is formed. Fewer than 100 synaptic genes mapping into the
4,785-gene panel, or an inability to find same-cell-type controls in a bin, means the instrument rather
than the biology produced the number, and the run is discarded rather than interpreted.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT = ROOT / "outputs/canonical/interpretability/synaptic_programs_in_tabpfn_selection.json"
N_GENES, N_CT = 4785, 31
MIN_SYNAPTIC_IN_PANEL = 100
LIBRARIES = ("SynGO_2024", "GO_Cellular_Component_2025")


def synaptic_genes(library: str) -> set[str]:
    """Gene symbols in the named Enrichr library, restricted to synaptic terms for the GO library."""
    import gseapy

    sets = gseapy.get_library(name=library, organism="Human")
    if library.startswith("GO_Cellular_Component"):
        sets = {k: v for k, v in sets.items() if "synap" in k.lower()}
    return {str(g).upper() for members in sets.values() for g in members}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-resamples", type=int, default=2000,
                    help="Matched resamples forming the null distribution of the synaptic share.")
    ap.add_argument("--n-bins", type=int, default=10,
                    help="Mean-expression quantile bins WITHIN each cell type that a control pair must "
                         "match. More bins is a tighter match and a sparser pool to draw from.")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    gene_names = [str(g).upper() for g in
                  np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True)]
    if len(gene_names) != N_GENES:
        raise SystemExit(f"expected {N_GENES} gene names, got {len(gene_names)}")

    files = sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))
    X = np.stack([torch.load(f, map_location="cpu", weights_only=False)["pseudobulk"].numpy()
                  for f in files])
    mean_expr = X.mean(0).ravel()                       # [n_ct * n_genes]
    print(f"expression matrix {X.shape}; {int((mean_expr > 0).sum())} non-degenerate pairs", flush=True)

    sel_files = [f for f in sorted(glob.glob(str(ROOT / "data/canonical/top_2000_features_fold?.json")))
                 if "A+C+E" not in f]
    per_fold = {}
    for f in sel_files:
        d = json.loads(Path(f).read_text())
        if int(d["n_features_total"]) != N_CT * N_GENES:
            raise SystemExit(f"{f}: n_features_total mismatch")
        per_fold[int(d["fold"])] = np.asarray(d["indices"], dtype=int)
    print(f"selection: {len(per_fold)} folds x {len(next(iter(per_fold.values())))} pairs", flush=True)

    ct_of = np.arange(mean_expr.size) // N_GENES
    gene_of = np.arange(mean_expr.size) % N_GENES
    keep = mean_expr > 0

    # bin by mean expression WITHIN each cell type, so a control matches on both
    bin_of = np.full(mean_expr.size, -1, dtype=int)
    for c in range(N_CT):
        m = keep & (ct_of == c)
        if m.sum() < a.n_bins:
            continue
        q = np.quantile(mean_expr[m], np.linspace(0, 1, a.n_bins + 1)[1:-1])
        bin_of[m] = np.searchsorted(q, mean_expr[m])
    strata = {}
    for i in np.flatnonzero(keep & (bin_of >= 0)):
        strata.setdefault((ct_of[i], bin_of[i]), []).append(i)
    strata = {k: np.asarray(v) for k, v in strata.items()}
    print(f"strata: {len(strata)} (cell type, expression bin) cells, "
          f"median pool {int(np.median([len(v) for v in strata.values()]))}", flush=True)

    results = {}
    for lib in LIBRARIES:
        syn = synaptic_genes(lib)
        in_panel = np.array([g in syn for g in gene_names], dtype=bool)
        n_in_panel = int(in_panel.sum())
        print(f"\n{lib}: {len(syn)} genes in library, {n_in_panel} of {N_GENES} in this panel")
        if n_in_panel < MIN_SYNAPTIC_IN_PANEL:
            results[lib] = {"status": "INVALID", "n_in_panel": n_in_panel,
                            "why": f"only {n_in_panel} synaptic genes map into the panel, below the "
                                   f"pre-declared minimum of {MIN_SYNAPTIC_IN_PANEL}"}
            print(f"  INVALID: {results[lib]['why']}")
            continue
        is_syn_pair = in_panel[gene_of]

        per_fold_out, obs_shares, ps, ratios = {}, [], [], []
        for fold, idx in sorted(per_fold.items()):
            idx = idx[keep[idx] & (bin_of[idx] >= 0)]
            obs = float(is_syn_pair[idx].mean())
            # draw a matched control set: same (cell type, bin) composition as the selection
            counts: dict[tuple[int, int], int] = {}
            for i in idx:
                counts[(ct_of[i], bin_of[i])] = counts.get((ct_of[i], bin_of[i]), 0) + 1
            null = np.empty(a.n_resamples)
            for r in range(a.n_resamples):
                drawn = np.concatenate([rng.choice(strata[k], size=n, replace=True)
                                        for k, n in counts.items()])
                null[r] = is_syn_pair[drawn].mean()
            # empirical add-one upper-tail p, the convention used elsewhere in this project
            p = float((1 + int((null >= obs).sum())) / (1 + null.size))
            ratio = float(obs / null.mean()) if null.mean() > 0 else float("nan")
            per_fold_out[str(fold)] = {"observed_share": obs, "null_mean": float(null.mean()),
                                       "null_sd": float(null.std()), "ratio": ratio, "p": p,
                                       "n_pairs_scored": int(idx.size)}
            obs_shares.append(obs); ps.append(p); ratios.append(ratio)
            print(f"  fold {fold}: observed {obs:.4f}  matched null {null.mean():.4f} "
                  f"+/- {null.std():.4f}  ratio {ratio:.3f}x  p {p:.4g}  (n={idx.size})")

        # the DETECTABLE ratio at 80% power, so a null result states what it could have seen
        sd = float(np.mean([v["null_sd"] for v in per_fold_out.values()]))
        mu = float(np.mean([v["null_mean"] for v in per_fold_out.values()]))
        detectable = float((mu + 2.49 * sd) / mu) if mu > 0 else float("nan")
        k_sig = int(sum(p < 0.05 for p in ps))
        results[lib] = {
            "status": "OK", "n_in_panel": n_in_panel, "per_fold": per_fold_out,
            "mean_ratio": float(np.mean(ratios)), "n_folds_p_below_0.05": k_sig,
            "n_folds": len(ps), "detectable_ratio_80pct": detectable,
            "direction_enriched": bool(np.mean(ratios) > 1.0),
        }
        print(f"  mean ratio {np.mean(ratios):.3f}x, {k_sig}/{len(ps)} folds at p<0.05, "
              f"detectable ratio at 80% power about {detectable:.3f}x")

    # POST-HOC, AND LABELLED AS POST-HOC. The pre-declared test was one-sided for ENRICHMENT. Every
    # fold in both resources came out BELOW the matched null instead, which was not predicted and is
    # therefore an observation, not a hypothesis test I planned. Reporting it bare would be a bare
    # negative; the mechanism below is cheap, uses data already in memory, and makes it interpretable.
    #
    # THE MECHANISM TO CHECK: XGBoost can only use a feature that VARIES across donors. If synaptic
    # pairs are less variable than abundance- and cell-type-matched non-synaptic pairs, a selection
    # optimised for usable variance would deplete them WITHOUT any biology about synapses.
    sd_expr = X.std(0).ravel()
    cv = np.divide(sd_expr, mean_expr, out=np.zeros_like(sd_expr), where=mean_expr > 0)
    print("\nPOST-HOC (not pre-declared): why is the selection DEPLETED of synaptic pairs?")
    for lib, res in results.items():
        if res.get("status") != "OK":
            continue
        syn = synaptic_genes(lib)
        is_syn = np.array([g in syn for g in gene_names], dtype=bool)[gene_of]
        # compare within the SAME strata used for the null, so abundance and cell type are held fixed
        s_cv, m_cv = [], []
        for k, pool in strata.items():
            a_ = pool[is_syn[pool]]
            b_ = pool[~is_syn[pool]]
            if a_.size >= 3 and b_.size >= 3:
                s_cv.append(cv[a_].mean()); m_cv.append(cv[b_].mean())
        s_cv, m_cv = np.array(s_cv), np.array(m_cv)
        w = stats.wilcoxon(s_cv, m_cv) if s_cv.size >= 6 else None
        ratio = float(s_cv.mean() / m_cv.mean()) if m_cv.mean() > 0 else float("nan")
        print(f"  {lib}: within {s_cv.size} matched strata, mean cross-donor CV is "
              f"{s_cv.mean():.4f} for synaptic pairs vs {m_cv.mean():.4f} for non-synaptic "
              f"({ratio:.3f}x)" + (f", Wilcoxon p {w.pvalue:.4g}" if w is not None else ""))
        res["posthoc_variance_check"] = {
            "n_strata": int(s_cv.size), "mean_cv_synaptic": float(s_cv.mean()),
            "mean_cv_matched_nonsynaptic": float(m_cv.mean()), "cv_ratio": ratio,
            "wilcoxon_p": (float(w.pvalue) if w is not None else None),
            "status": ("POST-HOC. The pre-declared test was one-sided for enrichment; the observed "
                       "direction was depletion in every fold of both resources. This checks whether "
                       "lower cross-donor variance at matched abundance explains it. It is an "
                       "observation to be confirmed by a pre-declared test, not a result."),
        }

    ok = [v for v in results.values() if v.get("status") == "OK"]
    if len(ok) == len(LIBRARIES) and all(v["n_folds_p_below_0.05"] == v["n_folds"] for v in ok) \
            and len({v["direction_enriched"] for v in ok}) == 1:
        verdict = ("SUCCESS by the pre-declared criterion: enriched above the matched null in every "
                   "fold, and the direction agrees across both resources.")
    elif not ok:
        verdict = "INVALID: no resource passed the panel-coverage gate; the instrument, not the biology."
    else:
        verdict = ("NOT ENRICHED above an abundance- and cell-type-matched null by the pre-declared "
                   "criterion. Read the detectable ratio beside this: it is what the design could have "
                   "seen, and a share inside the matched null is a real answer, not an absence.")
    print(f"\nVERDICT: {verdict}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "libraries": LIBRARIES, "n_resamples": a.n_resamples, "n_bins": a.n_bins,
        "results": results, "verdict": verdict,
        "background": ("Control pairs drawn with the SAME (cell type, mean-expression quantile bin) "
                       "composition as the selection. Unmatched testing is invalid here: the selection "
                       "is abundance-biased (AUC 0.6421, 3.57x median fold-change, cell-type Spearman "
                       "+0.9282 against the share of cells) and synaptic genes are neuronal."),
        "bounds": ("XGBoost can only select a feature that VARIES across donors, so an enrichment is a "
                   "statement about which programs carry useful cross-donor variance, NOT about causal "
                   "involvement in resilience. Folds share donors, so the 5 folds are not independent "
                   "replicates."),
    }, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
