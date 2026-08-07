"""Top-5 set stability for the gradient trio on the RESIDUAL targets.

Companion to `attention_identifiability.py`. Same question, harder reduction: the
registry scores the gradient methods as the MEAN over each cell type's retained top-K
genes of `mean_abs_attribution`, so the score depends on a gene SELECTION as well as on
the subject mean, and the per-subject npz carries no gene names.

The selection rule is therefore ANCHORED rather than assumed: taking each cell type's
own K columns with the largest mean absolute attribution must reproduce the recorded
score to storage precision. If it does, the recorded list is recoverable from the array
alone and no name lookup is needed.

The bootstrap holds the gene selection FIXED and resamples subjects. That is a partial
bootstrap and the caveat is stated rather than hidden: it measures the sampling
variability of the score GIVEN the selection, so it is a lower bound on the variability
of the full select-then-score pipeline. It is the right bound to have, because a set
that is already unstable with the selection frozen cannot become stable once the
selection is allowed to move too.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from src.analysis.whole_model.method_registry import score_captum  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
TARGETS = ("multi_axis", "gpath_only")
METHODS = (
    ("IG", "captum_ig/composite_attributions.npz",
     "captum_ig/composite_attribution_summary.json"),
    ("GradientSHAP", "captum_robustness/gradientshap_attributions.npz",
     "captum_robustness/gradientshap_attribution_summary.json"),
    ("SmoothGrad", "captum_robustness/smoothgrad_attributions.npz",
     "captum_robustness/smoothgrad_attribution_summary.json"),
)


def analyse(target: str, method: str, npz_rel: str, json_rel: str) -> dict:
    base = ROOT / "outputs/canonical/cogn_residual" / target / "interpretability"
    summary = json.loads((base / json_rel).read_text())
    recorded = score_captum(summary)

    with np.load(base / npz_rel, allow_pickle=True) as z:
        attr = np.abs(np.asarray(z["attributions"], dtype=np.float64))  # [N, C, G]

    n_subj, n_ct, _ = attr.shape
    per_gene_mean = attr.mean(axis=0)  # [C, G]

    # ANCHOR the selection rule. `top_genes_per_cell_type` keys are cell-type names in
    # the summary's own order; the npz column order is the canonical CELL_TYPE_ORDER.
    # Rather than assume an alignment, match each recorded score against the value the
    # rule produces for EVERY column and require a unique consistent assignment.
    lists = summary["top_genes_per_cell_type"]
    ks = {c: len(g) for c, g in lists.items() if g}
    rule = np.full((n_ct, max(ks.values())), np.nan)
    for j in range(n_ct):
        order = np.argsort(-per_gene_mean[j])
        for k in sorted(set(ks.values())):
            rule[j, k - 1] = per_gene_mean[j, order[:k]].mean()

    col_of: dict[str, int] = {}
    used: set[int] = set()
    worst = 0.0
    for cell_type, k in ks.items():
        target_val = recorded[cell_type]
        cand = np.abs(rule[:, k - 1] - target_val) / max(abs(target_val), 1e-30)
        for j in np.argsort(cand):
            if int(j) not in used:
                col_of[cell_type] = int(j)
                used.add(int(j))
                worst = max(worst, float(cand[j]))
                break

    # Fixed selection, resampled subjects.
    sel = np.zeros((n_ct, attr.shape[2]), dtype=bool)
    for cell_type, j in col_of.items():
        k = ks[cell_type]
        sel[j, np.argsort(-per_gene_mean[j])[:k]] = True
    counts = sel.sum(axis=1)

    scored_cts = np.array(sorted(col_of.values()))

    # Reduce to a per-subject [N, C] score ONCE, then bootstrap that. The score is a
    # mean over the selected genes and the bootstrap is a mean over subjects; both are
    # linear and the selection is held fixed, so the two means commute and the gene
    # axis can be collapsed before resampling rather than inside every replicate.
    # Resampling the full [N, C, G] tensor instead materialises a ~600 MB slice per
    # replicate to compute a quantity that does not depend on the replicate.
    per_subject = np.stack(
        [attr[:, j, :][:, sel[j]].mean(axis=1) for j in scored_cts], axis=1
    )  # [N, len(scored_cts)]

    rng = np.random.default_rng(42)
    exact_by_k: dict[int, float] = {}
    means = per_subject[rng.integers(0, n_subj, size=(10000, n_subj))].mean(axis=1)
    obs = per_subject.mean(axis=0)
    obs_order = np.argsort(-obs)
    for k in (1, 3, 5):
        o = set(obs_order[:k].tolist())
        top = np.argpartition(-means, k, axis=1)[:, :k]
        exact_by_k[k] = float(np.mean([set(r.tolist()) == o for r in top]))

    return {
        "target": target,
        "method": method,
        "anchor_rel_err": worst,
        "n_scored_cts": int(len(scored_cts)),
        "top1_exact": exact_by_k[1],
        "top3_exact": exact_by_k[3],
        "top5_exact": exact_by_k[5],
    }


def main() -> None:
    rows = [
        analyse(t, *m) for t in TARGETS for m in METHODS
    ]
    print(f"{'target':<11}{'method':<14}{'anchor':>10}{'nCT':>5}"
          f"{'top1':>8}{'top3':>8}{'top5':>8}  verdict")
    for r in rows:
        ok = "top5 STABLE" if r["top5_exact"] >= 0.90 else (
            "top5 usable" if r["top5_exact"] >= 0.70 else "top5 UNSTABLE"
        )
        flag = "" if r["anchor_rel_err"] < 1e-5 else "  <-- ANCHOR FAILED"
        print(f"{r['target']:<11}{r['method']:<14}{r['anchor_rel_err']:>10.2e}"
              f"{r['n_scored_cts']:>5}{r['top1_exact']:>8.3f}"
              f"{r['top3_exact']:>8.3f}{r['top5_exact']:>8.3f}  {ok}{flag}")
    out = ROOT / "outputs/canonical/interpretability/whole_model/gradient_identifiability/gradient_identifiability.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
