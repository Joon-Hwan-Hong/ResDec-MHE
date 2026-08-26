"""Build a planted-signal copy of the per-donor tensors, for the interpretability positive control.

THE QUESTION. The paper's interpretability claim is that no cell type present in the tissue carries an
equal share of the signal. A reviewer's sharp form is: at n=516 with 148,335 features, is "distributed"
just "underpowered to localise"? Section 1.4's powered null answers that analytically, but the
calculation assumes the instrument measures what it claims, and LOCO occlusion is PARTIAL (D635): it
zeros `pseudobulk` and `region_pseudobulk` while `cell_data`, the CCC edges and the cell-type mask
survive. So the power calculation is computed on an attenuated scale with an unknown attenuation
factor. **This measures that factor**: plant a signal of known size in a known cell type, retrain, and
ask whether the deployed suite recovers it.

THE DESIGN IS THE ONE `docs/plans/2026-08-23-post-v1-backlog.md` item 1 specifies, implemented as
written: several effect sizes bracketing the observed LOCO span (0.00409), cell types spanning the
abundance range, the marginal preserved, and the SAME controls run on the planted arm.

**THE TABPFN CACHE IS DELIBERATELY NOT REBUILT, and this is the decision that decides the experiment.**
The deployed encoder trains on `y - y_tabpfn_oof`. TabPFN is a strong tabular learner and a planted
signal is by construction learnable, so rebuilding its cache would let the base absorb the signal, hand
the encoder a residual with the signal already removed, and produce a recovery failure that says
nothing about the interpretability suite. Keeping the original cache is both the correct design for the
question and the cheaper one. **The planted arm therefore points at `data/canonical` unchanged.**

**THE MARGINAL IS PRESERVED EXACTLY, BY PERMUTATION.** For each planted gene, the injection REORDERS
which donor holds which value rather than changing any value:

    on the nonzero support S:  rank donors by  sqrt(1-a^2)*rank(x[S]) + a*rank(z[S]),
                               then deal x[S]'s own sorted values out in that order

The multiset of values in that gene is IDENTICAL before and after, so the across-donor mean, standard
deviation, skew, quantiles and zero count are unchanged to floating point. Only the donor-to-value
assignment moves, which is precisely what a planted signal should be. This is the `gene_axis` floor's
manipulation run in reverse: that floor permutes to DESTROY structure, this permutes to CREATE it.

**TWO EARLIER CONSTRUCTIONS WERE REJECTED, both measured rather than reasoned about.** (1) A linear mix
over the FULL across-donor vector filled in 60 percent of Splatter's zeros (22,318 -> 8,918) with
relative sd shifts to 7.8 percent; D676 established those zeros are real, 140-fold over-dispersed
against Poisson. (2) The same mix restricted to the observed support fixed Splatter but CREATED zeros in
dense rows: Astrocyte at alpha 0.4 went 337 -> 1,722 zeros with an 8.69 percent relative mean shift,
because rescaling a right-skewed expression distribution to a Gaussian mixture extends a left tail below
zero. **In both cases the suite could have recovered the planted cell type by detecting the perturbation
rather than the signal**, which is what the backlog's preserve-the-marginal instruction exists to
prevent. A permutation cannot fail this way, because it changes no value.

Because the injection is rank-based, `--alpha` sets an approximate SPEARMAN correlation with `z`, and
the achieved value is measured and recorded rather than assumed.

A gene is plantable only if at least `--min-nonzero` donors carry it, because a correlation injected on
a handful of points is not the effect size it claims to be.

`z` is a per-donor latent correlated with the deployed target, drawn once and reused across folds
because it is a property of the donor, not of the split.

WRITES A PARALLEL TREE and never touches `data/precomputed`. `precomputed_dir` is a config key, so
training against the planted tree is a config override rather than a code change.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
SRC = ROOT / "data/precomputed"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"


def target_by_donor() -> dict[str, float]:
    """The deployed cognition target per donor, keyed by individualID."""
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")
    return {s: float(v) for s, v in md["cogn_global"].items() if np.isfinite(v)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-type", required=True, help="exact deployed label to plant into")
    ap.add_argument("--alpha", type=float, required=True,
                    help="per-gene correlation with the latent z, in [0, 1)")
    ap.add_argument("--n-genes", type=int, default=200, help="genes in the planted set")
    ap.add_argument("--min-nonzero", type=int, default=100,
                    help="a gene is plantable only if at least this many donors carry it nonzero")
    ap.add_argument("--z-target-r", type=float, default=0.5,
                    help="correlation between the latent z and the deployed target")
    ap.add_argument("--seed", type=int, default=20260824)
    ap.add_argument("--out-root", type=Path, default=ROOT / "data/planted")
    args = ap.parse_args()
    if not 0.0 <= args.alpha < 1.0:
        raise SystemExit(f"--alpha must be in [0, 1); got {args.alpha}")

    cov = json.loads(COV.read_text())["per_cell_type"]
    idx = {e["cell_type"]: int(e["cell_type_index"]) for e in cov}
    med = {e["cell_type"]: e["median_cells"] for e in cov}
    if args.cell_type not in idx:
        raise SystemExit(f"unknown cell type {args.cell_type!r}; one of {sorted(idx)}")
    c = idx[args.cell_type]

    tag = f"{args.cell_type.replace(' ', '_').replace('/', '-')}__a{args.alpha:g}"
    out = args.out_root / tag
    if out.exists():
        raise SystemExit(f"{out} already exists. Delete it or choose another --out-root.")
    out.mkdir(parents=True)

    files = sorted(SRC.glob("*.pt"))
    sids = [f.stem for f in files]
    tgt = target_by_donor()
    have = np.array([s in tgt for s in sids])
    print(f"{len(files)} donors; {have.sum()} with a finite target; planting into "
          f"{args.cell_type!r} (index {c}, median {med[args.cell_type]} cells) at alpha {args.alpha}",
          flush=True)

    # z: a per-donor latent correlated with the target at approximately --z-target-r.
    rng = np.random.default_rng(args.seed)
    y = np.array([tgt.get(s, np.nan) for s in sids], float)
    yz = np.zeros(len(sids))
    yz[have] = (y[have] - y[have].mean()) / y[have].std()
    noise = rng.standard_normal(len(sids))
    noise = (noise - noise.mean()) / noise.std()
    z = args.z_target_r * yz + np.sqrt(1 - args.z_target_r ** 2) * noise
    z = (z - z.mean()) / z.std()
    print(f"  z vs target: r {np.corrcoef(z[have], y[have])[0,1]:+.4f} "
          f"(requested {args.z_target_r})", flush=True)

    # Read the planted cell type's row for every donor, choose the gene set, inject, write back.
    print("  pass 1: reading the target row from every donor", flush=True)
    rows = np.stack([torch.load(f, map_location="cpu",
                                weights_only=False)["pseudobulk"][c].numpy().astype(np.float64)
                     for f in files])                                    # [n_donors, n_genes]
    nz = (rows > 0).sum(0)
    eligible = np.where(nz >= args.min_nonzero)[0]
    if len(eligible) < args.n_genes:
        raise SystemExit(
            f"only {len(eligible)} genes have >= {args.min_nonzero} nonzero donors in this row, "
            f"fewer than the {args.n_genes} requested. Lower --n-genes or --min-nonzero, or plant "
            f"into a less sparse cell type.")
    var = rows.var(0)
    genes = eligible[np.argsort(-var[eligible])[:args.n_genes]]
    print(f"  {len(eligible)} of {rows.shape[1]} genes have >= {args.min_nonzero} nonzero donors; "
          f"planting into the {len(genes)} most variable of those", flush=True)

    before_mean, before_sd = rows[:, genes].mean(0), rows[:, genes].std(0)
    before_zeros = int((rows[:, genes] == 0).sum())
    new = rows.copy()
    ach = []
    for j in genes:
        col = rows[:, j]
        S = np.flatnonzero(col > 0)               # the observed support; zeros are never touched
        if S.size < 3:
            continue
        vals = np.sort(col[S])                    # this gene's own values, unchanged as a multiset
        rx = stats.rankdata(col[S])
        rz = stats.rankdata(z[S])
        score = (np.sqrt(1 - args.alpha ** 2) * ((rx - rx.mean()) / rx.std())
                 + args.alpha * ((rz - rz.mean()) / rz.std()))
        order = np.argsort(score)                 # smallest score gets the smallest value
        placed = np.empty(S.size)
        placed[order] = vals
        new[S, j] = placed
        ach.append(float(stats.spearmanr(placed, z[S]).statistic))
    ach = float(np.mean(ach)) if ach else float("nan")

    after_mean, after_sd = new[:, genes].mean(0), new[:, genes].std(0)
    after_zeros = int((new[:, genes] == 0).sum())
    dm, ds = float(np.abs(after_mean - before_mean).max()), float(np.abs(after_sd - before_sd).max())
    rm = float(np.nanmax(np.abs(after_mean - before_mean) / np.where(before_mean > 0, before_mean, np.nan)))
    rs = float(np.nanmax(np.abs(after_sd - before_sd) / np.where(before_sd > 0, before_sd, np.nan)))
    print(f"  sparsity: {before_zeros:,} zeros before, {after_zeros:,} after", flush=True)
    print(f"  marginal: max |dmean| {dm:.3e} ({rm*100:.4f}% rel), "
          f"max |dsd| {ds:.3e} ({rs*100:.4f}% rel)", flush=True)
    print(f"  achieved mean per-gene SPEARMAN with z, on the observed support: {ach:+.4f} "
          f"(requested {args.alpha})", flush=True)
    # A permutation changes no value, so both must hold EXACTLY. Anything else is a bug, not a
    # tolerance: it would mean the arm tests a perturbation rather than a planted signal.
    if after_zeros != before_zeros:
        raise SystemExit(f"zero count moved {before_zeros} -> {after_zeros}; a permutation cannot do "
                         f"that. The injection is not value-preserving.")
    if max(dm, ds) > 1e-9:
        raise SystemExit(f"marginal moved (max |dmean| {dm:.3e}, max |dsd| {ds:.3e}); a permutation "
                         f"cannot do that. The injection is not value-preserving.")

    print("  pass 2: writing the planted tree", flush=True)
    for i, f in enumerate(files):
        d = torch.load(f, map_location="cpu", weights_only=False)
        pb = d["pseudobulk"].clone()
        pb[c] = torch.from_numpy(new[i]).to(pb.dtype)
        d["pseudobulk"] = pb
        for k in list(d):
            if k.startswith("region_") and k.endswith("_pseudobulk"):
                v = d[k].clone()
                if v.ndim == 2 and v.shape[0] == pb.shape[0]:
                    v[c] = pb[c]
                    d[k] = v
        torch.save(d, out / f.name)
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(files)}", flush=True)
    for extra in ("gene_names.npy",):
        if (SRC / extra).exists():
            shutil.copy2(SRC / extra, out / extra)

    (out / "PLANTED.json").write_text(json.dumps({
        "cell_type": args.cell_type, "cell_type_index": c,
        "median_cells": med[args.cell_type],
        "alpha_requested": args.alpha, "alpha_achieved_mean": ach,
        "n_genes_planted": int(len(genes)), "gene_indices": [int(g) for g in genes],
        "min_nonzero": args.min_nonzero,
        "zeros_before": before_zeros, "zeros_after": after_zeros,
        "marginal_max_rel_delta_mean": rm, "marginal_max_rel_delta_sd": rs,
        "z_target_r_requested": args.z_target_r,
        "z_target_r_achieved": float(np.corrcoef(z[have], y[have])[0, 1]),
        "seed": args.seed, "n_donors": len(files),
        "marginal_max_abs_delta_mean": dm, "marginal_max_abs_delta_sd": ds,
        "tabpfn_cache": ("NOT rebuilt, by design. The encoder trains on y - y_tabpfn_oof; rebuilding "
                         "would let the base absorb the planted signal and hand the encoder a residual "
                         "with the signal already removed, producing a recovery failure that says "
                         "nothing about the interpretability suite. Train this arm against "
                         "data/canonical unchanged."),
        "construction": ("Per planted gene the across-donor vector becomes rescale(sqrt(1-a^2)*"
                         "zscore(x) + a*z) at x's own mean and sd, so each gene's across-donor mean "
                         "and variance are preserved to floating point while carrying correlation a "
                         "with the latent z by PERMUTATION: donors are reordered by "
                         "sqrt(1-a^2)*rank(x) + a*rank(z) and the gene's own sorted values are dealt "
                         "out in that order. No value changes, so mean, sd, skew, quantiles and zero "
                         "count are identical before and after. Two earlier constructions were "
                         "measured and rejected for disturbing the marginal (see the module "
                         "docstring); a permutation cannot fail that way."),
        "bounds": ("Only the pseudobulk row and its region images are planted. cell_data, the CCC "
                   "edges and cell_type_mask are UNCHANGED, matching what LOCO occlusion actually "
                   "zeros, so this control tests the instrument on the route the instrument uses and "
                   "is silent about the other two routes."),
    }, indent=2))
    print(f"\nwrote {out} ({len(files)} donors)")
    print(f"train with: precomputed_dir={out}  (tabpfn dirs UNCHANGED at data/canonical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
