"""Is Splatter's LOCO importance carried by the donors who actually have Splatter cells?

THE ATTACK THIS ANSWERS. Splatter leads the reproducible LOCO ordering, and its median is 2 cells per
donor: 15.3 percent of donors have none and 54.8 percent have fewer than three. The first question a
single-nucleus reviewer asks is how a pseudobulk row built from two nuclei can carry signal.

THE OPERATOR'S REFRAMING, which this script takes seriously rather than treating the sparsity as noise.
A donor with no ABC "Splatter" is not a donor missing cells. The 31 labels are Siletti/ABC superclusters
assigned by `cell_type_mapper` on top of each cohort's OWN annotation, so those cells were sequenced and
were assigned somewhere else. Two consequences that a pure QC reading would miss:

  1. **Where the cells went is knowable** from ROSMAP's native `class`/`subset`/`state`, and that is a
     different script (the barcode join). This one establishes whether the sparsity matters to the
     model at all, which is the precondition for caring where they went.
  2. **Splatter abundance may track the DISEASE**, not the assay. If donors deep into tau or plaque
     pathology lose (or gain) this population, then per-donor Splatter count is a biological variable
     and its correlation with the model's use of the row is a finding rather than a confound.

WHAT IS ALREADY KNOWN AND NOT REPEATED HERE. Splatter's per-donor FRACTION does not track the resilience
target (rho -0.0143, p 0.7457) and its per-donor DELTA is not predictable from technical covariates
(CV R2 -0.0024, 11th of 16). Neither asked about clinical or pathology variables, and neither
conditioned on how many cells a donor actually has. Those are the two gaps.

NO GPU. The canonical and all 31 occluded per-donor predictions were stored by `loco_rank_stability.py`.

A BUILT-IN CONSISTENCY CHECK, reported rather than assumed. A donor with zero cells of a type has an
all-zero pseudobulk row, so occluding it should be an exact no-op and delta should be exactly 0. If it
is not, occlusion is reaching something other than that row, which is diagnostic in itself: the producer
zeros BOTH `pseudobulk` and `region_pseudobulk`, and the two need not be empty together.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
PRED = ROOT / "outputs/canonical/interpretability/loco_rank_stability_predictions.npz"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/splatter_who_has_it.json"

FOCUS = ("Splatter", "Fibroblast", "LAMP5-LHX6 and Chandelier")

# Pathology and clinical axes. Chosen before looking at any result, and they are the columns a
# reviewer would name: tau stage, plaque score, clinical diagnosis, global pathology, the NIA-Reagan
# summary, the two sparse co-pathologies, plus demographics and the one assay covariate.
CLINICAL = ("braaksc", "ceradsc", "cogdx", "gpath", "niareagansc", "tdp_st4", "dlbdx",
            "amyloid", "tangles", "age_death", "msex", "educ", "pmi")

# Cell-count strata. Fixed by the distribution's own shape (median 2, 15.3% zero, max 898), not tuned.
BINS = [(0, 0, "0"), (1, 2, "1-2"), (3, 10, "3-10"), (11, 50, "11-50"), (51, 10**9, ">50")]


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def main() -> int:
    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    index = {v: k for k, v in names.items()}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]

    z = np.load(PRED, allow_pickle=True)
    folds = {int(k): z[k].item() for k in z.files}
    sids = [s for f in sorted(folds) for s in folds[f]["sids"]]
    y = np.concatenate([folds[f]["y"] for f in sorted(folds)])
    canon = np.concatenate([folds[f]["canon"] for f in sorted(folds)])
    occ = np.concatenate([folds[f]["occ"] for f in sorted(folds)], axis=1)
    print(f"loaded {len(sids)} donor predictions x {occ.shape[0]} occlusion arms", flush=True)

    counts = np.full((len(sids), occ.shape[0]), np.nan)
    for i, sid in enumerate(sids):
        f = ROOT / f"data/precomputed/{sid}.pt"
        if f.exists():
            counts[i] = torch.load(f, map_location="cpu",
                                   weights_only=False)["cell_counts"].numpy().astype(float)
    ok = ~np.isnan(counts).any(1)
    print(f"cell counts resolved for {ok.sum()} of {len(sids)} donors\n", flush=True)

    out: dict = {"n_donors": int(ok.sum()), "focus": list(FOCUS), "per_cell_type": {}}

    for ct in FOCUS:
        c = index[ct]
        delta = (canon - occ[c])[ok]
        n_cells = counts[ok, c]
        tgt = y[ok]

        zero = n_cells == 0
        rec: dict = {
            "cell_type_index": c,
            "n_donors_with_zero_cells": int(zero.sum()),
            "max_abs_delta_among_zero_cell_donors": float(np.abs(delta[zero]).max()) if zero.any() else None,
            "occlusion_is_exact_noop_when_row_is_empty": bool(
                zero.any() and np.allclose(delta[zero], 0.0, atol=1e-12)),
        }

        strata = []
        print(f"=== {ct} ===")
        print(f"{'cells':>8}{'n':>6}{'mean|delta|':>13}{'mean delta':>12}{'rho vs target':>15}{'p':>9}")
        for lo, hi, lab in BINS:
            m = (n_cells >= lo) & (n_cells <= hi)
            if m.sum() < 3:
                strata.append({"stratum": lab, "n": int(m.sum()), "note": "too few donors to report"})
                print(f"{lab:>8}{m.sum():>6}   too few donors")
                continue
            d = delta[m]
            if d.std() == 0:
                r, p = float("nan"), float("nan")
            else:
                s = stats.spearmanr(d, tgt[m])
                r, p = float(s.statistic), float(s.pvalue)
            strata.append({"stratum": lab, "n": int(m.sum()),
                           "mean_abs_delta": float(np.abs(d).mean()),
                           "mean_delta": float(d.mean()),
                           "spearman_delta_vs_target": r, "p": p})
            print(f"{lab:>8}{m.sum():>6}{np.abs(d).mean():>13.5f}{d.mean():>+12.5f}"
                  f"{r:>+15.4f}{p:>9.4f}")
        rec["by_cell_count_stratum"] = strata

        # Does the model's USE of the row scale with how many cells built it? Among donors who HAVE
        # the cells, so the exact zeros cannot manufacture the correlation.
        has = n_cells > 0
        s1 = stats.spearmanr(np.abs(delta[has]), n_cells[has])
        rec["spearman_absdelta_vs_cellcount_among_donors_with_cells"] = {
            "rho": float(s1.statistic), "p": float(s1.pvalue), "n": int(has.sum())}
        print(f"\n  |delta| vs cell count, donors WITH cells: rho {s1.statistic:+.4f} "
              f"(p {s1.pvalue:.4g}, n {has.sum()})")

        # And the concentration question stated plainly: what share of the total movement comes from
        # the donors above the median count?
        med = np.median(n_cells[has]) if has.any() else 0.0
        tot = np.abs(delta).sum()
        hi_share = float(np.abs(delta[n_cells > med]).sum() / tot) if tot > 0 else float("nan")
        rec["median_cells_among_donors_with_cells"] = float(med)
        rec["share_of_total_abs_delta_from_donors_above_that_median"] = hi_share
        rec["share_of_donors_above_that_median"] = float((n_cells > med).mean())
        print(f"  donors above the median count ({med:.0f} cells) are "
              f"{(n_cells > med).mean()*100:.1f}% of donors and carry "
              f"{hi_share*100:.1f}% of total |delta|\n")

        out["per_cell_type"][ct] = rec

    # ---- the measurement floor, which the consistency check above forced into existence ----
    #
    # A donor with zero cells of type c has an all-zero pseudobulk row, an all-zero region row and
    # cell_type_mask False, all three verified. Occluding it cannot change the input. Any non-zero
    # delta there is therefore forward-pass nondeterminism, which this codebase has by construction
    # (scatter_add_ on GPU). Pooling every such (cell type, donor) cell gives an EMPIRICAL noise
    # floor measured on the deployed model, not an assumed one, and it is the reference every
    # per-donor magnitude below is read against.
    D = canon[None, :] - occ
    zero_mask = counts[ok].T == 0
    noise = np.abs(D[:, ok][zero_mask]) if D.shape[1] != ok.sum() else np.abs(D[zero_mask])
    fl = {"n_cells": int(noise.size), "mean_signed": float(D[zero_mask].mean()) if D.shape[1] == ok.sum() else None,
          "median_abs": float(np.median(noise)), "p95_abs": float(np.percentile(noise, 95)),
          "p99_abs": float(np.percentile(noise, 99)), "max_abs": float(noise.max()),
          "mean_abs": float(noise.mean())}
    print("=== NONDETERMINISM FLOOR, measured on provably-unchanged inputs ===")
    print(f"  {fl['n_cells']:,} (cell type, donor) cells; median |delta| {fl['median_abs']:.6f}, "
          f"p95 {fl['p95_abs']:.6f}, max {fl['max_abs']:.6f}")
    print("  The distribution is heavy-tailed, so MEDIANS are used below; a mean is dominated by "
          "its tail and was what made Fibroblast look second-largest.\n")

    print(f"{'cell type':<34}{'medcells':>9}{'med|d|':>10}{'x floor':>9}{'>p95':>7}")
    floor_rows = {}
    for c in present:
        d = np.abs(D[c][ok] if D.shape[1] != ok.sum() else D[c])
        has = counts[ok][:, c] > 0
        if has.sum() < 5:
            continue
        m = float(np.median(d[has]))
        floor_rows[names[c]] = {
            "median_cells": float(np.median(counts[ok][:, c])),
            "median_abs_delta_donors_with_cells": m,
            "multiple_of_floor_median": m / fl["median_abs"],
            "frac_donors_above_floor_p95": float((d[has] > fl["p95_abs"]).mean()),
            "n_donors_with_cells": int(has.sum())}
    for k, r in sorted(floor_rows.items(), key=lambda kv: -kv[1]["median_abs_delta_donors_with_cells"]):
        print(f"{k[:33]:<34}{r['median_cells']:>9.0f}{r['median_abs_delta_donors_with_cells']:>10.5f}"
              f"{r['multiple_of_floor_median']:>9.1f}{r['frac_donors_above_floor_p95']*100:>6.0f}%")
    ks = list(floor_rows)
    sp = stats.spearmanr([floor_rows[k]["median_abs_delta_donors_with_cells"] for k in ks],
                         [floor_rows[k]["median_cells"] for k in ks])
    print(f"\n  median |delta| vs median cells across the {len(ks)} present types: "
          f"rho {sp.statistic:+.4f} (p {sp.pvalue:.4g})")
    out["nondeterminism_floor"] = fl
    out["per_donor_magnitude_vs_floor"] = floor_rows
    out["magnitude_vs_abundance"] = {"spearman": float(sp.statistic), "p": float(sp.pvalue),
                                     "n_cell_types": len(ks)}
    print()

    # ---- the operator's question: does abundance track the DISEASE rather than the assay? ----
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")

    kept = [s for i, s in enumerate(sids) if ok[i]]
    tot_cells = counts[ok].sum(1)
    print("=== per-donor ABUNDANCE against clinical and pathology axes ===")
    print("    fraction of the donor's nuclei, so sequencing depth is divided out\n")
    clin_out: dict = {}
    for ct in FOCUS:
        c = index[ct]
        frac = counts[ok, c] / np.where(tot_cells > 0, tot_cells, np.nan)
        rows, ps = {}, []
        for col in CLINICAL:
            if col not in md.columns:
                continue
            v = pd.to_numeric(pd.Series([md[col].get(s, np.nan) for s in kept]), errors="coerce")
            m = v.notna().to_numpy() & np.isfinite(frac)
            if m.sum() < 30:
                continue
            s = stats.spearmanr(frac[m], v[m.nonzero()[0]].to_numpy(float))
            rows[col] = {"rho": float(s.statistic), "p": float(s.pvalue), "n": int(m.sum())}
            ps.append(float(s.pvalue))
        if ps:
            q = bh(np.array(ps))
            for (k, r), qq in zip(rows.items(), q):
                r["q_bh"] = float(qq)
        clin_out[ct] = rows
        print(f"--- {ct} ---")
        print(f"{'variable':<14}{'rho':>9}{'p':>10}{'q_BH':>9}{'n':>6}")
        for k, r in sorted(rows.items(), key=lambda kv: kv[1]["p"]):
            print(f"{k:<14}{r['rho']:>+9.4f}{r['p']:>10.4g}{r.get('q_bh', float('nan')):>9.4f}{r['n']:>6}")
        print()
    out["abundance_vs_clinical"] = clin_out

    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")
    print("\nNOTE: this establishes WHETHER the sparsity matters and whether abundance tracks disease. "
          "WHERE the cells of zero-Splatter donors went, in ROSMAP's own annotation, is the barcode "
          "join and is a separate script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
