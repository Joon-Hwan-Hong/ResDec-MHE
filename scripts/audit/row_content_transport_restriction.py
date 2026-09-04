"""Does the transport recover when the comparison is restricted to rows that CONTAIN the same thing?

WHY THIS EXISTS. The residual-arm leave-one-cell-type-out ordering does not transport from ROSMAP to
SEA-AD (mean Spearman -0.1080 on the rank field, -0.0762 on the R2 field, against +0.3415 across
retraining inside ROSMAP). The standing explanation is the shared Allen ABC / Siletti vocabulary, and the
evidence for it is LABEL purity measured on SEA-AD's own annotation: restricting the ordering to the nine
labels at purity >= 0.65 lifts the R2 field to +0.3700 and leaves the rank field at -0.0293.

**LABEL PURITY IS THE WRONG LAYER FOR THIS CLAIM AND THIS SCRIPT MEASURES THE RIGHT ONE.** The model does
not read a label. It reads a per-cell-type pseudobulk row, and our leave-one-cell-type-out is zero-out
ablation of exactly that row at inference with no refitting. A label can be impure while the row it backs
still contains the same thing in both cohorts, and a label can be pure while the row differs. So the
restriction that tests the vocabulary explanation is one built on ROW CONTENT.

THE ROW-CONTENT SCORE. Per cell type, take the donor-mean pseudobulk row over the deployed 4,785-gene
panel in each cohort and correlate the two. Two versions, because they answer different questions:

  raw       correlation of the row itself. Dominated by how much a gene is expressed anywhere, so every
            pair scores high and it discriminates almost nothing. Reported so that is visible rather
            than assumed.
  centred   correlation after subtracting, gene by gene, the mean across that cohort's cell types. This
            is the cell type's own profile, the part that makes it that cell type, and it is the score
            the restriction uses.

THE ABUNDANCE CONTROL IS NOT OPTIONAL. A donor-mean row built from two nuclei is noisier than one built
from five hundred, so a cross-cohort correlation of rows is a candidate abundance ranking before it is
anything else, and this project has already had one per-cell-type ranking dissolve into exactly that. The
Spearman between the row-content score and median cells per donor is computed over the same 16 present
cell types and printed beside every restricted number. If the score is an abundance ranking, the
restriction is a power filter and must be read as one.

THE RESTRICTION IS SWEPT, NOT THRESHOLDED ONCE. A single cut chosen after seeing the data would carry no
weight. The agreement is reported across a grid, so a real mechanism shows as a trend and a spurious one
as a single lucky threshold. The label-purity restriction is recomputed here on the same LOCO artifacts
so the two instruments sit beside each other under one computation.

PRECONDITION. The unrestricted transport must reproduce the registered -0.1080 and -0.0762 before any
restricted number is printed.

TEN SEA-AD REGIONS ARE TEN TISSUES FROM THE SAME APPROXIMATELY 84 DONORS. Agreement across them is
CONSISTENCY, never replication, and nothing here builds a denominator by multiplying regions.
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
PRE = ROOT / "data/precomputed"
SEAAD_PB = ROOT / "outputs/replication/seaad/pseudobulk"
ROSMAP_LOCO = ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
SEAAD_LOCO = ROOT / "outputs/replication/seaad/whole_model/loco"
PURITY = ROOT / "outputs/canonical/interpretability/_abc_purity_16.json"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/row_content_transport_restriction.json"

REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
FIELDS = ("residual_delta_spearman", "delta_r2_vs_canonical")
# The registered unrestricted values this must reproduce before anything else is believed.
REGISTERED = {"residual_delta_spearman": -0.1080, "delta_r2_vs_canonical": -0.0762}
REGISTERED_TOL = 5e-4
GRID = (0.0, 0.50, 0.65, 0.75, 0.85, 0.90, 0.92, 0.94)


def present_abundance() -> dict[str, float]:
    """Median cells per donor for each present cell type, from the artifact the LOCO controls use."""
    cov = json.loads(COV.read_text())["per_cell_type"]
    return {e["cell_type"]: float(e["median_cells"]) for e in cov if e["median_cells"] >= 1}


def present_cell_types() -> list[str]:
    """The 16 cell types with a median of at least one cell per donor in the deployed tissue.

    The other 15 of the 31 names carry a median of zero cells, cannot support a per-cell-type
    statistic, and including them would let a roster artifact masquerade as an ordering.
    """
    cov = json.loads(COV.read_text())["per_cell_type"]
    return [e["cell_type"] for e in cov if e["median_cells"] >= 1]


def donor_mean_rows(files: list[str], want_median: bool = False):
    """Mean pseudobulk row per cell type over the donors that HAVE that cell type, plus the counts.

    Averaging over all donors including the ones with an all-zero row would shrink a sparse cell
    type's profile toward zero by exactly its absence rate, which would then be read as a content
    difference between cohorts that sample it at different rates. Only donors with cells contribute.
    """
    total, n_donor, order, counts = None, None, None, []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        if order is None:
            order = list(d["cell_type_order"])
            total = np.zeros((len(order), d["pseudobulk"].shape[1]), dtype=np.float64)
            n_donor = np.zeros(len(order), dtype=np.int64)
        elif list(d["cell_type_order"]) != order:
            raise RuntimeError(f"{f}: cell_type_order differs from the first donor's")
        pb, cnt = d["pseudobulk"].numpy(), d["cell_counts"].numpy()
        has = cnt > 0
        total[has] += pb[has]
        n_donor[has] += 1
        counts.append(cnt)
    mean = np.divide(total, np.maximum(n_donor, 1)[:, None])
    if want_median:
        return mean, n_donor, order, np.median(np.array(counts), axis=0)
    return mean, n_donor, order


def row_agreement(a: np.ndarray, b: np.ndarray, keep: list[int]) -> dict[str, dict[str, float]]:
    """Cross-cohort agreement of each kept row, raw and after centring across cell types."""
    ac = a[keep] - a[keep].mean(0, keepdims=True)
    bc = b[keep] - b[keep].mean(0, keepdims=True)

    def safe(x, y, kind):
        # A cell type a region never sampled has an all-zero row, and a correlation against a
        # constant is undefined rather than zero. Return NaN so the restriction drops it instead of
        # silently ranking it at the bottom of the grid.
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            return float("nan")
        return (float(np.corrcoef(x, y)[0, 1]) if kind == "pearson"
                else float(stats.spearmanr(x, y).statistic))

    out = {}
    for j, i in enumerate(keep):
        out[i] = {
            "raw_pearson": safe(a[i], b[i], "pearson"),
            "raw_spearman": safe(a[i], b[i], "spearman"),
            "centred_pearson": safe(ac[j], bc[j], "pearson"),
            "centred_spearman": safe(ac[j], bc[j], "spearman"),
        }
    return out


def loco_vector(path: Path, field: str, names: list[str]) -> np.ndarray:
    rows = json.loads(path.read_text())["per_cell_type"]
    by = {r["cell_type"]: r[field] for r in rows}
    return np.array([by[n] for n in names], dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", default="centred_spearman",
                    choices=["centred_spearman", "centred_pearson", "raw_spearman", "raw_pearson"],
                    help="the row-content score the restriction is swept over")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the unrestricted transport does not reproduce the registered value")
    args = ap.parse_args()

    present = present_cell_types()
    r_mean, r_n, order = donor_mean_rows(sorted(glob.glob(str(PRE / "*.pt"))))
    keep = [order.index(n) for n in present]

    per_region_scores, per_region_rows, seaad_median_cells = {}, {}, {}
    for region in REGIONS:
        files = sorted(glob.glob(str(SEAAD_PB / region / "*.pt")))
        if not files:
            continue
        s_mean, s_n, s_order, s_med = donor_mean_rows(files, want_median=True)
        seaad_median_cells[region] = {order[i]: s_med[i] for i in range(len(order))}
        if s_order != order:
            raise RuntimeError(f"{region}: cell_type_order differs from ROSMAP's")
        ag = row_agreement(r_mean, s_mean, keep)
        per_region_scores[region] = {order[i]: v for i, v in ag.items()}
        per_region_rows[region] = {order[i]: {"rosmap_donors_with_the_type": int(r_n[i]),
                                              "seaad_donors_with_the_type": int(s_n[i])}
                                   for i in keep}

    # The unrestricted transport, recomputed here so the restricted numbers come from one code path.
    transport = {}
    for field in FIELDS:
        r_vec = loco_vector(ROSMAP_LOCO, field, present)
        per_region = {}
        for region in per_region_scores:
            s_vec = loco_vector(SEAAD_LOCO / region / "loco_per_celltype.json", field, present)
            per_region[region] = {"rosmap": r_vec, "seaad": s_vec}
        rhos = [float(stats.spearmanr(v["rosmap"], v["seaad"]).statistic)
                for v in per_region.values()]
        transport[field] = {"per_region": per_region, "mean_rho_all16": float(np.mean(rhos)),
                            "rhos_all16": rhos}

    pre = {f: {"registered": REGISTERED[f], "recomputed": transport[f]["mean_rho_all16"],
               "abs_diff": abs(REGISTERED[f] - transport[f]["mean_rho_all16"]),
               "agree": abs(REGISTERED[f] - transport[f]["mean_rho_all16"]) <= REGISTERED_TOL}
           for f in FIELDS}
    ok = all(v["agree"] for v in pre.values())

    purity = json.loads(PURITY.read_text())["purity"]
    # One score per cell type, so the row-content restriction has the same SHAPE as the label-purity
    # one, which is a per-cell-type mean over the ten regions. A per-region cut and a per-cell-type
    # cut are different restrictions and both are reported rather than one standing for the other.
    median_score = {n: float(np.nanmedian([per_region_scores[r][n][args.score]
                                           for r in per_region_scores]))
                    for n in present}

    def sweep(select) -> dict:
        """Mean cross-cohort Spearman when the ordering is cut to the cell types `select` keeps."""
        out = {}
        for field in FIELDS:
            per_thr = []
            for thr in GRID:
                rhos, ns = [], []
                for region, v in transport[field]["per_region"].items():
                    scores = {n: select(region, n) for n in present}
                    idx = [k for k, n in enumerate(present)
                           if np.isfinite(scores[n]) and scores[n] >= thr]
                    if len(idx) < 3:
                        continue
                    rhos.append(float(stats.spearmanr(v["rosmap"][idx], v["seaad"][idx]).statistic))
                    ns.append(len(idx))
                per_thr.append({"threshold": thr,
                                "mean_rho": float(np.mean(rhos)) if rhos else None,
                                "n_regions": len(rhos),
                                "median_n_types": float(np.median(ns)) if ns else None})
            out[field] = per_thr
        return out

    payload = {
        "estimand": (
            "Mean cross-cohort Spearman of the residual-arm leave-one-cell-type-out ordering, ROSMAP "
            "against each SEA-AD region, under restrictions of the cell-type set. Our LOCO is zero-out "
            "ablation of a cell type's pseudobulk row at inference with no refitting, so it is partial "
            "occlusion of that feature block rather than the literature's leave-one-covariate-out."),
        "precondition_unrestricted_reproduces_registered": {**pre, "all_agree": ok},
        "row_content_scores": per_region_scores,
        "row_content_support": per_region_rows,
        "score_used": args.score,
        "sweep_by_row_content": sweep(lambda r, n: per_region_scores[r][n][args.score]),
        "sweep_by_row_content_median_over_regions": sweep(lambda r, n: median_score[n]),
        "sweep_by_label_purity": sweep(lambda r, n: purity[n]),
        "benchmarks": {
            "within_rosmap_retraining_5_seeds": 0.3415,
            "within_rosmap_donor_bootstrap_one_model": 0.5735,
            "chance_null_16_item_orderings": {"mean": -0.0012, "sd": 0.2609},
        },
        "bounds": (
            "n falls as either threshold rises and the chance null WIDENS as n falls, so a higher mean "
            "at a smaller n is not a stronger result; the trend across the grid carries this rather "
            "than any single cut. The model is badly miscalibrated on SEA-AD (occluded R2 -1.8 to "
            "-5.1), so a LOCO delta taken there is a weaker instrument than the same delta at home "
            "even where it is internally stable. Ten regions are ten tissues from the same "
            "approximately 84 donors."),
    }
    payload["unrestricted_transport"] = {f: transport[f]["mean_rho_all16"] for f in FIELDS}

    # THE ABUNDANCE CONTROL. n = 16, the present roster, the same instrument and the same n this
    # project used on the LOCO ordering itself.
    abundance = present_abundance()
    ab = np.array([abundance[n] for n in present])
    sc = np.array([median_score[n] for n in present])
    seaad_cells = {n: float(np.median([seaad_median_cells[r][n] for r in seaad_median_cells]))
                   for n in present}
    sa = np.array([seaad_cells[n] for n in present])
    fin = np.isfinite(sc)
    payload["abundance_control"] = {
        "n_cell_types": int(fin.sum()),
        "rosmap_median_cells_per_donor": {n: abundance[n] for n in present},
        "seaad_median_cells_per_donor_median_over_regions": seaad_cells,
        "row_content_vs_rosmap_abundance": {
            "spearman": float(stats.spearmanr(sc[fin], ab[fin]).statistic),
            "p": float(stats.spearmanr(sc[fin], ab[fin]).pvalue)},
        "row_content_vs_seaad_abundance": {
            "spearman": float(stats.spearmanr(sc[fin], sa[fin]).statistic),
            "p": float(stats.spearmanr(sc[fin], sa[fin]).pvalue)},
        "reading": (
            "A positive correlation means the row-content restriction is partly a power filter: rows "
            "backed by more cells are estimated better and therefore agree better. Report the "
            "restricted transport WITH this number, never without it."),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, default=float))

    print(f"PRECONDITION, unrestricted transport reproduces the registered value: {ok}")
    for f, v in pre.items():
        print(f"    {f:26s} registered {v['registered']:+.4f}  recomputed "
              f"{v['recomputed']:+.4f}  diff {v['abs_diff']:.2e}")
    print(f"\nROW-CONTENT score per cell type, {args.score}, ROSMAP against each SEA-AD region")
    hdr = f"{'cell type':36s} " + " ".join(f"{r:>6s}" for r in per_region_scores) + f" {'median':>8s}"
    print(hdr)
    print("-" * len(hdr))
    med = {}
    for n in present:
        vals = [per_region_scores[r][n][args.score] for r in per_region_scores]
        med[n] = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else float("nan")
        print(f"{n:36s} " + " ".join(f"{v:+6.2f}" for v in vals) + f" {med[n]:+8.2f}")
    print("\nTRANSPORT under each restriction (mean cross-cohort Spearman)")
    for label, key in (("row content, per region", "sweep_by_row_content"),
                       ("row content, per cell type", "sweep_by_row_content_median_over_regions"),
                       ("label purity", "sweep_by_label_purity")):
        print(f"  by {label}:")
        for field in FIELDS:
            cells = " ".join(
                f"{e['threshold']:.2f}:{e['mean_rho']:+.4f}(n{e['median_n_types']:.0f})"
                if e["mean_rho"] is not None else f"{e['threshold']:.2f}:--"
                for e in payload[key][field])
            print(f"    {field:26s} {cells}")
    ac = payload["abundance_control"]
    print(f"\nABUNDANCE CONTROL, n={ac['n_cell_types']}: row-content score against median cells per "
          f"donor\n    ROSMAP  rho {ac['row_content_vs_rosmap_abundance']['spearman']:+.4f} "
          f"p {ac['row_content_vs_rosmap_abundance']['p']:.4f}"
          f"    SEA-AD  rho {ac['row_content_vs_seaad_abundance']['spearman']:+.4f} "
          f"p {ac['row_content_vs_seaad_abundance']['p']:.4f}")
    print(f"\nwrote {OUT}")
    if args.strict and not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
