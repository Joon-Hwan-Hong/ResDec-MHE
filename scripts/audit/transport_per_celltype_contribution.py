"""Which cell types carry the cross-cohort transportable signal, and closing EXP-219's PROSE-ONLY gap.

WHY THIS IS THE PRIORITY-2 DELIVERABLE. The standing instruction is to build biology on what SURVIVES
its floor, and the arm that survives is cross-cohort TRANSPORT: the margin over the abundance-preserving
`gene_axis` floor is +0.1335 with 30 of 30 method-by-region cells positive on the present roster. But
that is one number for the whole roster. It says the model's cell-type attribution ordering transports
from ROSMAP to SEA-AD; it does not say WHICH populations carry that agreement, which is the part that
could be biology.

THE STATISTIC. For each of the 3 gradient methods and 10 SEA-AD regions, the transport margin is
`rho(ROSMAP_observed, region_observed) - rho(ROSMAP_floor, region_floor)` over the present roster. Drop
one cell type from the roster, recompute both terms, and the difference

    contribution(c) = margin_with_c - margin_without_c

is how much of the cross-cohort agreement that cell type is responsible for. **Positive means removing
it LOWERS the margin**, i.e. it carries transportable signal. It is computed on the MARGIN and never on
the raw concordance, because the raw ordering is largely floor: the empty and near-empty types hand the
floor rank agreement for free from anatomy, which is exactly what made the full 31-type roster
understate this arm five-fold.

THE STABILITY ESTIMATE IS THE POINT, NOT THE RANKING. A Spearman over 16 units moves when any one is
dropped, so a single contribution value is noise. Each cell type gets 30 of them, one per
(method, region) cell, and what is reported is the mean WITH the count of positive cells beside it. A
cell type that is positive in 30 of 30 is saying something; one that is positive in 17 of 30 is not.
The 10 regions are ten tissues from the same ~84 donors and the 3 methods are variants of one gradient
family, so these 30 are NOT 30 independent replicates, and the count is a consistency measure rather
than a significance test.

AND IT CLOSES A GAP THIS AUDIT LEFT OPEN. EXP-219 quotes Spearman(|per-CT attribution|, median cells)
-0.6206 and Spearman(LOCO importance, |attribution|) +0.4618, and the reproducer written for it had to
mark both PROSE-ONLY because no persisted per-cell-type attribution vector was found. It is here:
`score_captum` builds exactly that vector from the stored IG summary. Both numbers are recomputed and
checked against the record.

GUARD. The reconstruction must reproduce the STORED IG/MEC observed concordance and gene_axis floor to
1e-6 before any derived number is trusted, the same precondition the roster recomputation uses. A
pipeline that cannot reproduce the full number is measuring itself, not the biology.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
from src.analysis.whole_model.method_registry import score_captum  # noqa: E402

RO = ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap"
SE = ROOT / "outputs/replication/seaad/interpretability"
STORED = ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio_transport/gradient_trio_transport.json"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/whole_model/transport_per_celltype_contribution.json"

# The donor-mean arm, whose attributions measure deviation from a typical brain rather than from
# silence, read against the floor whose reference was permuted along with its input. Only IG has these
# artifacts, so this arm reports 10 (method, region) cells rather than 30, and says so.
AUDIT = ROOT / "outputs/audit_ig_baseline"
OUT_DM = AUDIT / "transport_per_celltype_contribution_donor_mean.json"

METHODS = ("ig", "gradientshap", "smoothgrad")
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
RECORDED_EXP219 = {"attribution_vs_abundance": -0.6206, "loco_vs_attribution": +0.4618}


def summary_path(root: Path, method: str, shuffle: str = "") -> Path:
    sfx = f"_shuffle_{shuffle}" if shuffle else ""
    if method == "ig":
        return root / f"captum_ig{sfx}" / "composite_attribution_summary.json"
    return root / f"captum_robustness{sfx}" / f"{method}_attribution_summary.json"


def donor_mean_paths(region: str) -> dict[str, Path]:
    """The four summaries of the donor-mean arm for one region.

    The producer appends its own ``_shuffle_<kind>`` suffix to whatever ``--out-dir`` it was given,
    which is why the ROSMAP floor directory carries the token twice. That doubled name is the real
    directory on disk, not a typo.
    """
    f = "composite_attribution_summary.json"
    return {
        "rosmap_observed": AUDIT / "captum_ig_donormean" / f,
        "rosmap_floor": AUDIT / "captum_ig_donormean_matchedfloor_shuffle_gene_axis" / f,
        "region_observed": AUDIT / "seaad_donormean" / region / f,
        "region_floor": AUDIT / "seaad_donormean_matchedfloor" / f"{region}_shuffle_gene_axis" / f,
    }


def vec(path: Path) -> dict[str, float]:
    return score_captum(json.loads(path.read_text()))


def rho(a, b, keys) -> float:
    return float(stats.spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arm", choices=["zero", "donor_mean_matched"], default="zero",
        help="Which attribution arm to compute contributions on. 'zero' (default) reproduces the "
             "result on record, from attributions taken against a zero reference. "
             "'donor_mean_matched' uses attributions taken against the fold's training-donor mean, "
             "read against a floor whose reference was permuted along with its input. Only IG has "
             "donor-mean artifacts, so that arm covers 10 (method, region) cells instead of 30.",
    )
    args = ap.parse_args()
    stored = json.loads(STORED.read_text())
    cov = {e["cell_type"]: e for e in json.loads(COV.read_text())["per_cell_type"]}
    med = {c: e["median_cells"] for c, e in cov.items()}

    ro_o, ro_f = vec(summary_path(RO, "ig")), vec(summary_path(RO, "ig", "gene_axis"))
    rg_o, rg_f = vec(summary_path(SE / "MEC", "ig")), vec(summary_path(SE / "MEC", "ig", "gene_axis"))
    keys_all = [c for c in ro_o if c in rg_o]
    sv = stored["results"]["ig"]["rosmap_vs_region"]["MEC"]
    for label, got, want in (("observed", rho(ro_o, rg_o, keys_all), sv["observed"]["spearman"]),
                             ("gene_axis floor", rho(ro_f, rg_f, keys_all),
                              sv["floor"]["gene_axis"]["floor_concordance"]["spearman"])):
        if abs(got - want) > 1e-6:
            raise SystemExit(f"GUARD FAILED on {label}: reconstructed {got:.6f} != stored {want:.6f}")
    print(f"guard: reconstruction reproduces the stored IG/MEC observed and floor to 1e-6 "
          f"over {len(keys_all)} units")

    keep = {c for c in med if med[c] >= 1}
    contrib: dict[str, list[float]] = {}
    n_cells = 0
    methods = METHODS if args.arm == "zero" else ("ig",)
    skipped: list[str] = []
    for m in methods:
        if args.arm == "zero":
            a_o, a_f = vec(summary_path(RO, m)), vec(summary_path(RO, m, "gene_axis"))
        for r in REGIONS:
            if args.arm == "zero":
                b_o = vec(summary_path(SE / r, m))
                b_f = vec(summary_path(SE / r, m, "gene_axis"))
            else:
                paths = donor_mean_paths(r)
                # A region whose donor-mean arm has not been run is SKIPPED and NAMED below. A
                # silently shortened roster would read as full coverage of the grid.
                if not all(q.exists() for q in paths.values()):
                    skipped.append(r)
                    continue
                a_o, a_f = vec(paths["rosmap_observed"]), vec(paths["rosmap_floor"])
                b_o, b_f = vec(paths["region_observed"]), vec(paths["region_floor"])
            ks = [c for c in a_o if c in b_o and c in keep]
            if len(ks) < 6:
                continue
            n_cells += 1
            full = rho(a_o, b_o, ks) - rho(a_f, b_f, ks)
            for c in ks:
                rest = [k for k in ks if k != c]
                loo = rho(a_o, b_o, rest) - rho(a_f, b_f, rest)
                contrib.setdefault(c, []).append(full - loo)
    if skipped:
        print(f"\n  NOT COVERED ({len(skipped)} of {len(REGIONS)} regions have no donor-mean arm "
              f"on disk): {', '.join(skipped)}")
    if n_cells == 0:
        raise SystemExit(f"no (method, region) cells available for arm {args.arm!r}")

    print(f"\nper-cell-type transport contribution over {n_cells} (method, region) cells, "
          f"roster of {len(contrib)} present types")
    print(f"{'cell type':<40}{'median cells':>13}{'mean contrib':>14}{'positive':>11}")
    rows = sorted(contrib.items(), key=lambda kv: -float(np.mean(kv[1])))
    out_rows = []
    for c, v in rows:
        v = np.array(v)
        pos = int((v > 0).sum())
        print(f"{c[:39]:<40}{med[c]:>13.0f}{v.mean():>+14.4f}{f'{pos}/{v.size}':>11}")
        out_rows.append({"cell_type": c, "median_cells": med[c], "mean_contribution": float(v.mean()),
                         "n_positive": pos, "n_cells": int(v.size)})

    # is the contribution ordering just abundance again? that is the standing hazard in this project
    cs = np.array([r["mean_contribution"] for r in out_rows])
    ms = np.array([r["median_cells"] for r in out_rows], float)
    ra = stats.spearmanr(cs, ms)
    print(f"\n  Spearman(transport contribution, median cells) = {ra.statistic:+.4f}  p {ra.pvalue:.4f}")
    print(f"  {'-> NOT an abundance ranking' if ra.pvalue > 0.05 else '-> tracks abundance; read with care'}")

    consistent = [r for r in out_rows if r["n_positive"] == r["n_cells"]]
    never = [r for r in out_rows if r["n_positive"] == 0]
    print(f"  positive in ALL {n_cells} cells: {len(consistent)} "
          f"({', '.join(r['cell_type'] for r in consistent) if consistent else 'none'})")
    print(f"  positive in NONE: {len(never)} "
          f"({', '.join(r['cell_type'] for r in never) if never else 'none'})")

    # CLOSE EXP-219's PROSE-ONLY gap: the attribution vector exists after all
    print("\nCLOSING EXP-219's PROSE-ONLY correlations with the ROSMAP IG vector:")
    pres = [c for c in ro_o if c in keep]
    att = np.array([abs(ro_o[c]) for c in pres])
    medv = np.array([med[c] for c in pres], float)
    imp = np.array([-cov[c]["delta_r2_full"] for c in pres])
    r1, r2 = stats.spearmanr(att, medv), stats.spearmanr(imp, att)
    for label, got, want in (("Spearman(|attribution|, median cells)", r1, RECORDED_EXP219["attribution_vs_abundance"]),
                             ("Spearman(LOCO importance, |attribution|)", r2, RECORDED_EXP219["loco_vs_attribution"])):
        agree = abs(got.statistic - want) < 0.05
        print(f"  {label:<42}{got.statistic:>+9.4f}  p {got.pvalue:.4f}   "
              f"recorded {want:+.4f}  {'AGREES' if agree else 'DIFFERS'}")

    res = {"n_method_region_cells": n_cells, "roster": len(contrib),
           "per_cell_type": out_rows,
           "spearman_contribution_vs_abundance": {"rho": float(ra.statistic), "p": float(ra.pvalue)},
           "positive_in_all_cells": [r["cell_type"] for r in consistent],
           "positive_in_no_cells": [r["cell_type"] for r in never],
           "exp219_closed": {
               "attribution_vs_abundance": {"recomputed": float(r1.statistic), "p": float(r1.pvalue),
                                            "recorded": RECORDED_EXP219["attribution_vs_abundance"]},
               "loco_vs_attribution": {"recomputed": float(r2.statistic), "p": float(r2.pvalue),
                                       "recorded": RECORDED_EXP219["loco_vs_attribution"]}},
           "bounds": ("The 30 (method, region) cells are NOT independent: ten regions are ten tissues "
                      "from the same ~84 donors and three methods are variants of one gradient family. "
                      "The positive count is a consistency measure, not a significance test. Dropping "
                      "one of 16 units moves a Spearman, so no single contribution value is meaningful.")}
    res["arm"] = args.arm
    if args.arm != "zero":
        res["regions_not_covered"] = skipped
        res["arm_note"] = (
            "Attributions taken against the fold's TRAINING-donor mean, read against a floor whose "
            "reference was permuted with the same order as its input. IG only, so these are 10 "
            "(method, region) cells at full coverage rather than 30, and the ordering here is NOT "
            "comparable cell-for-cell with the zero-baseline file: it is a different attribution.")
    # A separate file per arm. Writing both to one path would silently replace the result on record
    # with a differently-defined quantity that has the same shape.
    out = OUT if args.arm == "zero" else OUT_DM
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
