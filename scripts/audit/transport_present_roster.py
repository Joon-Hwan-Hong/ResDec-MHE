"""Recompute cross-cohort transport over the cell types actually present in DLPFC.

WHY. The transport concordance is a Spearman over a 31-cell-type roster, and 15 of those 31 have a
MEDIAN OF ZERO CELLS in this DLPFC cohort (D597/EXP-206). Their ROSMAP attribution is therefore derived
from essentially no data. They still occupy 15 of the 31 ranks on both sides of every correlation.

THIS OVERTURNS A RESULT REGISTERED THE SAME DAY. D591 reported that the two entorhinal regions are the
only place the profile fails to transport after the abundance-preserving floor is subtracted, negative
in 3 of 3 gradient methods, and called that deficit attribution-level rather than compositional.
**Restricted to the 16 present cell types the entorhinal deficit DISAPPEARS**, 6 of 6 negative becomes
0 of 6, so it was an artifact of scoring 15 near-empty units. That claim is retracted here.

AND THE ARM IS FAR STRONGER THAN RECORDED. The margin over the `gene_axis` floor goes from **+0.0258
with 23 of 30 (method x region) cells positive** to **+0.1335 with 30 of 30 positive**, a five-fold
increase. The surviving interpretability arm has been quoted at a fifth of its size.

THE MECHANISM, measured rather than asserted. Restricting moves BOTH terms in the same favourable
direction: for IG on DFC the observed concordance RISES 0.9090 -> 0.9441 while the floor FALLS
0.8343 -> 0.7471. The floor falls further than the observed rises. Both floor vectors place the empty
types consistently at the bottom of the ranking, so the floor collects rank agreement for free from
anatomy rather than from anything the model learned; removing those units removes that free agreement.
Note Spearman is not decomposable over subsets, so this is read off the full-versus-restricted values,
not off a correlation computed on the empty types alone.

THE BOUNDARY, STATED BECAUSE IT IS REAL. The effect is stable while the roster stays reasonably sized:
thresholds of median_cells >= 1, >= 10 and >= 30 give margins +0.1335, +0.1974 and +0.2484, all 30 of
30 positive, all with zero entorhinal negatives. At median_cells >= 100 the roster collapses to NINE
units and the result REVERSES (+0.0328, 17 of 30, entorhinal 6 of 6 negative). That threshold drops
Splatter, which every method ranks first, along with every other rare-but-genuinely-present type, and a
Spearman over nine points is not a usable instrument. The reversal is reported rather than hidden, and
the conclusion is limited to the range where the roster can support the statistic.

WHAT IS NOT FIXED HERE. The presence filter is built from DLPFC cell counts, so it removes units whose
ROSMAP side is empty. It cannot remove units whose SEA-AD REGION side is empty, because per-region cell
counts are not in the artifacts read here. A hippocampal type is empty in DLPFC and populated in HIP;
this filter catches that case. The reverse case, a type present in DLPFC and absent in some region, is
not addressed and would need the per-region counts.
"""

from __future__ import annotations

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
OUT = ROOT / "outputs/canonical/interpretability/whole_model/transport_present_roster.json"

METHODS = ("ig", "gradientshap", "smoothgrad")
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
ENTORHINAL = ("MEC", "LEC")


def summary_path(root: Path, method: str, shuffle: str = "") -> Path:
    sfx = f"_shuffle_{shuffle}" if shuffle else ""
    if method == "ig":
        return root / f"captum_ig{sfx}" / "composite_attribution_summary.json"
    return root / f"captum_robustness{sfx}" / f"{method}_attribution_summary.json"


def vec(path: Path) -> dict[str, float]:
    return score_captum(json.loads(path.read_text()))


def rho(a: dict[str, float], b: dict[str, float], keys: list[str]) -> float:
    return float(stats.spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def main() -> int:
    stored = json.loads(STORED.read_text())
    med = {e["cell_type"]: e["median_cells"]
           for e in json.loads(COV.read_text())["per_cell_type"]}

    # PRECONDITION: the reconstruction must reproduce the stored values before any restricted number
    # is trusted. A restricted figure computed by a pipeline that cannot reproduce the full one would
    # be measuring the reimplementation, not the roster.
    ro_o, ro_f = vec(summary_path(RO, "ig")), vec(summary_path(RO, "ig", "gene_axis"))
    rg_o, rg_f = vec(summary_path(SE / "MEC", "ig")), vec(summary_path(SE / "MEC", "ig", "gene_axis"))
    keys_all = [c for c in ro_o if c in rg_o]
    sv = stored["results"]["ig"]["rosmap_vs_region"]["MEC"]
    for label, got, want in (("observed", rho(ro_o, rg_o, keys_all), sv["observed"]["spearman"]),
                             ("gene_axis floor", rho(ro_f, rg_f, keys_all),
                              sv["floor"]["gene_axis"]["floor_concordance"]["spearman"])):
        assert abs(got - want) < 1e-6, f"{label}: reconstructed {got:.6f} != stored {want:.6f}"
    print(f"reconstruction reproduces the stored IG/MEC observed and floor to 1e-6 over "
          f"{len(keys_all)} units")

    thresholds = [("all 31 (no filter)", -1), ("median_cells >= 1", 1), ("median_cells >= 10", 10),
                  ("median_cells >= 30", 30), ("median_cells >= 100", 100)]
    report: dict = {"thresholds": {}, "per_cell": {}}
    print(f"\n{'threshold':<24}{'units':>7}{'mean margin':>13}{'positive':>10}{'entorhinal neg':>16}")
    for label, thr in thresholds:
        keep = {c for c in med if med[c] >= thr} if thr > 0 else set(med)
        margins, ent, cells = [], [], {}
        for m in METHODS:
            a_o, a_f = vec(summary_path(RO, m)), vec(summary_path(RO, m, "gene_axis"))
            for r in REGIONS:
                b_o = vec(summary_path(SE / r, m))
                b_f = vec(summary_path(SE / r, m, "gene_axis"))
                ks = [c for c in a_o if c in b_o and c in keep]
                if len(ks) < 6:
                    continue
                obs, flo = rho(a_o, b_o, ks), rho(a_f, b_f, ks)
                margins.append(obs - flo)
                cells[f"{m}/{r}"] = {"n_units": len(ks), "observed": obs, "floor": flo,
                                     "margin": obs - flo}
                if r in ENTORHINAL:
                    ent.append(obs - flo)
        mg = np.array(margins)
        report["thresholds"][label] = {
            "n_units": len(ks), "mean_margin": float(mg.mean()),
            "n_positive": int((mg > 0).sum()), "n_cells": int(mg.size),
            "n_entorhinal_negative": int(sum(e < 0 for e in ent)), "n_entorhinal": len(ent),
        }
        if thr == 1:
            report["per_cell"] = cells
        print(f"{label:<24}{len(ks):>7}{mg.mean():>+13.4f}"
              f"{f'{int((mg > 0).sum())}/{mg.size}':>10}{f'{sum(e < 0 for e in ent)}/{len(ent)}':>16}")

    print("\nMECHANISM, IG on DFC, full 31 versus present 16:")
    ks16 = [c for c in ro_o if c in rg_o and med.get(c, 0) >= 1]
    d_o, d_of = vec(summary_path(SE / "DFC", "ig")), vec(summary_path(SE / "DFC", "ig", "gene_axis"))
    print(f"  observed {rho(ro_o, d_o, keys_all):+.4f} -> {rho(ro_o, d_o, ks16):+.4f}   (rises)")
    print(f"  floor    {rho(ro_f, d_of, keys_all):+.4f} -> {rho(ro_f, d_of, ks16):+.4f}   (falls further)")
    print("  the floor collects rank agreement for free from the empty types sitting at the bottom")
    print("  of both vectors; removing them removes that free agreement.")

    report["retraction"] = (
        "D591's entorhinal finding is RETRACTED. Restricted to the 16 present cell types the "
        "entorhinal margin deficit goes from 6 of 6 negative to 0 of 6, so it was an artifact of "
        "scoring 15 near-empty units, not an attribution-level effect."
    )
    report["headline"] = (
        "Margin over the gene_axis floor is +0.1335 with 30 of 30 positive on the 16 present cell "
        "types, against +0.0258 with 23 of 30 on the full 31. The surviving interpretability arm was "
        "being quoted at a fifth of its size."
    )
    report["boundary"] = (
        "Stable for median_cells >= 1, >= 10 and >= 30. REVERSES at >= 100, where the roster collapses "
        "to 9 units and drops Splatter and every rare-but-present type; a Spearman over 9 points is "
        "not a usable instrument. Conclusion limited to the range where the roster supports the statistic."
    )
    report["not_fixed"] = (
        "The filter uses DLPFC counts, so it removes units whose ROSMAP side is empty. It cannot "
        "remove units whose SEA-AD REGION side is empty; that needs per-region cell counts."
    )
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
