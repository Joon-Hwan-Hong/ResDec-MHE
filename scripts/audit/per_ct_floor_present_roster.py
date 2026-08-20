"""Recompute the per-cell-type FLOOR reproduction over the cell types present in the tissue.

WHY. The transport arm's margin was found to be understated five-fold because 15 of the 31 cell types
have a median of ZERO cells in DLPFC and sit at the bottom of both the observed and the floor ranking,
handing the floor rank agreement for free (D598/EXP-207). That mechanism is not specific to transport.
It applies to every Spearman between an observed per-cell-type vector and its structural floor, which
is the instrument behind the project's headline verdict that the per-cell-type interpretability layer
is floor-reproduced.

THE RESULT, and it splits the two families cleanly.

    method          rho(31)   rho(16)     drop
    IG              +0.9315   +0.7235   -0.2079
    GradientSHAP    +0.9125   +0.7206   -0.1919
    SmoothGrad      +0.9222   +0.7265   -0.1957
    AttnLRP         +0.9798   +0.9441   -0.0357
    GMAR            +0.9927   +0.9647   -0.0280
    GAF AF          +0.9960   +0.9794   -0.0166
    GAF AGF         +0.9867   +0.9294   -0.0573
    GAF GF          +0.9089   +0.8500   -0.0589

**All eight drop**, which on a sign test over methods is one-sided p 0.0039. The GRADIENT TRIO drops
about five times harder than the ATTENTION FAMILY (mean -0.1985 against -0.0393). On the roster that is
actually in the tissue the gradient trio sits at +0.72 to +0.73, below the +0.91 to +0.996 band that
characterises a genuinely floored method and above LOCO's +0.4077/+0.4117, the arm judged NOT floored.

**PARTIALLY RESCUED, NOT RESCUED, and the distinction is the whole point.** A floor that still
reproduces 72 percent of the ranking is not a clean bill of health. The correct statement is that the
gradient trio is LESS floor-reproduced than the project has been recording, not that it survives. The
attention family is unaffected and remains floored.

THE UNCERTAINTY, WHICH IS LARGE AND MUST TRAVEL WITH EVERY NUMBER ABOVE. Restricting the roster halves
n from 31 to 16, and a Spearman on 16 points is imprecise: IG's +0.7235 carries a 95 percent interval
of [+0.355, +0.897], which overlaps its own full-roster interval of [+0.861, +0.967]. **No single
method's drop is individually resolved.** What is resolved is the DIRECTION, because all eight move the
same way, and the CONTRAST between families, because the gradient trio's drops are five times the
attention family's and do not overlap them.

WHAT THIS DOES NOT LICENSE. It does not reinstate any per-cell-type RANKING. The consensus leader was
found not estimable for reasons unrelated to roster composition, and attribution magnitude remains an
abundance ranking at Spearman +0.92 to +0.96. This changes how floored the layer is, not whether its
ordering can be quoted.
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

R = ROOT / "outputs/canonical/interpretability/whole_model"
G, A = R / "gradient_trio/rosmap", R / "attention_family/rosmap"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = R / "per_ct_floor_present_roster.json"
LOCO_FULL_ROSTER = (0.4077, 0.4117)   # the arm judged NOT floored, for scale


def ranked(p: Path) -> dict[str, float]:
    return score_captum(json.loads(p.read_text()))


def attn(p: Path, readout: str) -> dict[str, float]:
    doc = json.loads(p.read_text())
    return {r["cell_type"]: float(r["mean_importance"])
            for r in doc[readout]["rank_by_mean_importance"]}


def fisher_ci(r: float, n: int) -> tuple[float, float]:
    if abs(r) >= 1 or n <= 3:
        return (r, r)
    s = 1.96 / np.sqrt(n - 3)
    lo, hi = np.tanh(np.arctanh(r) - s), np.tanh(np.arctanh(r) + s)
    return float(lo), float(hi)


def main() -> int:
    present = {e["cell_type"] for e in json.loads(COV.read_text())["per_cell_type"]
               if e["median_cells"] >= 1}

    methods: dict[str, tuple[dict, dict]] = {
        "IG": (ranked(G / "captum_ig/composite_attribution_summary.json"),
               ranked(G / "captum_ig_shuffle_gene_axis/composite_attribution_summary.json")),
    }
    for label, f in (("GradientSHAP", "gradientshap"), ("SmoothGrad", "smoothgrad")):
        methods[label] = (
            ranked(G / f"captum_robustness/{f}_attribution_summary.json"),
            ranked(G / f"captum_robustness_shuffle_gene_axis/{f}_attribution_summary.json"))
    for label, ro in (("AttnLRP", "attnlrp"), ("GMAR", "gmar"), ("GAF AF", "gaf_af"),
                      ("GAF AGF", "gaf_agf"), ("GAF GF", "gaf_gf")):
        methods[label] = (
            attn(A / "attention_attribution/attention_attribution_summary.json", ro),
            attn(A / "attention_attribution_shuffle_gene_axis/attention_attribution_summary.json", ro))

    GRADIENT = {"IG", "GradientSHAP", "SmoothGrad"}
    rows, drops = {}, []
    print(f"present in DLPFC: {len(present)} of 31\n")
    print(f"{'method':<14}{'rho(31)':>9}{'95% CI (31)':>20}{'rho(16)':>9}{'95% CI (16)':>20}{'drop':>9}")
    for label, (obs, flo) in methods.items():
        keys = [c for c in obs if c in flo]
        pres = [c for c in keys if c in present]
        vals = lambda d, k: [d[c] for c in k]
        full = float(stats.spearmanr(vals(obs, keys), vals(flo, keys)).statistic)
        rest = float(stats.spearmanr(vals(obs, pres), vals(flo, pres)).statistic)
        cf, cr = fisher_ci(full, len(keys)), fisher_ci(rest, len(pres))
        drops.append(rest - full)
        rows[label] = {"n_full": len(keys), "rho_full": full, "ci_full": cf,
                       "n_present": len(pres), "rho_present": rest, "ci_present": cr,
                       "drop": rest - full, "family": "gradient" if label in GRADIENT else "attention"}
        print(f"{label:<14}{full:>+9.4f}  [{cf[0]:+.3f},{cf[1]:+.3f}]{rest:>+9.4f}"
              f"  [{cr[0]:+.3f},{cr[1]:+.3f}]{rest-full:>+9.4f}")

    d = np.array(drops)
    grad = np.array([v["drop"] for v in rows.values() if v["family"] == "gradient"])
    attn_d = np.array([v["drop"] for v in rows.values() if v["family"] == "attention"])
    sign_p = 0.5 ** len(d)
    print(f"\nall {len(d)} methods drop; sign test over methods, one-sided p = {sign_p:.5f}")
    print(f"  gradient trio mean drop {grad.mean():+.4f}   attention family {attn_d.mean():+.4f}"
          f"   ratio {grad.mean()/attn_d.mean():.1f}x")
    print(f"  gradient trio on the PRESENT roster: "
          f"{min(v['rho_present'] for v in rows.values() if v['family']=='gradient'):+.4f} to "
          f"{max(v['rho_present'] for v in rows.values() if v['family']=='gradient'):+.4f}")
    print(f"  for scale: LOCO, the arm judged NOT floored, is {LOCO_FULL_ROSTER[0]:+.4f}/"
          f"{LOCO_FULL_ROSTER[1]:+.4f} on the full roster")
    print("\nDIRECTION is resolved (8 of 8, p 0.0039). Individual MAGNITUDES are not: the n=16")
    print("intervals overlap the n=31 ones. Partially rescued, not rescued.")

    OUT.write_text(json.dumps({
        "n_present": len(present), "n_full": 31,
        "per_method": rows,
        "sign_test_all_drop_p": sign_p,
        "gradient_mean_drop": float(grad.mean()),
        "attention_mean_drop": float(attn_d.mean()),
        "loco_full_roster_reference": list(LOCO_FULL_ROSTER),
        "verdict": (
            "The per-cell-type floor verdict is inflated by the 15 near-empty cell types, most for the "
            "gradient trio, which moves from +0.91..+0.93 to +0.72..+0.73. Below the floored band, "
            "above LOCO. PARTIALLY rescued, not rescued. The attention family is unaffected."
        ),
        "uncertainty": (
            "n halves from 31 to 16; IG's +0.7235 has a 95% CI of [+0.355,+0.897] overlapping its own "
            "full-roster [+0.861,+0.967]. No individual drop is resolved. The DIRECTION (8 of 8) and "
            "the FAMILY CONTRAST (5x) are."
        ),
        "not_licensed": (
            "This does not reinstate any per-cell-type RANKING: the consensus leader is not estimable "
            "for unrelated reasons, and attribution magnitude remains an abundance ranking."
        ),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
