"""Does the per-cell-type attribution ORDERING itself survive moving the IG baseline off zero?

WHY THIS IS SEPARATE FROM TRANSPORT. Transport asks whether ROSMAP's ordering agrees with a SEA-AD
region's. This asks something prior and simpler: within ONE cohort, is the ordering under a
donor-mean reference even the same ordering as the one under a zero reference? If it is not, then
every per-cell-type statement this project has made from the zero-baseline artifacts is a statement
about a different quantity, and that has to be known before any of them is re-quoted.

WHAT IS REPORTED, AND WHY NOT A SINGLE RANK CORRELATION. Three readings, because they fail
differently:

  1. **Spearman over the present roster.** The overall agreement of the two orderings.
  2. **The TOP-3 SET.** This project's own finding is that only the top-3 SET is estimable, not the
     leader within it (the consensus leader is not identifiable). So set overlap, not rank equality,
     is the reportable unit, and it is reported as an intersection rather than a correlation.
  3. **Where each cell type moved.** A high Spearman with one population falling from 1st to 9th is
     not "the ordering survived", and a mean hides exactly that.

THE ROSTER IS THE 16 PRESENT CELL TYPES. Fifteen of the 31 have a median of zero cells in this
cohort, and they sit at the bottom of every vector, so including them inflates any agreement
statistic with free rank matches that come from anatomy rather than from the model.

WHAT THIS CANNOT SAY. Agreement between the two orderings does NOT make either one reportable
biology. Both are magnitude rankings, and per-cell-type magnitude has been reproduced by an
abundance-preserving control on every arm tried. This measures whether the baseline change moved the
ordering, nothing more.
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

SUMMARY = "composite_attribution_summary.json"
ZERO = ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/captum_ig"
DONOR_MEAN = ROOT / "outputs/audit_ig_baseline/captum_ig_donormean"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/audit_ig_baseline/per_celltype_ordering_by_baseline.json"


def vec(d: Path) -> dict[str, float]:
    p = d / SUMMARY
    if not p.exists():
        raise SystemExit(f"missing summary: {p}")
    return score_captum(json.loads(p.read_text()))


def main() -> int:
    med = {e["cell_type"]: e["median_cells"]
           for e in json.loads(COV.read_text())["per_cell_type"]}
    z, d = vec(ZERO), vec(DONOR_MEAN)
    keys = [c for c in z if c in d and med.get(c, 0) >= 1]
    if len(keys) < 6:
        raise SystemExit(f"roster too small to rank: {len(keys)} units")

    zs = np.array([z[k] for k in keys])
    ds = np.array([d[k] for k in keys])
    r = stats.spearmanr(zs, ds)
    print(f"ROSMAP per-cell-type ordering, {len(keys)} present cell types")
    print(f"  Spearman(zero-baseline score, donor-mean score) = {r.statistic:+.4f}  p {r.pvalue:.4g}")

    zr = {k: i + 1 for i, k in enumerate(sorted(keys, key=lambda c: -z[c]))}
    dr = {k: i + 1 for i, k in enumerate(sorted(keys, key=lambda c: -d[c]))}
    top3_z = [c for c in sorted(keys, key=lambda c: -z[c])[:3]]
    top3_d = [c for c in sorted(keys, key=lambda c: -d[c])[:3]]
    overlap = sorted(set(top3_z) & set(top3_d))
    print(f"\n  TOP-3 SET, zero baseline : {top3_z}")
    print(f"  TOP-3 SET, donor-mean    : {top3_d}")
    print(f"  overlap: {len(overlap)} of 3  {overlap}")

    moves = sorted(((abs(zr[k] - dr[k]), k) for k in keys), reverse=True)
    print(f"\n  biggest rank moves ({len(keys)} units):")
    print(f"  {'cell type':<40}{'median cells':>13}{'zero rank':>11}{'donor-mean':>12}{'move':>7}")
    for _, k in moves[:6]:
        print(f"  {k[:39]:<40}{med.get(k, 0):>13.0f}{zr[k]:>11}{dr[k]:>12}{dr[k] - zr[k]:>+7}")

    # THE STANDING HAZARD IN THIS PROJECT: is either ordering just an abundance ordering?
    ab = np.array([med.get(k, 0) for k in keys], float)
    rz, rd = stats.spearmanr(zs, ab), stats.spearmanr(ds, ab)
    print(f"\n  Spearman(score, median cells): zero {rz.statistic:+.4f} (p {rz.pvalue:.4g}), "
          f"donor-mean {rd.statistic:+.4f} (p {rd.pvalue:.4g})")
    print("  Neither ordering is made reportable by agreeing with the other. Both are magnitude")
    print("  rankings, and per-cell-type magnitude has been reproduced by an abundance-preserving")
    print("  control on every arm tried in this project.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_units": len(keys), "roster": keys,
        "spearman_zero_vs_donor_mean": {"rho": float(r.statistic), "p": float(r.pvalue)},
        "top3_zero": top3_z, "top3_donor_mean": top3_d, "top3_overlap": overlap,
        "ranks": {k: {"zero": zr[k], "donor_mean": dr[k], "move": dr[k] - zr[k]} for k in keys},
        "spearman_score_vs_abundance": {"zero": float(rz.statistic), "donor_mean": float(rd.statistic)},
        "reading": ("Measures whether the baseline change moved the within-cohort ordering. Does NOT "
                    "make either ordering reportable biology: both are magnitude rankings and "
                    "per-cell-type magnitude is abundance-reproduced on every arm tried. Only the "
                    "TOP-3 SET is estimable in this project, not the leader within it, so the set "
                    "overlap is the reportable line and the Spearman is context."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
