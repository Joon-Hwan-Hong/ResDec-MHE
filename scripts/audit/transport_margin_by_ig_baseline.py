"""Does the cross-cohort transport MARGIN survive moving the IG baseline off zero?

WHY A MARGIN AND NOT A CONCORDANCE. The transport arm's reportable quantity is
`observed - floor`, where the floor correlates the two cohorts' `gene_axis`-shuffled attributions.
That shuffle permutes gene labels within each (donor, cell type), so it preserves each cell type's
abundance and total expression exactly while destroying which gene is which. A RAW concordance of
0.80 between ROSMAP and a SEA-AD region is mostly anatomy: both vectors put the near-empty cell
types at the bottom, and rank agreement accrues for free. Only the gap over that floor is
attributable to what the model learned about genes.

**+0.1335 IS A 30-CELL MEAN AND MUST NOT BE COMPARED TO ONE CELL.** It averages 3 methods x 10
regions at `median_cells >= 1`. This script covers the IG row only, so it reproduces **10 of those
30 cells** and reports its own IG-only zero-baseline mean beside the new one. Comparing a
single-cell margin to the 30-cell mean is the fold-versus-fold-mean error, and comparing an
IG-only mean to a three-method mean is the same error one level up.

**BOTH TERMS MUST MOVE TOGETHER.** A margin formed from a donor-mean observed value and a
zero-baseline floor is not a margin at all: the two attributions differ in what they are deviations
FROM, so their difference measures the baseline swap rather than the model.

**AND THE FLOOR'S REFERENCE MUST MOVE WITH ITS INPUT (D-5).** Under a zero baseline `x_shuffled - 0`
IS the permuted `x_real - 0`, so the question never arose. Under a donor-mean baseline a SHARED
unshuffled reference makes the floor's input term `x_shuffled - mean_unshuffled`, and gene identity
re-enters through the reference: measured, that arm stays abundance-coupled at +0.5398 against
+0.3117 for the zero-baseline floor, while the matched floor reaches -0.1946 (EXP-249, EXP-250).
Both readings are reported. Neither is picked here.

PRECONDITION. The reconstruction must reproduce every STORED zero-baseline observed and floor value
to 1e-6 before any donor-mean number is printed. A pipeline that cannot reproduce what is already on
record is measuring its own reimplementation.

D-1 is NOT resolved here. The SEA-AD donor-mean arms read are those built with
`--seaad-baseline-source rosmap`, which is **Option B, ROSMAP's donor-mean applied to SEA-AD**.
Option A, each cohort's own donor-mean, is unimplemented and unmeasured.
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
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
METHODS = ("ig", "gradientshap", "smoothgrad")
TRIO = None  # set in main once ROOT-relative paths are needed


def zero_summary(method: str, region: str | None, shuffled: bool) -> Path:
    """The ZERO-baseline summary on record, for one (method, region, arm)."""
    sfx = "_shuffle_gene_axis" if shuffled else ""
    root = (ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap"
            if region is None else ROOT / f"outputs/replication/seaad/interpretability/{region}")
    if method == "ig":
        return root / f"captum_ig{sfx}" / SUMMARY
    return root / f"captum_robustness{sfx}" / f"{method}_attribution_summary.json"


def donor_mean_summary(method: str, region: str | None, arm: str) -> Path:
    """The DONOR-MEAN summary for one (method, region, arm).

    IG and the gradient trio were produced by different producers into different trees, so the
    resolution is explicit rather than pattern-matched: a wrong guess here would silently pair an
    observed arm with another arm's floor, which is the exact class of error this whole comparison
    exists to avoid.
    """
    A = ROOT / "outputs/audit_ig_baseline"
    if method == "ig":
        if region is None:
            d = {"observed": A / "captum_ig_donormean",
                 "fixed_floor": A / "captum_ig_donormean_shuffle_gene_axis_shuffle_gene_axis",
                 "matched_floor": A / "captum_ig_donormean_matchedfloor_shuffle_gene_axis"}[arm]
        else:
            d = {"observed": A / "seaad_donormean" / region,
                 "fixed_floor": A / "seaad_donormean_shuffle" / f"{region}_shuffle_gene_axis",
                 "matched_floor": A / "seaad_donormean_matchedfloor" / f"{region}_shuffle_gene_axis"}[arm]
        return d / SUMMARY
    stem = "rosmap" if region is None else region
    sfx = "_shuffle_gene_axis" if arm == "matched_floor" else ""
    return A / "trio_donormean" / f"{stem}{sfx}" / f"{method}_attribution_summary.json"

# zero-baseline arms, the ones already on record
ZERO_RO = ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/captum_ig"
ZERO_RO_F = ROOT / ("outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/"
                    "captum_ig_shuffle_gene_axis")
ZERO_SE = ROOT / "outputs/replication/seaad/interpretability"

# donor-mean arms. The producer APPENDS its own `_shuffle_<kind>` suffix to `--out-dir`, which is
# why the ROSMAP shuffled path carries the token twice; the doubled name is the real directory.
DM_RO = ROOT / "outputs/audit_ig_baseline/captum_ig_donormean"
DM_RO_F = ROOT / "outputs/audit_ig_baseline/captum_ig_donormean_shuffle_gene_axis_shuffle_gene_axis"
DM_RO_FM = ROOT / "outputs/audit_ig_baseline/captum_ig_donormean_matchedfloor_shuffle_gene_axis"
DM_SE = ROOT / "outputs/audit_ig_baseline/seaad_donormean"
DM_SE_F = ROOT / "outputs/audit_ig_baseline/seaad_donormean_shuffle"
DM_SE_FM = ROOT / "outputs/audit_ig_baseline/seaad_donormean_matchedfloor"

STORED = ROOT / "outputs/canonical/interpretability/whole_model/transport_present_roster.json"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/audit_ig_baseline/transport_margin_by_baseline.json"


def vec(p: Path) -> dict[str, float] | None:
    """Per-cell-type score vector from a summary FILE path, or None if that arm has not run.

    Takes the full file path, not a directory: the trio producer names its summaries per method
    (`gradientshap_attribution_summary.json`), so a directory-plus-fixed-filename convention cannot
    address them.
    """
    return score_captum(json.loads(p.read_text())) if p.exists() else None


def rho(a: dict[str, float], b: dict[str, float], keys: list[str]) -> float:
    return float(stats.spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def main() -> int:
    med = {e["cell_type"]: e["median_cells"]
           for e in json.loads(COV.read_text())["per_cell_type"]}
    present = {c for c, m in med.items() if m >= 1}
    stored = json.loads(STORED.read_text())["per_cell"]

    cells: dict[str, dict] = {}
    missing_dm: list[str] = []
    print(f"{'method':<14}{'region':<7}{'n':>4}  {'ZERO obs':>9}{'floor':>9}{'margin':>9}   "
          f"{'DM obs':>9}{'matchF':>9}{'margin':>9}")
    for method in METHODS:
        z_ro = vec(zero_summary(method, None, False))
        z_ro_f = vec(zero_summary(method, None, True))
        d_ro = vec(donor_mean_summary(method, None, "observed"))
        d_ro_fm = vec(donor_mean_summary(method, None, "matched_floor"))
        if z_ro is None or z_ro_f is None:
            print(f"{method:<14} zero-baseline ROSMAP arms missing; method skipped")
            continue
        for r in REGIONS:
            z_se, z_se_f = vec(zero_summary(method, r, False)), vec(zero_summary(method, r, True))
            if z_se is None or z_se_f is None:
                continue
            keys = [c for c in z_ro if c in z_se and c in present]
            zo, zf = rho(z_ro, z_se, keys), rho(z_ro_f, z_se_f, keys)

            # PRECONDITION, per cell: reproduce what is on record before printing anything new.
            want = stored.get(f"{method}/{r}")
            if want is not None:
                for lab, got, w in (("observed", zo, want["observed"]), ("floor", zf, want["floor"])):
                    if abs(got - w) >= 1e-6:
                        raise SystemExit(f"{method}/{r} zero {lab}: {got:.6f} != stored {w:.6f}")

            row = {"method": method, "region": r, "n_units": len(keys),
                   "zero": {"observed": zo, "floor": zf, "margin": zo - zf}}
            d_se = vec(donor_mean_summary(method, r, "observed"))
            d_se_fm = vec(donor_mean_summary(method, r, "matched_floor"))
            if None not in (d_ro, d_ro_fm, d_se, d_se_fm):
                for nm, v in (("dm ROSMAP obs", d_ro), ("dm ROSMAP floor", d_ro_fm),
                              ("dm region obs", d_se), ("dm region floor", d_se_fm)):
                    miss = [k for k in keys if k not in v]
                    if miss:
                        raise SystemExit(f"{method}/{r} {nm} does not cover the roster: {miss}")
                do, fm = rho(d_ro, d_se, keys), rho(d_ro_fm, d_se_fm, keys)
                row["donor_mean"] = {"observed": do, "matched_floor": fm, "margin": do - fm}
            else:
                missing_dm.append(f"{method}/{r}")
            cells[f"{method}/{r}"] = row
            dm = row.get("donor_mean")
            f6 = lambda x: f"{x:>+9.4f}"
            print(f"{method:<14}{r:<7}{len(keys):>4}  {f6(zo)}{f6(zf)}{f6(zo - zf)}   "
                  + (f"{f6(dm['observed'])}{f6(dm['matched_floor'])}{f6(dm['margin'])}"
                     if dm else f"{'--':>9}{'--':>9}{'--':>9}"))

    if missing_dm:
        print(f"\n  NOT YET ON DISK ({len(missing_dm)} of {len(cells)} cells have no donor-mean arm): "
              f"{', '.join(missing_dm[:8])}{' ...' if len(missing_dm) > 8 else ''}")

    def summarise(pick: str, label: str, subset=None):
        vals = [c["zero"]["margin"] if pick == "zero" else c["donor_mean"]["margin"]
                for c in cells.values()
                if (pick == "zero" or "donor_mean" in c) and (subset is None or c["method"] == subset)]
        if not vals:
            return None
        a = np.array(vals, float)
        k = int((a > 0).sum())
        pv = float(stats.binomtest(k, a.size, 0.5, alternative="greater").pvalue)
        print(f"  {label:<44} mean {a.mean():+.4f}   positive {k}/{a.size}   sign-test p {pv:.4g}")
        return {"mean_margin": float(a.mean()), "n_positive": k, "n_cells": int(a.size),
                "sign_test_p": pv}

    print()
    summary = {"zero_all_methods": summarise("zero", "ZERO baseline, all methods"),
               "donor_mean_all_methods": summarise("donor_mean", "DONOR-MEAN, matched floor, all methods")}
    for m in METHODS:
        summary[f"zero_{m}"] = summarise("zero", f"  zero, {m}", subset=m)
        summary[f"donor_mean_{m}"] = summarise("donor_mean", f"  donor-mean, {m}", subset=m)

    paired = [(c["zero"]["margin"] - c["donor_mean"]["margin"], k)
              for k, c in cells.items() if "donor_mean" in c]
    if len(paired) >= 3:
        d = np.array([x for x, _ in paired])
        k = int((d > 0).sum())
        pv = float(stats.binomtest(k, d.size, 0.5, alternative="greater").pvalue)
        w = stats.wilcoxon(d, alternative="greater") if d.size >= 6 else None
        print(f"\n  TEST OF THE DIFFERENCE (paired, same method, region and units):")
        print(f"    zero margin MINUS donor-mean margin: mean {d.mean():+.4f}, {k}/{d.size} positive, "
              f"sign-test p {pv:.4g}" + (f", Wilcoxon p {w.pvalue:.4g}" if w is not None else ""))
        print("    Two separate verdicts are not a comparison; this is the arms against each other.")
        summary["paired_difference"] = {"mean": float(d.mean()), "n_positive": k, "n": int(d.size),
                                        "sign_test_p": pv,
                                        "wilcoxon_p": (float(w.pvalue) if w is not None else None)}

    print("\n  READ THE SIGN TEST, NOT THE MEAN. Each cell is a difference of two Spearmans over ~16")
    print("  units and is not individually resolvable; consistency of DIRECTION across cells is what")
    print("  the original 30-of-30 claim rested on. **The cells are NOT independent**: 10 regions are")
    print("  ten tissues from the SAME ~84 donors and the 3 methods are variants of one gradient")
    print("  family (SmoothGrad literally wraps IG), so every p above is ANTI-CONSERVATIVE.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "methods": list(METHODS), "cells": cells, "summary": summary,
        "not_yet_on_disk": missing_dm,
        "d1": ("SEA-AD donor-mean is Option B (ROSMAP's donor-mean applied to SEA-AD), passed "
               "explicitly. Option A, each cohort's own, is unimplemented and unmeasured."),
        "d5": ("The donor-mean floor is the MATCHED reading: its reference is permuted with the same "
               "order as its input, so the floor's input term is pi(x - mean). The FIXED reading was "
               "measured to reintroduce abundance coupling (+0.5398 against -0.1946) and is not used "
               "here."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
