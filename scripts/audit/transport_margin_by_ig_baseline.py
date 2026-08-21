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


def vec(d: Path) -> dict[str, float] | None:
    p = d / SUMMARY
    return score_captum(json.loads(p.read_text())) if p.exists() else None


def rho(a: dict[str, float], b: dict[str, float], keys: list[str]) -> float:
    return float(stats.spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def main() -> int:
    med = {e["cell_type"]: e["median_cells"]
           for e in json.loads(COV.read_text())["per_cell_type"]}
    present = {c for c, m in med.items() if m >= 1}
    stored = json.loads(STORED.read_text())["per_cell"]

    z_ro, z_ro_f = vec(ZERO_RO), vec(ZERO_RO_F)
    d_ro, d_ro_f, d_ro_fm = vec(DM_RO), vec(DM_RO_F), vec(DM_RO_FM)
    if d_ro is None:
        raise SystemExit(f"the ROSMAP donor-mean observed arm is missing under {DM_RO}")

    rows: dict[str, dict] = {}
    print(f"{'region':<7}{'n':>4}  {'ZERO obs':>9}{'floor':>9}{'margin':>9}   "
          f"{'DM obs':>9}{'fixedF':>9}{'margin':>9}   {'matchF':>9}{'margin':>9}")
    for r in REGIONS:
        z_se, z_se_f = vec(ZERO_SE / r / "captum_ig"), vec(ZERO_SE / r / "captum_ig_shuffle_gene_axis")
        if z_se is None or z_se_f is None:
            print(f"{r:<7}  zero-baseline arms missing; skipped")
            continue
        keys = [c for c in z_ro if c in z_se and c in present]

        # PRECONDITION, per region: reproduce what is on record before printing anything new.
        zo, zf = rho(z_ro, z_se, keys), rho(z_ro_f, z_se_f, keys)
        want = stored.get(f"ig/{r}")
        if want is not None:
            for label, got, w in (("observed", zo, want["observed"]), ("floor", zf, want["floor"])):
                if abs(got - w) >= 1e-6:
                    raise SystemExit(
                        f"{r} zero-baseline {label}: reconstructed {got:.6f} != stored {w:.6f}")

        d_se = vec(DM_SE / r)
        d_se_f = vec(DM_SE_F / f"{r}_shuffle_gene_axis")
        d_se_fm = vec(DM_SE_FM / f"{r}_shuffle_gene_axis")
        row = {"n_units": len(keys), "zero": {"observed": zo, "floor": zf, "margin": zo - zf}}

        # The roster is defined by the ZERO-baseline arms above. If a donor-mean arm does not cover
        # it, the two margins would be over different unit sets even when both are labelled the same
        # size, so that is reported as a defect rather than intersected away.
        def _cov(v, name):
            missing = [k for k in keys if k not in v]
            if missing:
                raise SystemExit(f"{r} {name} does not cover the roster: missing {missing}")

        if d_se is not None:
            _cov(d_se, "donor-mean observed")
            do = rho(d_ro, d_se, keys)
            row["donor_mean_observed"] = do
            if d_se_f is not None and d_ro_f is not None:
                _cov(d_se_f, "fixed floor")
                f_ = rho(d_ro_f, d_se_f, keys)
                row["fixed_floor"] = {"floor": f_, "margin": do - f_}
            if d_se_fm is not None and d_ro_fm is not None:
                _cov(d_se_fm, "matched floor")
                fm = rho(d_ro_fm, d_se_fm, keys)
                row["matched_floor"] = {"floor": fm, "margin": do - fm}

        rows[r] = row

        def cell(d: dict | None, field: str) -> str:
            """One right-aligned 9-char column, or a dash when that arm has not run yet."""
            return f"{d[field]:>+9.4f}" if d else f"{'--':>9}"

        obs = {"v": row["donor_mean_observed"]} if "donor_mean_observed" in row else None
        print(f"{r:<7}{len(keys):>4}  {zo:>+9.4f}{zf:>+9.4f}{zo - zf:>+9.4f}   "
              f"{cell(obs, 'v')}"
              f"{cell(row.get('fixed_floor'), 'floor')}{cell(row.get('fixed_floor'), 'margin')}   "
              f"{cell(row.get('matched_floor'), 'floor')}{cell(row.get('matched_floor'), 'margin')}")

    def _summarise(pick, label):
        vals = [v for v in (r_.get(pick, {}).get("margin") if pick != "zero"
                            else r_["zero"]["margin"] for r_ in rows.values()) if v is not None]
        if not vals:
            print(f"\n  {label}: no cells complete yet")
            return None
        a = np.array(vals, float)
        print(f"\n  {label}: mean margin {a.mean():+.4f}, positive {int((a > 0).sum())}/{a.size}, "
              f"range [{a.min():+.4f}, {a.max():+.4f}]")
        return {"mean_margin": float(a.mean()), "n_positive": int((a > 0).sum()),
                "n_cells": int(a.size), "min": float(a.min()), "max": float(a.max())}

    summary = {
        "zero_baseline_IG_only": _summarise("zero", "ZERO baseline, IG only"),
        "donor_mean_fixed_floor": _summarise("fixed_floor", "DONOR-MEAN, fixed floor (contaminated)"),
        "donor_mean_matched_floor": _summarise("matched_floor", "DONOR-MEAN, matched floor (D-5 A)"),
    }
    # THE INSTRUMENT IS THE SIGN TEST, NOT THE MAGNITUDE, and that is the point rather than a
    # consolation. These are per-donor tissue measurements with real biological and technical noise;
    # a per-cell margin of a few hundredths on a 16-point Spearman is far inside that cell's own
    # resolution, so no single cell can carry the claim. What CAN carry it is direction repeated
    # across cells, which is exactly how the +0.1335 result earned its weight: 30 of 30 positive.
    # Judging these margins by whether any one of them is individually "significant" would be the
    # wrong standard imported from a setting with far more power per unit.
    for name, key in (("zero baseline", "zero"), ("donor-mean matched floor", "matched_floor")):
        vals = [(r_["zero"]["margin"] if key == "zero" else r_.get(key, {}).get("margin"))
                for r_ in rows.values()]
        vals = [v for v in vals if v is not None]
        if len(vals) < 2:
            continue
        k, n = int(sum(v > 0 for v in vals)), len(vals)
        p_sign = float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)
        summary.setdefault("sign_test", {})[key] = {"n_positive": k, "n": n, "p_one_sided": p_sign}
        print(f"\n  SIGN TEST, {name}: {k}/{n} regions positive, one-sided p {p_sign:.4g}")
    print("\n  READ THE SIGN TEST, NOT THE MEAN. Each cell's margin is a difference of two Spearmans")
    print("  over ~16 units and is not individually resolvable at this size; consistency of DIRECTION")
    print("  across cells is what the original 30-of-30 claim rested on.")
    print("  **AND THE REGIONS ARE NOT INDEPENDENT**: the 10 SEA-AD regions are ten tissues from the")
    print("  SAME ~84 donors, so the binomial p above is ANTI-CONSERVATIVE and is an upper bound on")
    print("  the evidence, not a calibrated p-value. Quote k/n and the shared-donor caveat together.")
    # A TEST OF THE DIFFERENCE, not two separate verdicts. "Zero baseline is 10/10 and the matched
    # arm is 6/10" compares two significance statements, which is not a comparison. These arms are
    # PAIRED: same regions, same 16 units, same ROSMAP observed vector. So the per-region difference
    # is itself a statistic, and a sign test on IT is the instrument the claim actually needs.
    paired = [(r_["zero"]["margin"] - r_["matched_floor"]["margin"], r)
              for r, r_ in rows.items() if "matched_floor" in r_]
    if len(paired) >= 3:
        diffs = np.array([d for d, _ in paired])
        k = int((diffs > 0).sum())
        p_d = float(stats.binomtest(k, diffs.size, 0.5, alternative="greater").pvalue)
        w = stats.wilcoxon(diffs, alternative="greater") if diffs.size >= 6 else None
        print(f"\n  TEST OF THE DIFFERENCE (paired, same regions and units):")
        print(f"    zero margin MINUS matched margin: mean {diffs.mean():+.4f}, "
              f"{k}/{diffs.size} regions positive, sign-test p {p_d:.4g}")
        if w is not None:
            print(f"    Wilcoxon signed-rank on the same paired differences: p {w.pvalue:.4g}")
        print("    The regions share ~84 donors, so both p-values are ANTI-CONSERVATIVE. What they")
        print("    support is that the baseline correction REMOVED the margin, not a claim that the")
        print("    corrected margin is exactly zero.")
        summary["paired_difference"] = {
            "mean": float(diffs.mean()), "n_positive": k, "n": int(diffs.size),
            "sign_test_p": p_d,
            "wilcoxon_p": (float(w.pvalue) if w is not None else None),
            "per_region": {r: float(d) for d, r in paired},
        }
    print("\n  The IG-only zero-baseline mean is the LIKE-FOR-LIKE comparator. The +0.1335 on record")
    print("  is a THREE-METHOD mean over 30 cells; GradientSHAP and SmoothGrad are not in this table.")

    # ROSTER SENSITIVITY. The zero-baseline margin GREW when the roster was tightened
    # (+0.1335 -> +0.1974 -> +0.2484 at median_cells >= 1 / 10 / 30) because the near-empty types hand
    # the floor free rank agreement from anatomy. If the corrected margin is near zero at >= 1 but
    # rises the same way, the two arms are behaving alike and the roster is doing the work; if it
    # stays flat at zero, it is not. Reported for both arms so the comparison is like-for-like, and
    # the >= 100 threshold is deliberately omitted: it collapses the roster to 9 units, where a
    # Spearman is not a usable instrument and the zero-baseline result itself reverses.
    print(f"\n  ROSTER SENSITIVITY. Both columns are the SAME regions (paired), so while the")
    print(f"  grid is partial the ZERO column is restricted to whatever the matched arm covers.")
    print(f"  {'threshold':<22}{'units':>7}{'ZERO mean':>11}{'pos':>7}{'MATCHED mean':>14}{'pos':>7}")
    sens = {}
    for label, thr in (("median_cells >= 1", 1), ("median_cells >= 10", 10),
                       ("median_cells >= 30", 30)):
        kp = {c for c, m in med.items() if m >= thr}
        zs, zs_paired, ms, n_units = [], [], [], 0
        for r, row in rows.items():
            z_se = vec(ZERO_SE / r / "captum_ig")
            z_se_f = vec(ZERO_SE / r / "captum_ig_shuffle_gene_axis")
            ks = [c for c in z_ro if c in z_se and c in kp]
            n_units = len(ks)
            zm = rho(z_ro, z_se, ks) - rho(z_ro_f, z_se_f, ks)
            zs.append(zm)
            d_se, d_se_fm = vec(DM_SE / r), vec(DM_SE_FM / f"{r}_shuffle_gene_axis")
            if d_se is not None and d_se_fm is not None and d_ro_fm is not None:
                ms.append(rho(d_ro, d_se, ks) - rho(d_ro_fm, d_se_fm, ks))
                # PAIRED. While the grid is partial the two arms cover different region sets, and a
                # 10-region mean next to a 5-region mean is not a comparison. The ZERO column below
                # is restricted to exactly the regions the matched arm has.
                zs_paired.append(zm)
        za, ma = np.array(zs_paired if ms else zs), np.array(ms)
        sens[label] = {"n_units": n_units,
                       "zero": {"mean": float(za.mean()), "n_positive": int((za > 0).sum()),
                                "n": int(za.size)},
                       "matched": ({"mean": float(ma.mean()), "n_positive": int((ma > 0).sum()),
                                    "n": int(ma.size)} if ma.size else None)}
        m_txt = f"{ma.mean():>+14.4f}{f'{int((ma > 0).sum())}/{ma.size}':>7}" if ma.size else f"{'--':>14}{'--':>7}"
        print(f"  {label:<22}{n_units:>7}{za.mean():>+11.4f}"
              f"{f'{int((za > 0).sum())}/{za.size}':>7}{m_txt}")
        sens[label]["zero_all_regions"] = {"mean": float(np.mean(zs)), "n": len(zs)}
    summary["roster_sensitivity"] = sens

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "method": "ig", "regions": rows, "summary": summary,
        "comparator": ("Read the donor-mean rows against the IG-ONLY zero-baseline mean printed here, "
                       "never against the +0.1335 headline, which averages 3 methods x 10 regions."),
        "d1": ("SEA-AD donor-mean is Option B (ROSMAP's donor-mean applied to SEA-AD), passed "
               "explicitly. Option A, each cohort's own, is unimplemented and unmeasured."),
        "d5": ("fixed floor keeps one shared UNSHUFFLED reference, measured to let gene identity back "
               "in through the reference (coupling +0.5398 vs +0.3117 for the zero-baseline floor). "
               "matched floor permutes the reference with the SAME order as the input, giving an "
               "input term of pi(x - mean) and a coupling of -0.1946. Both reported; neither picked."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
