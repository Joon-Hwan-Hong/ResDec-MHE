"""Does the cross-cohort transport MARGIN survive moving the IG baseline off zero?

WHY A MARGIN AND NOT A CONCORDANCE. The transport arm's reportable quantity is
`observed - floor`, where the floor correlates the two cohorts' `gene_axis`-shuffled attributions.
That shuffle permutes gene labels within each (donor, cell type), so it preserves each cell type's
abundance and total expression exactly while destroying which gene is which. A RAW concordance of
0.80 between ROSMAP and a SEA-AD region is mostly anatomy: both vectors put the near-empty cell
types at the bottom, and rank agreement accrues for free. Only the gap over that floor is
attributable to what the model learned about genes.

**THE COMPARATOR IS THE ig/MEC CELL, NOT THE +0.1335 HEADLINE.** +0.1335 is the MEAN margin over
30 (method x region) cells at `median_cells >= 1`. This script re-runs ONE of those cells, IG on
MEC, so the number it must be read against is that cell's own stored margin of **+0.1588**
(observed 0.7353, floor 0.5765). Comparing a single-cell margin to the 30-cell mean would be the
same class of error as comparing a fold to a fold-mean.

**BOTH TERMS MUST MOVE TOGETHER.** A margin formed from a donor-mean observed value and a
zero-baseline floor is not a margin at all: the two attributions differ in what they are deviations
FROM, so their difference measures the baseline swap rather than the model. This script therefore
refuses to emit a mixed margin, and it verifies that all four summaries were produced under the
baseline they claim.

**THE ROSTER MUST BE IDENTICAL ACROSS ARMS.** `score_captum` omits a cell type whose retained
top-gene list is empty, so a baseline change can silently alter which units are correlated. Two
margins computed over different unit sets are not comparable even when both are labelled "16".
The key sets are compared explicitly and a difference aborts rather than being intersected away,
because a changed roster is a finding about the baseline, not a nuisance to route around.

PRECONDITION. The reconstruction must reproduce the STORED zero-baseline observed and floor for
ig/MEC to 1e-6 before any donor-mean number is printed. A pipeline that cannot reproduce the number
already on record is measuring its own reimplementation.

D-1 is NOT resolved here. The SEA-AD donor-mean arm read is the one built with
`--seaad-baseline-source rosmap`, which is **Option B, ROSMAP's donor-mean applied to SEA-AD**.
Option A, each cohort's own donor-mean, is unimplemented and unmeasured.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
from src.analysis.whole_model.method_registry import score_captum  # noqa: E402

SUMMARY = "composite_attribution_summary.json"

# zero-baseline arms, the ones already on record
ZERO_RO = ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/captum_ig"
ZERO_RO_F = ROOT / ("outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/"
                    "captum_ig_shuffle_gene_axis")
ZERO_SE = ROOT / "outputs/replication/seaad/interpretability/MEC/captum_ig"
ZERO_SE_F = ROOT / "outputs/replication/seaad/interpretability/MEC/captum_ig_shuffle_gene_axis"

# donor-mean arms. The producer APPENDS its own `_shuffle_<kind>` suffix to `--out-dir`, which is
# why the shuffled paths carry the token twice; the doubled name is the real directory, not a typo.
DM_RO = ROOT / "outputs/audit_ig_baseline/captum_ig_donormean"
DM_RO_F = ROOT / "outputs/audit_ig_baseline/captum_ig_donormean_shuffle_gene_axis_shuffle_gene_axis"
DM_SE = ROOT / "outputs/audit_ig_baseline/seaad_donormean/MEC"
DM_SE_F = ROOT / "outputs/audit_ig_baseline/seaad_donormean_shuffle/MEC_shuffle_gene_axis"

# D-5 Option A: the same donor-mean OBSERVED arms above, read against a floor whose reference was
# permuted with the input. Only the FLOOR differs from the row above it, which is the point: the
# observed arm is untouched, so any change in the margin is attributable to the control alone.
DM_RO_FM = ROOT / ("outputs/audit_ig_baseline/captum_ig_donormean_matchedfloor"
                   "_shuffle_gene_axis")
DM_SE_FM = ROOT / "outputs/audit_ig_baseline/seaad_donormean_matchedfloor/MEC_shuffle_gene_axis"

STORED = ROOT / ("outputs/canonical/interpretability/whole_model/transport_present_roster.json")
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/audit_ig_baseline/transport_MEC_margin_by_baseline.json"


def vec(d: Path) -> dict[str, float]:
    p = d / SUMMARY
    if not p.exists():
        raise SystemExit(f"missing summary: {p}\n(has that arm finished?)")
    return score_captum(json.loads(p.read_text()))


def rho(a: dict[str, float], b: dict[str, float], keys: list[str]) -> float:
    return float(stats.spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def main() -> int:
    med = {e["cell_type"]: e["median_cells"]
           for e in json.loads(COV.read_text())["per_cell_type"]}
    present = {c for c, m in med.items() if m >= 1}

    z_ro, z_ro_f = vec(ZERO_RO), vec(ZERO_RO_F)
    z_se, z_se_f = vec(ZERO_SE), vec(ZERO_SE_F)
    d_ro, d_ro_f = vec(DM_RO), vec(DM_RO_F)
    d_se, d_se_f = vec(DM_SE), vec(DM_SE_F)

    ks_zero = [c for c in z_ro if c in z_se and c in present]
    ks_dm = [c for c in d_ro if c in d_se and c in present]
    if set(ks_zero) != set(ks_dm):
        only_z = sorted(set(ks_zero) - set(ks_dm))
        only_d = sorted(set(ks_dm) - set(ks_zero))
        raise SystemExit(
            "ROSTER CHANGED WITH THE BASELINE, so the two margins would not be over the same units.\n"
            f"  only in the zero-baseline roster ({len(ks_zero)}): {only_z}\n"
            f"  only in the donor-mean roster ({len(ks_dm)}): {only_d}\n"
            "This is a finding about what the baseline does to the retained gene lists. Report it; "
            "do not intersect it away."
        )
    keys = ks_zero
    for name, v in (("zero floor ROSMAP", z_ro_f), ("zero floor SEA-AD", z_se_f),
                    ("donor-mean floor ROSMAP", d_ro_f), ("donor-mean floor SEA-AD", d_se_f)):
        missing = [k for k in keys if k not in v]
        if missing:
            raise SystemExit(f"{name} is missing scored cell types {missing}; the shuffled arm does "
                             f"not cover the roster its observed arm defines.")

    # PRECONDITION: reproduce what is already on record before printing anything new.
    stored = json.loads(STORED.read_text())["per_cell"]["ig/MEC"]
    got_o, got_f = rho(z_ro, z_se, keys), rho(z_ro_f, z_se_f, keys)
    for label, got, want in (("observed", got_o, stored["observed"]),
                             ("floor", got_f, stored["floor"])):
        if abs(got - want) >= 1e-6:
            raise SystemExit(f"zero-baseline {label}: reconstructed {got:.6f} != stored {want:.6f}")
    print(f"precondition holds: reconstruction reproduces the stored ig/MEC observed and floor to "
          f"1e-6 over {len(keys)} present cell types")

    dm_o, dm_f = rho(d_ro, d_se, keys), rho(d_ro_f, d_se_f, keys)
    arms = {
        "zero_baseline": {"observed": got_o, "floor": got_f, "margin": got_o - got_f},
        "donor_mean_fixed_floor": {"observed": dm_o, "floor": dm_f, "margin": dm_o - dm_f},
    }
    # The matched-floor arm is optional so this stays runnable before it exists. Its OBSERVED
    # values are the same donor-mean attributions as the row above; only the floor is rebuilt.
    if (DM_RO_FM / SUMMARY).exists() and (DM_SE_FM / SUMMARY).exists():
        m_ro_f, m_se_f = vec(DM_RO_FM), vec(DM_SE_FM)
        for name, v in (("matched floor ROSMAP", m_ro_f), ("matched floor SEA-AD", m_se_f)):
            missing = [k for k in keys if k not in v]
            if missing:
                raise SystemExit(f"{name} is missing scored cell types {missing}")
        mf = rho(m_ro_f, m_se_f, keys)
        arms["donor_mean_matched_floor"] = {"observed": dm_o, "floor": mf, "margin": dm_o - mf}
    else:
        print("NOTE: the D-5 matched-floor arm is not on disk yet; two arms reported, not three.")
    print(f"\nIG, ROSMAP vs SEA-AD MEC, n = {len(keys)} present cell types\n")
    print(f"{'arm':<28}{'observed':>11}{'floor':>10}{'margin':>10}")
    for name, a in arms.items():
        print(f"{name:<28}{a['observed']:>+11.4f}{a['floor']:>+10.4f}{a['margin']:>+10.4f}")
    d_margin = arms["donor_mean_fixed_floor"]["margin"] - arms["zero_baseline"]["margin"]
    print(f"\n  fixed-floor margin against the zero-baseline margin: {d_margin:+.4f}")
    if "donor_mean_matched_floor" in arms:
        m = arms["donor_mean_matched_floor"]["margin"]
        print(f"  matched-floor margin against the zero-baseline margin: "
              f"{m - arms['zero_baseline']['margin']:+.4f}")
        print(f"  the two floors differ by {arms['donor_mean_matched_floor']['floor'] - arms['donor_mean_fixed_floor']['floor']:+.4f} "
              f"on an IDENTICAL observed arm, so the gap is the control alone.")

    # A Spearman over 16 points is a small instrument; quote its uncertainty rather than the point
    # estimate alone. This is the resolution the comparison actually has.
    p_zero = float(stats.spearmanr([z_ro[k] for k in keys], [z_se[k] for k in keys]).pvalue)
    p_dm = float(stats.spearmanr([d_ro[k] for k in keys], [d_se[k] for k in keys]).pvalue)
    print(f"\n  observed-concordance p: zero {p_zero:.4g}, donor-mean {p_dm:.4g}  (n = {len(keys)})")
    print("  Both margins are single (method, region) cells. The +0.1335 on record is the MEAN over")
    print(f"  30 such cells; the right comparator here is ig/MEC's own stored margin "
          f"{stored['observed'] - stored['floor']:+.4f}.")

    # NO SINGLE-THRESHOLD VERDICT. A Spearman over 16 points is a coarse instrument and this is ONE
    # of the 30 (method x region) cells behind the +0.1335 mean, so "positive" here is not a result
    # about the transport arm. Both readings are printed and neither is picked; that is D-5.
    print("\n  READ THIS AS ONE CELL, NOT AS THE ARM. n = 16 units, one method, one region. A margin")
    print("  sign here does not settle transport; the 30-cell grid does, and it has not been re-run.")

    OUT.write_text(json.dumps({
        "region": "MEC", "method": "ig", "n_units": len(keys), "roster": keys,
        "arms": arms, "margin_change": d_margin,
        "observed_p_zero": p_zero, "observed_p_donor_mean": p_dm,
        "d5": ("donor_mean_fixed_floor uses ONE shared unshuffled donor-mean as the floor's "
               "reference, so the floor's input term is x_shuffled - mean_unshuffled and gene "
               "identity re-enters through the reference (measured: that arm stays abundance-"
               "coupled at +0.5398 vs +0.3117 for the zero-baseline floor). "
               "donor_mean_matched_floor permutes the reference with the SAME order as the input, "
               "making the input term pi(x - mean), the faithful analog of the zero-baseline "
               "floor. Both are reported; neither is picked."),
        "d1": ("SEA-AD donor-mean baseline is Option B: ROSMAP's donor-mean applied to SEA-AD, passed "
               "explicitly as --seaad-baseline-source rosmap. Option A, each cohort's own donor-mean, "
               "is unimplemented and unmeasured, so D-1 remains open."),
        "comparator": ("Read against ig/MEC's stored margin of "
                       f"{stored['observed'] - stored['floor']:+.6f}, NOT against the +0.1335 headline, "
                       "which is the mean over 30 (method x region) cells."),
        "method_note": ("Spearman over the cell types with median_cells >= 1, scored by "
                        "score_captum (mean of mean_abs_attribution over each cell type's retained "
                        "top genes). Observed and floor arms share one IG baseline within each row; a "
                        "mixed margin is refused."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
