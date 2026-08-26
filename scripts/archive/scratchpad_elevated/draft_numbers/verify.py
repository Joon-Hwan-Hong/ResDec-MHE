"""Re-derive every number added to the results draft on 2026-08-06, from primary artifacts.

Each number written into manuscript prose this session was verified in-turn as it was
written (D281-D293). This script makes that repeatable: it re-derives them all in one
command so the new prose can be re-checked after any artifact refresh, rather than
trusted because someone checked it once.

Numbers sourced from the REGISTRY rather than from an artifact are listed at the end
and explicitly NOT verified here, because MASTER-INFO can be behind the disk.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
OK, BAD = [], []


def check(label: str, got, want, tol=5e-3, fmt="{:.4f}"):
    same = abs(float(got) - float(want)) <= tol
    (OK if same else BAD).append(label)
    mark = "ok " if same else "FAIL"
    print(f"  [{mark}] {label:<52} draft {fmt.format(want)}   artifact {fmt.format(got)}")


print("=== 1. efficacy headline (draft: R2 = 0.455 +/- 0.083) ===")
r2 = []
for f in range(5):
    z = np.load(ROOT / f"outputs/canonical/p5_canonical_seed42/fold{f}/val_predictions_best.npz")
    r2.append(r2_score(z["targets"], z["predictions"]))
r2 = np.asarray(r2)
check("mean R2", r2.mean(), 0.455, tol=1e-3)
check("cross-fold std, ddof=1", r2.std(ddof=1), 0.083, tol=1e-3)

print("\n=== 2. SEA-AD efficacy transport (draft paragraph, D288) ===")
full = json.loads((ROOT / "outputs/replication/seaad/efficacy_transport/full/report.json").read_text())
base = json.loads((ROOT / "outputs/replication/seaad/efficacy_transport/base/report.json").read_text())
m, pn = full["configs"]["primary"]["metrics"], full["configs"]["primary"]["permutation_null"]
bm = base["brackets"]["raw"]["metrics"]
check("composite Spearman", m["spearman"], 0.46, tol=6e-3)
check("composite CI low", m["spearman_ci"][0], 0.26, tol=6e-3)
check("composite CI high", m["spearman_ci"][1], 0.64, tol=6e-3)
check("composite zero-shot R2", pn["zero_shot_r2_obs"], -2.48, tol=6e-3)
check("composite recalibrated R2", m["cv_recal_r2"], 0.16, tol=6e-3)
check("base Spearman", bm["spearman"], 0.44, tol=6e-3)
check("base zero-shot R2", bm["zero_shot_r2"], -1.83, tol=6e-3)

print("\n=== 3. transport concordance, MEDIANS over 10 regions (D286) ===")
dp = json.loads((ROOT / "outputs/canonical/interpretability/whole_model/data_profile_transport/data_profile_transport.json").read_text())
gt = json.loads((ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio_transport/gradient_trio_transport.json").read_text())
regs = dp["regions"]
med = lambda blk: float(np.median([blk["rosmap_vs_region"][r]["observed"]["spearman"] for r in regs]))
check("model-free mean expression", med(dp["results"]["mean_expression"]), 0.94, tol=6e-3)
check("model-free cell abundance", med(dp["results"]["cell_abundance"]), 0.91, tol=6e-3)
check("model-free between-donor variance", med(dp["results"]["gene_variance"]), 0.45, tol=6e-3)
check("IG attribution transport", med(gt["results"]["ig"]), 0.83, tol=6e-3)
check("GradientSHAP transport", med(gt["results"]["gradientshap"]), 0.82, tol=6e-3)
check("SmoothGrad transport", med(gt["results"]["smoothgrad"]), 0.83, tol=6e-3)
mexp = [dp["results"]["mean_expression"]["rosmap_vs_region"][r]["observed"]["spearman"] for r in regs]
check("mean-expression spread, min", min(mexp), 0.45, tol=6e-3)
check("mean-expression spread, max", max(mexp), 0.97, tol=6e-3)

print("\n=== 4. attribution ranks and Splatter per-gene IG (D282) ===")
ig = json.loads((ROOT / "outputs/canonical/interpretability/captum_ig/composite_attribution_summary.json").read_text())
lst = ig["cell_types_ranked_by_total_attribution"]
names = [e["cell_type"] for e in lst]
spl = lst[names.index("Splatter")]["total_abs_attribution"]
check("Splatter mean per-gene IG", spl / ig["n_genes"], 7.18e-5, tol=5e-7, fmt="{:.3e}")
for ct, want in (("Deep-layer intratelencephalic", 13),
                 ("Deep-layer corticothalamic and 6b", 7),
                 ("Upper-layer intratelencephalic", 17)):
    check(f"rank of {ct[:28]}", names.index(ct) + 1, want, tol=0, fmt="{:.0f}")

print("\n=== 5. consensus: Splatter top-5 in 8 of 11 (D282) ===")
ch = json.loads((ROOT / "outputs/canonical/interpretability/figures/consensus_heatmap/consensus_heatmap_data.json").read_text())
rk = ch["ranks"]["Splatter"]
n_top5 = sum(1 for m_, r_ in rk.items() if isinstance(r_, int) and r_ <= 5)
check("Splatter top-5 method count", n_top5, 8, tol=0, fmt="{:.0f}")
for m_, want in (("GAF AGF", 7), ("GAF GF", 25), ("CMI", 18)):
    check(f"Splatter rank under {m_}", rk[m_], want, tol=0, fmt="{:.0f}")

print("\n=== 6. encoder-SAE causal patching (D284) ===")
sae = json.loads((ROOT / "outputs/canonical/interpretability/sae_causal_patching_31ct.json").read_text())
ss = sae["summary_statistics"]
check("encoder baseline R2", sae["encoder_baseline_mean_r2"], 0.4485, tol=1e-4)
check("SAE round-trip R2", sae["sae_baseline_mean_r2"], 0.4482, tol=1e-4)
check("round-trip difference", abs(sae["encoder_baseline_mean_r2"] - sae["sae_baseline_mean_r2"]),
      2.7e-4, tol=1e-5, fmt="{:.3e}")
check("across-CT mean |dR2|", ss["across_ct_mean_abs_delta_r2"], 1.57e-4, tol=1e-6, fmt="{:.3e}")
check("random band std (POOLED, n=50)", ss["random_saturate_delta_r2_std"], 5.52e-4, tol=1e-5, fmt="{:.3e}")
check("max |dR2| (Splatter)", ss["max_abs_ct_delta_r2"], 8.88e-4, tol=1e-5, fmt="{:.3e}")
check("max as multiple of band", ss["max_abs_ct_delta_r2"] / ss["random_saturate_delta_r2_std"], 1.61, tol=6e-3)
band = ss["random_saturate_delta_r2_std"]
n_over = sum(1 for e in sae["per_ct"] if abs(e["saturate_delta_r2_mean"]) > band)
check("cell types above 1x band", n_over, 3, tol=0, fmt="{:.0f}")
n_2x = sum(1 for e in sae["per_ct"] if abs(e["saturate_delta_r2_mean"]) > 2 * band)
check("cell types above 2x band", n_2x, 0, tol=0, fmt="{:.0f}")

print("\n=== 7. target-swap concordance (D287) ===")
dcr = json.loads((ROOT / "outputs/canonical/cogn_residual/differential/gpath_only_v8refresh/dcr_canonical_vs_gpath_only.json").read_text())
rhos = {k: v["spearman_rho"] for k, v in dcr.items()}
kept = {k: v for k, v in rhos.items() if k != "gaf_gf"}
check("target-swap min over 7 kept", min(kept.values()), 0.79, tol=6e-3)
check("target-swap max over 7 kept", max(kept.values()), 0.96, tol=6e-3)
check("GAF-GF outlier", rhos["gaf_gf"], -0.003, tol=6e-3)

print("\n=== 8. SEA-AD moderation replication (D289; artifact located 2026-08-06, #435) ===")
rep = json.loads((ROOT / "outputs/replication/seaad/replication_report.json").read_text())
hl = rep["headline"]
for reg, obs, null, gap, pv, n in (
    ("DFC", 0.826, 0.531, 0.295, 0.168, 77),
    ("MTG", 0.924, 0.615, 0.309, 0.012, 81),
    ("MEC", 0.870, 0.656, 0.215, 0.040, 78),
):
    h = hl[reg]
    check(f"{reg} observed concordance", h["obs_concordance_interp"], obs, tol=1e-3)
    check(f"{reg} null median", h["null_q50_frac"], null, tol=1e-3)
    check(f"{reg} null-calibrated gap", h["gap"], gap, tol=1e-3)
    check(f"{reg} p_interp", h["p_interp"], pv, tol=1e-3)
    check(f"{reg} n donors", h["n_donors_included"], n, tol=0, fmt="{:.0f}")
cra = rep["cross_region_agreement"]
check("triple-evaluable pairs", cra["n_evaluable_triple"], 581, tol=0, fmt="{:.0f}")
check("three-way agreement", cra["three_way_agreement"], 0.787, tol=1e-3)
check("pairs where all three agree", cra["n_all_agree"], 457, tol=0, fmt="{:.0f}")
check("ROSMAP concordance among agreeing", cra["rosmap_concordance_among_agreeing"], 0.952, tol=1e-3)
assert hl["DFC"]["is_primary"], "DFC must be flagged as the pre-registered primary"
print("  [ok ] DFC carries is_primary=True, so 'pre-registered primary' is the artifact's own label")

sp = rep["specificity"]
deltas = {r: sp[r]["delta"] for r in ("DFC", "MTG", "MEC")}
check("specificity margin, min over regions", min(deltas.values()), 0.09, tol=5e-3)
check("specificity margin, max over regions", max(deltas.values()), 0.23, tol=5e-3)
ctrl_p = [sp[r]["control_p"] for r in ("DFC", "MTG", "MEC")]
check("control p, min", min(ctrl_p), 0.078, tol=5e-3)
check("control p, max", max(ctrl_p), 0.440, tol=5e-3)
assert all(v > 0 for v in deltas.values()), "substrate must beat control in EVERY region"
print("  [ok ] substrate exceeds the control in all three regions, and every control p is NS")

print("\n=== 9. SEA-AD region non-independence (D310) ===")
import itertools
occ_base = ROOT / "outputs/replication/seaad/whole_model/occlusion"
ros = {}
for r in ("DFC", "MTG", "MEC", "V1C", "ITG", "AnG", "STG", "FI", "HIP", "LEC"):
    f = occ_base / r / "occlusion_deltas.npz"
    if f.exists():
        ros[r] = {str(x) for x in np.load(f, allow_pickle=True)["subject_ids"]}
rows = sum(len(v) for v in ros.values())
distinct = len(set().union(*ros.values()))
ov = [len(ros[a] & ros[b]) / min(len(ros[a]), len(ros[b]))
      for a, b in itertools.combinations(ros, 2)]
check("region-donor rows across 10 regions", rows, 532, tol=0, fmt="{:.0f}")
check("DISTINCT donors", distinct, 84, tol=0, fmt="{:.0f}")
check("median pairwise donor overlap", float(np.median(ov)), 1.00, tol=1e-3)
check("min pairwise donor overlap", float(min(ov)), 0.930, tol=2e-3)
# the DFC nesting that explains the 77 vs 80 gap (D309)
eff = {str(x) for x in np.load(
    ROOT / "outputs/replication/seaad/efficacy_transport/full/raw/composite_faithful/ensemble.npz",
    allow_pickle=True)["val_subject_ids"]}
check("efficacy DFC roster", len(eff), 77, tol=0, fmt="{:.0f}")
check("occlusion DFC roster", len(ros["DFC"]), 80, tol=0, fmt="{:.0f}")
assert eff <= ros["DFC"], "the labelled roster must NEST inside the label-free one"
print("  [ok ] efficacy DFC roster nests inside the occlusion roster (label-free superset)")

print("\n=== 10. the DEPLOYED consensus, floored as a whole (D277/EXP-120) ===")
# Reuses the validated reconstruction rather than restating it, so this check cannot
# drift from the analysis that produced the published numbers.
sys.path.insert(0, str(ROOT / ".scratchpad/consensus_floor"))
import analyse as _cf  # noqa: E402

_mm = _cf.consensus_floor_summary("marginal_matched")
_ga = _cf.consensus_floor_summary("gene_axis")
if _mm is None or _ga is None:
    BAD.append("consensus floor: floored LOCO arm absent, cannot rebuild the 10-method statistic")
    print("  [FAIL] floored LOCO arm absent")
else:
    check("consensus ranking methods", _mm["n_methods"], 10, tol=0, fmt="{:.0f}")
    check("marginal_matched floored top count", _mm["floored_max_count"], 8, tol=0, fmt="{:.0f}")
    check("marginal_matched rho(observed, floored)", _mm["spearman"], 0.85, tol=5e-3)
    check("marginal_matched top-5 overlap", _mm["top5_overlap"], 5, tol=0, fmt="{:.0f}")
    check("gene_axis rho(observed, floored)", _ga["spearman"], 0.85, tol=5e-3)
    check("gene_axis top-5 overlap", _ga["top5_overlap"], 4, tol=0, fmt="{:.0f}")
    # The draft's claim is about the ARGMAX SET, which a correlation cannot carry.
    tie = ["Fibroblast", "Splatter"]
    assert _mm["observed_top"] == tie, f"observed top moved: {_mm['observed_top']}"
    assert _mm["floored_top"] == tie, f"marginal_matched floored top moved: {_mm['floored_top']}"
    print(f"  [ok ] marginal_matched reproduces the observed tie exactly: {tie}")
    assert _ga["floored_top"] != tie, "gene_axis is supposed to DIFFER at the head"
    print(f"  [ok ] gene_axis differs at the head, as the draft states: {_ga['floored_top']}")

print("\n=== 11. the non-negativity projection is INERT on the CF ordering (EXP-102, Note S7) ===")
_CF = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals"


def _cf_per_ct(p):
    d = json.loads(p.read_text())
    acc = np.zeros(int(d["n_cell_types"]))
    for r in d["results"]:
        acc += np.asarray(r["per_ct_abs_delta"], float)
    return d["cell_types"], acc


_cts, _dep = _cf_per_ct(_CF / "rosmap/counterfactuals_fold0.json")
_, _nn = _cf_per_ct(_CF / "rosmap_nonneg/counterfactuals_fold0.json")
check("CF deployed vs non-negative rho", spearmanr(_dep, _nn).statistic, 0.99, tol=5e-3)
_oa, _ob = np.argsort(-_dep), np.argsort(-_nn)
check("CF top-5 overlap", len({_cts[i] for i in _oa[:5]} & {_cts[i] for i in _ob[:5]}), 5, tol=0, fmt="{:.0f}")
# The draft says the FOUR leading entries permute AMONG THEMSELVES: same set, new order.
# An earlier revision said "the leading two exchange places", which this assertion caught
# as false (deployed Ependymal/Choroid plexus against non-negative Upper rhombic lip/Ependymal).
_top4a, _top4b = [_cts[i] for i in _oa[:4]], [_cts[i] for i in _ob[:4]]
assert set(_top4a) == set(_top4b) and _top4a != _top4b, (
    f"leading four are not a permutation of one another: {_top4a} vs {_top4b}")
print(f"  [ok ] leading four permute among themselves: {_top4a} -> {_top4b}")
assert [_cts[i] for i in _oa[4:6]] == [_cts[i] for i in _ob[4:6]], "ranks 5 and 6 moved"
print(f"  [ok ] ranks 5 and 6 identical: {', '.join(_cts[i] for i in _oa[4:6])}")

print("\n=== 12. consensus leader non-identifiability (draft: 55.8 / 36.1 / 8.1 per cent) ===")
# EXP-124 / D364-D365. The draft sentence added on 2026-08-06 states that the
# Fibroblast/Splatter tie is the typical outcome rather than an accident of this sample.
_cb = json.loads((ROOT / ".scratchpad/resid_identif/consensus_bootstrap.json").read_text())
_c = _cb["composite"]
check("tie at the top, per cent", 100 * _c["p_any_tie_at_top"], 55.8, tol=0.05, fmt="{:.1f}")
check("Fibroblast leads outright, per cent",
      100 * _c["p_strict_lead"]["Fibroblast"], 36.1, tol=0.05, fmt="{:.1f}")
check("Splatter leads outright, per cent",
      100 * _c["p_strict_lead"]["Splatter"], 8.1, tol=0.05, fmt="{:.1f}")
check("methods resampled", _c["n_resampled"], 8, tol=0, fmt="{:.0f}")
check("methods held fixed", _c["n_held_fixed"], 2, tol=0, fmt="{:.0f}")
# The draft says the leading set of three reproduces in essentially every replicate and
# that the set of five is NOT reported because its membership is tie-decided.
check("top-3 set reproduction", _c["set_exact"]["3"], 1.0, tol=1e-3)
_amb = _c["observed_set_ambiguous"]
_ok = _amb["5"] is True and _amb["3"] is False
(OK if _ok else BAD).append("top-5 tie-decided, top-3 not")
print(f"  [{'ok ' if _ok else 'FAIL'}] top-5 tie-decided, top-3 not"
      f"{'':<15} draft claim   artifact ambiguous@5={_amb['5']} ambiguous@3={_amb['3']}")

print("\n" + "=" * 78)
print(f"VERIFIED FROM ARTIFACTS: {len(OK)} of {len(OK) + len(BAD)}")
if BAD:
    print("FAILED:")
    for b in BAD:
        print(f"   {b}")
print("""
ALL numbers added to the draft on 2026-08-06 are now artifact-derived. The SEA-AD
moderation block was the last registry-sourced set; its artifact was located at
outputs/replication/seaad/replication_report.json and is checked in section 8 above.
The specificity margin is now wired in too (section 8): deltas 0.2312 / 0.1688 / 0.0934
for DFC / MTG / MEC, and control p 0.4396 / 0.0779 / 0.0799, all non-significant. Every
number added to the draft this session is artifact-derived.""")
raise SystemExit(1 if BAD else 0)
