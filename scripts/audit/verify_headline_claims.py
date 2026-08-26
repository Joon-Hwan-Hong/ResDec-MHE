"""Does every claim V1 actually makes reproduce from an artifact, right now?

WHY THIS EXISTS, and why it is not the same as the other two checkers. `verify_provenance_index.py`
asks whether the INDEX is internally sound. `verify_headline_agreement.py` asks whether the DOCUMENTS
agree. Neither asks the question you want answered before writing: **take the three headline sentences,
and check each number in them against a file.**

**IT ALSO SETTLES A CONFUSION WORTH NAMING.** Three method decisions are open (which native cell-type
vocabulary to rebuild on, how to handle the sex artifact, where the ante-mortem producers write). It is
easy to read those as making the headlines provisional. They do not. Each opens a DIFFERENT analysis:
a repartition would produce a new cross-cohort result, a reference change would unblock gene lists, a
rewiring would move future outputs. **None of them alters a number in the claims below**, and this
script is the check that says so rather than the assertion.

Every claim names its artifact and the key inside it. A claim with no artifact fails here.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
I = ROOT / "outputs/canonical/interpretability"
C = ROOT / "outputs/canonical/cogn_residual"
M = ROOT / "outputs/canonical/modalities_snapshot"
OUT = ROOT / "outputs/canonical/headline_claims_verification.json"


PANEL_OUT = ROOT / "outputs/canonical/interpretability/baseline_panel_under_selection.json"
TRANSPORT_BASE = ROOT / "outputs/replication/seaad/efficacy_transport/base/report.json"
TRANSPORT_FULL = ROOT / "outputs/replication/seaad/efficacy_transport/full/report.json"
PLANT = ROOT / "outputs/canonical/interpretability/plant_signal_readout.json"
MODSNAP = ROOT / "outputs/canonical/modalities_snapshot"


def pooled_oof(root: Path) -> float:
    """Pooled out-of-fold R2 over both nested seeds. Not stored anywhere; the npz hold predictions."""
    import numpy as np
    t, q = [], []
    for seed in ("seed21", "seed42"):
        for fold in range(5):
            f = root / seed / f"fold{fold}" / "val_predictions_best.npz"
            z = np.load(f, allow_pickle=True)
            t.extend(float(v) for v in z["targets"])
            q.extend(float(v) for v in z["predictions"])
    t, q = np.asarray(t), np.asarray(q)
    return float(1.0 - ((t - q) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def dig(path: Path, *keys):
    d = json.loads(path.read_text())
    for k in keys:
        d = d[k] if isinstance(d, dict) else d[int(k)]
    return d


def fold_mean(path: Path, arm: str) -> float:
    """5-fold mean R2 for one arm of `best_vs_tabpfn_summary.json`.

    Neither 0.4550 nor 0.4189 is STORED: the file holds per-fold values and both headline figures are
    their means. Searching the artifact for the printed number therefore finds nothing, which is how a
    real artifact gets mistaken for a missing one.
    """
    pf = json.loads(path.read_text())["per_fold"]
    vals = [f[arm]["r2"] for f in pf if arm in f]
    if not vals:
        raise KeyError(f"no arm {arm!r} in {path.name}")
    return sum(vals) / len(vals)


def ckpt_mean(root: Path, folds: int = 5) -> float:
    vals = []
    for f in range(folds):
        c = sorted((root / f"fold{f}" / "checkpoints").glob("best-*.ckpt"))
        assert len(c) == 1, f"fold{f}: {len(c)} best checkpoints"
        vals.append(float(re.match(r"best-\d+-([0-9.]+)\.ckpt", c[0].name).group(1)))
    return sum(vals) / len(vals)


# (headline, claim as the write-up states it, expected, tolerance, how to get it from an artifact)
CLAIMS = [
    ("H1", "oracle-epoch ceiling R2 0.4550", 0.4550, 5e-4,
     lambda: dig(ROOT / "outputs/canonical/permutation_test_n50_full/permutation_summary.json",
                 "canonical_mean_r2")),
    ("H1", "same, re-derived from the best checkpoints", 0.4550, 5e-4,
     lambda: ckpt_mean(ROOT / "outputs/canonical/p5_canonical_seed42")),
    ("H1", "TabPFN reference 0.4189 (5-fold mean of tab_ge)", 0.4189, 5e-4,
     lambda: fold_mean(ROOT / "outputs/canonical/p5_canonical_seed42/best_vs_tabpfn_summary.json",
                       "tab_ge"))
    ,
    ("H1", "ours 0.4550 from the same file, for a like-for-like pair", 0.4550, 5e-4,
     lambda: fold_mean(ROOT / "outputs/canonical/p5_canonical_seed42/best_vs_tabpfn_summary.json",
                       "ours")),
    ("H2", "Splatter top-3 in 5 of 5 trained models", 5, 0,
     lambda: dig(I / "loco_top3_survival.json", "top_k_counts", "Splatter")),
    ("H2", "chance probability 0.00370", 0.00370, 5e-6,
     lambda: dig(I / "loco_top3_survival.json", "chance_any_exact")),
    ("H2", "planted control, Splatter alpha 0.4: rank 1 of 16", 1, 0,
     lambda: dig(I / "plant_signal_readout.json", "per_arm", "Splatter__a0.4", "rank_within_arm")),
    ("H2", "planted control, z against the other cell types 14.9", 14.9, 0.05,
     lambda: dig(I / "plant_signal_readout.json", "per_arm", "Splatter__a0.4",
                 "z_against_other_cell_types")),
    ("H2", "retraining agreement +0.3415 vs donor bootstrap +0.5735", 0.5735, 5e-4,
     lambda: dig(I / "loco_rank_stability.json", "spearman_observed", "median")),
    ("H3", "VGF raw +0.2695", 0.2695, 5e-5,
     lambda: dig(M / "vgf_covariate_robustness.json", "arms", "none", "r")),
    ("H3", "VGF fully adjusted +0.2831", 0.2831, 5e-5,
     lambda: dig(M / "vgf_covariate_robustness.json", "arms", "minus_all", "r")),
    ("H3", "serum predicts brain synaptic proteins, 10 of 67 BH", 10, 0,
     lambda: dig(M / "serum_predicts_brain_proteins_sexadj.json", "n_surviving_BH")),
    ("H3", "clinical AUC 0.6415", 0.6415, 5e-5,
     lambda: dig(C / "clinical_discrimination_resilient.json", "serum metabolome", "auc")),
    ("H3", "clinical AUC lower bound 0.5610", 0.5610, 5e-5,
     lambda: dig(C / "clinical_discrimination_resilient.json", "serum metabolome", "ci95", "0")),
    ("H3", "clinical AUC upper bound 0.7249", 0.7249, 5e-5,
     lambda: dig(C / "clinical_discrimination_resilient.json", "serum metabolome", "ci95", "1")),
    ("H3", "matched benchmark, cognitive score +0.34238", 0.34238, 5e-5,
     lambda: dig(C / "matched_clinical_vs_composite.json", "mean_of_folds", "cognitive_score")),
    ("H3", "matched benchmark, donor-matched composite +0.13212", 0.13212, 5e-5,
     lambda: dig(C / "matched_clinical_vs_composite.json", "mean_of_folds",
                 "composite_donor_matched")),
    # --- added 2026-08-25 (EXP-303/D713): every number V1's OWN CLAIM TEXT asserts, not only the
    # ones this project's documents happened to carry. Verifying my documents against artifacts and
    # never verifying the CLAIM against artifacts is how a false universal reached the headline.
    ("H1", "nested deployable R2 +0.4266 (pooled OOF, both seeds)", 0.4266, 1e-3,
     lambda: pooled_oof(ROOT / "outputs/audit_nested_v2")),
    ("H1", "22 baselines in the panel", 22.0, 0.5,
     lambda: float(dig(PANEL_OUT, "n_baselines"))),
    ("H1", "per-seed comparisons at or below 0.0625: 101 of 110", 101.0, 0.5,
     lambda: float(dig(PANEL_OUT, "comparisons_at_or_below_bound"))),
    ("H1", "per-seed comparisons ABOVE it, both XGBoost variants: 9", 9.0, 0.5,
     lambda: float(dig(PANEL_OUT, "comparisons_above_bound"))),
    ("H1", "Stouffer-combined worst p across 22 baselines 0.00160", 0.00160, 5e-5,
     lambda: float(dig(PANEL_OUT, "stouffer_max_p"))),
    ("H1", "SEA-AD transport, base Spearman 0.441", 0.441, 1e-3,
     lambda: dig(TRANSPORT_BASE, "brackets", "raw", "metrics", "spearman")),
    ("H1", "SEA-AD transport, full-stack Spearman 0.460", 0.460, 1e-3,
     lambda: dig(TRANSPORT_FULL, "configs", "primary", "metrics", "spearman")),
    ("H1", "SEA-AD transport, n=77", 77.0, 0.5,
     lambda: float(dig(TRANSPORT_BASE, "brackets", "raw", "metrics", "n"))),
    ("H1", "SEA-AD transport, permutation p 0.0005", 0.0005, 5e-5,
     lambda: dig(TRANSPORT_BASE, "brackets", "raw", "permutation_null", "spearman_p")),
    ("H2", "planted control, z for Splatter at alpha 0.1 is 12.5", 12.5, 0.05,
     lambda: dig(PLANT, "per_arm", "Splatter__a0.1", "z_against_other_cell_types")),
    # --- added 2026-08-25 (EXP-305): the NON-numeric clauses of the claim text, made checkable.
    # Verifying only the printed numbers left the qualitative assertions unchecked, and one of them
    # (the planted control's "z 12.5 and 14.9") turned out to be a selection from three arms.
    ("H1", "SEA-AD transport negative control is at chance, Spearman 0.019", 0.019, 1e-3,
     lambda: dig(TRANSPORT_BASE, "brackets", "raw", "negative_control", "spearman")),
    ("H2", "Splatter is the ONLY cell type in the top-3 of all 5 models", 1.0, 0.5,
     lambda: float(len(dig(ROOT / "outputs/canonical/interpretability/loco_top3_survival.json",
                           "survivors_in_all_models")))),
    ("H2", "planted control, the OMITTED middle arm: Splatter a0.2 rank 3 of 16", 3.0, 0.5,
     lambda: float(dig(PLANT, "per_arm", "Splatter__a0.2", "rank_within_arm"))),
    ("H2", "planted control, that arm's z is 1.4, not 12.5 or 14.9", 1.44, 0.02,
     lambda: dig(PLANT, "per_arm", "Splatter__a0.2", "z_against_other_cell_types")),
    ("H2", "planted control does NOT localise in an abundant type: Astrocyte z 0.083", 0.083, 5e-3,
     lambda: dig(PLANT, "per_arm", "Astrocyte__a0.4", "z_against_other_cell_types")),
    ("H3", "VGF: six attacks plus the unadjusted baseline is 7 arms", 7.0, 0.5,
     lambda: float(len(dig(MODSNAP / "vgf_covariate_robustness.json", "arms")))),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true", help="exit nonzero if any claim fails")
    args = ap.parse_args()

    rows, failed = [], []
    print(f"{'':<4}{'claim':<52}{'expected':>11}{'measured':>12}")
    for hl, claim, want, tol, get in CLAIMS:
        try:
            got = float(get())
            ok = abs(got - want) <= tol
            note = "" if ok else "  MISMATCH"
        except Exception as exc:
            got, ok, note = float("nan"), False, f"  ARTIFACT ERROR: {type(exc).__name__}"
        if not ok:
            failed.append((hl, claim, want, got))
        rows.append({"headline": hl, "claim": claim, "expected": want, "measured": got, "ok": ok})
        print(f"{hl:<4}{claim[:51]:<52}{want:>11.5f}{got:>12.5f}{note}")

    for hl in ("H1", "H2", "H3"):
        n = [r for r in rows if r["headline"] == hl]
        print(f"\n  {hl}: {sum(r['ok'] for r in n)} of {len(n)} claims reproduce")
    print(f"\n{'ALL CLAIMS REPRODUCE' if not failed else f'{len(failed)} FAILED'}")
    print("One method decision is open, the cell-type vocabulary, and it changes no number above: it\n"
          "would produce a NEW analysis rather than revise these. The other two were resolved on\n"
          "2026-08-25 (D709).")
    print("\nTWO PLACES WHERE THE V1 CLAIM TEXT DISAGREES WITH THESE ARTIFACTS. Fix the TEXT.\n"
          "  1. It gives H2's chance probability as 0.0036. The artifact holds 0.00370, which rounds\n"
          "     to 0.0037. The 0.0036 form matches the RETIRED 0.00364, which reproduced from\n"
          "     nothing (EXP-281). Write 0.00370.\n"
          "  2. It says 'over 22 baselines at paired Wilcoxon p<=0.0625 per seed'. That universal is\n"
          "     FALSE: 9 of 110 comparisons sit at 0.09375, both XGBoost variants (EXP-303). Write\n"
          "     the Stouffer-combined range and the 101 of 110, per control-doc section 1.2c-bis.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"claims": rows, "n_failed": len(failed)}, indent=2))
    print(f"wrote {OUT}")
    return 1 if (failed and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
