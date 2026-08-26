"""Does the co-pathology correction do the same thing in SEA-AD that it did in ROSMAP?

T1's claim is not "the corrected target predicts better". It is that resilience as usually
operationalised (cognition residualized on the AD axis ALONE) leaves non-AD burden inside
what gets called resilience, so the label partly measures having AVOIDED a stroke or TDP-43
rather than having TOLERATED pathology. On ROSMAP that was shown by CONSTRUCTION, not by fit:
the corrected and uncorrected targets correlate Pearson +0.839 and half the cohort moves more
than 10 percentile points in resilience rank.

That claim is about the TARGET, so it can be replicated without retraining anything. This
script builds the SEA-AD analog and measures the same two quantities.

THE MIRROR, and the choice inside it
------------------------------------
T1 residualizes COGNITION on the co-pathology PANEL. The SEA-AD moderation replication
(EXP-073) instead pairs an outcome with a single pathology MODERATOR
(`neuropath_gpath_mirror`). Two things could be called the co-pathology analog:

  (a) correct the OUTCOME: residualize the harmonized composite on the panel;
  (b) correct the MODERATOR: replace the gpath mirror with a co-pathology composite.

**(a) is taken here**, because it is what T1 does: T1 changes the target, not the moderator.
(b) is a different question (which burden moderates) and is not what the co-pathology
direction established. Logged so the choice is visible rather than implied.

TWO DIFFERENCES FROM T1 THAT TRAVEL WITH EVERY NUMBER BELOW
-----------------------------------------------------------
1. **Whole-cohort fit, not per fold.** T1 fits the residualization on each fold's TRAIN split.
   SEA-AD is a TRANSFER cohort here: its donors are scored by ROSMAP-trained models
   (`fold = -1`, `n_folds_ensembled = 5`), so there is no train split to fit on and the
   coefficients are fit on all available donors. This is not leakage into a trained model,
   because nothing is trained on SEA-AD, but it is a different estimator and the two must not
   be compared coefficient-for-coefficient.
2. **Hippocampal sclerosis has no SEA-AD analog** and is simply absent from the design. That
   is a cohort DIFFERENCE. The asymmetry is stated once and neither cohort's inputs are
   rebuilt to resemble the other's.

Read-only over metadata workbooks. Touches no run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

PORTAL = Path("/host/milan/tank/Joon/__datasets/SEA-AD/metadata/portal")
DONOR_XLSX = PORTAL / "sea-ad_cohort_donor_metadata_072524.xlsx"
OUT_JSON = ROOT / ".scratchpad/copath/seaad_copath_target.json"

# SEA-AD donor column -> the ROSMAP T1 axis it mirrors. Ordinal strings are rank-encoded by
# their own sorted order, which preserves ordering without asserting a spacing the data does
# not carry.
AXES = {
    "Overall CAA Score": "caa_4gp",
    "Highest Lewy Body Disease": "dlbdx",
    "Total Microinfarcts (not observed grossly)": "ci_num2_gct",
    "Total microinfarcts in screening sections": "ci_num2_mct",
    "Atherosclerosis": "cvda_4gp2",
    "Arteriolosclerosis": "arteriol_scler",
    "LATE": "tdp_st4",
}
AD_AXIS = "Overall AD neuropathological Change"   # the gpath mirror, always in the design


def encode(s: pd.Series) -> pd.Series:
    """Numeric if it already is; otherwise rank-encode the ordinal's own sorted levels."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() >= s.notna().sum():
        return num
    levels = sorted(x for x in s.dropna().unique())
    return s.map({lv: i for i, lv in enumerate(levels)}).astype(float)


def design(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Indicator-PLUS-fill missingness, matching src/data/residualization.py.

    The fill value is arithmetically inert: moving it shifts the axis by (c'-c)*indicator and
    the indicator is itself in the design, so fitted values and residuals are unchanged and
    only the indicator's coefficient absorbs the offset. That inertness is what separates
    filling from coding unmeasured as absent.
    """
    X, names = [], []
    for c in cols:
        v = encode(df[c])
        na = v.isna()
        if na.any():
            X.append(na.astype(float).to_numpy()); names.append(f"{c}_missing")
            v = v.fillna(0.0)
        X.append(v.to_numpy()); names.append(c)
    X = np.column_stack(X)
    return np.column_stack([np.ones(len(df)), X]), ["intercept"] + names


def residualize(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    r = np.full_like(y, np.nan, dtype=float)
    r[ok] = y[ok] - X[ok] @ beta
    return r


def rosmap_comparator() -> dict:
    """Pearson(copath_all target, gpath_only target) over the canonical per-fold residual targets.

    This is the quantity the SEA-AD result is compared against. It is COMPUTED here so the results
    JSON cannot carry a typed-in number. Reported as a fold MEAN with its range, because the single
    figure previously circulated (+0.8817) is fold 0 alone and is the SMALLEST of the five folds.
    """
    import numpy as _np
    from scipy import stats as _st
    base = Path("/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual")
    rs = []
    for f in range(5):
        a = _np.load(base / f"copath_all/cache/residual_target_fold{f}.npz", allow_pickle=True)
        b = _np.load(base / f"gpath_only/cache/residual_target_fold{f}.npz", allow_pickle=True)
        rs.append(float(_st.pearsonr(_np.asarray(a["target"], float), _np.asarray(b["target"], float))[0]))
        n = len(a["target"])
    return {"pearson_fold_mean": float(_np.mean(rs)), "pearson_min": float(_np.min(rs)),
            "pearson_max": float(_np.max(rs)), "per_fold": [round(x, 4) for x in rs],
            "n_folds": len(rs), "n_subjects": int(n),
            "what": "Pearson(copath_all residual target, gpath_only residual target)"}


def main() -> None:
    dm = pd.read_excel(DONOR_XLSX).set_index("Donor ID")
    dm.index = dm.index.astype(str)
    print(f"SEA-AD donors: {len(dm)}")

    from src.data.cohorts.seaad import SeaadCohort  # noqa: E402
    # the harmonized composite is built by the shipped cohort adapter, not re-derived here,
    # so the outcome is identical to the one EXP-073 replicated on.
    try:
        coh = SeaadCohort.from_config(ROOT / "configs/cohorts/seaad.yaml", region="DFC")
        y_ser = coh.outcome("harmonized_composite")
        y_ser.index = y_ser.index.astype(str)
    except Exception as e:
        raise SystemExit(
            f"could not build the shipped harmonized composite ({type(e).__name__}: {e}). "
            "Refusing to substitute MMSE silently: EXP-073 replicated on the harmonized "
            "composite, and quietly swapping the outcome would make this incomparable to it.")
    y = y_ser.reindex(dm.index).to_numpy(dtype=float)
    print(f"outcome '{y_ser.name}': n non-null = {int(np.isfinite(y).sum())}")

    # UNCORRECTED: residualize on the AD axis alone (the gpath-only analog)
    X_ad, n_ad = design(dm, [AD_AXIS])
    r_ad = residualize(y, X_ad)
    # CORRECTED: AD axis + the seven co-pathology axes (the T1 analog)
    X_all, n_all = design(dm, [AD_AXIS] + list(AXES))
    r_all = residualize(y, X_all)
    print(f"design columns: AD-only {X_ad.shape[1]-1}, co-pathology {X_all.shape[1]-1}")

    ok = np.isfinite(r_ad) & np.isfinite(r_all)
    n = int(ok.sum())
    pear = float(pearsonr(r_ad[ok], r_all[ok]).statistic)
    spear = float(spearmanr(r_ad[ok], r_all[ok]).statistic)
    pr_ad = pd.Series(r_ad[ok]).rank(pct=True).to_numpy() * 100
    pr_all = pd.Series(r_all[ok]).rank(pct=True).to_numpy() * 100
    shift = np.abs(pr_ad - pr_all)
    frac10 = float((shift > 10).mean())

    print(f"\nn used = {n}")
    print(f"corrected vs uncorrected target: Pearson {pear:+.4f}, Spearman {spear:+.4f}")
    print(f"median |percentile shift| = {np.median(shift):.2f}, "
          f"fraction moving >10 percentile = {frac10:.4f}")
    # ROSMAP comparator, COMPUTED not typed. The previous version printed and stored a hardcoded
    # +0.839 that no line of this script ever calculated, sitting in a results JSON beside genuinely
    # computed values where a reader would reasonably take it for a measurement.
    _rc = rosmap_comparator()
    print(f"\nROSMAP T1 comparison (COMPUTED): Pearson fold-mean {_rc['pearson_fold_mean']:+.4f} "
          f"range {_rc['pearson_min']:+.4f} to {_rc['pearson_max']:+.4f} over {_rc['n_folds']} folds, "
          f"n={_rc['n_subjects']}")

    # how much of the AD-only residual do the co-pathology axes explain
    Xc, _ = design(dm, list(AXES))
    r2 = float(1 - np.nansum(residualize(r_ad, Xc)[ok] ** 2) / np.nansum((r_ad[ok] - r_ad[ok].mean()) ** 2))
    print(f"in-sample R2 of the co-pathology axes on the AD-only residual: {r2:+.4f}")
    print("   (in-sample and n is small; ROSMAP's comparable CV figure was 0.126-0.147)")

    OUT_JSON.write_text(json.dumps({
        "cohort": "SEA-AD", "n_donors_total": int(len(dm)), "n_used": n,
        "outcome": str(y_ser.name),
        "axes_available": list(AXES.values()),
        "axes_absent_vs_rosmap": ["hspath_typ (no SEA-AD analog)"],
        "ad_axis": AD_AXIS,
        "fit": "WHOLE-COHORT, not per fold: SEA-AD is a transfer cohort (fold=-1, "
               "n_folds_ensembled=5) so there is no train split to fit on",
        "corrected_vs_uncorrected": {"pearson": pear, "spearman": spear,
                                     "median_abs_percentile_shift": float(np.median(shift)),
                                     "frac_moving_gt_10_percentile": frac10},
        "copath_insample_r2_on_ad_only_residual": r2,
        # COMPUTED from the canonical per-fold residual targets. Was a hardcoded literal plus two
        # prose strings; anything not calculated by this script now lives under a key that says so.
        "rosmap_reference_computed": _rc,
        "rosmap_reference_external_prose_NOT_COMPUTED_HERE": {
            "copath_cv_r2": "0.126-0.147 (quoted from the ROSMAP CV run; recompute before citing)"},
    }, indent=2))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
