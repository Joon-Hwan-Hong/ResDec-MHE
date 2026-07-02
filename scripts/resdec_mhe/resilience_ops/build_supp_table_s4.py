"""Build Supplementary Table S4 (residual-cognition variant suite).

Reads only existing gitignored outputs (no model or analysis recompute) and
writes a single multi-sheet workbook to
outputs/canonical/manuscript_figures/tables/Table_S4.xlsx.

Sheets:
  1. Variant performance   per variant plain / stacked R2, per-fold R2,
                           cross-seed mean and std, perm-null z and p, and the
                           correlation with raw cognition.
  2. gpath_only attribution per-cell-type integrated-gradients ranking on the
                           gpath_only (single-axis pathology-residualized) target.
  3. multi_axis attribution per-cell-type integrated-gradients ranking on the
                           multi_axis (three-axis pathology-residualized) target.
  4. Learning curve        sub-N held-out R2 (100, 200, 300, 400) versus the
                           full N=516 cohort, from the k5 learning-curve summary.

Every number traces to a named source file. The correlation of each residual
target with raw cognition (gpath_only 0.881, multi_axis 0.831) is reported in
the manuscript draft from the residualization provenance, and no precomputed
correlation exists in any variant cache, so those two values are carried as
draft-reported with a provenance note rather than re-derived (which would
require loading the raw cognition labels, a recompute outside these caches).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops._supp_table_helpers import (  # noqa: E402
    write_supp_workbook,
)

COGN = ROOT / "outputs" / "canonical" / "cogn_residual"
GP = COGN / "gpath_only"
MA = COGN / "multi_axis"
OUT_DIR = ROOT / "outputs" / "canonical" / "manuscript_figures" / "tables"
OUT_PATH = OUT_DIR / "Table_S4.xlsx"

# Source files (confirmed on read 2026-06-21).
GP_STACKED_SUMMARY = GP / "p5_rf_stacked_vs_canonical_summary.json"
GP_BEST = GP / "p5_seed42" / "best_vs_tabpfn_summary.json"
GP_PERM = GP / "permutation_test_n50_stacked" / "permutation_summary.json"
GP_SEED = GP / "seed_variation_paired_stats.json"
GP_LC = GP / "learning_curve_k5" / "learning_curve_paired_stats.json"
GP_CAPTUM = GP / "interpretability" / "captum_ig" / "composite_attribution_summary.json"

MA_BEST = MA / "p5_seed42" / "best_vs_tabpfn_summary.json"
# Residual-variant stacked-vs-TabPFN-base summary (produced by
# build_rf_stacked_vs_canonical_summary.py) for multi_axis, mirroring the
# gpath_only GP_STACKED_SUMMARY. Supplies tabpfn_only_base (residual TabPFN
# base) and stacked_avg_base (stacked model) per fold.
MA_STACKED_SUMMARY = MA / "p5_rf_stacked_vs_canonical_summary.json"
MA_PERM = MA / "permutation_test_n20_stacked" / "permutation_summary.json"
MA_CAPTUM = MA / "interpretability" / "captum_ig" / "composite_attribution_summary.json"

# Draft-reported correlation of each residual target with raw cognition.
# Source: docs/results/2026-06-09-resilience-integrated-results-draft.md
# (residualization provenance; no precomputed correlation exists in a cache).
R_WITH_RAW_GPATH = 0.881
R_WITH_RAW_MULTI = 0.831
DRAFT_REL = "docs/results/2026-06-09-resilience-integrated-results-draft.md"


def _load(path: Path) -> dict | list:
    with path.open() as fh:
        return json.load(fh)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"STOP (anchor or key mismatch): {msg}")


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _check_sheet_text(name: str, df: pd.DataFrame) -> None:
    """Guard the sheet name length and scan every string cell for em or en dashes."""
    _require("—" not in name and "–" not in name, f"dash present in sheet name {name!r}")
    _require(len(name) <= 31, f"sheet name exceeds 31 chars: {name!r}")
    for col in df.columns:
        _require("—" not in str(col) and "–" not in str(col), f"dash present in header {col!r}")
        if df[col].dtype == object:
            for val in df[col].dropna().tolist():
                if isinstance(val, str):
                    _require("—" not in val and "–" not in val, f"dash present in cell {val!r}")


# ---------------------------------------------------------------------------
# Sheet 1: Variant performance
# ---------------------------------------------------------------------------
def build_variant_performance() -> tuple[pd.DataFrame, dict]:
    gp_stack = _load(GP_STACKED_SUMMARY)
    gp_best = _load(GP_BEST)
    gp_perm = _load(GP_PERM)
    gp_seed = _load(GP_SEED)
    ma_best = _load(MA_BEST)
    ma_stack = _load(MA_STACKED_SUMMARY)
    ma_perm = _load(MA_PERM)

    for key in ("tabpfn_only_base", "stacked_avg_base"):
        _require(key in gp_stack, f"{_rel(GP_STACKED_SUMMARY)} missing key {key}")
        _require(key in ma_stack, f"{_rel(MA_STACKED_SUMMARY)} missing key {key}")
    _require("per_fold" in gp_best, f"{_rel(GP_BEST)} missing per_fold")
    _require("per_fold" in ma_best, f"{_rel(MA_BEST)} missing per_fold")

    # gpath_only.
    gp_plain_folds = [float(x) for x in gp_stack["tabpfn_only_base"]]
    gp_stacked_folds = [float(x) for x in gp_stack["stacked_avg_base"]]
    gp_best_folds = [float(f["ours"]["r2"]) for f in gp_best["per_fold"]]
    # The stacked summary stacked_avg_base must match the best-summary ours.r2
    # (both are the stacked averaged-base model on seed 42).
    _require(
        np.allclose(gp_stacked_folds, gp_best_folds, atol=1e-6),
        "gpath_only stacked_avg_base disagrees with p5_seed42 ours.r2",
    )
    gp_plain_mean = float(np.mean(gp_plain_folds))
    gp_stacked_mean = float(np.mean(gp_stacked_folds))

    # multi_axis (same layout as gpath_only): the plain base is the residual
    # TabPFN base (tabpfn_only_base), the stacked is stacked_avg_base, and the
    # stacked per-fold must match the p5_seed42 best-summary ours.r2.
    ma_plain_folds = [float(x) for x in ma_stack["tabpfn_only_base"]]
    ma_stacked_folds = [float(x) for x in ma_stack["stacked_avg_base"]]
    ma_best_folds = [float(f["ours"]["r2"]) for f in ma_best["per_fold"]]
    _require(
        np.allclose(ma_stacked_folds, ma_best_folds, atol=1e-6),
        "multi_axis stacked_avg_base disagrees with p5_seed42 ours.r2",
    )
    ma_plain_mean = float(np.mean(ma_plain_folds))
    ma_stacked_mean = float(np.mean(ma_stacked_folds))

    # Cross-seed (gpath_only has a 5-seed paired-stats file; multi_axis does not).
    gp_cs_mean = float(gp_seed["cross_seed_mean_stacked"])
    gp_cs_std = float(gp_seed["cross_seed_std_stacked"])

    def _fold_str(folds: list[float]) -> str:
        return ", ".join(f"{v:.4f}" for v in folds)

    rows = [
        {
            "variant": "gpath_only",
            "residualization_axes": "gpath",
            "plain_r2_tabpfn_base_mean": round(gp_plain_mean, 4),
            "stacked_r2_mean": round(gp_stacked_mean, 4),
            "stacked_per_fold_r2": _fold_str(gp_stacked_folds),
            "cross_seed_mean_stacked": round(gp_cs_mean, 4),
            "cross_seed_std_stacked": round(gp_cs_std, 4),
            "perm_null_n": int(gp_perm["n_permutations"]),
            "perm_null_z": round(float(gp_perm["z_under_null"]), 3),
            "perm_null_p_one_sided": round(float(gp_perm["p_value_one_sided"]), 4),
            "perm_n_null_ge_canonical": int(gp_perm["n_null_ge_canonical"]),
            "r_with_raw_cognition": R_WITH_RAW_GPATH,
            "r_with_raw_source": "draft-reported, residualization provenance",
        },
        {
            "variant": "multi_axis",
            "residualization_axes": "gpath, tangsqrt, amylsqrt",
            "plain_r2_tabpfn_base_mean": round(ma_plain_mean, 4),
            "stacked_r2_mean": round(ma_stacked_mean, 4),
            "stacked_per_fold_r2": _fold_str(ma_stacked_folds),
            "cross_seed_mean_stacked": "not computed (single seed)",
            "cross_seed_std_stacked": "not computed (single seed)",
            "perm_null_n": int(ma_perm["n_permutations"]),
            "perm_null_z": round(float(ma_perm["z_under_null"]), 3),
            "perm_null_p_one_sided": round(float(ma_perm["p_value_one_sided"]), 4),
            "perm_n_null_ge_canonical": int(ma_perm["n_null_ge_canonical"]),
            "r_with_raw_cognition": R_WITH_RAW_MULTI,
            "r_with_raw_source": "draft-reported, residualization provenance",
        },
    ]
    df = pd.DataFrame(rows)

    src = (
        f"gpath_only plain and stacked R2: {_rel(GP_STACKED_SUMMARY)} "
        f"(tabpfn_only_base, stacked_avg_base). "
        f"gpath_only per-fold and cross-seed: {_rel(GP_BEST)}, {_rel(GP_SEED)}. "
        f"gpath_only perm null: {_rel(GP_PERM)}. "
        f"multi_axis plain and stacked R2: {_rel(MA_STACKED_SUMMARY)} "
        f"(tabpfn_only_base, stacked_avg_base). "
        f"multi_axis per-fold: {_rel(MA_BEST)} (ours.r2). "
        f"multi_axis perm null: {_rel(MA_PERM)}. "
        f"r with raw cognition (gpath_only {R_WITH_RAW_GPATH}, "
        f"multi_axis {R_WITH_RAW_MULTI}) reported in {DRAFT_REL} "
        f"from residualization provenance (no precomputed correlation in cache)."
    )
    df["source_file"] = src

    anchors = {
        "gp_plain": gp_plain_mean,
        "gp_stacked": gp_stacked_mean,
        "gp_z": float(gp_perm["z_under_null"]),
        "gp_p": float(gp_perm["p_value_one_sided"]),
        "gp_cs_mean": gp_cs_mean,
        "gp_cs_std": gp_cs_std,
        "ma_plain": ma_plain_mean,
        "ma_stacked": ma_stacked_mean,
        "ma_z": float(ma_perm["z_under_null"]),
        "ma_p": float(ma_perm["p_value_one_sided"]),
    }
    return df, anchors


# ---------------------------------------------------------------------------
# Sheets 2 and 3: per-cell-type integrated-gradients attribution ranking
# ---------------------------------------------------------------------------
def build_attribution(captum_path: Path) -> pd.DataFrame:
    summ = _load(captum_path)
    key = "cell_types_ranked_by_total_attribution"
    _require(key in summ, f"{_rel(captum_path)} missing key {key}")
    ranked = summ[key]
    _require(len(ranked) == 31, f"{_rel(captum_path)} expected 31 cell types")
    rows = []
    for rank, entry in enumerate(ranked, start=1):
        _require(
            "cell_type" in entry and "total_abs_attribution" in entry,
            f"{_rel(captum_path)} ranking entry missing expected keys",
        )
        rows.append(
            {
                "rank": rank,
                "cell_type": entry["cell_type"],
                "total_abs_attribution": float(entry["total_abs_attribution"]),
            }
        )
    df = pd.DataFrame(rows)
    df["source_file"] = (
        f"{_rel(captum_path)} (cell_types_ranked_by_total_attribution). "
        "Integrated-gradients composite attribution on the residual-cognition target."
    )
    return df


# ---------------------------------------------------------------------------
# Sheet 4: Learning curve
# ---------------------------------------------------------------------------
def build_learning_curve() -> tuple[pd.DataFrame, float]:
    lc = _load(GP_LC)
    for key in (
        "Ns",
        "cross_seed_mean_per_N",
        "cross_seed_std_per_N",
        "within_seed_cross_fold_std_per_N",
        "canonical_N516_seed42_mean",
        "subN_vs_N516_seed42_paired_wilcoxon_less",
    ):
        _require(key in lc, f"{_rel(GP_LC)} missing key {key}")

    n516_mean = float(lc["canonical_N516_seed42_mean"])
    rows = []
    for n in lc["Ns"]:
        nk = str(n)
        sub = lc["subN_vs_N516_seed42_paired_wilcoxon_less"][f"N{n}"]
        rows.append(
            {
                "train_n": int(n),
                "cross_seed_mean_r2": round(float(lc["cross_seed_mean_per_N"][nk]), 4),
                "cross_seed_std_r2": round(float(lc["cross_seed_std_per_N"][nk]), 4),
                "within_seed_cross_fold_std_r2": round(
                    float(lc["within_seed_cross_fold_std_per_N"][nk]), 4
                ),
                "n_seeds": len(lc.get("seeds", [])),
                "vs_n516_paired_wilcoxon_p_less": round(float(sub["p_less"]), 5),
                "vs_n516_n_canonical_wins": int(sub["n_canonical_wins"]),
            }
        )
    # Full-cohort reference row (N=516, seed 42, single seed; no cross-seed std).
    rows.append(
        {
            "train_n": 516,
            "cross_seed_mean_r2": round(n516_mean, 4),
            "cross_seed_std_r2": "not computed (reference, single seed)",
            "within_seed_cross_fold_std_r2": "not computed (reference)",
            "n_seeds": 1,
            "vs_n516_paired_wilcoxon_p_less": "reference",
            "vs_n516_n_canonical_wins": "reference",
        }
    )
    df = pd.DataFrame(rows)
    df["source_file"] = (
        f"{_rel(GP_LC)} (cross_seed_mean_per_N, cross_seed_std_per_N, "
        "within_seed_cross_fold_std_per_N, canonical_N516_seed42_mean, "
        "subN_vs_N516_seed42_paired_wilcoxon_less). gpath_only target, k5 random "
        "subsamples per N."
    )
    return df, n516_mean


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    perf_df, perf_anchors = build_variant_performance()
    gp_attr_df = build_attribution(GP_CAPTUM)
    ma_attr_df = build_attribution(MA_CAPTUM)
    lc_df, lc_n516_mean = build_learning_curve()

    sheets = {
        "Variant performance": perf_df,
        "gpath_only attribution": gp_attr_df,
        "multi_axis attribution": ma_attr_df,
        "Learning curve": lc_df,
    }
    for name, df in sheets.items():
        _check_sheet_text(name, df)

    write_supp_workbook(sheets, OUT_PATH, autosize=False)

    # ---- Smoke check: reopen and assert sheets present, non-empty, anchors hold.
    reopened = pd.read_excel(OUT_PATH, sheet_name=None)
    expected = set(sheets)
    _require(set(reopened) == expected, f"reopened sheets {set(reopened)} != {expected}")
    for name, df in reopened.items():
        _require(not df.empty, f"sheet {name!r} is empty")

    # Structural checks only (no pinned numbers): every performance quantity is
    # finite and the perm-null p-values are valid probabilities, so a corrupt or
    # mis-keyed source file is caught while the table renders the current data.
    import math

    for key in ("gp_stacked", "gp_plain", "gp_z", "gp_cs_mean", "gp_cs_std",
                "ma_stacked", "ma_plain", "ma_z"):
        _require(math.isfinite(perf_anchors[key]),
                 f"{key} is not finite: {perf_anchors[key]}")
    for key in ("gp_p", "ma_p"):
        _require(0.0 <= perf_anchors[key] <= 1.0,
                 f"{key} is not a valid probability: {perf_anchors[key]}")
    _require(math.isfinite(lc_n516_mean),
             f"learning-curve N=516 mean is not finite: {lc_n516_mean}")

    # gpath_only attribution ranking is non-empty (leader read from data).
    _require(len(gp_attr_df) == 31, "gpath_only attribution sheet expected 31 rows")

    print(f"Wrote {OUT_PATH}")
    print("Sheets (name: shape):")
    for name, df in reopened.items():
        print(f"  {name}: {df.shape}")
    print("Structural checks passed (rendered from current sources):")
    print(f"  gpath_only stacked R2 = {perf_anchors['gp_stacked']:.4f}")
    print(f"  gpath_only plain  R2 = {perf_anchors['gp_plain']:.4f}")
    print(f"  gpath_only perm-null z = {perf_anchors['gp_z']:.3f}, "
          f"p = {perf_anchors['gp_p']:.4f}")
    print(f"  gpath_only cross-seed mean/std = {perf_anchors['gp_cs_mean']:.4f} / "
          f"{perf_anchors['gp_cs_std']:.4f}")
    print(f"  multi_axis stacked R2 = {perf_anchors['ma_stacked']:.4f}")
    print(f"  multi_axis plain  R2 = {perf_anchors['ma_plain']:.4f}")
    print(f"  multi_axis perm-null z = {perf_anchors['ma_z']:.3f}, "
          f"p = {perf_anchors['ma_p']:.4f} (N={int(perf_df.iloc[1]['perm_null_n'])})")
    print(f"  gpath_only attribution rank 1 = {gp_attr_df.iloc[0]['cell_type']}")
    print(f"  gpath_only r-with-raw = {R_WITH_RAW_GPATH} (draft-reported)")


if __name__ == "__main__":
    main()
