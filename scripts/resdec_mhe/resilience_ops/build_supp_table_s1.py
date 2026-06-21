"""Supplementary Table S1: baseline panel, ablations, paired tests, variance, calibration.

One Excel workbook (five sheets) assembled entirely from existing canonical
outputs (no model or analysis recompute). Every value is selected, filtered,
sorted, or rounded from a named source file. No statistic is re-derived. A
source_file column on each sheet records the originating path.

Sheets:
  1. Baseline panel       external baselines plus the ResDec-MHE headline row
                          from paper_baseline_table.csv (the our-method ablation
                          rows are excluded), sorted by r2_mean descending.
  2. Ablations            the our-method ablation rows from
                          paper_baseline_table.csv (each labeled by what was
                          changed and its R-squared, with delta vs canonical),
                          plus the architecture-versus-regularization
                          decomposition costs.
  3. Paired tests + FDR   per baseline, the paired one-sided Wilcoxon p at
                          seed 42, the Stouffer combined p across five seeds,
                          and the Benjamini-Hochberg q.
  4. Variance + seeds     cross-seed mean and std, seed-by-fold ANOVA variance
                          components, and mixed-effects variance shares.
  5. Calibration coverage nominal versus empirical coverage at 0.5, 0.68, 0.8,
                          and 0.95, with the over-confident gap in percentage
                          points.

Classification of the 36 paper_baseline_table.csv rows into external baselines
versus our-method ablations is carried by the model identifier. Rows whose model
starts with "p5_" are our-method runs. Of those, the canonical run
(p5_canonical_seed42) is the ResDec-MHE headline and is shown on the Baseline
panel sheet; the remaining p5_ rows are ablations. Every non-p5_ row is an
external or reference baseline and is shown on the Baseline panel sheet.

Inputs (read-only):
  outputs/canonical/interpretability/paper_baseline_table.csv
  outputs/canonical/interpretability/statistical_rigor.json
  outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json
  outputs/canonical/interpretability/baseline_fdr_correction.json
  outputs/canonical/interpretability/seed_variance_decomposition.json
  outputs/canonical/interpretability/mixed_effects_variance.json
  outputs/canonical/interpretability/architecture_vs_regularization_decomposition.json

Output:
  outputs/canonical/manuscript_figures/tables/Table_S1.xlsx

No em dashes or en dashes in any sheet name, column header, cell text, or note.
Hyphens only in compound words. No cell-type or gene highlight (rows are models
or statistics). pathlib for all paths. STOP-and-report on any missing key or
anchor mismatch (raise with a clear message rather than substituting a field).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

_ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
_INTERP = _ROOT / "outputs" / "canonical" / "interpretability"
_OUT_DIR = _ROOT / "outputs" / "canonical" / "manuscript_figures" / "tables"
_OUT_PATH = _OUT_DIR / "Table_S1.xlsx"

# Named source files (read-only).
_CSV_BASELINE = _INTERP / "paper_baseline_table.csv"
_JSON_RIGOR = _INTERP / "statistical_rigor.json"
_JSON_SEED_WILCOXON = _INTERP / "seed_variation_wilcoxon_all_baselines.json"
_JSON_FDR = _INTERP / "baseline_fdr_correction.json"
_JSON_SEED_VAR = _INTERP / "seed_variance_decomposition.json"
_JSON_MIXED = _INTERP / "mixed_effects_variance.json"
_JSON_ARCH = _INTERP / "architecture_vs_regularization_decomposition.json"

# Provenance path strings recorded into each sheet (relative to repo root).
_REL_CSV = "outputs/canonical/interpretability/paper_baseline_table.csv"
_REL_RIGOR = "outputs/canonical/interpretability/statistical_rigor.json"
_REL_SEED_WILCOXON = (
    "outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json"
)
_REL_FDR = "outputs/canonical/interpretability/baseline_fdr_correction.json"
_REL_SEED_VAR = "outputs/canonical/interpretability/seed_variance_decomposition.json"
_REL_MIXED = "outputs/canonical/interpretability/mixed_effects_variance.json"
_REL_ARCH = (
    "outputs/canonical/interpretability/architecture_vs_regularization_decomposition.json"
)

# Headline run identifier inside paper_baseline_table.csv.
_CANONICAL_MODEL = "p5_canonical_seed42"
_TABPFN_MODEL = "tabpfn_2_6_standalone"
_NO_TABPFN_MODEL = "p5_ablation_no_tabpfn"

# Anchors that must match source to the stated precision.
_ANCHOR_RESDEC_R2 = 0.4436
_ANCHOR_RESDEC_STD = 0.0996
_ANCHOR_TABPFN_R2 = 0.3994
_ANCHOR_NO_TABPFN_R2 = 0.266
_ANCHOR_WILCOXON_SEED42_P = 0.03125


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _require(condition: bool, message: str) -> None:
    """STOP-and-report guard. Missing field or anchor mismatch raises."""
    if not condition:
        raise ValueError(f"Table S1 integrity check failed: {message}")


def _require_key(mapping: dict, key: str, where: str) -> None:
    _require(key in mapping, f"missing key '{key}' in {where}")


def _check_sheet_text(name: str, df: pd.DataFrame) -> None:
    """Guard the sheet name length and scan every string cell for em or en dashes."""
    _require("—" not in name and "–" not in name, f"dash present in sheet name {name!r}")
    _require(len(name) <= 31, f"sheet name {name!r} exceeds 31 chars ({len(name)})")
    for col in df.columns:
        _require("—" not in str(col) and "–" not in str(col), f"dash present in header {col!r}")
        if df[col].dtype == object:
            for val in df[col].dropna().tolist():
                if isinstance(val, str):
                    _require("—" not in val and "–" not in val, f"dash present in cell {val!r}")


def _build_baseline_panel(df: pd.DataFrame) -> pd.DataFrame:
    """External baselines plus the ResDec-MHE headline row, sorted by r2_mean."""
    is_our_method = df["model"].str.startswith("p5_")
    is_ablation = is_our_method & (df["model"] != _CANONICAL_MODEL)
    panel = df.loc[~is_ablation].copy()

    cols = [
        "display_name",
        "r2_mean",
        "r2_std",
        "mae_mean",
        "rmse_mean",
        "pearson_mean",
        "spearman_mean",
    ]
    missing = [c for c in cols if c not in df.columns]
    _require(not missing, f"{_REL_CSV} missing columns {missing}")
    panel = panel[cols].sort_values("r2_mean", ascending=False).reset_index(drop=True)
    panel.insert(0, "rank_by_r2", range(1, len(panel) + 1))
    panel["source_file"] = _REL_CSV
    return panel


def _build_ablations(df: pd.DataFrame) -> pd.DataFrame:
    """Our-method ablation rows plus the architecture-vs-regularization costs."""
    is_our_method = df["model"].str.startswith("p5_")
    is_ablation = is_our_method & (df["model"] != _CANONICAL_MODEL)
    abl = df.loc[is_ablation].copy()

    canonical_r2 = float(
        df.loc[df["model"] == _CANONICAL_MODEL, "r2_mean"].iloc[0]
    )

    abl = abl[["display_name", "r2_mean", "r2_std", "mae_mean", "rmse_mean"]].copy()
    abl["delta_r2_vs_canonical"] = abl["r2_mean"] - canonical_r2
    abl = abl.sort_values("r2_mean", ascending=False).reset_index(drop=True)

    ablation_rows = []
    for _, r in abl.iterrows():
        ablation_rows.append(
            {
                "row_kind": "model ablation (per-fold R2)",
                "what_changed": r["display_name"],
                "r2_mean": float(r["r2_mean"]),
                "r2_std": float(r["r2_std"]),
                "mae_mean": float(r["mae_mean"]),
                "rmse_mean": float(r["rmse_mean"]),
                "delta_r2_vs_canonical": float(r["delta_r2_vs_canonical"]),
                "cost_std": None,
                "wilcoxon_p_one_sided": None,
                "source_file": _REL_CSV,
            }
        )

    # Architecture-versus-regularization decomposition costs (paired per-fold).
    arch = _load_json(_JSON_ARCH)
    _require_key(arch, "decomposition", _REL_ARCH)
    decomp = arch["decomposition"]
    cost_label = {
        "architecture_cost": (
            "Architecture cost (canonical minus entropy-reg lambda=0)"
        ),
        "regularization_cost_max_lambda": (
            "Regularization cost at lambda=1.0 (lambda=0 minus lambda=1.0)"
        ),
        "diff_test_cost": "DiffAttn cost (canonical minus DiffAttn variant)",
    }
    cost_rows = []
    for key, label in cost_label.items():
        _require_key(decomp, key, f"{_REL_ARCH}::decomposition")
        block = decomp[key]
        for field in ("mean", "std", "wilcoxon_p_one_sided"):
            _require_key(block, field, f"{_REL_ARCH}::decomposition::{key}")
        cost_rows.append(
            {
                "row_kind": "decomposition cost (paired per-fold delta R2)",
                "what_changed": label,
                "r2_mean": None,
                "r2_std": None,
                "mae_mean": None,
                "rmse_mean": None,
                "delta_r2_vs_canonical": float(block["mean"]),
                "cost_std": float(block["std"]),
                "wilcoxon_p_one_sided": float(block["wilcoxon_p_one_sided"]),
                "source_file": _REL_ARCH,
            }
        )
    ordered = [
        "row_kind",
        "what_changed",
        "r2_mean",
        "r2_std",
        "mae_mean",
        "rmse_mean",
        "delta_r2_vs_canonical",
        "cost_std",
        "wilcoxon_p_one_sided",
        "source_file",
    ]
    # Build one DataFrame from the combined record list (ablation rows then cost
    # rows). Avoiding pd.concat of two frames with disjoint all-NA columns keeps
    # column dtypes stable and silences the pandas FutureWarning.
    out = pd.DataFrame(ablation_rows + cost_rows, columns=ordered)
    return out


def _build_paired_tests() -> pd.DataFrame:
    """Per baseline: seed-42 Wilcoxon p, Stouffer p across seeds, BH q."""
    wil = _load_json(_JSON_SEED_WILCOXON)
    fdr = _load_json(_JSON_FDR)
    _require_key(wil, "per_baseline", _REL_SEED_WILCOXON)
    _require_key(fdr, "per_baseline", _REL_FDR)

    fdr_by_name = {}
    for entry in fdr["per_baseline"]:
        for field in ("baseline", "bh_q_value", "bonferroni_significant"):
            _require_key(entry, field, f"{_REL_FDR}::per_baseline")
        fdr_by_name[entry["baseline"]] = entry

    rows = []
    for name, block in wil["per_baseline"].items():
        _require_key(block, "per_seed", f"{_REL_SEED_WILCOXON}::per_baseline::{name}")
        _require(
            "42" in block["per_seed"],
            f"missing seed '42' for baseline '{name}' in {_REL_SEED_WILCOXON}",
        )
        seed42 = block["per_seed"]["42"]
        _require_key(
            seed42,
            "wilcoxon_p_one_sided_greater",
            f"{_REL_SEED_WILCOXON}::per_baseline::{name}::per_seed::42",
        )
        _require_key(
            block,
            "stouffer_p_one_sided",
            f"{_REL_SEED_WILCOXON}::per_baseline::{name}",
        )
        _require(
            name in fdr_by_name,
            f"baseline '{name}' present in Wilcoxon file but absent from FDR file",
        )
        fdr_entry = fdr_by_name[name]
        rows.append(
            {
                "baseline": name,
                "wilcoxon_p_one_sided_seed42": float(
                    seed42["wilcoxon_p_one_sided_greater"]
                ),
                "stouffer_p_one_sided_5seeds": float(block["stouffer_p_one_sided"]),
                "bh_q_value": float(fdr_entry["bh_q_value"]),
                "bonferroni_significant": bool(fdr_entry["bonferroni_significant"]),
                "source_file": (
                    f"{_REL_SEED_WILCOXON}; {_REL_FDR}"
                ),
            }
        )
    out = pd.DataFrame(rows)
    out = out.sort_values("stouffer_p_one_sided_5seeds").reset_index(drop=True)
    return out


def _build_variance_seeds() -> pd.DataFrame:
    """Cross-seed mean and std, ANOVA variance shares, mixed-effects shares."""
    sv = _load_json(_JSON_SEED_VAR)
    mx = _load_json(_JSON_MIXED)

    for field in (
        "seed_index",
        "seed_means",
        "grand_mean",
        "variance_fraction",
        "std_attributable_per_component",
    ):
        _require_key(sv, field, _REL_SEED_VAR)

    seed_index = sv["seed_index"]
    seed_means = sv["seed_means"]
    _require(
        len(seed_index) == len(seed_means),
        f"seed_index and seed_means length mismatch in {_REL_SEED_VAR}",
    )
    cross_seed_mean = sum(seed_means) / len(seed_means)
    # Sample std (ddof=1) across the five per-seed means.
    n = len(seed_means)
    var_unbiased = sum((m - cross_seed_mean) ** 2 for m in seed_means) / (n - 1)
    cross_seed_std = var_unbiased ** 0.5

    var_frac = sv["variance_fraction"]
    std_comp = sv["std_attributable_per_component"]
    for field in ("seed", "fold", "residual_interaction"):
        _require_key(var_frac, field, f"{_REL_SEED_VAR}::variance_fraction")
        _require_key(
            std_comp, field, f"{_REL_SEED_VAR}::std_attributable_per_component"
        )

    _require_key(mx, "mixed_effects", _REL_MIXED)
    _require_key(mx["mixed_effects"], "variance_components", f"{_REL_MIXED}::mixed_effects")
    mvc = mx["mixed_effects"]["variance_components"]
    for field in (
        "var_seed",
        "var_fold",
        "var_residual",
        "frac_seed",
        "frac_fold",
        "frac_residual",
        "ratio_fold_to_seed",
    ):
        _require_key(mvc, field, f"{_REL_MIXED}::mixed_effects::variance_components")

    rows = []
    # Per-seed canonical R2 means.
    for seed, mean in zip(seed_index, seed_means):
        rows.append(
            {
                "quantity": f"canonical R2 mean at seed {seed}",
                "value": float(mean),
                "source_file": _REL_SEED_VAR,
            }
        )
    rows.append(
        {
            "quantity": "cross-seed mean of per-seed R2 means",
            "value": float(cross_seed_mean),
            "source_file": _REL_SEED_VAR,
        }
    )
    rows.append(
        {
            "quantity": "cross-seed std of per-seed R2 means (ddof=1)",
            "value": float(cross_seed_std),
            "source_file": _REL_SEED_VAR,
        }
    )
    rows.append(
        {
            "quantity": "grand mean R2 over 25 seed-by-fold cells",
            "value": float(sv["grand_mean"]),
            "source_file": _REL_SEED_VAR,
        }
    )
    # ANOVA variance fractions.
    for comp in ("seed", "fold", "residual_interaction"):
        rows.append(
            {
                "quantity": f"ANOVA variance fraction, {comp}",
                "value": float(var_frac[comp]),
                "source_file": _REL_SEED_VAR,
            }
        )
        rows.append(
            {
                "quantity": f"ANOVA std attributable, {comp}",
                "value": float(std_comp[comp]),
                "source_file": _REL_SEED_VAR,
            }
        )
    # Mixed-effects variance shares.
    rows.append(
        {
            "quantity": "mixed-effects variance, seed",
            "value": float(mvc["var_seed"]),
            "source_file": _REL_MIXED,
        }
    )
    rows.append(
        {
            "quantity": "mixed-effects variance, fold",
            "value": float(mvc["var_fold"]),
            "source_file": _REL_MIXED,
        }
    )
    rows.append(
        {
            "quantity": "mixed-effects variance, residual",
            "value": float(mvc["var_residual"]),
            "source_file": _REL_MIXED,
        }
    )
    rows.append(
        {
            "quantity": "mixed-effects variance fraction, seed",
            "value": float(mvc["frac_seed"]),
            "source_file": _REL_MIXED,
        }
    )
    rows.append(
        {
            "quantity": "mixed-effects variance fraction, fold",
            "value": float(mvc["frac_fold"]),
            "source_file": _REL_MIXED,
        }
    )
    rows.append(
        {
            "quantity": "mixed-effects variance fraction, residual",
            "value": float(mvc["frac_residual"]),
            "source_file": _REL_MIXED,
        }
    )
    rows.append(
        {
            "quantity": "mixed-effects ratio of fold variance to seed variance",
            "value": float(mvc["ratio_fold_to_seed"]),
            "source_file": _REL_MIXED,
        }
    )
    return pd.DataFrame(rows)


def _build_calibration() -> pd.DataFrame:
    """Nominal versus empirical coverage at 0.5, 0.68, 0.8, 0.95 with gap (pp)."""
    rigor = _load_json(_JSON_RIGOR)
    _require_key(rigor, "calibration_coverage", _REL_RIGOR)
    cal = rigor["calibration_coverage"]
    nominal_levels = [0.5, 0.68, 0.8, 0.95]
    rows = []
    for level in nominal_levels:
        key = f"coverage_at_{level}"
        _require_key(cal, key, f"{_REL_RIGOR}::calibration_coverage")
        empirical = float(cal[key])
        rows.append(
            {
                "nominal_coverage": level,
                "empirical_coverage": empirical,
                "gap_pp_nominal_minus_empirical": (level - empirical) * 100.0,
                "source_file": _REL_RIGOR,
            }
        )
    return pd.DataFrame(rows)


def _verify_anchors(df_baseline_csv: pd.DataFrame) -> None:
    """Re-assert the named anchor numbers against source to stated precision."""
    resdec_r2 = float(
        df_baseline_csv.loc[
            df_baseline_csv["model"] == _CANONICAL_MODEL, "r2_mean"
        ].iloc[0]
    )
    resdec_std = float(
        df_baseline_csv.loc[
            df_baseline_csv["model"] == _CANONICAL_MODEL, "r2_std"
        ].iloc[0]
    )
    tabpfn_r2 = float(
        df_baseline_csv.loc[
            df_baseline_csv["model"] == _TABPFN_MODEL, "r2_mean"
        ].iloc[0]
    )
    no_tabpfn_r2 = float(
        df_baseline_csv.loc[
            df_baseline_csv["model"] == _NO_TABPFN_MODEL, "r2_mean"
        ].iloc[0]
    )
    rigor = _load_json(_JSON_RIGOR)
    wilcoxon_p = float(
        rigor["paired_wilcoxon"][_TABPFN_MODEL]["p_value"]
    )

    _require(
        round(resdec_r2, 4) == _ANCHOR_RESDEC_R2,
        f"ResDec-MHE r2_mean {resdec_r2} != anchor {_ANCHOR_RESDEC_R2}",
    )
    _require(
        round(resdec_std, 4) == _ANCHOR_RESDEC_STD,
        f"ResDec-MHE r2_std {resdec_std} != anchor {_ANCHOR_RESDEC_STD}",
    )
    _require(
        round(tabpfn_r2, 4) == _ANCHOR_TABPFN_R2,
        f"TabPFN-2.6 r2_mean {tabpfn_r2} != anchor {_ANCHOR_TABPFN_R2}",
    )
    _require(
        round(no_tabpfn_r2, 3) == _ANCHOR_NO_TABPFN_R2,
        f"no-TabPFN ablation r2_mean {no_tabpfn_r2} != anchor {_ANCHOR_NO_TABPFN_R2}",
    )
    _require(
        wilcoxon_p == _ANCHOR_WILCOXON_SEED42_P,
        f"Wilcoxon vs TabPFN seed42 p {wilcoxon_p} != anchor {_ANCHOR_WILCOXON_SEED42_P}",
    )


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(_CSV_BASELINE)
    _require(
        len(df) == 36,
        f"paper_baseline_table.csv expected 36 rows, found {len(df)}",
    )
    for col in ("model", "display_name", "r2_mean", "r2_std", "source_path", "notes"):
        _require(col in df.columns, f"missing column '{col}' in {_REL_CSV}")

    # STOP-and-report before building if anchors do not match source.
    _verify_anchors(df)

    sheets = {
        "Baseline panel": _build_baseline_panel(df),
        "Ablations": _build_ablations(df),
        "Paired tests + FDR": _build_paired_tests(),
        "Variance + seeds": _build_variance_seeds(),
        "Calibration coverage": _build_calibration(),
    }
    for name in sheets:
        _check_sheet_text(name, sheets[name])
        _require(not sheets[name].empty, f"sheet '{name}' is empty")

    with pd.ExcelWriter(_OUT_PATH, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            worksheet = writer.sheets[name]
            worksheet.freeze_panes = "A2"

    _smoke_check(sheets)


def _smoke_check(built: dict) -> None:
    """Reopen the workbook, assert sheets present and non-empty, re-check anchors."""
    reopened = pd.read_excel(_OUT_PATH, sheet_name=None)
    expected = list(built.keys())
    for name in expected:
        _require(name in reopened, f"sheet '{name}' missing after reopen")
        _require(not reopened[name].empty, f"sheet '{name}' empty after reopen")

    # Anchor 1: ResDec-MHE r2_mean and r2_std on the Baseline panel sheet.
    panel = reopened["Baseline panel"]
    resdec = panel.loc[
        panel["display_name"].str.contains("ResDec-MHE", regex=False)
        & ~panel["display_name"].str.contains("FiLM", regex=False)
    ]
    _require(len(resdec) == 1, "expected exactly one ResDec-MHE headline row in panel")
    _require(
        round(float(resdec["r2_mean"].iloc[0]), 4) == _ANCHOR_RESDEC_R2,
        "panel ResDec-MHE r2_mean anchor mismatch after reopen",
    )
    _require(
        round(float(resdec["r2_std"].iloc[0]), 4) == _ANCHOR_RESDEC_STD,
        "panel ResDec-MHE r2_std anchor mismatch after reopen",
    )
    # Anchor 2: TabPFN-2.6 r2_mean on the Baseline panel sheet.
    tabpfn = panel.loc[
        panel["display_name"].str.contains("TabPFN-2.6 standalone", regex=False)
    ]
    _require(len(tabpfn) == 1, "expected exactly one TabPFN-2.6 row in panel")
    _require(
        round(float(tabpfn["r2_mean"].iloc[0]), 4) == _ANCHOR_TABPFN_R2,
        "panel TabPFN-2.6 r2_mean anchor mismatch after reopen",
    )
    # Anchor 3: no-TabPFN ablation R2 on the Ablations sheet.
    abl = reopened["Ablations"]
    no_tabpfn = abl.loc[
        abl["what_changed"].str.contains("no TabPFN", regex=False, na=False)
    ]
    _require(len(no_tabpfn) == 1, "expected exactly one no-TabPFN ablation row")
    _require(
        round(float(no_tabpfn["r2_mean"].iloc[0]), 3) == _ANCHOR_NO_TABPFN_R2,
        "Ablations no-TabPFN r2_mean anchor mismatch after reopen",
    )
    # Anchor 4: paired Wilcoxon vs TabPFN at seed 42 on the Paired tests sheet.
    paired = reopened["Paired tests + FDR"]
    tab_row = paired.loc[paired["baseline"] == "TabPFN-2.6"]
    _require(len(tab_row) == 1, "expected exactly one TabPFN-2.6 paired-test row")
    _require(
        float(tab_row["wilcoxon_p_one_sided_seed42"].iloc[0])
        == _ANCHOR_WILCOXON_SEED42_P,
        "paired-test Wilcoxon seed42 p anchor mismatch after reopen",
    )

    print(f"Wrote {_OUT_PATH}")
    print("Sheet inventory (name: shape):")
    for name in expected:
        print(f"  {name}: {reopened[name].shape}")
    print("Anchor verification: all 4 anchors matched source after reopen.")


if __name__ == "__main__":
    main()
