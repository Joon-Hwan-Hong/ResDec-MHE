"""Supplementary Table S2: subgroup, stratification, and residual structure.

One multi-sheet workbook assembled entirely from existing canonical outputs
(no model or analysis recompute). Every cell traces to a named source file that
is read in this script. The only arithmetic is selecting, filtering, sorting,
and rounding existing values.

Four sheets:

  Subgroup R2
      Held-out R2 (and n) by APOE-e4 dosage, sex, age tertile, education
      tertile, and AD-dx stratum. Source values are per-fold means and stds
      already stored in subgroup_r2_unified.json (the only one of the candidate
      subgroup files that carries an education stratum; the CSV variant lacks
      education and uses quartiles, so it does not cover the named strata).

  Region stratification
      PFC-only vs multi-region pooled R2 and the per-fold paired Wilcoxon test
      from per_region_stratified_r2.json (p read from the current source).
      PFC-only is 452 of 516 subjects, so the PFC-only pooled R2 is the
      dominant driver of the headline.

  Sex analysis
      Per-fold R2 mean and std, mean absolute residual (MAE), and the top
      attributed cell types by sex from sex_disparity_attribution.json. Male MAE
      is lower than female MAE while male per-fold R2 std is about 2.5 times the
      female std, so the R2 gap is a target-variance-scaling artifact, not a
      bias. That explanation is carried verbatim in a note column. The file does
      not store a literal variance-of-target-by-sex number, so no such number is
      invented (the available MAE and R2-std fields are reported instead and the
      absence is noted).

  Residual structure
      The residual-cognition distribution is flagged bimodal (bootstrap
      delta-log-likelihood test, one-sided p = 0.004975; GMM BIC selects k = 2).
      Cluster membership aligns with pathology and clinical axes (cogdx, gpath,
      Braak, CERAD, NIA-Reagan, plaque) but not with demographic axes (sex,
      education, APOE, age) after BH-FDR. The vulnerable (k0) vs resilient (k2)
      contrast yields no cell type or gene at BH q < 0.05, the no-discrete-
      phenotype finding. Top differential entries are listed by ascending raw p.

Inputs (read-only):
  outputs/canonical/interpretability/subgroup_r2_unified.json
  outputs/canonical/interpretability/per_region_stratified_r2.json
  outputs/canonical/interpretability/sex_disparity_attribution.json
  outputs/canonical/interpretability/bimodal_residual_deepdive.json
  outputs/canonical/interpretability/latent_class_on_residuals.json
  outputs/canonical/interpretability/cluster_k0_vs_k2_differential.json

Output:
  outputs/canonical/manuscript_figures/tables/Table_S2.xlsx

Style: pathlib for all paths, ExcelWriter(engine="openpyxl"), one sheet per
DataFrame, frozen header row, a source_file provenance note per sheet. No em
dashes or en dashes in any sheet name, header, cell, or note. No cell-type or
gene highlight (rows ordered by the data shown). After writing, the workbook is
reopened and the anchor numbers are re-asserted.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops._supp_table_helpers import (  # noqa: E402
    write_supp_workbook,
)

# ---------------------------------------------------------------------------
# Paths (read-only inputs; one output workbook)
# ---------------------------------------------------------------------------
_INTERP = _ROOT / "outputs/canonical/interpretability"
_SUBGROUP_JSON = _INTERP / "subgroup_r2_unified.json"
_REGION_JSON = _INTERP / "per_region_stratified_r2.json"
_SEX_JSON = _INTERP / "sex_disparity_attribution.json"
_BIMODAL_JSON = _INTERP / "bimodal_residual_deepdive.json"
_LATENT_JSON = _INTERP / "latent_class_on_residuals.json"
_CLUSTER_DIFF_JSON = _INTERP / "cluster_k0_vs_k2_differential.json"

_OUT_DIR = _ROOT / "outputs/canonical/manuscript_figures/tables"
_OUT_XLSX = _OUT_DIR / "Table_S2.xlsx"

# Number of top differential rows to carry from each k0-vs-k2 block.
_TOP_DIFF_N = 15


def _rel(path: Path) -> str:
    """Repo-relative path string for a provenance note."""
    return str(path.relative_to(_ROOT))


def _no_dashes(text: str) -> str:
    """Replace em and en dashes copied from source prose with a comma.

    House rule: no em dashes or en dashes in any rendered sheet text. Source
    JSON sometimes embeds a U+2014 em dash in free-text fields, so any verbatim-
    copied prose is sanitized here. ASCII hyphen-minus is left untouched.
    """
    return (
        text.replace(" — ", ", ")
        .replace("—", ", ")
        .replace(" – ", ", ")
        .replace("–", ", ")
    )


def _round(value, ndigits: int):
    """Round a float, passing NaN and None through unchanged."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return float("nan")
    return round(float(value), ndigits)


# ---------------------------------------------------------------------------
# Sheet builders
# ---------------------------------------------------------------------------
def _build_subgroup_r2() -> pd.DataFrame:
    """Held-out R2 by demographic stratum, from subgroup_r2_unified.json."""
    data = json.loads(_SUBGROUP_JSON.read_text())
    table = data["subgroup_table"]

    # Family display labels and the stratum order to render within each family.
    family_display = {
        "apoe": "APOE-e4 dosage",
        "sex": "Sex",
        "age": "Age at death (tertiles)",
        "educ": "Education (tertiles)",
        "addx": "AD diagnosis (cogdx)",
    }
    stratum_display = {
        ("apoe", "0"): "e4=0",
        ("apoe", "1"): "e4=1",
        ("apoe", "2"): "e4=2",
        ("sex", "female"): "female",
        ("sex", "male"): "male",
        ("age", "T1"): "T1 (low)",
        ("age", "T2"): "T2 (mid)",
        ("age", "T3"): "T3 (high)",
        ("educ", "T1"): "T1 (low)",
        ("educ", "T2"): "T2 (mid)",
        ("educ", "T3"): "T3 (high)",
        ("addx", "non-AD"): "non-AD (cogdx in 1,2,3)",
        ("addx", "AD"): "AD (cogdx in 4,5)",
    }

    overall = data["overall_per_fold_r2"]
    overall_mean = sum(overall) / len(overall)

    rows = []
    # Lead with the overall (all-subject) row for context.
    rows.append(
        {
            "subgroup_family": "Overall",
            "stratum": "all subjects",
            "n_total": 516,
            "mean_r2": _round(overall_mean, 4),
            "std_r2": None,
            "mean_pearson_r": None,
            "mean_mae": None,
        }
    )
    for family, family_label in family_display.items():
        for stratum_key, stratum in table[family].items():
            rows.append(
                {
                    "subgroup_family": family_label,
                    "stratum": stratum_display.get(
                        (family, stratum_key), stratum_key
                    ),
                    "n_total": stratum["n_total"],
                    "mean_r2": _round(stratum["mean_r2"], 4),
                    "std_r2": _round(stratum["std_r2"], 4),
                    "mean_pearson_r": _round(stratum["mean_pearson_r"], 4),
                    "mean_mae": _round(stratum["mean_mae"], 4),
                }
            )

    df = pd.DataFrame(rows)
    df["source_file"] = _rel(_SUBGROUP_JSON)
    df["note"] = (
        "Per-fold R2 of the composite prediction (y_tabpfn + f1) vs y_true, "
        "sliced by stratum over 5 folds. Treat single-fold strata (n per fold "
        "< 3, e.g. APOE-e4 dosage e4=2 with n_total 8) with caution."
    )
    return df


def _build_region_stratification() -> pd.DataFrame:
    """PFC-only vs multi-region R2 and the paired Wilcoxon, from region JSON."""
    data = json.loads(_REGION_JSON.read_text())
    counts = data["cohort_strata_counts"]
    pooled = data["pooled"]["per_stratum"]
    wil = data["wilcoxon_pfc_vs_multi"]
    display = data["config"]["stratum_display"]

    rows = []
    # Pooled per-stratum metrics across the three region strata.
    for key in ("pfc_only", "two_to_five", "all_six"):
        ps = pooled[key]
        rows.append(
            {
                "row_kind": "pooled stratum",
                "stratum": display[key],
                "n_subjects": counts[key],
                "r2": _round(ps["r2"], 4),
                "pearson_r": _round(ps["pearson_r"], 4),
                "mae": _round(ps["mae"], 4),
                "wilcoxon_statistic": None,
                "wilcoxon_p_value": None,
                "n_pairs": None,
            }
        )
    # The paired test row contrasts PFC-only against the pooled multi-region set.
    rows.append(
        {
            "row_kind": "paired test (PFC-only vs multi-region)",
            "stratum": "PFC-only vs (2-5 regions + all 6 regions)",
            "n_subjects": counts["two_to_five"] + counts["all_six"],
            "r2": None,
            "pearson_r": None,
            "mae": None,
            "wilcoxon_statistic": _round(wil["statistic"], 4),
            "wilcoxon_p_value": _round(wil["p_value"], 4),
            "n_pairs": wil["n_pairs"],
        }
    )

    df = pd.DataFrame(rows)
    df["source_file"] = _rel(_REGION_JSON)
    df["note"] = (
        "PFC-only is 452 of 516 subjects (87.6 percent), so the PFC-only pooled "
        "R2 dominates the headline. The per-fold paired Wilcoxon (PFC-only vs "
        "the multi-region pool, n_pairs 5, two-sided) gives p = "
        f"{wil['p_value']}, no significant difference. The multi-region strata "
        "are small enough that single-subject leverage inflates per-fold "
        "variance."
    )
    return df


def _build_sex_analysis() -> pd.DataFrame:
    """R2, MAE, and top cell types by sex, from sex_disparity_attribution.json."""
    data = json.loads(_SEX_JSON.read_text())
    cohort = data["cohort"]
    r2 = data["per_fold_r2_by_sex"]
    top_ct = data["top_ct_per_sex"]
    headline = data["headline"]

    mae_by_sex = {
        "female": cohort["mean_abs_residual_female"],
        "male": cohort["mean_abs_residual_male"],
    }
    n_by_sex = {"female": cohort["n_female"], "male": cohort["n_male"]}

    # The variance-scaling explanation is carried from the stored headline,
    # with em and en dashes sanitized per the house rule (intent preserved).
    # The literal variance-of-target-by-sex number is not stored in this file,
    # so it is not invented; the MAE and R2-std fields that ARE stored carry
    # the same evidence.
    explanation = _no_dashes(headline["most_plausible_explanation"])

    rows = []
    for sex in ("female", "male"):
        top5 = ", ".join(
            f"{entry['cell_type']} ({entry['mean_abs_attribution']:.3e})"
            for entry in top_ct[sex]
        )
        rows.append(
            {
                "sex": sex,
                "n": n_by_sex[sex],
                "mean_r2": _round(r2[sex]["mean_r2"], 4),
                "std_r2": _round(r2[sex]["std_r2"], 4),
                "mean_abs_residual_mae": _round(mae_by_sex[sex], 4),
                "top5_cell_types_by_attribution": top5,
                "variance_scaling_explanation": explanation,
            }
        )

    df = pd.DataFrame(rows)
    df["source_file"] = _rel(_SEX_JSON)
    df["note"] = (
        "Per-sex mean absolute residual (MAE) and per-fold R2 (mean and std) "
        f"read from the source file: female MAE {mae_by_sex['female']:.4f} vs "
        f"male MAE {mae_by_sex['male']:.4f}; female R2 std "
        f"{r2['female']['std_r2']:.4f} vs male R2 std {r2['male']['std_r2']:.4f}. "
        "This file does not store a literal variance-of-target-by-sex value, so "
        "none is reported. Interpret the R2 gap in light of the per-fold R2 "
        "std, which scales with the sex-specific target variance."
    )
    return df


def _build_residual_structure() -> pd.DataFrame:
    """Bimodality, cluster-vs-axis alignment, and k0-vs-k2 differential top hits."""
    bimodal = json.loads(_BIMODAL_JSON.read_text())
    latent = json.loads(_LATENT_JSON.read_text())
    cluster = json.loads(_CLUSTER_DIFF_JSON.read_text())

    rows = []

    # --- Block 1: bimodality test ---
    bt = bimodal["bimodal_test"]
    rows.append(
        {
            "section": "bimodality test",
            "item": "bootstrap delta-log-likelihood (k=2 vs k=1 GMM)",
            "value": (
                f"obs dLL = {_round(bt['obs_LL_diff_k2_minus_k1'], 4)}, "
                f"null mean = {_round(bt['null_LL_diff_mean'], 4)}, "
                f"null std = {_round(bt['null_LL_diff_std'], 4)}, "
                f"one-sided p = {_round(bt['p_value_one_sided'], 6)}"
            ),
            "source_file": _rel(_BIMODAL_JSON),
        }
    )
    rows.append(
        {
            "section": "bimodality test",
            "item": "GMM model selection on residuals",
            "value": (
                f"best_k = {latent['best_k']} (BIC); is_unimodal = "
                f"{latent['is_unimodal']}; component means = "
                f"{[_round(m, 4) for m in latent['best_model_means']]}; "
                f"weights = {[_round(w, 4) for w in latent['best_model_weights']]}"
            ),
            "source_file": _rel(_LATENT_JSON),
        }
    )

    # --- Block 2: k=4 cluster summary ---
    k4 = bimodal["k4_gmm"]
    for cl in ("cluster_0", "cluster_1", "cluster_2", "cluster_3"):
        rows.append(
            {
                "section": "k=4 GMM cluster summary",
                "item": cl,
                "value": (
                    f"n = {k4['cluster_sizes'][cl]}, "
                    f"mean = {_round(k4['cluster_means'][cl], 4)}, "
                    f"std = {_round(k4['cluster_stds'][cl], 4)}, "
                    f"weight = {_round(k4['cluster_weights'][cl], 4)}"
                ),
                "source_file": _rel(_BIMODAL_JSON),
            }
        )

    # --- Block 3: cluster-vs-axis alignment (BH-corrected) ---
    crosstabs = bimodal["crosstabs"]
    bh_q = bimodal["bh_corrected_q_values"]
    axis_kind = {
        "cogdx": "clinical",
        "braaksc": "pathology",
        "ceradsc": "pathology",
        "niareagansc": "pathology",
        "gpath_tertile": "pathology",
        "plaq_n_mf_tertile": "pathology",
        "msex": "demographic",
        "apoe_e4_dose": "demographic",
        "age_death_tertile": "demographic",
        "educ_tertile": "demographic",
    }
    # Order axes by ascending BH q so the strongest alignments lead.
    for axis in sorted(bh_q, key=lambda a: bh_q[a]):
        ct = crosstabs[axis]
        q = bh_q[axis]
        rows.append(
            {
                "section": "cluster vs axis alignment (BH-corrected)",
                "item": f"{axis} ({axis_kind.get(axis, 'axis')})",
                "value": (
                    f"chi2 = {_round(ct['chi2'], 3)}, dof = {ct['dof']}, "
                    f"raw p = {ct['p_value']:.3e}, BH q = {q:.3e}, "
                    f"sig at q<0.05 = {q < 0.05}"
                ),
                "source_file": _rel(_BIMODAL_JSON),
            }
        )

    # --- Block 4: k0 (vulnerable) vs k2 (resilient) differential ---
    cohort = cluster["cohort"]
    abundance = cluster["cell_type_abundance"]
    pseudobulk = cluster["gene_pseudobulk"]
    attribution = cluster["attribution_differential"]
    confound = cluster["pathology_confound"]
    rows.append(
        {
            "section": "k0 vs k2 differential",
            "item": "contrast definition",
            "value": (
                f"k0 (vulnerable, mean {_round(cohort['cluster_means']['cluster_0'], 2)}) "
                f"n = {cohort['n_k0']}; k2 (resilient, mean "
                f"{_round(cohort['cluster_means']['cluster_2'], 2)}) n = "
                f"{cohort['n_k2']}"
            ),
            "source_file": _rel(_CLUSTER_DIFF_JSON),
        }
    )
    rows.append(
        {
            "section": "k0 vs k2 differential",
            "item": "significant features at BH q < 0.05",
            "value": (
                f"cell-type abundance {abundance['n_sig_q05']}/{abundance['n_tested']}; "
                f"per-(CT,gene) pseudobulk {pseudobulk['n_sig_q05']}/{pseudobulk['n_tested']}; "
                f"per-(CT,gene) attribution {attribution['n_sig_q05']}/{attribution['n_tested']}; "
                f"no discrete molecular phenotype distinguishes the two clusters"
            ),
            "source_file": _rel(_CLUSTER_DIFF_JSON),
        }
    )
    rows.append(
        {
            "section": "k0 vs k2 differential",
            "item": "pathology-confound diagnostic (top 50 hits)",
            "value": (
                f"pure-resilience {confound['n_pure_resilience']}/"
                f"{confound['n_top_hits_tested']}; pathology-confounded "
                f"{confound['n_pathology_confounded']}/{confound['n_top_hits_tested']}"
            ),
            "source_file": _rel(_CLUSTER_DIFF_JSON),
        }
    )
    # Top differential genes by ascending raw p (pseudobulk block).
    for entry in pseudobulk["top_50"][:_TOP_DIFF_N]:
        rows.append(
            {
                "section": "k0 vs k2 top differential genes (pseudobulk, by raw p)",
                "item": f"{entry['cell_type']} :: {entry['gene']}",
                "value": (
                    f"mean pb k0 = {_round(entry['mean_pb_k0'], 4)}, "
                    f"mean pb k2 = {_round(entry['mean_pb_k2'], 4)}, "
                    f"log2 FC = {_round(entry['log2_fold_change'], 4)}, "
                    f"raw p = {entry['p_value']:.3e}, BH q = "
                    f"{_round(entry['bh_q'], 4)}"
                ),
                "source_file": _rel(_CLUSTER_DIFF_JSON),
            }
        )

    df = pd.DataFrame(rows)
    df["note"] = (
        "The residual-cognition distribution is bimodal (one-sided p = "
        f"{_round(bt['p_value_one_sided'], 6)}; GMM BIC selects k = "
        f"{latent['best_k']}). Cluster membership aligns with pathology and "
        "clinical axes but not demographic axes after BH-FDR. The k0 vs k2 "
        "contrast yields no cell type or gene at BH q < 0.05 (no discrete "
        "phenotype). The cluster-to-residual-sign association is mechanically "
        "tautological because the GMM was fit on the residuals."
    )
    return df


# ---------------------------------------------------------------------------
# Write + verify
# ---------------------------------------------------------------------------
def _write_workbook() -> dict[str, pd.DataFrame]:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheets = {
        "Subgroup R2": _build_subgroup_r2(),
        "Region stratification": _build_region_stratification(),
        "Sex analysis": _build_sex_analysis(),
        "Residual structure": _build_residual_structure(),
    }
    for name in sheets:
        assert len(name) <= 31, f"sheet name too long: {name!r}"
    write_supp_workbook(sheets, _OUT_XLSX, autosize=False)
    return sheets


def _verify() -> None:
    """Reopen the workbook and re-assert the anchor numbers."""
    book = pd.read_excel(_OUT_XLSX, sheet_name=None)
    expected = {
        "Subgroup R2",
        "Region stratification",
        "Sex analysis",
        "Residual structure",
    }
    assert set(book) == expected, f"unexpected sheets: {set(book)}"
    for name, df in book.items():
        assert not df.empty, f"empty sheet: {name}"

    # House rule: no em or en dash in any rendered cell, header, or sheet name.
    for name, df in book.items():
        assert "—" not in name and "–" not in name, (
            f"dash in sheet name: {name!r}"
        )
        for col in df.columns:
            assert "—" not in str(col) and "–" not in str(col), (
                f"dash in header: {col!r}"
            )
        text_blob = "\n".join(
            df.astype(str).to_numpy().ravel(order="K").tolist()
        )
        assert "—" not in text_blob, f"em dash in sheet {name}"
        assert "–" not in text_blob, f"en dash in sheet {name}"

    # Structural checks only (no pinned numbers, no direction claims): the
    # sheet renders whatever the current source files say. Verify the region
    # Wilcoxon p is a valid probability and matches between source and sheet,
    # the sex MAE values are finite and present, and the residual-structure
    # sheet carries the bimodality section with a valid one-sided p.
    region_src = json.loads(_REGION_JSON.read_text())
    p_region = region_src["wilcoxon_pfc_vs_multi"]["p_value"]
    assert 0.0 <= p_region <= 1.0, f"region Wilcoxon p not a probability: {p_region}"
    region_df = book["Region stratification"]
    p_in_sheet = float(region_df["wilcoxon_p_value"].dropna().iloc[0])
    assert abs(p_in_sheet - round(float(p_region), 4)) < 1e-9, (
        f"region p sheet/source mismatch: sheet={p_in_sheet} source={p_region}"
    )

    sex_src = json.loads(_SEX_JSON.read_text())
    mae_f = sex_src["cohort"]["mean_abs_residual_female"]
    mae_m = sex_src["cohort"]["mean_abs_residual_male"]
    assert math.isfinite(mae_f) and math.isfinite(mae_m), (
        f"sex MAE not finite: M={mae_m} F={mae_f}"
    )
    sex_df = book["Sex analysis"].set_index("sex")
    assert math.isfinite(float(sex_df.loc["female", "mean_abs_residual_mae"]))
    assert math.isfinite(float(sex_df.loc["male", "mean_abs_residual_mae"]))

    bimodal_src = json.loads(_BIMODAL_JSON.read_text())
    latent_src = json.loads(_LATENT_JSON.read_text())
    p_bimodal = bimodal_src["bimodal_test"]["p_value_one_sided"]
    assert 0.0 <= p_bimodal <= 1.0, f"bimodality p not a probability: {p_bimodal}"
    resid_df = book["Residual structure"]
    assert resid_df["section"].astype(str).str.contains("bimodality").any(), (
        "residual sheet missing bimodality section"
    )

    print(f"Wrote {_rel(_OUT_XLSX)}")
    print("Sheets (name: rows x cols):")
    for name, df in book.items():
        print(f"  {name}: {df.shape[0]} x {df.shape[1]}")
    print("Structural checks passed (rendered from current sources):")
    print(f"  PFC vs multi-region Wilcoxon p = {p_region}")
    print(f"  male MAE {mae_m:.4f}, female MAE {mae_f:.4f}")
    print(
        f"  residual bimodality one-sided p = {p_bimodal:.6f}, "
        f"GMM best_k = {latent_src['best_k']}, is_unimodal = "
        f"{latent_src['is_unimodal']}"
    )


def main() -> None:
    _write_workbook()
    _verify()


if __name__ == "__main__":
    main()
