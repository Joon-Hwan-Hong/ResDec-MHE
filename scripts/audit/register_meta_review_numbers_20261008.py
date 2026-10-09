"""Register the meta-review revision's new manuscript numbers in the number ledger sources.

Plain entries go to docs/manuscript/number_sources.json; a value that already names a different
quantity goes to docs/manuscript/number_collisions_resolved.json as "value @ phrase". Every entry
is verified with the checker's own reproduction function before anything is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from checks import _reproduces  # noqa: E402

MR = "outputs/canonical/meta_review_20261008"
SPEC = f"{MR}/psychad_specificity.json"
PAIRED = f"{MR}/psychad_paired_differences.json"
EXTRACT = f"{MR}/manuscript_number_extract.json"
ASSAY = f"{MR}/assay_correlation_intervals.json"
HES4 = f"{MR}/hes4_partial_association_intervals.json"
COMPARE = f"{MR}/gene_covariates/compare.json"
THREE = f"{MR}/gene_covariates/three_method_consensus/summary.json"
RNA = f"{MR}/rna_identity/rna_identity_exclusions.json"
VGF = f"{MR}/serum_vgf/serum_vgf_conditioning.json"
SEAAD_ZERO = f"{MR}/seaad_zero_pathology.json"
CM = f"{MR}/countmatched/zeroing_summary.json"
REF = f"{MR}/reference_readouts/reference_readouts.json"
IG = "outputs/audit_ig_baseline/gene_lists_by_baseline.json"

RAW = "route_by_outcome"
PLAIN = {
    "0.5265": (SPEC, [RAW, "raw_route_composite__vs__raw_negative_cdr", "boot95", "0"], "PsychAD raw-route ensemble vs -CDR, bootstrap low"),
    "0.6237": (SPEC, [RAW, "raw_route_composite__vs__raw_negative_cdr", "boot95", "1"], "same, bootstrap high"),
    "0.5478": (SPEC, ["scale_reference", "raw_negative_cdr__vs__negative_braak", "spearman"], "-CDR vs -Braak stage, 762 PsychAD donors"),
    "0.5418": (SPEC, ["scale_reference", "raw_negative_cdr__vs__negative_cerad", "spearman"], "-CDR vs -CERAD score, 762 PsychAD donors"),
    "0.3062": (SPEC, [RAW, "raw_route_composite__vs__adjusted_negative_cdr", "spearman"], "raw-cognition models vs Braak/CERAD-adjusted -CDR"),
    "320": (SPEC, ["within_diagnosis", "AD", "raw_route_composite__vs__raw_negative_cdr", "n"], "PsychAD donors with AD Tier1 diagnosis"),
    "0.4276": (SPEC, ["within_diagnosis", "AD", "raw_route_composite__vs__raw_negative_cdr", "spearman"], "raw-route ensemble vs -CDR within AD"),
    "0.2435": (SPEC, ["within_diagnosis", "AD", "negative_braak__vs__raw_negative_cdr", "spearman"], "-Braak vs -CDR within AD"),
    "0.0296": (PAIRED, ["all", "model_minus_braak", "observed"], "model minus Braak Spearman, all 762"),
    "-0.0271": (PAIRED, ["all", "model_minus_braak", "boot95", "0"], "paired bootstrap low"),
    "0.0852": (PAIRED, ["all", "model_minus_braak", "boot95", "1"], "paired bootstrap high"),
    "0.0678": (PAIRED, ["AD", "model_minus_braak", "boot95", "0"], "within-AD paired bootstrap low"),
    "0.2963": (PAIRED, ["AD", "model_minus_braak", "boot95", "1"], "within-AD paired bootstrap high"),
    "0.3518": ("outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json",
               ["per_baseline", "XGBoost [A]", "baseline_mean_r2"], "best expression-only reference, fold-mean R2"),
    "0.6464": (EXTRACT, ["values", "SHISA6/MGE.interaction_adj"], "SHISA6/MGE interaction, covariate-adjusted"),
    "1.6124": (EXTRACT, ["values", "GRM8/CGE.interaction_adj"], "GRM8/CGE interaction, covariate-adjusted"),
    "0.0501": (EXTRACT, ["values", "GRM8/CGE.consensus_q_orig"], "GRM8/CGE four-method consensus q"),
    "0.0386": (THREE, ["displayed_original", "SHISA6/MGE interneuron"], "three-method consensus q, displayed pairs"),
    "0.1244": (EXTRACT, ["values", "HES4.score_orig_min"], "HES4 partial-association score, minimum of seven"),
    "0.3202": (EXTRACT, ["values", "HES4.score_orig_max"], "HES4 partial-association score, maximum of seven"),
    "0.1188": (EXTRACT, ["values", "HES4.score_adj_min"], "covariate-adjusted HES4 score, minimum"),
    "0.3116": (EXTRACT, ["values", "HES4.score_adj_max"], "covariate-adjusted HES4 score, maximum"),
    "0.9613": (COMPARE, ["estimate_sign_agreement_over_original_consensus_pairs", "gcm_independence", "spearman_estimates"],
               "original vs adjusted partial-association estimates over 910 consensus pairs"),
    "0.2633": (ASSAY, ["rows", "0", "fisher_95", "0"], "serum metabolome r Fisher low"),
    "0.5030": (ASSAY, ["rows", "0", "fisher_95", "1"], "serum metabolome r Fisher high"),
    "-0.3394": (ASSAY, ["rows", "4", "fisher_95", "0"], "monocyte RNA r Fisher low"),
    "0.0309": (ASSAY, ["rows", "4", "fisher_95", "1"], "monocyte RNA r Fisher high"),
    "0.5294": (EXTRACT, ["values", "plasma.cognition_gap_sd_abs"], "plasma-covered minus absent cognition, cohort SD (magnitude)"),
    "16.9": (EXTRACT, ["values", "rna.hla_ylinked_share_percent"], "HLA and chrY-only share of the additive decomposition, percent"),
    "657": (COMPARE, ["n_consensus_adjusted"], "four-method consensus pairs with covariates"),
    "0.2442": (SPEC, ["within_diagnosis", "CTRL", "negative_braak__vs__raw_negative_cdr", "spearman"], "-Braak vs -CDR within controls"),
    "0.1588": (SPEC, ["within_diagnosis", "CTRL", "raw_route_composite__vs__raw_negative_cdr", "spearman"], "raw-route ensemble vs -CDR within controls"),
    "366": (EXTRACT, ["values", "sst_group.carrying_donors_below_50"], "SST-enriched group carrying donors below fifty nuclei"),
    "0.0181": (RNA, ["exclusions", "hla_xy", "microglia_expressed_genes", "microglia_gap"], "advantage without HLA and chrX/Y genes"),
    "0.1633": (VGF, ["a_and_b_partial_correlations", "VGF", "partial_given_cognition_pathology_age", "r"], "VGF partial r"),
    "0.0240": (VGF, ["a_and_b_partial_correlations", "VGF", "partial_given_cognition_pathology_age", "p_two_sided"], "VGF partial p"),
    "0.0966": (VGF, ["a_and_b_partial_correlations", "VGF", "context_correlations_same_donors", "r_serum_prediction_with_cogn_global"], "serum-predicted VGF vs cognition at death"),
    "0.0723": (VGF, ["c_alternative_heldout_pathology_adjusted_target", "r"], "serum-predicted VGF vs outside-donor adjusted cognition"),
    "0.316": (VGF, ["c_alternative_heldout_pathology_adjusted_target", "p"], "its p"),
    "0.6402": (IG, ["arms", "donor_mean", "measured_coupling"], "IG-expression coupling, training-donor mean reference"),
    "0.67": (EXTRACT, ["values", "quantile_diagnosis.median_se_ratio_none"], "inter-quantile analytic/bootstrap SE ratio, no covariates"),
    "0.69": (EXTRACT, ["values", "quantile_diagnosis_sparse.median_se_ratio_none"], "same in sparsely sampled populations"),
    "0.58": (EXTRACT, ["values", "quantile_diagnosis_sparse.median_se_ratio_full"], "same with covariates"),
    "0.0012": (EXTRACT, ["values", "enrichment_original.Deep-layer near-projecting.negative_partial_association.min_q"], "enrichment q, lowest"),
    "0.0167": (EXTRACT, ["values", "enrichment_original.Deep-layer intratelencephalic.negative_partial_association.min_q"], "enrichment q, highest of range"),
    "17": (EXTRACT, ["values", "rna.n_hla_genes"], "HLA genes among the monocyte-microglia transcripts"),
    "2026.1": (EXTRACT, ["values", "enrichment_original.msigdb_release"], "MSigDB release of the enrichment gene sets"),
    "0.6652": (f"{MR}/rosmap_nested_predictions_display.json", ["pearson_mean_vs_observed"], "Pearson r of plotted nested-prediction donor means"),
    "1.682": ("outputs/canonical/interpretability/loco_present_roster_power.json", ["dz_at_5_folds"], "detectable-drop factor at five folds"),
    "76": (EXTRACT, ["values", "monocyte.analysis_batch_read_length_bp"], "read length of the monocyte analysis batch"),
    "0.2": (EXTRACT, ["values", "planting.requested_correlation_1"], "requested planting correlation, middle arm"),
    "0.4": (EXTRACT, ["values", "planting.requested_correlation_2"], "requested planting correlation, strongest arm"),
    "28.51": (EXTRACT, ["values", "rna.mhc_start_mb"], "GRCh38 MHC region start, Mb"),
    "33.48": (EXTRACT, ["values", "rna.mhc_end_mb"], "GRCh38 MHC region end, Mb"),
    "0.4280": (EXTRACT, ["values", "seaad.braak_min"], "SEA-AD negated Braak vs cognition, lowest region"),
    "0.5372": (EXTRACT, ["values", "seaad.braak_max"], "SEA-AD negated Braak vs cognition, highest region"),
    "0.0571": (REF, ["psychad_demographics", "readings", "negative_age_at_death__vs__raw_negative_cdr__spearman", "estimate"], "PsychAD negated age vs -CDR"),
    "0.0876": (REF, ["psychad_demographics", "readings", "sex_male1__vs__raw_negative_cdr__point_biserial_pearson", "estimate"], "PsychAD male sex vs -CDR"),
    "-0.0063": (REF, ["earlier_cognition", "bins", "0", "predictors", "tissue_nested_prediction", "partial_r_holding_death_composite"], "tissue partial r, final year"),
    "0.3642": (REF, ["earlier_cognition", "bins", "7", "predictors", "tissue_nested_prediction", "partial_r_holding_death_composite"], "tissue partial r, 15-22 years"),
    "0.1195": (EXTRACT, ["values", "earlier.gpath_partial_max"], "negated gpath partial r, largest bin"),
    "0.2392": (REF, ["earlier_cognition", "bins", "5", "predictors", "negative_age_at_death", "partial_r_holding_death_composite"], "negated age partial r, 7-10 years"),
    "0.3035": (REF, ["earlier_cognition", "bins", "7", "predictors", "negative_age_at_death", "partial_r_holding_death_composite"], "negated age partial r, 15-22 years"),
    "0.0467": (EXTRACT, ["values", "encoder.gain_scored_fold_five_seed"], "five-seed scored-fold-selected composite fold mean minus TabPFN fold mean"),
    "0.1790": (SEAAD_ZERO, ["range_zero", "0"], "SEA-AD zero-pathology Spearman, lowest of 50"),
    "0.5404": (SEAAD_ZERO, ["range_zero", "1"], "SEA-AD zero-pathology Spearman, highest of 50"),
    "-0.0296": (SEAAD_ZERO, ["mean_change_range", "0"], "SEA-AD regional mean Spearman change with zero pathology, lowest"),
    "0.0033": (SEAAD_ZERO, ["mean_change_range", "1"], "same, highest"),
    "0.00012": (CM, ["canonical", "per_population", "Astrocyte", "cost_mean"], "astrocyte zeroing cost, canonical five models"),
    "0.00467": (CM, ["arms", "Astrocyte", "table", "per_population", "Astrocyte", "cost_mean"], "thinned astrocyte zeroing cost, count-matched models"),
    "0.00108": (CM, ["canonical", "per_population", "MGE interneuron", "cost_mean"], "MGE interneuron zeroing cost, canonical five models"),
    "0.00600": (CM, ["arms", "MGE_interneuron", "table", "per_population", "MGE interneuron", "cost_mean"], "thinned MGE interneuron zeroing cost, count-matched models"),
    "0.00755": (CM, ["arms", "Astrocyte", "table", "per_population", "Splatter", "cost_mean"], "SST-enriched group cost in astrocyte-matched models"),
    "0.00282": (CM, ["arms", "MGE_interneuron", "table", "per_population", "Splatter", "cost_mean"], "SST-enriched group cost in MGE-matched models"),
    "0.07": (EXTRACT, ["values", "enrichment_original.LAMP5-LHX6 and Chandelier.positive_partial_association.min_q"], "allograft rejection q"),
}
CONTEXT = {
    "0.1841 @ a difference of 0.1841": (PAIRED, ["AD", "model_minus_braak", "observed"], "within-AD model minus Braak"),
    "0.0501 @ and 0.0501 in the other four": (EXTRACT, ["values", "HES4.consensus_q_other_four"], "HES4 consensus q, four populations"),
    "92 @ Among the 92 control donors": (SPEC, ["within_diagnosis", "CTRL", "raw_route_composite__vs__raw_negative_cdr", "n"], "PsychAD control donors"),
    "194 @ partial r 0.1633": (VGF, ["a_and_b_partial_correlations", "VGF", "partial_given_cognition_pathology_age", "n"], "VGF conditioning n"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sources_path = ROOT / "docs/manuscript/number_sources.json"
    coll_path = ROOT / "docs/manuscript/number_collisions_resolved.json"
    sources = json.loads(sources_path.read_text())
    coll = json.loads(coll_path.read_text())
    failures = []
    for value, (art, key, note) in PLAIN.items():
        entry = {"artifact": art, "key": key, "note": note}
        if value in sources and sources[value]["artifact"] != art:
            failures.append(f"{value}: already names {sources[value]['artifact']}; needs a context entry")
            continue
        ok, detail = _reproduces(entry, value, ROOT)
        if not ok:
            failures.append(f"{value}: {detail}")
        sources[value] = entry
    for label, (art, key, note) in CONTEXT.items():
        entry = {"artifact": art, "key": key, "note": note}
        ok, detail = _reproduces(entry, label.split(" @ ")[0], ROOT)
        if not ok:
            failures.append(f"{label}: {detail}")
        coll[label] = entry
    if failures:
        print("\n".join(failures))
        raise SystemExit(f"{len(failures)} entries failed; nothing written")
    if args.write:
        sources_path.write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n")
        coll_path.write_text(json.dumps(coll, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(PLAIN)} plain and {len(CONTEXT)} context entries verified" + (" and written" if args.write else ""))


if __name__ == "__main__":
    main()
