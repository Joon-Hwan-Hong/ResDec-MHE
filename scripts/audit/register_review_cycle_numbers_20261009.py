"""Register the 9 October review-cycle round's new manuscript numbers in the number ledger sources.

Same rules as register_meta_review_numbers_20261008.py: plain entries in number_sources.json, a value
that already names a different quantity as "value @ phrase" in number_collisions_resolved.json, every
entry reproduced with the checker's own function before anything is written. Entries come from the
reviewed sidecars docs/reviews/review_20261008_round3/checked_*_numbers.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from checks import _reproduces  # noqa: E402

PLAIN = {
    '-0.0447': ('outputs/canonical/meta_review_20261008/psychad_specificity.json', ['within_diagnosis', 'CTRL', 'raw_route_composite__vs__raw_negative_cdr', 'boot95', '0'], 'lower 95% donor-bootstrap bound (2,000 resamples) of the raw-route composite-pathology ensemble Spearman 0.1588 with negated CDR, 92 control donors'),
    '0.3431': ('outputs/canonical/meta_review_20261008/psychad_specificity.json', ['within_diagnosis', 'CTRL', 'raw_route_composite__vs__raw_negative_cdr', 'boot95', '1'], 'upper bound of the same control-stratum interval'),
    '89': ('outputs/canonical/meta_review_20261008/psychad_specificity.json', ['within_diagnosis', 'DLBD', 'raw_route_composite__vs__raw_negative_cdr', 'n'], 'PsychAD donors with Tier1 diagnosis DLBD'),
    '0.2907': ('outputs/canonical/meta_review_20261008/psychad_specificity.json', ['within_diagnosis', 'DLBD', 'raw_route_composite__vs__raw_negative_cdr', 'spearman'], 'raw-route composite-pathology ensemble Spearman with negated CDR, 89 DLBD donors; no paired model-minus-Braak difference exists for this stratum'),
    '0.0708': ('outputs/canonical/meta_review_20261008/psychad_specificity.json', ['within_diagnosis', 'DLBD', 'raw_route_composite__vs__raw_negative_cdr', 'boot95', '0'], 'lower donor-bootstrap 95% bound of 0.2907'),
    '0.4701': ('outputs/canonical/meta_review_20261008/psychad_specificity.json', ['within_diagnosis', 'DLBD', 'raw_route_composite__vs__raw_negative_cdr', 'boot95', '1'], 'upper donor-bootstrap 95% bound of 0.2907'),
    '0.0710': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['psychad_demographics', 'sensitivity_exact_numeric_age_only', 'negative_age_at_death__vs__raw_negative_cdr__spearman_exact_age_only', 'boot', 'ci95', '0'], 'lower donor-bootstrap 95% bound of the exact-age reading'),
    '0.2448': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['psychad_demographics', 'sensitivity_exact_numeric_age_only', 'negative_age_at_death__vs__raw_negative_cdr__spearman_exact_age_only', 'boot', 'ci95', '1'], 'upper donor-bootstrap 95% bound of the exact-age reading'),
    '524': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['psychad_demographics', 'sensitivity_exact_numeric_age_only', 'negative_age_at_death__vs__raw_negative_cdr__spearman_exact_age_only', 'n'], 'donors with exact numeric age (762 - 238)'),
    '0.1912': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '0', 'original_scaled'], 'SHISA6/MGE product-term interaction coefficient per expression SD (ddof 1, 516 donors), raw global cognition and global pathology; Fig. 3B value'),
    '0.0681': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '0', 'original_scaled_ci95', '0'], 'HC3 robust 95% lower bound, per expression SD'),
    '0.3142': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '0', 'original_scaled_ci95', '1'], 'HC3 robust 95% upper bound, per expression SD'),
    '0.2317': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '5', 'original_scaled'], 'GRM8/CGE interaction coefficient per expression SD'),
    '0.1016': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '5', 'original_scaled_ci95', '0'], 'HC3 robust 95% lower bound'),
    '0.3617': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '5', 'original_scaled_ci95', '1'], 'HC3 robust 95% upper bound'),
    '0.1921': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '0', 'adjusted_scaled'], 'SHISA6/MGE covariate-adjusted interaction per original expression SD, 515 donors'),
    '0.2426': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure2.data.json', ['B_interactions', '5', 'adjusted_scaled'], 'GRM8/CGE covariate-adjusted interaction per original expression SD, 515 donors'),
    '0.2936': ('outputs/replication/seaad_copath/reporting_decision.json', ['headline', 'DFC', 'null_width'], 'DFC pathology-stratified permutation null q95 minus q50 (0.8960 - 0.6024), 1,000 permutations, 77 donors'),
    '0.1856': ('outputs/replication/seaad_copath/reporting_decision.json', ['headline', 'MTG', 'null_width'], 'MTG null q95 minus q50'),
    '0.1855': ('outputs/replication/seaad_copath/reporting_decision.json', ['headline', 'MEC', 'null_width'], 'MEC null q95 minus q50'),
    '0.2601': ('outputs/canonical/meta_review_20261008/serum_vgf/serum_vgf_conditioning.json', ['a_and_b_partial_correlations', 'SV2B', 'partial_given_cognition_pathology_age', 'r'], 'same partial for SV2B, largest of ten, n 194'),
    '193': ('outputs/canonical/meta_review_20261008/serum_vgf/serum_vgf_conditioning.json', ['a_and_b_partial_correlations', 'STX4', 'partial_given_cognition_pathology_age', 'n'], 'complete-case n for STX4 (others 194)'),
    '-0.0989': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure5.data.json', ['C_proteins', '16', 'relevance_r'], 'GSTP1 Pearson with cross-fitted co-pathology-adjusted cognitive target, 487 modelling donors; lowest of the eight non-VGF/SYT12 supported proteins'),
    '0.0306': ('outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_revision_20261008b/figure5.data.json', ['C_proteins', '48', 'relevance_r'], 'SYT1, highest of those eight'),
    '-0.0133': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['earlier_cognition', 'bins', '7', 'predictors', 'tissue_nested_prediction', 'ci95_fisher_z', '0'], 'lower within-fold Fisher 95% bound of the deepest-bin partial 0.3642'),
    '0.6509': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['earlier_cognition', 'bins', '7', 'predictors', 'tissue_nested_prediction', 'ci95_fisher_z', '1'], 'upper bound of the same'),
    '0.1207': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['earlier_cognition', 'bins', '0', 'predictors', 'negative_age_at_death', 'partial_r_holding_death_composite'], 'negated age at death partial r with final-year cognition holding death cognition (CI 0.0157 to 0.2230), 365 donors; tissue -0.0063'),
    '0.0614': ('outputs/canonical/cogn_residual/panel_slope_cogn_global/permutation_test_n20_stacked/permutation_summary.json', ['canonical_mean_r2'], 'seed-42 fold-mean R2 of the historical-decline model from its training-time scoring (re-inference gives 0.0605); not the two-run 0.0698'),
    '-0.2528': ('outputs/canonical/cogn_residual/panel_slope_cogn_global/permutation_test_n20_stacked/permutation_summary.json', ['null_mean'], 'mean of twenty whole-retraining permutation draws'),
    '0.7797': ('outputs/canonical/blood_vs_radc_resilience_measure.json', ['arms', 'metabolome_253', 'readouts', 'observed_resilience_residual', 'global', 'fold_wise_rho'], 'within-fold (n-3 weighted Fisher-z) Spearman of the observed pathology-adjusted level target with RADC cogng_path_slope, 248 donors (positive control '),
    '0.3523': ('outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json', ['serum_metabolome', 'arms', 'panel_alone', 'r'], 'serum metabolome ridge alone, same 186 donors and target'),
    '11235813': ('/host/milan/tank/Joon/neurodegeneration-connectome/data/mapmycells_result/output.json', ['config', 'type_assignment', 'rng_seed'], 'mapper RNG seed, multiregion run only'),
    '0.36': ('outputs/canonical/interpretability/plant_signal_readout.json', ['per_arm', 'Astrocyte__a0.4', 'alpha_achieved'], 'achieved planting strength, strongest astrocyte arm'),
    '0.0062': ('outputs/canonical/meta_review_20261008/consensus_enrichment_adjusted.json', ['populations', 'Oligodendrocyte', 'negative_partial_association', 'terms_q_lt_0p10', '0', 'q_bh'], 'oligodendrocyte negative consensus genes, extracellular matrix organization q, covariate-adjusted'),
    '7': ('outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json', ['earlier_cognition', 'bins', '5', 'years_before_death', '0'], 'lower edge of the seven-to-ten-year lag bin'),
    '29': ('docs/manuscript/derived_numbers.json', ['assay_ridge_parameters', 'penalty_grid_count', 'value'], 'number of log-spaced ridge penalties in the standalone assay ridges'),
    '1.10.0': ('docs/manuscript/derived_numbers.json', ['versions', 'salmon', 'value'], 'salmon version recorded in every monocyte quantification run'),
    '3.2.0': ('docs/manuscript/derived_numbers.json', ['versions', 'xgboost', 'base'], 'installed xgboost, pinned in requirements.lock.txt'),
}
CONTEXT = {
    "0.0062 @ lowest q 0.0062": ("outputs/canonical/meta_review_20261008/consensus_enrichment_adjusted.json", ["populations", "Oligodendrocyte precursor", "all", "terms_q_lt_0p10", "0", "q_bh"], "oligodendrocyte-precursor consensus genes, lowest potassium-channel set q, covariate-adjusted"),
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
