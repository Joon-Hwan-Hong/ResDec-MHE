"""Register the 9 October round-6 numbers (review-cycle experiments) in the number ledger sources.

Same rules as register_review_cycle_numbers_20261009.py; entries come from
docs/reviews/review_20261008_round3/checked_round6_numbers.json, each reproduced before writing.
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
    '0.1667': ('outputs/canonical/review_cycle_20261009/readouts/r2_seaad_beyond_staging.json', ['regions', 'HIP', 'partial', 'braak', 'five_model_mean'], 'smallest five-model partial Spearman holding Braak (HIP, 37 donors)'),
    '0.3228': ('outputs/canonical/review_cycle_20261009/readouts/r2_seaad_beyond_staging.json', ['regions', 'MTG', 'partial', 'braak', 'five_model_mean'], 'largest five-model partial Spearman holding Braak (MTG, 81 donors)'),
    '0.4240': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'AD', 'zeros_spearman'], 'Spearman of the zero-pathology raw-cognition ensemble with -CDR, 320 AD donors'),
    '0.1805': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'AD', 'zeros_minus_braak', 'observed'], 'zero-pathology ensemble minus -Braak Spearman, AD stratum, paired donor bootstrap'),
    '0.0632': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'AD', 'zeros_minus_braak', 'boot95', 0], 'lower 95% bound of that AD difference'),
    '0.2953': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'AD', 'zeros_minus_braak', 'boot95', 1], 'upper 95% bound of that AD difference'),
    '0.2668': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['paired_differences', 'DLBD', 'model_minus_braak', 'observed'], 'composite-input ensemble minus -Braak Spearman with -CDR, 89 DLBD donors'),
    '0.5379': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['paired_differences', 'DLBD', 'model_minus_braak', 'boot95', 1], 'upper 95% bound of the DLBD difference'),
    '0.2504': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'DLBD', 'zeros_minus_braak', 'observed'], 'zero-pathology ensemble minus -Braak, DLBD'),
    '-0.0178': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'DLBD', 'zeros_minus_braak', 'boot95', 0], 'lower 95% bound, zero-pathology DLBD difference'),
    '0.5286': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['zero_pathology', 'DLBD', 'zeros_minus_braak', 'boot95', 1], 'upper 95% bound, zero-pathology DLBD difference'),
    '0.1897': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['paired_differences', 'SCZ', 'model_minus_braak', 'observed'], 'model minus -Braak Spearman, schizophrenia stratum, n 51'),
    '0.1112': ('outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json', ['paired_differences', 'Tauopathy', 'model_minus_braak', 'observed'], 'model minus -Braak Spearman, tauopathy stratum, n 30'),
    '0.1222': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['copath', 'copath_only', 'Deep-layer near-projecting', 'score'], 'smallest HES4 score conditioning on the 15-column co-pathology design'),
    '0.3132': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['copath', 'copath_only', 'Deep-layer intratelencephalic', 'score'], 'largest HES4 score, co-pathology design'),
    '0.1068': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['copath', 'copath_plus_donor_covariates', 'Deep-layer near-projecting', 'score'], 'smallest, co-pathology plus donor covariates'),
    '0.3001': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['copath', 'copath_plus_donor_covariates', 'Deep-layer intratelencephalic', 'score'], 'largest, co-pathology plus donor covariates'),
    '0.1742': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'CGE interneuron', 'score'], 'CGE HES4 score, global pathology only (stored primary value)'),
    '0.1029': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['nucqual', 'arms', 'gpath_plus_qc', 'CGE interneuron', 'score'], 'CGE HES4 score with nuclear-quality covariates'),
    '0.0935': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['nucqual', 'arms', 'gpath_plus_qc', 'Deep-layer near-projecting', 'score'], 'smallest score with nuclear-quality covariates'),
    '0.2734': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['nucqual', 'arms', 'gpath_plus_qc', 'Deep-layer intratelencephalic', 'score'], 'largest score with nuclear-quality covariates'),
    '0.0946': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'Astrocyte', 'score'], 'astrocyte HES4 score'),
    '0.1797': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'Astrocyte', 'boot95', 1], 'astrocyte upper 95% bound'),
    '0.1105': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'Oligodendrocyte precursor', 'score'], 'OPC HES4 score'),
    '0.1904': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'Oligodendrocyte precursor', 'boot95', 1], 'OPC upper bound'),
    '-0.0159': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'Oligodendrocyte', 'score'], 'oligodendrocyte HES4 score'),
    '0.0044': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'all_516_donors', 'Microglia', 'score'], 'microglia HES4 score'),
    '0.1640': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'paired_differences', 'mean(7 neuronal) - mean(4 glial)', 'diff'], 'mean of seven neuronal minus mean of four glial scores'),
    '0.1022': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'paired_differences', 'mean(7 neuronal) - mean(4 glial)', 'boot95', 0], 'lower bound of that difference'),
    '0.2233': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['allpops', 'paired_differences', 'mean(7 neuronal) - mean(4 glial)', 'boot95', 1], 'upper bound of that difference'),
    '311': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['overlap', 'n_overlap'], 'modelling donors also in Mathys 2023 [4]'),
    '205': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['overlap', 'hes4_by_reference_membership', 'not_in_reference', 'CGE interneuron', 'n'], 'donors outside Mathys 2023'),
    '0.2957': ('outputs/canonical/review_cycle_20261009/hes4/hes4_external.json', ['psychad', 'rows', 'Deep-layer intratelencephalic', 'score'], 'PsychAD HES4 score, -CDR given Braak and CERAD'),
    '748': ('outputs/canonical/review_cycle_20261009/hes4/hes4_external.json', ['psychad', 'rows', 'Deep-layer intratelencephalic', 'n'], 'PsychAD donors with deep-layer IT nuclei'),
    '0.2277': ('outputs/canonical/review_cycle_20261009/hes4/hes4_external.json', ['psychad', 'rows', 'Upper-layer intratelencephalic', 'score'], 'PsychAD HES4 score, upper-layer IT'),
    '-0.0466': ('outputs/canonical/review_cycle_20261009/hes4/hes4_external.json', ['seaad', 'MEC', 'b_rosmap_matched__harmonized_composite', 'Deep-layer near-projecting', 'score'], 'lowest SEA-AD HES4 estimate (MEC deep-layer near-projecting, n 47)'),
    '0.2434': ('outputs/canonical/review_cycle_20261009/hes4/hes4_external.json', ['seaad', 'MEC', 'b_rosmap_matched__harmonized_composite', 'Deep-layer intratelencephalic', 'score'], 'highest SEA-AD HES4 estimate (MEC deep-layer IT, n 78), the one interval above zero'),
    '0.1834': ('outputs/canonical/review_cycle_20261009/readouts/r6_fig4b_donor_intervals.json', ['targets', 'raw_cognition', 'fold_and_donor_cluster_bootstrap', 'ci95', 0], 'lower fold-and-donor 95% bound, raw-cognition excess'),
    '0.5333': ('outputs/canonical/review_cycle_20261009/readouts/r6_fig4b_donor_intervals.json', ['targets', 'raw_cognition', 'fold_and_donor_cluster_bootstrap', 'ci95', 1], 'upper bound'),
    '-0.0917': ('outputs/canonical/review_cycle_20261009/readouts/r6_fig4b_donor_intervals.json', ['targets', 'pathology_adjusted_level', 'fold_and_donor_cluster_bootstrap', 'ci95', 0], 'lower bound, pathology-adjusted excess'),
    '0.2273': ('outputs/canonical/review_cycle_20261009/readouts/r6_fig4b_donor_intervals.json', ['targets', 'pathology_adjusted_level', 'fold_and_donor_cluster_bootstrap', 'ci95', 1], 'upper bound, pathology-adjusted excess'),
    '0.0009': ('outputs/canonical/review_cycle_20261009/genotype_control/bootstrap.json', ['microglia_expressed_genes', 'per_donor_gap_bootstrap', 'microglia_minus_runner_up', 'ci95', 0], 'lower bound'),
    '0.0233': ('outputs/canonical/review_cycle_20261009/genotype_control/bootstrap.json', ['microglia_expressed_genes', 'per_donor_gap_bootstrap', 'microglia_minus_runner_up', 'ci95', 1], 'upper bound'),
    '-0.0003': ('outputs/canonical/review_cycle_20261009/genotype_control/bootstrap.json', ['every_shared_gene', 'per_donor_gap_bootstrap', 'microglia_minus_runner_up', 'ci95', 0], 'lower bound, all genes'),
    '0.0217': ('outputs/canonical/review_cycle_20261009/genotype_control/bootstrap.json', ['every_shared_gene', 'per_donor_gap_bootstrap', 'microglia_minus_runner_up', 'ci95', 1], 'upper bound, all genes'),
    '129': ('outputs/canonical/review_cycle_20261009/genotype_control/cis.json', ['n_donors'], 'paired donors with WGS'),
    '0.024': ('outputs/canonical/review_cycle_20261009/genotype_control/cis.json', ['kinship', 'kinship_max'], 'maximum KING kinship among 8,256 pairs (0.02395)'),
    '0.0214': ('outputs/canonical/review_cycle_20261009/genotype_control/cis.json', ['gene_sets', 'microglia_expressed_genes', 'unadjusted_same_donors', 'microglia_gap'], 'microglia advantage, same 129 donors, unadjusted'),
    '0.003': ('outputs/canonical/review_cycle_20261009/genotype_control/cis.json', ['gene_sets', 'microglia_expressed_genes', 'cis_adjusted', 'population_search_p'], 'population-search permutation p after adjustment'),
    '0.0216': ('outputs/canonical/review_cycle_20261009/genotype_control/cis.json', ['post_hoc_reassigned_dosage_null', 'microglia_expressed_genes', 'adjusted_gap_mean'], 'mean advantage over 500 draws with dosages from other-chromosome genes (post hoc)'),
    '840': ('outputs/canonical/review_cycle_20261009/genotype_control/results.json', ['summary', '2a_eqtl_gene_exclusion', 'tissue', 'microglia_expressed_genes', 'n_removed'], 'eQTLGen blood and GTEx cortex eGenes among 1,633'),
    '0.0177': ('outputs/canonical/review_cycle_20261009/genotype_control/results.json', ['summary', '2a_eqtl_gene_exclusion', 'tissue', 'microglia_expressed_genes', 'gap_after'], 'microglia advantage after removing those 840 genes'),
    '0.004': ('outputs/canonical/review_cycle_20261009/genotype_control/results.json', ['summary', '2a_eqtl_gene_exclusion', 'tissue', 'microglia_expressed_genes', 'population_search_p'], 'population-search p after removal'),
    '0.2479': ('outputs/canonical/review_cycle_20261009/readouts/r3b_posthoc_age_pmi_conditioning.json', ['proteins', 'SV2B', 'age_pmi', 'r'], 'largest partial r holding age and PMI among the ten'),
    '0.0996': ('outputs/canonical/review_cycle_20261009/readouts/r3_serum_age_pmi.json', ['comparison_surviving_union', 9, 'sex_age_pmi', 'r'], 'lowest refit r among the ten (SYN1), sex+age+PMI residualized refit'),
    '0.2339': ('outputs/canonical/review_cycle_20261009/readouts/r3_serum_age_pmi.json', ['comparison_surviving_union', 0, 'sex_age_pmi', 'r'], 'highest refit r among the ten (CD44), sex+age+PMI residualized refit'),
    '0.1393': ('outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json', ['bins', 1, 'educ', 'partial_r'], 'smallest education-added partial, 1-2 y (1-15 y bins)'),
    '0.3104': ('outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json', ['bins', 4, 'educ', 'partial_r'], 'largest education-added partial, 5-7 y'),
    '0.0722': ('outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json', ['bins', 2, 'last2', 'partial_r'], 'two-visit terminal comparator, 2-3 y bin (lowest)'),
    '0.2451': ('outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json', ['bins', 7, 'last2', 'partial_r'], 'two-visit terminal comparator, 15-22 y bin (highest)'),
    '0.1203': ('outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json', ['bins', 3, 'last2', 'partial_r'], 'smallest last-two-assessment partial, 3-5 y (3-10 y bins)'),
    '0.2078': ('outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json', ['bins', 4, 'last2', 'partial_r'], 'largest last-two-assessment partial, 5-7 y'),
    '0.0472': ('outputs/canonical/review_cycle_20261009/readouts/r5_blood_decline_partial.json', ['arms', 'metabolome_253', 'partial_fold_wise_spearman_holding_level_target'], 'serum partial holding the level target'),
    '-0.0894': ('outputs/canonical/review_cycle_20261009/readouts/r5_blood_decline_partial.json', ['arms', 'metabolome_253', 'partial_boot95', 0], 'lower bound'),
    '0.1861': ('outputs/canonical/review_cycle_20261009/readouts/r5_blood_decline_partial.json', ['arms', 'metabolome_253', 'partial_boot95', 1], 'upper bound'),
    '-0.0981': ('outputs/canonical/review_cycle_20261009/readouts/r5_blood_decline_partial.json', ['arms', 'stacked_346', 'partial_boot95', 0], 'lower bound'),
    '0.1371': ('outputs/canonical/review_cycle_20261009/readouts/r5_blood_decline_partial.json', ['arms', 'stacked_346', 'partial_boot95', 1], 'upper bound'),
    '427': ('outputs/canonical/review_cycle_20261009/hes4/hes4_rosmap.json', ['overlap', 'n_reference_donors'], "donors in Mathys 2023, validated against the paper's counts"),
    '74': ('outputs/canonical/review_cycle_20261009/genotype_control/results.json', ['summary', '2a_eqtl_gene_exclusion', 'cell_type_matched', 'microglia_expressed_genes', 'n_removed'], 'OneK1K monocyte and SingleBrain microglia eGenes among 1,633'),
    '18': ('outputs/canonical/review_cycle_20261009/derived_counts.json', ['hes4_seaad_matched_positive'], 'HES4 ROSMAP-matched SEA-AD scores above zero, of 21 region-population estimates'),
    '212154': ('outputs/canonical/review_cycle_20261009/genotype_control/cis.json', ['kinship', 'n_ld_pruned_variants'], 'LD-pruned variants used for kinship'),
    '95.9': ('outputs/canonical/review_cycle_20261009/genotype_control/bootstrap.json', ['microglia_expressed_genes', 'per_donor_gap_bootstrap', 'fraction_of_resamples_microglia_ranks_first'], 'percent of donor resamples in which microglia ranked first'),
}
SCALE = {'95.9': 100}
CONTEXT = {}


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
        if value in SCALE:
            entry["scale"] = SCALE[value]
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
