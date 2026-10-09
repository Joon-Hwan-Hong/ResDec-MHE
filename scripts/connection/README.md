# Ante-mortem and cross-tissue analyses

These analyses connect measurements collected during life to cognitive phenotypes and post-mortem brain measurements. They include assay-only prediction, serum-to-brain protein correspondence, longitudinal and clinical comparisons, and molecular inputs supplied to the tissue model. The [project overview](../../README.md) describes the manuscript's broader cellular question.

The primary tissue hybrid predicts **raw global cognition**. Its encoder training residual, observed cognition minus the tabular prediction, differs from **pathology-adjusted cognitive resilience**, the cognitive residual after adjustment for measured neuropathologies. Most standalone assay ridges target the latter. Diagnosis classifiers, slope-trained arms and joint blood/pathology/demographic encoders have their own targets and inputs.

## Source navigation

| Analysis | Current source entry points | Local reported artifacts |
|---|---|---|
| Circulating assay predictions and corrected scale handling | [serum_heldout_corrected.py](modalities/serum_heldout_corrected.py); [monocyte resilience arm](monocyte/run_resilience_arm.py) | `outputs/canonical/modalities_snapshot/serum_heldout_corrected.json`; `outputs/monocyte_quant/resilience_arm.json` |
| Serum prediction of measured brain proteins; plasma/brain correspondence | [serum_predicts_brain_proteins.py](modalities/serum_predicts_brain_proteins.py); [same_molecule_plasma_brain.py](modalities/same_molecule_plasma_brain.py) | `outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json`; `same_molecule_plasma_brain.json` in the same directory |
| VGF and agreement between brain-protein platforms | [vgf_covariate_robustness.py](mediation/vgf_covariate_robustness.py); [srm_vs_tmt_agreement.py](crosstissue/srm_vs_tmt_agreement.py) | `outputs/canonical/modalities_snapshot/vgf_covariate_robustness.json`; `srm_vs_tmt_agreement.json`. These producers retain scratch output paths; the reported snapshots are separate local artifacts. |
| Targeted brain proteins conditional on the tissue score; addition to prior cognition | [srm_adds_to_brain_model.py](modalities/srm_adds_to_brain_model.py); [two_stage_cognition_plus_omics.py](modalities/two_stage_cognition_plus_omics.py) | Same-named JSONs in `outputs/canonical/modalities_snapshot/` |
| Earlier cognitive level and blood-draw windows | [brain_signal_in_time.py](temporal/brain_signal_in_time.py); [resilience_pred_vs_decline.py](modalities/resilience_pred_vs_decline.py); [all_arms_vs_decline.py](modalities/all_arms_vs_decline.py) | `outputs/canonical/brain_signal_in_time.json`; `blood_stacked_signal_in_time.json`; the two assay JSONs in `modalities_snapshot/` |
| Diagnosis and prior-cognitive-assessment comparisons | [clinical_discrimination_resilient.py](benchmark/clinical_discrimination_resilient.py); [clinical_discrimination_model_vs_blood.py](benchmark/clinical_discrimination_model_vs_blood.py); [matched_clinical_vs_composite.py](benchmark/matched_clinical_vs_composite.py) | Same-named JSONs in `outputs/canonical/cogn_residual/` |
| Adjusted post-draw slope and dementia conversion | [prognostic_cognitive_slope.py](benchmark/prognostic_cognitive_slope.py); [prognostic_resilience_signature_cox.py](benchmark/prognostic_resilience_signature_cox.py) | Same-named JSONs in `outputs/canonical/cogn_residual/` |
| Assay signatures supplied to model components | [build_serum_signature.py](modalities/build_serum_signature.py); [build_multiassay_signature.py](modalities/build_multiassay_signature.py) | Per-fold NPZs and reports under `outputs/canonical/`; model training/evaluation code is elsewhere under `scripts/resdec_mhe/` |

The [modalities guide](modalities/README.md) describes output routing and dependencies. Listed results, clinical/assay data, cached predictions and the manuscript are stored in the local research workspace. Local interpretation and provenance records are `docs/MASTER-INFO.md`, `docs/results/EXPERIMENT-INDEX.md`, `docs/manuscript/number_sources.json` and `docs/manuscript/number_ledger.json`; current recovery state is `docs/handoffs/CURRENT.md`.

## Findings retained in the manuscript

- The serum metabolome predicted pathology-adjusted cognitive level at Pearson r = 0.3897 in 194 donors outside the modelling cohort, after fitting 253 donors. Each assay retains its own fitting and scoring population.
- The **sex-adjusted** serum-to-brain scan retained 10 of 67 proteins after Benjamini–Hochberg correction in 195 held-out donors. The raw/legacy unsuffixed artifacts retain 8; their filenames identify the variants.
- A level-trained serum score correlated with endpoint-excluded post-draw slope at unadjusted r = 0.2380 in 86 held-out donors. Separate adjusted serum analyses did not detect an association with strictly post-draw slope in 175 donors or dementia conversion in 213 donors with 45 events. These use distinct score protocols, rosters and windows.
- Adding serum to cognition measured at the draw changed held-out correlation by 0.0002 in 186 donors; targeted post-mortem brain proteins added 0.0111 in 333 donors. The corrected targeted-protein score also had partial r = 0.1438 conditional on the cached tissue score in 487 donors.
- The 62-protein SRM/TMT comparison measured median cross-platform r = 0.1653 in 400 donors. Same-molecule plasma/brain correspondence was undetected in the tested 462-donor comparison.

## Exploratory and historical branches

The gene-instrument work in [instrument/](instrument/), brain-guided metabolite discovery in [discovery/](discovery/), pathway analyses in [pathways/](pathways/) and earlier mediation/cross-tissue scripts retain their original analyses. Local records document their results and historical design decisions. The imputation branch is at [scripts/analysis/connection](../analysis/connection/), including [build_e_virtual_biopsy.py](../analysis/connection/build_e_virtual_biopsy.py).

Some question-specific producers coexist with similarly named files in `modalities/`, and some still write `.scratchpad/`. The code and recorded run identify each producer's target, variant and output path. Gene-instrument detectable-effect calculations apply to the recorded cohort and instrument design. Pooled exploratory mediation and model-imputation comparisons retain their own assumptions and donor roles.

## Execution and scientific fidelity

For an approved analysis, the execution plan specifies the exact producer, inputs, variant, dependencies and destination. A run can replace an artifact cited by the manuscript. Preserve existing rosters, targets, scales, fitting/scoring roles, folds, seeds, stopping rules and tests. Training-only preprocessing is analysis-specific: raw serum log/fill/filter procedures differ from already centered-log targeted proteins and from the diagnosis classifiers.

Many scripts contain absolute workspace/dataset paths, while others use checkout-relative paths. Invoke the existing project interpreter through `/home/bic/joonh/.local/bin/uv run --no-sync --quiet /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python` from the repository root.
