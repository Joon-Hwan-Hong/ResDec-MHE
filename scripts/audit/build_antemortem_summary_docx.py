"""Build the ante-mortem / translational summary document.

The summary distinguishes assay ridges, model-input comparisons and blood encoder arms, with their
targets, scoring populations and source artifacts.

RUN: .venv/bin/python scripts/audit/build_antemortem_summary_docx.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/results/2026-09-11-antemortem-translational-summary.docx"


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


EFFICACY = load("docs/manuscript/derived_numbers.json")["efficacy"]
ASSAYS = load("outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")
CLINICAL = load("outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json")
BLOOD_COGNITION = load("outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json")
BLOOD_COMPOSITE = load("outputs/canonical/blood_encoder_composite/arm_vs_null.json")
COVERAGE = load("outputs/canonical/coverage_selection_by_platform.json")
BLOOD_DONORS = sum(count for n, count in COVERAGE["donors_by_n_platforms"].items() if int(n) >= 2)
MONOCYTE = load("outputs/monocyte_quant/resilience_arm.json")
BRAIN_TIME = load("outputs/canonical/brain_signal_in_time.json")
BRAIN_BINS = {tuple(record["years_before_death"]): record for record in BRAIN_TIME["bins"]}
SRM_MATCHED = load("outputs/canonical/modalities_snapshot/srm_matched_n.json")
SRM_MODEL = load("outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json")["SRM_round1_67prot"]
PROGNOSTIC = load("outputs/canonical/modalities_snapshot/prognostic_one_outcome.json")
SERUM_POST_DRAW = load("outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json")
SERUM_ADJUSTED_SLOPE = load("outputs/canonical/cogn_residual/prognostic_cognitive_slope.json")
SERUM_CONVERSION = load("outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json")
DIRECT_DECLINE = load("outputs/canonical/decline_arm_two_seed_score.json")
MATCHED_COGNITION = load("outputs/canonical/cogn_residual/matched_clinical_vs_composite.json")
TWO_STAGE = load("outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json")
REPORTING = load("docs/manuscript/derived_numbers.json")["temporal_and_clinical_reporting"]
ASSAY_METHODS = "Methods, Molecular assays and cross-tissue comparisons"
CLINICAL_METHODS = "Methods, Longitudinal and clinical assay comparisons"
CROSS_ASSAY_METHODS = "Methods, Molecular assays and cross-tissue comparisons"
INPUT_METHODS = "Methods, Blood and brain-protein inputs to prediction models"
BLOOD_METHODS = INPUT_METHODS
MODEL_METHODS = "Methods, Tissue prediction and statistical evaluation"
TIME_METHODS = "Methods, External cohort and longitudinal tissue analyses"


def burden_at_lag(years: tuple[float, float], stratum: str) -> dict:
    return next(record for record in BRAIN_BINS[years]["r_vs_residual_by_death_time_burden"]
                if record["stratum"] == stratum)


def assay_donors(platform: str) -> str:
    record = ASSAYS[f"{platform}|corrected"]
    return f"{record['n_train']} fitting,\n{record['n_heldout']} held out"


RIDGE = ("Held-out ridge (scikit-learn) on the assay's own features, predicting the "
         "pathology-adjusted cognitive residual. r is the Pearson correlation between the held-out "
         "prediction and the target. Fitted on modelling-cohort donors carrying the assay, scored "
         "on donors carrying it from outside that cohort, so every scored donor sits outside the "
         f"fit ({ASSAY_METHODS}).")
STANDALONE = "Assay-only ridge fitted to that assay's measurements."

SUMMARY_HEADER = ["Modality / assay", "How it relates\nto the model", "Donors",
                  "Analysis, and what estimator produced the number",
                  "What of the model was used", "Result", "Why it matters", "Source"]

SUMMARY = [
 ("Serum metabolome\n(Metabolon HD4)", "STANDALONE\nassay ridge", assay_donors("metabolon"),
  RIDGE, STANDALONE, f"r {ASSAYS['metabolon|corrected']['r']:.4f}",
  "A held-out molecular correlate of pathology-adjusted cognitive level.", ASSAY_METHODS),
 ("Serum lipidome", "STANDALONE\nassay ridge", assay_donors("baker"), "As above.", STANDALONE,
  f"r {ASSAYS['baker|corrected']['r']:.4f}",
  "A peripheral association on the lipidome's own fitting and scoring donors.",
  f"{ASSAY_METHODS}; {CROSS_ASSAY_METHODS}"),
 ("Serum oxylipins", "STANDALONE\nassay ridge", assay_donors("leiden"), "As above.", STANDALONE,
  f"r {ASSAYS['leiden|corrected']['r']:.4f}",
  "An inflammatory-mediator panel associated with pathology-adjusted cognitive level.", ASSAY_METHODS),
 ("Plasma proteome\n(SomaScan aptamer)", "STANDALONE\nassay ridge", assay_donors("somascan"),
  ("As above. Measured well beyond this cohort, so its prospective reading was taken on the 710 "
  "held-out donors, restricted to the 528 with three or more cognitive visits at or after the "
  f"draw ({CLINICAL_METHODS})."), STANDALONE, f"r {ASSAYS['somascan|corrected']['r']:.4f}",
  ("Weakest of the four, and its roster is selected: the 173 carrying it sit 0.53 sd lower in "
  "cognition than the 343 without it, at p 3.0e-9, where the other four assays are flat."),
  ASSAY_METHODS),
 ("Monocyte transcriptome", "STANDALONE\nassay ridge",
  f"{MONOCYTE['n_train']} fitting,\n{MONOCYTE['n_test']} held out",
  ("As above. Quantified here with salmon against GENCODE v44 on GRCh38, restricted to the "
  "longer-read sequencing batch because batch is nearly confounded with cohort membership "
  f"({ASSAY_METHODS})."), STANDALONE,
  "r -0.1599;\ndetectable correlation\n0.2680",
  "A peripheral transcriptome. Its residual association was not detected at this sample size.", ASSAY_METHODS),
 ("Bulk DLPFC RNA-seq\n(brain comparator)", "STANDALONE\nassay ridge",
  f"{PROGNOSTIC['bulk_brain']['n']} held out",
  ("Same ridge, same folds, over the 22,985 genes passing the same training-donor-only detection "
  f"and variance filter ({ASSAY_METHODS}). A different assay from the single nuclei modelled here."),
  STANDALONE,
  (f"r {PROGNOSTIC['bulk_brain']['r_vs_slope']:.4f} on historical decline,\n"
  f"z {PROGNOSTIC['bulk_brain']['z']:.2f}"),
  ("The scored slope uses the whole cognitive follow-up with its final assessment removed. "
  f"Serum reached {PROGNOSTIC['serum_metabolome']['r_vs_slope']:.4f} on "
  f"{PROGNOSTIC['serum_metabolome']['n']} donors under that same retrospective window."), ASSAY_METHODS),
 ("Targeted brain proteome\n(SRM, 67 proteins)", "Assay ridge and\ntwo model-input\ncomparisons", str(SRM_MODEL["n"]),
  ("Centered-log proteins were scored out of fold within the modelling cohort, on the model's "
  "five frozen donor folds. Imputation means, feature eligibility and ridge-penalty selection "
  "used each fold's training donors. The partial correlation conditions on the model score. "
  "The panel separately entered the tabular predictor and encoder conditioning vector."),
  ("Cached scoring-fold-selected out-of-fold tissue prediction for the partial correlation. "
  "Tabular base and conditioning vector for the separate cognitive-composite integration."),
  (f"partial r {SRM_MODEL['srm_given_model']['partial_r']:.4f}, "
  f"z {SRM_MODEL['srm_given_model']['z']:.3f}\nconditional on the model score;\n"
  "+0.0029 for the tabular-input content contrast"),
  ("Post-mortem assay evaluated against pathology-adjusted cognition conditional on the model "
  "score in the same donors. Its separate integration estimates measure added prediction "
  "accuracy."), f"{CROSS_ASSAY_METHODS}; {INPUT_METHODS}"),
 ("Chromatin accessibility\n(multiome cCRE matrix)", "STANDALONE\nassay ridge", "111 across six regions\n(92, 57, 54, 54, 48, 31)",
  ("Donor nuclei summed over 1,010,153 cCREs within a region, counts per million, log-transformed, "
  "then the same detection and variance filter and the same inner cross-validated ridge as the "
  f"standalone circulating-assay predictors, out of fold on the model's own folds ({CROSS_ASSAY_METHODS})."), STANDALONE,
  ("Resilience associations undetected:\n-0.2019 to 0.0980\n(detectable correlations 0.2885 to 0.4850).\n"
  "Pathology: 0.3441 prefrontal,\n0.3749 hippocampus"),
  ("Chromatin profiles associated with measured pathology; their pathology-adjusted cognitive "
  "associations were undetected in these regional fits. Prior work on the same "
  "resource linked chromatin to resilience under a different definition."), CROSS_ASSAY_METHODS),
 ("Five-platform\nante-mortem signature", "MODEL-INTEGRATED\nthis is the fusion\nexperiment", "346",
  ("Eight components per platform plus one missingness bit per platform, standardised within each "
  f"fold's training donors alone ({INPUT_METHODS}). This is the ante-mortem data used AS INPUT to the "
  "model."),
  "Supplied to the named tissue-model components in Table 3.",
  "Content contrasts -0.0019 to\n+0.0028 at the model inputs;\nintervals include zero",
  "The measured comparisons quantify added prediction from blood content at these model components.",
  INPUT_METHODS),
 ("Blood encoder\n(five assay platforms)", "MODEL ARCHITECTURE\nblood and covariates", str(BLOOD_DONORS),
  ("The cross-attention architecture fitted to raw global cognition, with five platforms as its "
  "entities, retained autopsy pathology and demographic inputs, four seeds on five folds, and an "
  "otherwise matched label-shuffled arm."),
  "Architecture fitted to blood panels plus pathology and demographics, without a tabular base.",
  (f"rho {BLOOD_COGNITION['arm_mean']:.4f}; excess over its own label-shuffled arm "
  f"{BLOOD_COGNITION['paired_difference']:+.4f} "
  f"[{BLOOD_COGNITION['interval'][0]:+.4f}, {BLOOD_COGNITION['interval'][1]:+.4f}], "
  f"{BLOOD_COGNITION['folds_arm_above_null']}/{BLOOD_COGNITION['n_folds']} folds"),
  "Joint-input prediction from blood panels, autopsy pathology and donor characteristics.",
  f"{BLOOD_METHODS}; EXP-420; arm_vs_null_cogn.json"),
 ("Blood composite\n(five assay platforms)", "MODEL ARCHITECTURE\nplus blood TabPFN base",
  str(BLOOD_DONORS),
  ("A TabPFN base on the blood panels plus a trained encoder residual, predicting the "
  "pathology-adjusted cognitive residual on four seeds and five folds. The encoder retains "
  "autopsy pathology and demographic inputs."),
  "The encoder with its conditioning inputs is paired against the blood-panel base.",
  (f"base rho {BLOOD_COMPOSITE['base_alone_rho']:.4f}; encoder increment "
  f"{BLOOD_COMPOSITE['encoder_increment_rho']:+.4f} "
  f"[{BLOOD_COMPOSITE['encoder_increment_interval'][0]:+.4f}, "
  f"{BLOOD_COMPOSITE['encoder_increment_interval'][1]:+.4f}]"),
  ("The tabular base carries the residual association; adding the encoder reduces it on these "
  "donors."),
  f"{BLOOD_METHODS}; EXP-421; blood_encoder_composite/arm_vs_null.json"),
 ("Cross-attention model\non snRNA-seq\n(the paper's model)", "THE MODEL ITSELF", "516",
  ("Hybrid tabular base plus encoder residual, predicting the global cognitive composite. "
  "The encoder retains autopsy pathology and demographic inputs. "
  f"Five-fold cross-validation. {EFFICACY['oracle_ceiling_seed42_fold_mean']['value']:.4f} is "
  "the seed-42 fold mean with the epoch chosen on the scored fold; "
  f"{EFFICACY['nested_pooled_oof']['value']:.4f} is pooled out of fold across seeds 21 and 42, "
  "1,032 prediction rows over 516 donors, with the epoch chosen on an inner training split."),
  ("Tabular base plus residual encoder; its training residual is distinct from the "
  "pathology-adjusted cognitive target used by the standalone assay ridges."),
  (f"R2 {EFFICACY['oracle_ceiling_seed42_fold_mean']['value']:.4f} / "
  f"{EFFICACY['nested_pooled_oof']['value']:.4f}"),
  "The post-mortem anchor for the ante-mortem comparisons.", f"Abstract; {MODEL_METHODS}"),
]

HIGHLIGHTS = [
 ("What the ante-mortem work establishes", [
  ("Blood drawn years before death reaches a quantity defined at autopsy. The serum metabolome "
  f"predicts the pathology-adjusted cognitive residual at r {ASSAYS['metabolon|corrected']['r']:.4f} "
  f"on {ASSAYS['metabolon|corrected']['n_heldout']} held-out donors after fitting on "
  f"{ASSAYS['metabolon|corrected']['n_train']}. Four circulating assays have positive held-out "
  "associations, with their fitting and scoring populations listed in Table 1."),
  ("The five-platform score reaches a donor's cognitive level, while its association with their "
  "rate of decline is not detected. Holding the composite at death "
  "fixed, the five-platform score reached their earliest assessment, a median of 7.44 years "
  "before death, at partial 0.2701 against a 0.1501 floor, and their own rate of decline at "
  "0.0014 against a 0.1568 floor."),
  ("The post-mortem model's reading of earlier cognition persists in the high-pathology third. "
  f"In the third of donors carrying the most pathology, 0.5508 among {burden_at_lag((0., 1.), 'high_pathology')['n']} "
  f"donors in the last year of life and 0.4414 among {burden_at_lag((10., 15.), 'high_pathology')['n']} "
  "at ten to fifteen years, clearing what each group could resolve in all seven that scored. "
  f"The low-pathology third falls from 0.2759 on {burden_at_lag((0., 1.), 'low_pathology')['n']} donors "
  f"to 0.0371 on {burden_at_lag((10., 15.), 'low_pathology')['n']}."),
  ("On the slope of the whole cognitive history after removing the final assessment, bulk "
  f"prefrontal RNA-seq reached r {PROGNOSTIC['bulk_brain']['r_vs_slope']:.4f} on "
  f"{PROGNOSTIC['bulk_brain']['n']} held-out donors and serum reached "
  f"{PROGNOSTIC['serum_metabolome']['r_vs_slope']:.4f} on "
  f"{PROGNOSTIC['serum_metabolome']['n']}. This window describes retrospective history."),
  ("For the post-draw question, the serum model trained on pathology-adjusted cognitive level "
  f"was associated with subsequent slope at r {SERUM_POST_DRAW['pred_vs_slope_r']:.4f} on "
  f"{SERUM_POST_DRAW['n']} outside-cohort donors. The final assessment was excluded and at "
  "least three remaining visits spanning one year were required. The unadjusted association "
  f"has permutation p {SERUM_POST_DRAW['p']:.4f} and an exact three-assay Bonferroni p "
  f"{REPORTING['serum_post_draw']['bonferroni_p']['value']:.4f}."),
  ("A separate serum score–slope analysis adjusted for cognition at the draw, age, sex, "
  f"education and visit count gave partial r {SERUM_ADJUSTED_SLOPE['sig']['partial_r']:.4f} "
  f"in {SERUM_ADJUSTED_SLOPE['n']} donors, p {SERUM_ADJUSTED_SLOPE['sig']['p']:.4f}. "
  "A serum-signature conversion analysis was also not detected. These tested comparisons "
  "differ from the unadjusted, endpoint-excluded post-draw association."),
  ("A tissue model trained directly on historical pathology-adjusted decline reached "
  f"Spearman {DIRECT_DECLINE['two_seed']['fisher_z_spearman']:.4f} across "
  f"{REPORTING['direct_decline']['scoring_donors']['value']} donors. Its two seeds reused five "
  "donor folds and checkpoints were selected on the scored fold. This is a retrospective "
  "target comparison with scored-fold checkpoint selection."),
  ("The serum signal is spread across the panel rather than carried by one pathway. Tryptophan "
  "metabolism led at q 0.0001, yet no vendor pathway grouping beat a size-matched random set once "
  "the number tested was accounted for, and the lipid fraction carried markedly less, 0.1950 "
  "against a random set's 0.3079."),
  ("VGF, named a top causal regulator of Alzheimer's networks years before this panel was measured, "
  "held against resilience from r 0.2695 to 0.2831 across every covariate entered singly and "
  "together. Agreement with the model's removal ordering was not detected at Spearman 0.2941, "
  "p 0.2688 over sixteen cell types."),
  (f"The cross-attention encoder fitted on blood panels with retained autopsy pathology and "
  f"demographic inputs predicts raw cognition in {BLOOD_DONORS} donors: "
  f"rho {BLOOD_COGNITION['arm_mean']:.4f}, with an excess over its own label-shuffled arm of "
  f"{BLOOD_COGNITION['paired_difference']:+.4f} "
  f"[{BLOOD_COGNITION['interval'][0]:+.4f}, {BLOOD_COGNITION['interval'][1]:+.4f}], "
  f"positive in {BLOOD_COGNITION['folds_arm_above_null']} of {BLOOD_COGNITION['n_folds']} folds. "
  "On the pathology-adjusted residual, the blood TabPFN base reaches "
  f"rho {BLOOD_COMPOSITE['base_alone_rho']:.4f}, and the encoder increment is "
  f"{BLOOD_COMPOSITE['encoder_increment_rho']:+.4f} "
  f"[{BLOOD_COMPOSITE['encoder_increment_interval'][0]:+.4f}, "
  f"{BLOOD_COMPOSITE['encoder_increment_interval'][1]:+.4f}] "
  "on the same population. The comparison evaluates the joint blood, pathology and demographic "
  "inputs (EXP-420, EXP-421)."),
 ]),
 ("What the integration and cross-tissue comparisons bound", [
  ("Blood-content contrasts at the tested model components had intervals including zero, "
  "while the synthetic outcome-containing input moved R2 by 0.1526 in all "
  "five folds. Combining outside the model behaved the same way, a linear combiner gaining 0.0125 "
  "and a latent over all 516 donors 0.0094, both intervals spanning zero."),
  ("The monocyte transcriptome's residual association was not detected, at r -0.1599 on 107 "
  "held-out donors in a design able to resolve 0.2680."),
  ("Chromatin accessibility across six brain regions has no detected association with the residual, "
  "while the "
  "same block read global pathology at 0.3441 in prefrontal cortex and 0.3749 in hippocampus."),
  ("Mediation from serum through brain protein to resilience was not detected. Correspondence "
  "between the same molecule measured in plasma and in brain was not detected across "
  "462 donors, the best-powered cross-tissue test in the series."),
 ]),
 ("Clinical comparisons and measured incremental information", [
  ("Within Braak IV to VI the serum metabolome separated donors who died cognitively normal from "
  "those who died demented at an area under the curve of 0.6415 on 209 donors. The demographic "
  "fit reached 0.4502 with an interval including chance. On the 113 donors carrying both scores, "
  "the model reached 0.8665 and the serum 0.7083; adding serum improved the model-score fit at "
  "likelihood-ratio p 0.0224. "
  "The serum AUC comes from a five-fold logistic model trained on cognitive diagnosis, "
  "separate from the continuous-residual assay ridge. The tissue score was reused from its "
  "cached nested predictions. Flagging 12.9 percent gave an observed 1.61-fold enrichment "
  "within this retrospective autopsy-defined stratum."),
  ("A prior global cognitive composite, selected closest to three years before death with a "
  "minimum one-year gap, reached a mean per-fold R2 of "
  f"{MATCHED_COGNITION['mean_of_folds']['cognitive_score']:.4f} against "
  f"{MATCHED_COGNITION['mean_of_folds']['composite_donor_matched']:.4f} for the tissue predictor "
  f"on the same {REPORTING['matched_cognitive_benchmark']['scoring_donors']['value']} donors."),
  ("In the separate two-stage level-target comparison, adding serum to the global cognitive "
  f"composite at the draw changed held-out correlation by "
  f"{TWO_STAGE['serum_metabolome']['two_stage_minus_cognition']['delta_r']:.4f} in "
  f"{TWO_STAGE['serum_metabolome']['n_heldout']} donors. The post-mortem SRM panel added "
  f"{TWO_STAGE['srm_brain_panel']['two_stage_minus_cognition']['delta_r']:.4f} in "
  f"{TWO_STAGE['srm_brain_panel']['n_heldout']} donors; its prior cognitive visit was selected "
  "closest to three years before death with a minimum one-year gap."),
  ("The reading depends on drawing near the time of interest. The association weakened as the "
  "draw-to-death interval widened, at an interaction of -0.1198 with p 0.0104, the correlation "
  "falling from 0.4383 in the third drawn a median of 1.70 years before death to 0.2158 in the "
  "third drawn 6.23 years before, and neither age at death nor pathology accounted for it."),
  ("Prospective prediction in donors who were still cognitively normal did not resolve at these "
  "sample sizes, and the plasma arm's held-out prospective reading reached 0.0179 against a 0.1217 "
  "floor where one cognitive measurement at the draw reached 0.2626."),
  ("Agreement between two brain mass-spectrometry platforms measuring the same proteins had "
  "median r 0.1653, providing an empirical cross-platform comparison."),
 ]),
]

DETAIL = [
 (f"Table 2. What the post-mortem model carries backward in time ({TIME_METHODS})",
  ["Analysis", "Result", "Scored donors / units", "Comparison / sensitivity"],
  [("Prediction vs composite 3 to 5 y before death", "0.6591", str(BRAIN_BINS[(3., 5.)]["n_donors"]), ""),
   ("Holding the composite at death fixed, 1 to 2 y and 3 to 5 y",
    "partial 0.1480 at 1 to 2 y and 0.3067 at 3 to 5 y",
    f"{BRAIN_BINS[(1., 2.)]['n_donors']} at 1 to 2 y; {BRAIN_BINS[(3., 5.)]['n_donors']} at 3 to 5 y",
    "each above its own group's floor"),
   ("Vs earliest assessment, median 7.36 y", "partial 0.1319", "516", "0.1231"),
   ("Endpoint-trained prediction vs historical slope, controlling the death composite",
    "partial -0.0434", "468", "0.1292"),
   ("Tissue model trained directly on historical pathology-adjusted decline",
    (f"Fisher-z Spearman {DIRECT_DECLINE['two_seed']['fisher_z_spearman']:.4f}; mean R2 "
    f"{DIRECT_DECLINE['two_seed']['mean_r2']:.4f}. Seeds 21 and 42 use the same five donor folds; "
    "checkpoints selected on the scored fold. The 20-draw training null belongs to seed 42 alone"),
    str(REPORTING['direct_decline']['scoring_donors']['value']),
    "selected-checkpoint target comparison"),
   ("Residual, high-pathology third", "0.5508 in the last year of life to 0.4414 at 10 to 15 y",
    (f"{burden_at_lag((0., 1.), 'high_pathology')['n']} in the last year; "
    f"{burden_at_lag((10., 15.), 'high_pathology')['n']} at 10 to 15 y"),
    "cleared in all seven groups that scored"),
   ("Residual, low-pathology third", "0.2759 in the last year of life to 0.0371 at 10 to 15 y",
    (f"{burden_at_lag((0., 1.), 'low_pathology')['n']} in the last year; "
    f"{burden_at_lag((10., 15.), 'low_pathology')['n']} at 10 to 15 y"), ""),
   ("Prediction vs the cohort's own pathology-adjusted decline rate", "Spearman 0.5516, 9.76 sd above a permutation null; model trained on global cognitive level", "321", "observed residual reaches 0.7908"),
  ]),
 (f"Table 3. Integration comparisons ({INPUT_METHODS})",
  ["Input design", "Change in R2 and the comparator", "Interval"],
  [("Tabular base append (TabPFN top-2000 tissue columns plus the signature, NaN for a donor with no draw)",
    "-0.0019. Raw gain +0.0203, but permuting values within platform gave +0.0222 and permuting whole donor records gave +0.0144, so a block of that width raised the fit whatever it held.",
    "-0.0116 to 0.0065"),
   ("Conditioning vector modulating the encoder while the donor representation forms",
    "-0.0160 against the cached scoring-fold-selected tissue predictor; a second training seed gave -0.0270 against its same-seed tissue predictor",
    "-0.0411 to 0.0063"),
   ("One learned representation per assay platform, supplied to both cross-attention operations; coverage masks exclude absent assays",
    "+0.0028, four-seed mean against a content-shuffled control at the matched seed", "-0.0112 to 0.0169"),
   ("Training objective aligning tissue and blood representations from the same donor",
    "-0.0036 against a permuted-pairing control", "-0.0446 to 0.0379"),
   ("All panel components supplied as assay representations in place of the compressed signatures",
    "-0.0021 against the content-shuffled control at the matched seed", "-0.0288 to 0.0215"),
   ("Brain protein columns appended to the tabular predictor", "+0.0029 (raw +0.0077), a gain in four of five folds", "-0.0083 to 0.0122"),
   ("Brain protein panel as an encoder conditioning input", "-0.0051", "-0.0396 to 0.0227"),
   ("Synthetic input control containing each donor's own outcome",
    "+0.1526, a gain in all five folds", "0.0925 to 0.2164"),
  ]),
 (f"Table 4. Does blood reach cognitive resilience, and how does it compare ({ASSAY_METHODS}; {CROSS_ASSAY_METHODS})",
  ["Analysis", "Result", "Donors (other units stated)"],
  [("Five-platform score vs the cohort's pathology-adjusted decline rate", "Spearman 0.1632, 2.88 sd above a within-fold permutation null", "321"),
   ("Serum in donors who were still cognitively normal", "r 0.2267", "93"),
   ("Plasma in cognitively normal donors", "r 0.0429, rising only with impairment", "394"),
   ("Most favourable test of that difference, treating the two as independent", "p 0.1082, so each measurement stands on its own", ""),
   ("Which metabolites carry it", "Tryptophan metabolism led at q 0.0001, but no vendor pathway grouping beat a size-matched random set once the number tested was accounted for, so the association is spread across the panel", "253"),
   ("Lipid fraction", "576 of 1565 metabolites reached 0.1950 where a size-matched random set reached 0.3079", "253"),
   ("Stratified on diagnosis about three years before death", "held at r 0.2005 to 0.2457 across all three stages", "335"),
   ("Stratified on diagnosis at death", "only the demented stratum carried it. That diagnosis was taken at the same visit as the outcome and compressed the unimpaired spread from 0.7711 to 0.6146", "335"),
  ]),
 (f"Table 5. Cross-tissue: does the periphery read the brain ({CROSS_ASSAY_METHODS})",
  ["Analysis", "Result", "Donors (other units stated)"],
  [("VGF in post-mortem brain vs cognitive resilience", "r 0.2695 unadjusted, 0.2831 with age, sex, post-mortem interval, education and APOE ε4 allele dosage entered singly and together", "487"),
   ("VGF vs the model's removal ordering", "Spearman 0.2941, p 0.2688; agreement not detected", "16 cell types"),
   ("Serum metabolome predicting brain proteins", "10 of 67 predicted after Benjamini-Hochberg correction", "195 outside the cohort"),
   ("Mediation, serum through brain protein to resilience", "not detected, so a serial pathway is unsupported at this sample size", ""),
   ("Same molecule measured in plasma and in brain", "correspondence not detected", "462"),
   ("Agreement between the two brain proteomic platforms", "median r 0.1653 across proteins measured by both mass-spectrometry platforms; VGF second of 62 at 0.6429. This is empirical cross-platform agreement", "62 proteins"),
   ("Training-size-matched targeted SRM and discovery TMT panels",
    (f"Pearson r {SRM_MATCHED['srm_matched_mean_r']:.4f} for the 67-protein SRM panel, averaged "
    f"over {SRM_MATCHED['repeats']} training subsets, against {SRM_MATCHED['tmt_r']:.4f} for the "
    "4,647-protein TMT panel. The original held-out SRM scoring set was retained"),
    f"{SRM_MATCHED['match_n']} training donors per fit; {SRM_MATCHED['repeats']} SRM subsets"),
  ]),
 (f"Table 6. Retrospective diagnostic discrimination and cognitive assessment ({CLINICAL_METHODS})",
  ["Analysis", "Result", "Scored donors"],
  [("Design", "Restricted to Braak stage IV to VI so every donor carried advanced tangle pathology. 53 donors with a cognitively normal diagnosis (cogdx=1) against 156 with dementia (cogdx>=4), excluding 63 with mild cognitive impairment", "209"),
   ("Neuropathology in the same stratum", "tangle density reached an area under the curve of 0.7691, so what blood offers here is availability before death", "209"),
   ("Serum metabolome, diagnosis-trained logistic score",
    ("five-fold logistic regression predicting cognitive diagnosis within the high-pathology stratum; "
    "area under the curve 0.6415, interval 0.5610 to 0.7249"), "209"),
   ("Demographics singly", "0.4647, 0.4946, 0.5383, none reaching significance", "209"),
   ("Demographics combined", "0.4502, interval 0.3601 to 0.5432, including chance", "209"),
   ("The model's own score",
    (f"{CLINICAL['model, UNFITTED (raw resilience score)']['auc']:.4f}; "
    "cached nested tissue prediction of the global cognitive composite, reused directly for "
    "the diagnosis contrast; cognitive-target discrimination rather than independent target validation"),
    str(CLINICAL["n_common"])),
   ("Serum metabolome, matched to the model",
    f"diagnosis-trained five-fold logistic score; area under the curve {CLINICAL['serum metabolome']['auc']:.4f}",
    str(CLINICAL["n_common"])),
   ("Matched model-minus-serum comparison", (f"paired AUC difference {CLINICAL['paired']['model vs serum']['mean']:.4f}, "
    f"p {CLINICAL['paired']['model vs serum']['p']:.3f}"), str(CLINICAL["n_common"])),
   ("Serum added to a fit already carrying the model's score", "likelihood-ratio p 0.0224. The two scores agree at Spearman 0.2800; the arithmetic reference 0.1860 is the product of each score's Spearman correlation with the binary diagnosis", "113"),
   ("Observed operating point",
    ("flagging 12.9 percent of donors gave an enrichment of 1.61 fold in the retrospective "
    "autopsy-defined stratum; prospective recruitment performance was not evaluated"), "209"),
   ("Prior global cognitive composite against the tissue predictor",
    ("Pathology-adjusted cognitive level target; prior visit closest to three years before death, "
    "allowing a minimum one-year gap. The comparator is the copath_all seed-42 tissue predictor "
    "selected on its scored fold. Mean per-fold R2 "
    f"{MATCHED_COGNITION['mean_of_folds']['cognitive_score']:.4f} against "
    f"{MATCHED_COGNITION['mean_of_folds']['composite_donor_matched']:.4f} on the same scored donors"),
    str(REPORTING['matched_cognitive_benchmark']['scoring_donors']['value'])),
   ("Two-stage serum increment over cognition at the draw",
    ("A ridge fit to the global cognitive composite at the serum visit predicted the level target; "
    "a second ridge fit the serum panel to its training residual. Held-out delta-r "
    f"{TWO_STAGE['serum_metabolome']['two_stage_minus_cognition']['delta_r']:.4f}"),
    f"{TWO_STAGE['serum_metabolome']['n_train']} fitting; {TWO_STAGE['serum_metabolome']['n_heldout']} held out"),
   ("Two-stage targeted brain SRM increment over prior cognition",
    ("Post-mortem SRM panel fit to the prior-composite ridge's training residual; prior visit "
    "closest to three years before death with a minimum one-year gap. Held-out delta-r "
    f"{TWO_STAGE['srm_brain_panel']['two_stage_minus_cognition']['delta_r']:.4f}"),
    f"{TWO_STAGE['srm_brain_panel']['n_train']} fitting; {TWO_STAGE['srm_brain_panel']['n_heldout']} held out"),
  ]),
 (f"Table 7. Time: how far before death the signal holds ({CLINICAL_METHODS}; {TIME_METHODS})",
  ["Analysis", "Result", "Scored donors / events"],
  [("Draw-to-death interval interaction", "-0.1198 at p 0.0104. The correlation falls from 0.4383 in the third drawn a median of 1.70 y before death to 0.2158 in the third drawn 6.23 y before", "441"),
   ("Same, with age at death and global pathology and their products in the model", "-0.1246 at p 0.0098, so neither accounts for it", "441"),
   ("Within a person, first draw against last, a median 10.08 y apart", "0.2657 where that many donors resolve 0.3989", "47"),
   ("Serum resilience signature: cognitively normal donors followed to dementia",
    (f"Cox hazard ratio {SERUM_CONVERSION['hr']['sig']['hr']:.4f} "
    f"[{SERUM_CONVERSION['hr']['sig']['ci95'][0]:.4f}, "
    f"{SERUM_CONVERSION['hr']['sig']['ci95'][1]:.4f}], "
    f"p {SERUM_CONVERSION['hr']['sig']['p']:.4f}. Signature fitted on "
    f"{SERUM_CONVERSION['n_fitting_set']}; {SERUM_CONVERSION['n_overlap_crossfitted']} "
    f"overlap donors cross-fitted and {SERUM_CONVERSION['n_prognostic_in_no_fit']} outside "
    "that fitting set. Increment over cognition, age, sex and education not detected"),
    f"{SERUM_CONVERSION['n_prognostic']} donors; {SERUM_CONVERSION['n_events']} events"),
   ("Serum resilience signature: adjusted post-draw cognitive slope",
    (f"Partial r {SERUM_ADJUSTED_SLOPE['sig']['partial_r']:.4f}, "
    f"p {SERUM_ADJUSTED_SLOPE['sig']['p']:.4f}; detectable partial r "
    f"{SERUM_ADJUSTED_SLOPE['sig']['detectable_partial_r_80pct']:.4f}. Adjusted for "
    "cognition at draw, age, sex, education and post-draw visit count; at least three "
    "post-draw visits. Signature trained on pathology-adjusted cognitive level, not slope"),
    f"{SERUM_ADJUSTED_SLOPE['n']} donors; {SERUM_ADJUSTED_SLOPE['n_signature_fit']} signature-fitting donors"),
   ("Level-trained serum score vs endpoint-excluded post-draw slope",
    (f"Pearson r {SERUM_POST_DRAW['pred_vs_slope_r']:.4f}; z {SERUM_POST_DRAW['z']:.3f}; "
    f"uncorrected permutation p {SERUM_POST_DRAW['p']:.4f}; exact three-assay Bonferroni "
    f"p {REPORTING['serum_post_draw']['bonferroni_p']['value']:.4f}. Visits at/after the draw, "
    "final assessment excluded, at least three remaining visits spanning one year; "
    "association unadjusted for cognition at the draw"),
    f"{SERUM_POST_DRAW['n']} outside-cohort scoring donors"),
   ("Held-out plasma donors, subsequent rate of decline", "0.0179 where the design resolves 0.1217", "528 of 710"),
   ("Plasma score vs pathology-adjusted level, its full held-out scoring set", "0.1242", "710"),
   ("One cognitive measurement taken at the draw, same rate", "0.2626", "527"),
   ("Five-platform score vs earliest assessment, median 7.44 y before death, holding the composite at death fixed", "partial 0.2701 where that comparison resolves 0.1501", "346"),
   ("Same score vs the donor's own rate of decline", "0.0014 where 0.1568 was resolvable", "317"),
   ("Tissue model through the same instrument on the same donors", "0.1737 against the earliest assessment", "346"),
  ]),
]


def shade_header(row):
    for cell in row.cells:
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True


def bold_method_references(paragraph):
    names = [ASSAY_METHODS, CLINICAL_METHODS, CROSS_ASSAY_METHODS, INPUT_METHODS, BLOOD_METHODS,
             MODEL_METHODS, TIME_METHODS]
    pattern = re.compile("|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)))
    text = paragraph.text
    matches = list(pattern.finditer(text))
    if not matches:
        return
    paragraph.clear()
    cursor = 0
    for match in matches:
        paragraph.add_run(text[cursor:match.start()])
        paragraph.add_run(match.group()).bold = True
        cursor = match.end()
    paragraph.add_run(text[cursor:])


def add_table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    repeat = OxmlElement("w:tblHeader")
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    shade_header(t.rows[0])
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    if widths:
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for p in cell.paragraphs:
                bold_method_references(p)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for run in p.runs:
                    run.font.size = Pt(8)
    return t


def main() -> None:
    doc = Document()
    heading = doc.styles["Heading 1"]
    heading.font.size = Pt(14)
    heading.paragraph_format.line_spacing = 1.1
    heading.paragraph_format.space_after = Pt(8)
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Inches(0.5))

    doc.add_heading("Ante-mortem and translational results", level=0)
    p = doc.add_paragraph(
        "Cell-type expression associations and predictive reliance identify different neuronal "
        "populations in ROSMAP. Serum collected during life predicts pathology-adjusted cognitive "
        "level in donors outside the fitting cohort. Temporal and clinical comparisons distinguish "
        "that association from historical decline, post-draw change and improvement over cognitive "
        "assessment. The tables identify the estimator, target and donor population for each result.")
    for r in p.runs:
        r.font.size = Pt(9)

    doc.add_heading("Highlights: what the ante-mortem work shows", level=1)
    for head, points in HIGHLIGHTS:
        h = doc.add_paragraph()
        hr = h.add_run(head)
        hr.bold = True
        hr.font.size = Pt(10)
        h.paragraph_format.space_before = Pt(8)
        h.paragraph_format.space_after = Pt(2)
        for pt in points:
            b = doc.add_paragraph(pt, style="List Bullet")
            b.paragraph_format.space_after = Pt(3)
            for r in b.runs:
                r.font.size = Pt(9)
    doc.add_page_break()

    doc.add_heading("Table 1. What each measurement is, and what was done with it", level=1)
    add_table(doc, SUMMARY_HEADER, SUMMARY,
              widths=[1.15, 1.0, 0.7, 1.9, 1.25, 1.3, 1.5, 1.2])

    note = doc.add_paragraph(
        "Standalone assay rows report a ridge on that assay's features. The five-platform signature "
        "and brain protein panel are inputs at specified model components. The blood encoder and composite "
        "rows fit the cross-attention architecture to blood itself, on donors carrying at least two "
        "platforms. Their cognition and pathology-adjusted residual results have different targets.")
    for r in note.runs:
        r.font.size = Pt(9)
        r.italic = True

    for title, header, rows in DETAIL:
        doc.add_page_break()
        doc.add_heading(title, level=1)
        add_table(doc, header, rows, widths=([2.8, 5.8, 1.4] if len(header) == 3
                                           else [3.0, 4.4, 1.3, 1.3]))

    doc.add_heading("Source artifacts for the reporting updates", level=1)
    for source in (
        "docs/manuscript/derived_numbers.json",
        "docs/manuscript/number_ledger.json",
        "outputs/canonical/modalities_snapshot/serum_heldout_corrected.json",
        "outputs/monocyte_quant/resilience_arm.json",
        "outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json",
        "outputs/canonical/coverage_selection_by_platform.json",
        "outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json",
        "outputs/canonical/blood_encoder_composite/arm_vs_null.json",
        "outputs/canonical/blood_only_student_outside_the_cohort.json",
        "outputs/canonical/brain_signal_in_time.json",
        "outputs/canonical/modalities_snapshot/srm_matched_n.json",
        "outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json",
        "outputs/canonical/modalities_snapshot/prognostic_one_outcome.json",
        "outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json",
        "outputs/canonical/cogn_residual/prognostic_cognitive_slope.json",
        "outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json",
        "outputs/canonical/decline_arm_two_seed_score.json",
        "outputs/canonical/cogn_residual/matched_clinical_vs_composite.json",
        "outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json",
    ):
        doc.add_paragraph(source, style="List Bullet")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"[SAVED] {OUT.relative_to(ROOT)}")
    print(f"        {len(SUMMARY)} summary rows, {len(DETAIL)} detail tables, "
          f"{sum(len(r) for _, _, r in DETAIL)} detail rows")


if __name__ == "__main__":
    main()
