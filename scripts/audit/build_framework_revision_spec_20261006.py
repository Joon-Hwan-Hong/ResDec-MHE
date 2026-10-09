"""Build the approved framework-led native manuscript specification, never Word.

Read current native anchors, preserve every citation control once, and compose
reporting prose around the source-verified six-figure applications. No scientific
fit, inference, test, canonical figure or binary manuscript write is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, W, _text

WORK = ROOT / ".scratchpad/framework_reframing_20261006/implementation/manuscript_spec"
BASELINE = "d6ed17b681ef3a6b158cf28323a0c16ac40572b93789dee4bb4a1813eedc10fe"
TABLES = {
    1: "cohort_characteristics",
    2: "gene_consensus",
    3: "annotation_purity",
    4: "assay_rosters",
    5: "tissue_benchmarks",
    6: "tissue_accuracy",
    7: "alternative_targets",
    8: "expression_zeroing",
    9: "software_seeds",
}
CAPTION_ANCHORS = {1: 24, 2: 35, 3: 45, 4: 52, 5: 58, 6: 70}
SUPFIG_FAMILIES = {
    1: "gene_evidence",
    2: "annotation_context",
    3: "attribution_controls",
    4: "myeloid_sensitivity",
    5: "input_controls",
    6: "clinical_references",
}
SUPFIG_IDS = {
    "gene_evidence": 4,
    "annotation_context": 2,
    "attribution_controls": 3,
    "myeloid_sensitivity": 10,
    "input_controls": 8,
    "clinical_references": 7,
}
IMAGE_ANCHORS = {1: 23, 2: 34, 3: 44, 4: 51, 5: 57, 6: 69}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def table_tokens(text):
    for number, family in TABLES.items():
        text = re.sub(
            r"\b(?:Supplementary Table "
            + str(number)
            + r"|Table S"
            + str(number)
            + r")\b",
            "{{TABLE:" + family + "}}",
            text,
        )
    text = re.sub(
        r"\b(?:Supplementary Figure |Figure S|Fig\. S)([1-6])\b",
        lambda m: "{{SUPFIG:" + SUPFIG_FAMILIES[int(m[1])] + "}}",
        text,
    )
    # A panel letter follows the numbered figure without a word boundary.
    text = re.sub(
        r"\b(?:Supplementary Figure |Figure S|Fig\. S)([1-6])(?=[A-Z])",
        lambda m: "{{SUPFIG:" + SUPFIG_FAMILIES[int(m[1])] + "}}",
        text,
    )
    return text


def compose(original):
    r = {}
    r[14] = (
        "Cognition varies among people carrying Alzheimer's disease pathology. We developed a machine-learning framework to predict cognition from cell-type-resolved brain gene expression or molecular profiles collected from blood during life and investigate the information contributing to those predictions. Brain models integrate expression averaged within cell populations, individual-nucleus profiles and expression-derived cell-to-cell communication. In 516 Religious Orders Study and Rush Memory and Aging Project donors, nested cognitive prediction achieved pooled R² 0.4266. Population perturbations identified expression dependence in a mapped group enriched for SST, NPY and NOS1 in its dorsolateral prefrontal input source. Complementary analyses identified gene relationships involving cognition and pathology in seven neuronal populations. SHISA6 and GRM8 expression accompanied more positive cognition–pathology slopes in distinct interneuron populations, while HES4 expression covaried with cognition after pathology adjustment across neuronal populations, including corticothalamic and 6b neurons. Independent brain data extended the analysis across ten anatomical regions. A model combining available measurements from five blood-assay platforms with autopsy pathology and donor information predicted cognition in 272 donors (Spearman ρ 0.3382). In 136 paired donors, monocyte RNA corresponded most strongly to microglial RNA among 31 brain populations, with a mean same-person advantage of 0.0209. Serum metabolome profiles predicted ten of 67 measured brain proteins, and VGF related positively to pathology-adjusted cognition. A separate serum-metabolome predictor estimated this cognitive level in 194 donors outside the tissue-modelling sample (r 0.3897). The framework also predicted pathology-adjusted historical cognitive decline in 468 donors (ρ 0.2459). These applications connect cognitive prediction with cellular interrogation and measured brain–blood correspondence, identifying molecular hypotheses for cognitive variation and resilience."
    )
    r[17] = (
        "We asked how cellular gene expression and measurements collected from blood during life can inform molecular studies of cognition and cognitive resilience. Ageing cohorts describe resilience through regression residuals or quantile matching, applied to cognitive level or decline {{CIT:17:0}}. These outcomes depend on the cognitive and pathological measurements used {{CIT:17:1}}. Here cognitive resilience denotes cognition after adjustment for measured neuropathologies; cognitive level and historical rate of change are identified separately. A framework that retains cellular molecular information while accommodating peripheral assays can connect cognitive prediction with specific biological questions."
    )
    r[18] = (
        "Cellular studies connect resilience to both population abundance and molecular state. Expression of genes associated with protective rare variants is enriched in inhibitory SST and PVALB subclusters {{CIT:18:0}}, and bulk-tissue estimates implicate PVALB-positive neuronal proportions {{CIT:18:1}}. Studies separating maintained cognition at high pathology from low pathology at advanced age implicate astrocytes in the former phenotype and excitatory neurons with oligodendrocyte precursors in the latter {{CIT:18:2}}. Multiregion chromatin analyses link resilience to epigenomic integrity and vulnerable excitatory populations {{CIT:18:3}}, while regulatory analyses across 687 donors identify a glial programme at comparable neuropathological burden {{CIT:18:4}}. Preserving cell populations and their expression profiles allows these different molecular measurements to be examined against a common cognitive question."
    )
    r[19] = (
        "Cellular identity also depends on sampling and annotation. A broad expression profile averages sparse neuronal populations with other cells assigned to the same label. Marker-defined inhibitory subclasses include SST, VIP, PVALB and LAMP5 populations {{CIT:19:0}}. Histological studies reported relative sparing of nitric-oxide-synthase-expressing neurons in some neocortical and hippocampal compartments {{CIT:19:1}}, alongside loss and other changes in entorhinal cortex, hippocampus and additional regions {{CIT:19:2}}. Comparing marker profiles and native annotations across sources and brain regions can locate the cellular information associated with cognition within its anatomical context."
    )
    r[20] = (
        "Population-average expression permits gene comparisons within defined cell types, while individual-nucleus profiles retain variation among cells assigned to a population. Cell-type prediction studies have combined held-out evaluation with gene and cell attribution {{CIT:20:0}}. An integrated predictor can preserve these complementary inputs together with expression-derived communication and quantify which molecular information contributes to its predictions. Measured expression, pathology and cognition can then be investigated with partial association, mediation and interaction analyses {{CIT:20:1}}. Model interrogation and observed gene relationships provide complementary evidence for selecting cellular hypotheses."
    )
    r[21] = (
        "Blood collected during life offers a second molecular measurement context for these hypotheses. Ante-mortem profiles have predicted brain-derived resilience signatures {{CIT:21:0}}, and plasma markers associate with autopsy pathology {{CIT:21:1}}. A cerebrospinal-fluid model of cognitive impairment has yielded a plasma signature partly recapitulating its synaptic-protein biomarker {{CIT:21:2}}. Paired blood and brain assays can reveal which cellular RNA profiles and measured brain proteins correspond to circulating measurements. Cognitive histories and sampling dates establish whether those molecular readouts relate to attained cognitive level, historical decline or change after collection."
    )
    r[22] = (
        "We developed a framework for molecular cognitive prediction and cellular interrogation, ResDec-MHE, integrating an initial prediction from a pretrained tabular model with learned summaries of population expression, individual nuclei and expression-derived communication. The Religious Orders Study and Rush Memory and Aging Project (ROSMAP) supplied brain gene expression, blood, cognitive and neuropathological measurements. The Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD) and PsychAD supplied independent anatomical and clinical contexts. Brain, blood and combined-input applications linked cognitive prediction to cellular interrogation; measured gene and paired-assay analyses examined molecular relationships with pathology, cognition and sampling time (Fig. 1)."
    )
    r[26] = "Cohorts and a molecular framework for cognitive prediction"
    r[27] = (
        "We assembled cell-type-resolved brain gene expression, neuropathology and cognitive assessments for 516 ROSMAP donors {{CIT:22:0}}. The sample included 334 women and had a median age at death of 89.2 years (interquartile range, 84.7–93.2), median education of 16 years and median Braak stage IV. Two single-nucleus RNA sequencing (snRNA-seq) resources contributed 3,877,624 nuclei from the modelling donors, mapped to 31 shared cell populations and a common 4,785-gene panel {{CIT:22:1}}. The multiregion resource sampled frontal pole, angular gyrus, middle temporal cortex, entorhinal cortex, hippocampus and thalamus; a separate resource supplied dorsolateral prefrontal cortex (DLPFC). Samples retained population-average expression, individual-nucleus profiles and expression-derived communication (Fig. 1A,B; Table S1; Methods, Cohorts, gene expression and cognitive outcomes)."
    )
    r[28] = "Neuronal expression information and cognition–pathology relationships"
    r[29] = (
        "To locate the cellular expression information used in cognitive prediction, we set one population's pooled and regional mean expression to zero and scored the fitted model on the same donors. Individual nuclei, population presence, communication and the foundation prediction remained available. Among the 16 populations present in the median ROSMAP donor, five-run mean R² losses ranged from −0.00108 to 0.01512 (Fig. 2A; Table S8; Methods, Cell-population expression dependence and attribution). The interrogation models used checkpoints selected on their scored folds. "
    )
    r[30] = (
        "A mapped group enriched for SST, NPY and NOS1 in its DLPFC-derived component ranked among the leading three in all five technical runs, despite median sampling of two nuclei per donor. Native annotations classified 70.09 percent of its pooled nuclei as neuronal. Its source-specific molecular identity is examined below. Across 500 donor resamples, the ordering of population dependence correlated with the full-data ordering at Spearman 0.5735, compared with −0.0147 after outcome shuffling. We compared this cellular dependence with measured gene relationships involving pathology and cognition."
    )
    r[31] = (
        "Partial association after pathology adjustment, mediation and two expression-by-pathology interaction procedures contributed to a mixed-method gene consensus across the same 516 donors. Robust rank aggregation combined statistical support, with Storey q below 0.10 defining supported genes (Fig. S1; Table S2; Methods, Expression associations with pathology and cognition). Deep-layer intratelencephalic neurons carried 225 consensus genes, medial ganglionic eminence (MGE) interneurons 164, deep-layer corticothalamic and 6b neurons 137, upper-layer intratelencephalic neurons 128 and caudal ganglionic eminence (CGE) interneurons 67. Counts correlated with median nuclei per donor at Spearman 0.7314 across the 16 present populations."
    )
    r[32] = (
        "Seven neuronal populations exceeded sampling-depth-preserving donor-reassignment comparisons on both consensus gene count and strength of gene support. These included CGE and MGE interneurons, LAMP5-LHX6 and Chandelier cells, deep-layer corticothalamic and 6b, deep-layer intratelencephalic, deep-layer near-projecting and upper-layer intratelencephalic neurons. Median nuclei ranged from 36 to 1,037 among the seven, overlapping astrocytes at 519 and oligodendrocytes at 540. The supported populations therefore spanned different sampling depths, with the smallest gene-level rank-aggregation p of 3.65 × 10−7 in corticothalamic and 6b neurons. The reassignment procedure and its two fixed comparison statistics are specified in Methods."
    )
    r[33] = (
        "Signed estimates identified distinct gene–population relationships. Higher SHISA6 expression in MGE interneurons accompanied a more positive cognition–pathology slope, with interaction coefficient 0.6431 and 95% robust confidence interval [0.2290, 1.0572]; its consensus q was 0.0243. GRM8 in CGE interneurons gave coefficient 1.5399 [0.6756, 2.4042] and mean-interaction q 0.0279. Figure 2B compares the mean interaction for all three focal genes across the seven supported populations, expressed per population-specific expression SD. Figure 2C shows the change in the cognition–pathology slope relative to each gene's median expression, using the original interaction estimates and observed expression range. HES4's partial associations were positive across the seven displayed neuronal populations, with six at method q below 0.10 (Fig. 2D). The corticothalamic and 6b example gave residual-product statistic T 4.6339 and consensus q 0.0212. Its standardized residual-product association characterizes covariation after separate linear adjustment for global pathology. These measurements nominate gene- and population-specific relationships for studying cognition at measured pathology; complete estimates and the four constituent analyses remain in Table S2."
    )
    r[36] = "Independent anatomical applications and cellular identity"
    r[37] = (
        "We applied five ROSMAP-trained full-framework models independently to each of ten SEA-AD brain regions, with 31–81 scored donors per region. Across the 50 model–region evaluations, Spearman correlations with SEA-AD's harmonized last-visit cognitive composite ranged from 0.1804 to 0.5521 (Fig. 3A; Table S3; Methods, External cohort and longitudinal tissue analyses). All regional rank estimates were positive, while absolute R² values were negative on the external cognitive scale. Regional samples share donors, and each region's five models score the same people. These applications extend the molecular predictor across anatomical inputs while retaining region-specific outcome and calibration information."
    )
    r[38] = (
        "Marker profiles located the SST/NPY/NOS1-enriched group within the independent anatomical data. In SEA-AD, its modal native subclass was Sst Chodl, with 72.1 percent modal-subclass share in prefrontal cortex. The group had the highest SST expression among present populations in most carrying donors across nine regions, including 95.1 percent in superior temporal, 94.7 percent in middle temporal and 93.8 percent in prefrontal cortex. Hippocampal SST was undetected in 76.5 percent (Fig. 3B). Microglial CSF1R leadership was 97.5 percent in hippocampus, providing a marker comparison on that regional input. The profiles identify related molecular populations across regions while exposing anatomical variation in their measured markers."
    )
    r[39] = (
        "The focal group's expression and cellular mixture also varied by ROSMAP input source. Joint SST, NOS1 and NPY population-average profiles are shown for 327 DLPFC-only, 70 multiregion-only and 40 overlapping-source donors carrying the group (Fig. 3C). In DLPFC-only donors, it led expression on SST and NPY in 82.6 percent and on NOS1 in 80.4 percent, each at median rank one. Multiregion-only SST leadership was 1.4 percent. Native annotations showed different cellular mixtures among 912 assigned DLPFC nuclei and 17,715 multiregion nuclei (Fig. 3D; Fig. S2; Table S3). Restricting expression zeroing and scoring to the 405 DLPFC-resource-only donors retained the leading-three ranking in all five runs. Source-resolved markers and composition thus characterize the neuronal component contributing to the shared mapped label."
    )
    r[40] = (
        "Population-average molecular profiles were broadly similar across ROSMAP and SEA-AD. After centering each gene across populations within its cohort, median agreement across ten regions ranged from 0.74 to 0.96 among the sixteen populations; the focal SST/NPY/NOS1-enriched group gave 0.87. Model expression-dependence ordering varied more substantially: mean ROSMAP–SEA-AD agreement was −0.0762, compared with 0.3415 across ROSMAP retrainings and 0.5735 under donor resampling. Annotation comparisons under native and shared population vocabularies further resolved the focal marker profile (Methods, Cell-population expression dependence and attribution). Related cellular molecular profiles therefore occurred alongside different population dependence in the transported predictor."
    )
    r[41] = (
        "Gene–pathology relationships were examined in dorsolateral frontal, middle temporal and medial entorhinal SEA-AD samples. SHISA6 and GRM8 mean-interaction estimates were negative in the frontal sample and positive in the two temporal samples; HES4 estimates were positive in ROSMAP and all three regions (Fig. S2). These regional analyses used SEA-AD's co-pathology-adjusted last-visit outcome, compared with raw global cognition in ROSMAP. Full gene-sign agreement above pathology-stratified permutation comparisons was 0.1942 in middle temporal and 0.2026 in medial entorhinal cortex, at p 0.0280 and 0.0210 in 81 and 78 donors; the frontal sample gave 0.2338 at p 0.1878 in 77 donors. The anatomical and outcome definitions specify where each observed expression relationship was evaluated (Methods, Expression associations with pathology and cognition)."
    )
    r[42] = (
        "A separate comparison quantified population contributions to cross-cohort attribution ordering (Fig. S3). LAMP5-LHX6 and Chandelier cells contributed positively in all 30 zero-reference region–method comparisons, with mean contribution 0.0588. Using the ROSMAP training-donor mean as the expression reference gave an integrated-gradients contribution of 0.0255, positive in nine of ten regions. Each of the gene-identity permutation and moment-matched expression controls recovered its method's original leading population in seven of eight readouts, with other model inputs retained. These reference and input comparisons accompany the biological gene analyses and specify the information represented by the model readouts (Methods, Cell-population expression dependence and attribution)."
    )
    r[43] = (
        "PsychAD provided a complementary clinical endpoint in 762 Mount Sinai donors. A target-matched transported foundation component ranked donors at Spearman 0.5789 against clinical dementia rating oriented toward better cognition and at 0.3380 against its pathology-adjusted residual. These comparisons used the cohort's own cognitive and pathology measurements (Methods, External cohort and longitudinal tissue analyses)."
    )
    r[46] = "Ante-mortem molecular inputs to cognitive prediction"
    r[47] = (
        "We tested cognitive prediction with the available measurements from all five circulating-assay platforms. Of the 516 discovery donors, 348 carried at least one raw assay and 346 had analyzable model inputs; assay combinations and missingness are shown in Figure 4A. Raw assay coverage comprised 253 serum-metabolome, 214 lipidome, 252 oxylipin, 173 plasma-proteome and 141 monocyte-RNA donors; usable monocyte inputs and primary paired RNA analyses retained 136 profiles (Table S4; Methods, Molecular assays and cross-tissue comparisons). Each model and comparison retained its own eligible donors."
    )
    r[48] = (
        "A separately trained molecular encoder used the blood platforms as its input entities in 272 donors carrying at least two assays, retaining autopsy global pathology, amyloid and tangles together with donor covariates. Its mean within-fold raw-cognition Spearman correlation was 0.3382. Against the corresponding outcome-shuffled joint-input model, the excess was 0.3612, with 95% interval [0.2540, 0.4806] (Fig. 4B; Methods, Blood and brain-protein inputs to prediction models). Four technical runs shared the five donor folds. For pathology-adjusted cognitive level, the matched excess was 0.0603 [−0.0089, 0.1296]. The application demonstrates molecular prediction with assay-level inputs under explicitly defined pathology and donor conditioning."
    )
    r[49] = (
        "Standalone assay models provided a separate evaluation in ROSMAP donors outside the tissue-modelling sample. Serum metabolome profiles predicted pathology-adjusted cognitive level at Pearson r 0.3897 in 194 donors; lipidome gave 0.2393 in 155, oxylipins 0.1916 in 192, plasma proteins 0.1242 in 710 and monocyte RNA −0.1599 in 107 (Fig. 4C; Table S4). Each assay's pathology adjustment and ridge predictor were fitted on its own modelling-cohort donors. These assay-specific estimates relate circulating measurements to cognitive level and establish the serum comparison used in the subsequent molecular and timing analyses."
    )
    r[50] = (
        "Combined-input models supplied blood measurements to the tissue predictor through assay conditioning, platform tokens and alignment objectives (Fig. S5; Methods, Blood and brain-protein inputs to prediction models). Comparisons with content-reassigned and coverage-preserving controls tested their input function. In the blood-only pathology-adjusted target comparison, a foundation predictor gave correlation 0.3111; adding the encoder changed correlation by −0.1189 [−0.2331, −0.0077]. The model-input comparisons and separate population/assay allocation summaries are reported with their targets and control procedures, alongside the directly measured peripheral–brain relationships examined next."
    )
    r[53] = "Measured peripheral–brain molecular correspondence"
    r[54] = (
        "To identify brain molecular information represented in peripheral measurements, we compared paired monocyte and brain RNA in 136 donors. After sex, age and measurement-depth adjustment, across-gene correlations over 1,633 shared microglia-expressed genes were higher for same-person than different-person pairs, with mean advantage 0.0209 (Fig. 5A,B; Methods, Molecular assays and cross-tissue comparisons). Microglia had the largest advantage across 31 brain populations, exceeding the population-search comparison at p 0.001. Using all 1,714 shared genes retained its leading position, with advantage 0.0195 (Fig. S4)."
    )
    r[55] = (
        "Serum metabolome profiles predicted ten of 67 targeted brain proteins after sex adjustment and Benjamini–Hochberg correction. Model fitting used up to 250 discovery donors and scoring up to 195 ROSMAP donors outside that sample; the ten supported proteins had 194–195 scoring donors and included VGF, SYN1, SYT1 and SV2B (Fig. 5C; Methods, Molecular assays and cross-tissue comparisons). Combining serum predictability with protein association to pathology-adjusted cognition on disjoint donor samples exposed distinct relationships across the full panel. VGF and SYT12 occupied positive positions on both axes, while SYN1, SYT1 and SV2B had different cognitive associations."
    )
    r[56] = (
        "VGF supplied a concrete connection between serum-accessible brain abundance and cognition. Serum predicted measured brain VGF at r 0.1985 and Benjamini–Hochberg q 0.03889 in 195 separately scored donors. In 487 donors carrying the measured brain protein, VGF correlated with the out-of-fold pathology-adjusted cognitive target at r 0.2695, and the correlation after demographic and post-mortem covariate adjustment was 0.2831 (Fig. 5D). Network and mouse experiments previously nominated VGF as an AD regulator {{CIT:55:0}}. The paired assays thus connect a measured brain protein with both circulating molecular information and pathology-adjusted cognitive variation."
    )
    r[59] = "Cognitive level, historical decline and sampling time"
    r[60] = (
        "We trained the framework directly on pathology-adjusted historical cognitive decline in 468 donors with at least three dated assessments. Across two technical runs on the retained donor folds, mean R² was 0.0698 and Fisher-combined Spearman correlation was 0.2459; every fold–run R² was positive (Fig. 6A,B; Table S7; Methods, External cohort and longitudinal tissue analyses). Figure 6A shows individual donor predictions from one run, while the summaries in Figure 6B retain both. This application relates molecular inputs to the rate of cognitive change over a person's observed history, extending the framework beyond the cognitive composite nearest death."
    )
    r[61] = (
        "Clinical measurements provided the reference for interpreting molecular prediction of attained cognitive level. On 271 matched donors, prediction of pathology-adjusted cognitive level gave mean fold R² 0.3424 using cognition measured near three years before death, compared with 0.1321 for the separately trained pathology-adjusted tissue model. In outside-cohort two-stage comparisons, serum changed prediction correlation by 0.0002 beyond cognition at collection in 186 donors, and targeted brain proteins added 0.0111 beyond the selected prior assessment in 333 (Fig. S6; Methods, Longitudinal and clinical assay comparisons). These comparisons retain the clinical information available at the molecular sampling time."
    )
    r[62] = (
        "A separate evaluation compared nested cognitive-level predictions from the raw-cognition tissue model with earlier assessments across 3,975 dated visits. Raw correlations were 0.6591 three to five years before death and 0.6373 five to seven years earlier. After accounting for cognition at death, correlations with earlier cognitive variation ranged from 0.1480 in the second year to 0.3067 in the third to fifth years (Fig. 6C; Methods, External cohort and longitudinal tissue analyses). The available donors and visits were retained separately by lag, connecting the tissue score to cognitive history at a defined distance from its terminal target."
    )
    r[63] = (
        "Historical relationships differed with neuropathology measured at death. In its highest third, tissue predictions correlated with earlier pathology-adjusted cognition from 0.5508 in the final year to 0.4414 ten to fifteen years earlier; in the lowest third, correlations declined from 0.2759 to 0.0371 across those windows. Serum and tissue scores evaluated on the same available donors in the 253-donor serum-score sample carried different historical lag profiles (Methods, External cohort and longitudinal tissue analyses; Longitudinal and clinical assay comparisons)."
    )
    r[64] = (
        "A separate serum analysis related blood-collection interval to pathology-adjusted cognitive level in 441 donors. The standardized prediction-by-interval coefficient was −0.1198, with 95% interval [−0.2114, −0.0283] and p 0.0104. Descriptive correlations declined from 0.4383 for draws a median 1.70 years before death to 0.2158 at 6.23 years. Restricting intervals to below ten years retained 426 donors and gave coefficient −0.0736 [−0.1608, 0.0136] (Fig. 6D; Methods, Longitudinal and clinical assay comparisons). The relationship between serum prediction and attained cognitive level therefore varied with the sampling interval."
    )
    r[65] = (
        "Two serum evaluations examined cognitive change after collection. In 86 held-out donors, the level-trained score correlated with endpoint-excluded cognitive slopes at r 0.2380, with permutation p 0.0149 and Bonferroni-adjusted p 0.0448 across three assay comparisons. A separate 175-donor analysis gave partial r 0.1138, p 0.1394 after adjustment for cognition at collection, age, sex, education and visit count (Fig. 6E). It used a different donor sample and strictly post-draw window. These prospective comparisons retain their conditioning and timing definitions separately from the directly trained historical-decline model."
    )
    r[66] = (
        "Among 213 donors cognitively normal at collection, serum-score association with subsequent dementia conversion gave hazard ratio 0.8618 [0.6530, 1.1372] across 45 events. The demographic and cognition model had C-index 0.7046, compared with 0.7123 after adding serum, with likelihood-ratio p 0.2919 (Methods, Longitudinal and clinical assay comparisons). These results specify the clinical increment associated with the level-trained serum measurement."
    )
    r[67] = (
        "At autopsy Braak stages IV to VI, a diagnosis-trained serum classifier distinguished cognitive normality from dementia at AUC 0.6415 [0.5610, 0.7249] in 209 donors. On 113 donors carrying both measurements, serum AUC was 0.7083 and the nested raw-cognitive-level tissue prediction's AUC was 0.8665 (Fig. S6; Methods, Longitudinal and clinical assay comparisons)."
    )
    # Six Discussion paragraphs, each develops one scientific implication.
    r[72] = (
        "The integrated framework connects molecular cognitive prediction with cell-specific interrogation and measurements obtained during life. Its brain models preserve population-average expression, variation among nuclei and expression-derived communication, while assay-level inputs support complementary molecular applications. The neuronal analyses localized cognition–pathology relationships to defined populations and genes, independent regional data supplied anatomical context, and paired assays identified selective peripheral–brain RNA and protein correspondence. Direct modelling of pathology-adjusted historical decline added a cognitive-rate target to the level-based applications. These results provide a common framework for relating molecular measurements to distinct aspects of cognitive variation and selecting biological hypotheses for follow-up."
    )
    r[73] = (
        "The neuronal results identify molecular state and cellular identity as complementary targets for resilience studies. Prior ROSMAP work linked SST abundance to cognition and HES4 expression in excitatory neurons to resilience {{CIT:73:0}}; the present positive conditional associations extend the HES4 relationship across the supported neuronal populations, including corticothalamic and 6b neurons. The broader intratelencephalic populations accord with previous resilience signatures {{CIT:73:1}}. The SST/NPY/NOS1-enriched component motivates comparison with nitric-oxide-synthase neurons reported to be relatively preserved in some neocortical and hippocampal compartments {{CIT:73:2}}. SHISA6/MGE and GRM8/CGE interactions add specific synaptic-function hypotheses. Experimental work identified Shisa6 as an AMPA-receptor auxiliary protein affecting receptor localization and synaptic responses {{CIT:73:3}}, and mouse experiments linked mGlu8 perturbation in thalamocortical circuits to excitatory transmission and sensorimotor activity {{CIT:73:4}}. These contexts motivate testing the receptor-related hypotheses in the human populations carrying the observed cognition–pathology relationships."
    )
    r[74] = (
        "Independent anatomical applications help define the conditions under which these cellular measurements can be compared. Full-framework cognitive ranks remained positively associated with SEA-AD cognition across all ten regions, while the external scale required separate calibration. SST marker leadership across nine regions and similar centered population-expression profiles locate a related molecular identity across brain sites. Source-specific cellular mixtures and the frontal-versus-temporal SHISA6/GRM8 signs refine the populations and contexts that follow-up experiments should resolve. Model dependence also changed across cohorts and attribution references. The measured gene relationships and their sampling context consequently supply the specific biological tests, with model readouts identifying how each predictor used its available information."
    )
    r[75] = (
        "Ante-mortem modelling and paired molecular assays connect circulating information to both cognition and characterized brain measurements. The neural assay application predicted raw cognition under autopsy-pathology and donor conditioning, while separate assay regressions evaluated pathology-adjusted cognitive level in outside-sample donors. Monocyte correspondence was greatest for microglial RNA among the brain populations examined. Serum metabolome profiles predicted selected brain proteins, with VGF connecting positive serum predictability to positive cognitive-resilience association on distinct donor samples. VGF is a neuropeptide precursor whose overexpression partially rescued memory impairment and neuropathology in an AD mouse model {{CIT:75:0}}. The human observations identify a defined molecular relationship for investigating which circulating analytes carry its brain-abundance information and whether that correspondence changes over repeated sampling."
    )
    r[76] = (
        "Cognitive target and sampling time determine the interpretation of a molecular readout. The directly trained historical-decline model related brain expression to pathology-adjusted rate of cognitive change, whereas level-trained tissue scores tracked earlier cognitive variation conditional on their terminal target. Cognitive loss accelerates near the end of life {{CIT:76:0}}, making the sampling interval part of a molecular comparison's biological context. Serum correspondence with attained cognitive level was weaker for more distant draws, with the below-ten-year sensitivity giving a smaller interaction estimate. Subsequent-slope and conversion analyses supplied their own conditioning and visit windows, and clinical assessments accounted for substantial level-prediction information. Together, these findings support molecular characterization alongside the cognitive measurements available at collection and identify the longitudinal designs needed to evaluate added prospective information."
    )
    r[77] = (
        "The framework and its applications define tractable next studies. Spatial and single-cell measurements can resolve the SST/NPY/NOS1-enriched component of the mixed mapped population, while population-specific perturbations can test SHISA6, GRM8 and HES4 hypotheses under measured pathology. Independent anatomical data can establish where signed gene relationships and molecular prediction recur. Repeated circulating assays linked to cognitive histories and characterized brain tissue can test how the selected RNA/protein relationships evolve and whether they improve prediction beyond concurrent clinical assessment. Preserving the distinct inputs, cellular summaries and cognitive targets supports these extensions within one molecular modelling framework."
    )
    # Methods: retain exact reference implementations, native equations and links.
    r[92] = (
        "Cognitive-level resilience is the residual after regressing observed cognition on measured neuropathologies, the outcome used for the standalone assay comparisons. Writing y for the cognitive composite and P for the pathology design matrix, the ordinary least-squares residual is"
    )
    r[80] = (
        "The merged expression dataset combined a DLPFC snRNA-seq resource {{CIT:80:0}} with a separately generated multiregion resource {{CIT:80:1}}. It contained 522 donors and 3,913,067 nuclei before modelling eligibility. The 516 donors with the required expression inputs, mapped populations and cognitive score contributed 3,877,624 nuclei: 1,614,229 from the DLPFC resource and 2,263,395 from the multiregion resource. Six donors lacked usable model inputs. By source, 405 modelling donors contributed only DLPFC-resource data, 71 only multiregion data and 40 both; by anatomy, 450 had prefrontal cortex as the only sampled region. Multiregion sites were frontal pole, angular gyrus, middle temporal cortex, entorhinal cortex, hippocampus and thalamus. Source nucleus-quality filtering was retained. Cohort summaries use the actual modelling, input and cognitive-scoring donor sets, observed finite values and source category labels; medians and quartiles use linear interpolation without imputation (Table S1)."
    )
    r[86] = (
        "Nuclei from both sources were mapped into the Allen Brain Cell whole-brain supercluster vocabulary using the Allen Institute's cell_type_mapper {{CIT:86:0}}. The mapper assigns nuclei by hierarchical correlation against reference cluster statistics over thirty markers per side of a node comparison, using log counts per million and bootstrap subsampling of half the markers. The shared vocabulary permits comparison of separately annotated cortical and multiregion sources. Sixteen of its 31 superclusters carry at least one nucleus in the median modelling donor. The remaining populations include cerebellar, hippocampal, subcortical and ventricular labels represented through the multiregion component. Prefrontal cortex was the only sampled region in 450 donors; population-absence masks retain the observed coverage."
    )
    r[90] = (
        "Figure 1A uses existing provider UMAP coordinates, grouping native labels into eight broad display classes. ROSMAP's overview uses its 111-donor multiregion resource; SEA-AD uses the provider's global embedding across ten regions; PsychAD coordinates are restricted to the 762-donor Mount Sinai input sample. Equally spaced source-row subsets display 60,000 nuclei for ROSMAP and PsychAD and 6,000 per SEA-AD region. PsychAD's display retains at least one existing nucleus from each input donor. Provider coordinate spaces remain separate. Atlas-based glass brains approximate the sampled anatomy with bilateral parcel proxies; ROSMAP frontal pole and its separate DLPFC source use different frontal proxies, while SEA-AD medial and lateral entorhinal sites share the available entorhinal parcel. Exact source mappings, mesh and display records accompany the figure code."
    )
    r[97] = original[97].replace(
        "For the four pathology-adjusted target variants",
        "For pathology-adjusted brain level and historical-rate variants",
    )
    r[103] = (
        "Checkpoint selection differed by analysis. Scoring-fold selection chose the epoch with highest R² on the scored donors. Nested evaluation selected the epoch on an inner split of the outer training donors, then scored the untouched outer fold. The primary nested estimate pooled two technical runs' out-of-fold predictions; fold-paired comparisons averaged each run's five fold estimates. Cellular interrogation and directly trained historical-decline evaluation used scoring-fold-selected checkpoints. Neural blood arm/control correlations used validation of the live weights at training completion, with scored-fold R² monitored for stopping and checkpointing. Accuracy quantities and benchmark configurations retain their own selection and aggregation definitions (Tables S5 and S6)."
    )
    r[104] = (
        "The pooled nested estimate used 1,032 out-of-fold rows, comprising one prediction per technical run for each of the same 516 donors. The matched nested encoder-increment comparison averaged the two technical runs within each fold and compared those five means with the five foundation-model fold values. Paired statistical comparisons used these five fold summaries. Donors remained the biological units."
    )
    r[109] = (
        "External brain evaluation used ten cortical and hippocampal SEA-AD regions from overlapping donors {{CIT:109:0}}. The molecular-input union contained 84 donors, 51 women and 33 men, with median age at death 90 years and education 16 years. Eighty-one donors had a finite harmonized cognitive endpoint; this union comprised 49 women and 32 men with median age 91 years. Region-specific scoring samples contained 31–81 donors. The transported cognitive composite was the unadjusted last-valid four-domain z-mean defined on the widest SEA-AD donor set. Models trained on ROSMAP were applied unchanged, with rank agreement evaluated by Spearman correlation. SEA-AD nuclei used the same reference taxonomy, mapping configuration and fixed gene-panel order as ROSMAP. Re-running the mapper over twenty thousand ROSMAP nuclei reproduced 0.99485 of assignments. The panel preceded normalize-total and log transformation, so per-nucleus normalization used its panel sum. All panel genes were present in all ten regions. Input counts, native clinical/pathology category distributions and regional overlaps are specified in Tables S1 and S3."
    )
    r[110] = (
        "Five ROSMAP-trained full-composite models were evaluated separately in each SEA-AD region, retaining each model's prediction vector, donor order and cognitive target. Each regional set of five evaluations reused the same scoring donors; regional estimates remained separate because donor samples overlap. Spearman correlations assessed rank agreement and R² assessed calibration on the external cognitive scale (Fig. 3A; Table S3). Source anatomical slots and real donor communication inputs were retained; frontoinsular and primary visual inputs used the provider's prefrontal-slot fallback. A separate foundation-component control reassigned ROSMAP cognitive scores before fitting and transport."
    )
    r[111] = (
        "PsychAD's Mount Sinai collection supplied DLPFC expression for 762 transport donors without ROSMAP overlap, including 455 women and 307 men. Median age at death was 85 years; its upper quartile fell in the source's censored 90+ category, which remained censored in demographic summaries. Education was unavailable for all 762 donors. The source Tier1 diagnostic vocabulary included AD, other neurological and psychiatric disorders and controls, with 124 unavailable labels; clinical dementia rating was available in the full transport sample. Nuclei used the shared reference taxonomy and fixed brain panel before normalization. The reported target-matched foundation-component evaluation used fold-0 top-2000 expression features, dropping unavailable selected columns from both labelled training context and scoring inputs. Its raw outcome was the seven-level clinical dementia rating oriented toward better cognition; its residual outcome adjusted rating for native Braak stage and CERAD score, using the corresponding pathology-adjusted ROSMAP context. The control reassigned ROSMAP training targets over 200 refits (Table S1)."
    )
    r[112] = (
        "Historical cognitive-level comparisons used separate predictions from the raw-cognition tissue model, averaging each donor's two nested out-of-fold runs. An observed visit was selected within each of eight lag bins. Correlations were computed within folds and combined by Fisher transformation. Endpoint-adjusted comparisons residualized prediction and earlier cognition against an intercept and cognition at death within each fold, then correlated residuals with positive standard deviations. Each bin retained its scoring count; deepest-bin partial comparisons had fewer eligible folds. Sensitivities held donor sets fixed over available lag intersections. Earlier cognitive residuals used pathology measured at death, with fixed high/low thirds of that burden; strata below fifteen donors retained counts without a reported correlation. Figure 6C uses actual bin medians and the corresponding within-fold Fisher intervals."
    )
    r[113] = (
        "The directly trained historical-decline model used 468 donors with cognitive slopes over at least three dated assessments, preserving each retained donor's original fold. Slopes were residualized on the same fifteen-column pathology design used for cognitive level. The architecture was trained separately on this rate target. Seeds 42 and 21 were scored from checkpoints selected by scored-fold R². Figure 6A uses the seed-42 per-donor target and predictions exported by Lightning validation in bf16-mixed precision. Figure 6B summarizes both runs' five fold estimates from full-precision model evaluation with the cached nucleus branch. Both paths use the same fixed-order, 24-donor fold batching and precomputed nucleus inputs; their evaluation quantities are retained separately. Mean R² averages ten fold–run values, and Spearman correlations are averaged on the Fisher-z scale. The twenty-draw retraining null is specific to seed 42 and its own accuracy quantity; it is retained separately from the two-run aggregate (Table S7)."
    )
    r[115] = (
        "Prediction-time expression zeroing sets one population's pooled and regional mean-expression rows to zero, retaining fitted weights and scoring the same donors. For cell type c, the cost is the reduction in R² after that intervention,"
    )
    r[117] = (
        "Positive costs indicate lower accuracy after zeroing. Individual nuclei, the population-presence mask, communication edges, pathology and donor inputs retain their observed values. The perturbation quantifies model dependence on the changed mean-expression inputs."
    )
    r[118] = (
        "The encoder intervention recomputed its output after expression zeroing and added the fixed foundation prediction, scored against raw cognition. Five technical runs shared the frozen donor folds; Figure 2A uses identically styled run observations with their mean, while seed identities remain in the software manifest. Donor-resampling analyses assessed ordering variability separately (Tables S8 and S9)."
    )
    r[120] = (
        "The donor-attention head uses the scoring batch's context. In the source-restricted comparison, the focal population was zeroed only in the 405 DLPFC-resource-only donors, and both intervention scopes were scored on those same donors using raw-cognition composite R² with the foundation prediction fixed."
    )
    r[122] = (
        "Marker comparisons retained donors with at least one nucleus assigned to the focal population. Its pseudobulk expression was ranked against all present populations in that donor. Rank was one plus the number of populations with strictly greater expression, allowing tied maxima. We reported median rank and the fraction at rank one; reference population/marker comparisons used the same procedure. Native-partition comparisons selected the first row attaining a positive maximum. The winning-label fraction was divided by the mean equal-choice chance, calculated as the reciprocal of each donor's number of present rows. Partitions retained their own donors and carrying populations. A SEA-AD-subclass recode combined ROSMAP shared rows by their modal SEA-AD subclasses. Figure 3B displays within-donor leading fractions for five markers across ten regions; eligibility concerns the focal input population and differs from cognitive-scoring counts. Figure 3C displays donor-level SST and NOS1 mean log expression, coloured by NPY on shared scales across the three ROSMAP input-source groups, retaining zeros. These population-average profiles preserve their donor units."
    )
    r[138] = original[138].replace(
        "The stored values were combined", "The method p-values were combined"
    )
    r[141] = (
        "Figure 2B retains SHISA6, HES4 and GRM8 across the seven neuronal populations supported by the mixed-method comparison. Mean-model interaction coefficients and HC3 intervals are multiplied by each gene's sample expression SD (ddof = 1) across all 516 fitted donors, including population-absence entries; symbols identify that method's global Storey q. Figure 2C displays SHISA6/MGE and GRM8/CGE slope differences as the original interaction coefficient multiplied by expression minus its observed median. Its pointwise interval multiplies the original coefficient limits by the same offset and orders the resulting endpoints; expression ranges and rugs use the actual donor inputs. Figure 2D displays HES4's signed standardized residual-product association, equal to the residual-product mean divided by its SD, or signed T divided by the square root of fitted n. This is the original partial-association effect quantity. Figure S1 retains the four original method-specific q-values and the separate rank-aggregation consensus for all twenty-one focal gene–population pairs. Missing original method values remain unavailable, and Table S2 retains all original estimates, intervals and method coverage."
    )
    r[142] = (
        "SEA-AD gene interactions used its harmonized last-visit cognitive composite after whole-cohort co-pathology adjustment. Models regressed that outcome on mapped pseudobulk expression, the global-pathology-mirroring composite and their product, with HC3 covariance. Adjustment included overall AD neuropathologic change, cerebral amyloid angiopathy, Lewy body burden, gross and screening microinfarcts, atherosclerosis, arteriolosclerosis and limbic-predominant age-related TDP-43 encephalopathy, retaining source ordinal encodings and missingness indicators. Signs were compared with fixed ROSMAP signs from raw-composite models. Concordance was the fraction of evaluable signs agreeing minus the median from pathology-stratified permutations; corresponding finite permutation controls supplied p-values. The focal comparison in Figure S2 retains separately standardized expression, pathology and cognition in ROSMAP, DFC, MTG and MEC. Its point estimates are the original interaction coefficients with bars spanning one HC3 standard error; regional donor samples overlap."
    )
    r[144] = (
        "Standalone assay predictors estimated pathology-adjusted cognitive level using modelling-cohort donors carrying each assay, then scored assay donors outside that cohort. Every panel retained its own fitting, preprocessing and scoring sample. The neural assay-input application used a separate 272-donor sample, target and conditioning design, described under Blood and brain-protein inputs to prediction models."
    )
    r[146] = (
        original[146]
        .replace("348 carry at least one", "348 carried at least one")
        .replace(
            "and every association was fitted on the donors carrying that assay, with the sample size stated beside each figure and no imputation across assays",
            "with 346 carrying analyzable model inputs. Each association used donors carrying that assay and its stated fitting/scoring set",
        )
    )
    r[151] = (
        original[151]
        .replace("For Figure 5,", "For Figure 5C,D,")
        .replace("The raw scatter", "The donor scatter")
    )
    r[152] = (
        original[152]
        .replace("Figure 5A includes", "Figure 5C includes")
        .replace("rosters", "donor sets")
    )
    r[153] = original[153].replace(
        "pooled cached brain expression inputs", "pooled brain expression inputs"
    )
    r[155] = (
        "Paired RNA comparisons calculated all monocyte-donor × brain-donor correlations on the adjusted shared-gene profiles. Each donor's advantage was its same-person correlation minus its mean correlation with the other 135 brain donors. Figure 5B shows the empirical distribution of these 136 advantages alongside the oligodendrocyte–microglia reference, using the same pooled brain input construction, donors, adjustment and 1,633 genes. Figure 5A retains the mean gaps for all 31 populations and both the microglia-expressed and complete shared-gene sets. Source-component composition of the paired donors is specified above (Fig. S4)."
    )
    r[157] = (
        original[157]
        .replace("roster", "donor set")
        .replace(
            "stored within-fold Fisher intervals (Fig. 6D)",
            "within-fold Fisher intervals",
        )
    )
    r[158] = original[158].replace("(Fig. 6E)", "(Fig. 6E)")
    r[159] = (
        original[159]
        .replace(
            "Figure 6C compares stored full-roster results",
            "Figure 6D compares full-sample results",
        )
        .replace("Each roster", "Each donor set")
        .replace("stored 95% interval", "95% interval")
        .replace("each roster", "each donor set")
    )
    r[164] = (
        original[164]
        .replace(
            "a frozen pathology-adjusted cognitive-level target from the model cache",
            "the fixed pathology-adjusted cognitive-level target",
        )
        .replace("slope roster", "slope donor set")
    )
    r[166] = (
        original[166]
        .replace(
            "Its checkpoint was selected by validation R2 on the scored fold, with the same selection rule for the outcome-permuted arm.",
            "Scored-fold R² was monitored for stopping and checkpointing. The reported arm and outcome-permuted-control correlations were validation metrics from the live model weights at training completion, using the same validation procedure for both arms.",
        )
        .replace("The five blood platforms", "The five circulating-assay platforms")
        .replace(
            "A second residual arm",
            "Figure 4B summarizes raw-cognition prediction and its joint-input label-shuffled comparison. A second residual arm",
        )
    )
    r[169] = original[169].replace(
        "Figure S5's routing summaries", "Platform-allocation summaries in Figure S5"
    )
    r[171] = original[171].replace("stored intervals", "intervals")
    r[179] = (
        "Training and resampling routines use specified seeds; fold assignments, gene panels and population sets are read from files. Each analysis defines technical-run replication and donor resampling. Graphics-card reductions can be numerically nondeterministic. Robust rank aggregation, the Cauchy combination test and Storey q-values are implemented against their published definitions; other statistics use the libraries specified above."
    )
    r[194] = (
        "Supplementary Table 1 | Discovery and independent-cohort characteristics. ROSMAP summaries use the 516 modelling donors; SEA-AD separately reports the 84-donor molecular-input and 81-donor finite-endpoint unions; PsychAD uses the 762-donor Mount Sinai transport sample. Native demographic, clinical and pathology categories and their missingness are retained. Regional samples overlap. PsychAD's oldest-age category remains censored at 90+, and education is unavailable. RNA-input and sampled nucleus counts retain their stated cohort/resource scope. Broad discovery-assay coverage is distinguished from each analysis's fitting and scoring sample."
    )
    r[196] = (
        original[196]
        .replace(
            "fifty stored full-composite predictions",
            "fifty full-composite regional evaluations",
        )
        .replace(
            "Source paths and exact prediction hashes identify the recorded evaluations.",
            "Prediction sources and model identities accompany the table.",
        )
    )
    r[198] = original[198].replace("recorded fold coverage", "fold coverage")
    r[199] = original[199].replace(
        "Six tissue-prediction accuracy quantities",
        "Tissue-prediction accuracy and selection protocols",
    )
    r[200] = (
        original[200]
        .replace("stored", "reported")
        .replace("recorded accuracy", "accuracy")
        .replace(
            "direct historical-slope row", "directly trained historical-decline row"
        )
    )
    return r


def insertions():
    return [
        {
            "key": "opening_independent_cohorts",
            "after": 27,
            "template": 27,
            "order": 1,
            "text": "Independent brain collections supplied complementary anatomical and clinical contexts. SEA-AD contributed ten regions from 84 donors, including 81 with an eligible cognitive endpoint; regional scoring samples contained 31–81 donors {{CIT:22:2}}. PsychAD supplied DLPFC expression and clinical dementia ratings for 762 Mount Sinai donors. Median age was 90 years in the SEA-AD input sample and 85 years in PsychAD. The cohort table reports clinical measures, sex, pathology and regional overlap for each donor set (Fig. 1A; Table S1; Methods, External cohort and longitudinal tissue analyses).",
        },
        {
            "key": "opening_antemortem_assays",
            "after": 27,
            "template": 27,
            "order": 2,
            "text": "ROSMAP also supplied monocyte RNA, plasma proteins, serum metabolites, serum lipids and serum oxylipins collected during life. At least one assay was available in 348 discovery donors, and 346 had analyzable blood inputs. Assay-specific samples supported alternative molecular-input modelling, paired brain–blood comparisons and scoring in ROSMAP donors outside the tissue-modelling sample (Fig. 1B; Table S1; Methods, Molecular assays and cross-tissue comparisons).",
        },
        {
            "key": "opening_framework_function",
            "after": 27,
            "template": 27,
            "order": 3,
            "text": "ResDec-MHE integrates a pretrained tabular foundation predictor with learned molecular summaries to predict cognition and interrogate the information contributing to those predictions. Brain, blood and combined-input applications retain their own molecular inputs and cognitive targets. The primary tissue model predicted the global cognitive composite nearest death, achieving pooled R² 0.4266 when scoring donors were withheld from fitting and training-epoch selection. The matched nested fold comparison gave mean R² increment 0.0026 over the foundation predictor, with paired p 0.8017. Subsequent analyses examined population expression dependence, measured gene relationships with pathology and cognition, and molecular correspondence between brain and blood (Fig. 1C,D; Methods, Tissue prediction and statistical evaluation).",
        },
        {
            "key": "paired_rna_donor_variation",
            "after": 54,
            "template": 54,
            "order": 1,
            "text": "Donor-level distributions established the scale and variation of the paired RNA relationship. The monocyte–microglia advantage was smaller than the oligodendrocyte–microglia brain-input reference, whose mean advantage was 0.1959 (Fig. 5B). These paired measurements identify a distributed peripheral–central expression component with substantial between-person overlap; the independent units are donors.",
        },
        {
            "key": "rna_transcript_display",
            "after": 155,
            "template": 155,
            "order": 1,
            "text": "Figure S4 retains the full adjusted pairing matrix in its original donor order and the sixteen transcripts with the largest absolute contributions to the Pearson matching advantage. Adjusted monocyte and microglial donor rows were centered across genes and divided by their Euclidean norms. Each transcript's term was the mean product of its monocyte entry and its same-donor microglial entry minus the mean of the other 135 microglial entries. The sum over all 1,633 transcripts equals the mean paired-profile advantage. Displayed terms retain their signs and are expressed as percentages of that total; the full contribution table accompanies the figure data.",
        },
        {
            "key": "figure1_molecular_input_displays",
            "after": 90,
            "template": 90,
            "order": 1,
            "text": "Figure 1B uses actual ROSMAP model-input examples. The population-average and nucleus matrices retain the same thirty-two genes selected by input variance without cognitive or pathology outcomes, with fifteen present population rows and twenty-four astrocyte nuclei. Population means use all available nuclei within a population. Both matrices retain normalized log expression on a shared sequential bilbao scale. Blood displays use sixteen donors with complete five-platform inputs from the fold-0 feature cache and ten varying columns per platform. Each displayed feature is standardized across these donors with population SD (ddof = 0), without clipping, for visualization only. Their zero-centred purple–orange scale differs from the brain-expression scale; the examples use separate brain and blood donors. C's model summaries and D's output plots are schematic formats with no study estimates.",
        },
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions-manifest", type=Path)
    parser.add_argument("--allow-pending-captions", action="store_true")
    args = parser.parse_args()
    master = ROOT / "docs/manuscript/manuscript.docx"
    if sha(master) != BASELINE:
        raise SystemExit("Incoming master changed; re-anchor current author document.")
    WORK.mkdir(parents=True, exist_ok=True)
    doc = Docx(master)
    original = {}
    anchors = []
    controls = []
    for i, node in enumerate(doc.paras):
        raw = _text(node)
        value = raw
        for j, control in enumerate(node.iter(W + "sdt")):
            if control.find(W + "sdtPr/" + W + "citation") is not None:
                token = f"{{{{CIT:{i}:{j}}}}}"
                shown = _text(control)
                value = value.replace(shown, token, 1)
                controls.append({"token": token, "paragraph": i, "shown": shown})
        sty = node.find(W + "pPr/" + W + "pStyle")
        original[i] = value
        anchors.append(
            {
                "paragraph": i,
                "text": raw,
                "tokenized_text": value,
                "text_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "style": sty.get(W + "val") if sty is not None else "",
                "has_math": bool(node.xpath(".//m:oMath", namespaces=node.nsmap)),
                "has_hyperlink": bool(list(node.iter(W + "hyperlink"))),
            }
        )
    r = compose(original)
    ins = insertions()
    deletions = [68]
    moves = [
        {"paragraph": 189, "after": 186},
        {"paragraph": 190, "after": 189},
        {"paragraph": 201, "after": 194},
        {"paragraph": 200, "after": 197},
    ]
    # P68 is the previous clinical-discrimination paragraph, now accurately in P67.
    caption_inputs = {
        1: ROOT / ".scratchpad/framework_reframing_20261006/root/figure1/caption.txt"
    }
    if args.captions_manifest:
        manifest = json.loads(args.captions_manifest.read_text())
        for key, path in manifest["main_caption_paths"].items():
            caption_inputs[int(key)] = ROOT / path
        for key, path in manifest.get("supplementary_caption_paths", {}).items():
            r[int(key)] = (ROOT / path).read_text().strip()
    caption_overrides = {}
    pending = []
    for fig, anchor in CAPTION_ANCHORS.items():
        path = caption_inputs.get(fig)
        if path and path.exists():
            raw_caption = path.read_text().strip()
            revised_caption = raw_caption
            if fig == 1:
                revised_caption = revised_caption.replace(
                    "existing provider UMAPs", "provider cell embeddings (UMAPs)"
                )
            if fig == 5:
                revised_caption = revised_caption.replace(
                    "same cached pooled brain inputs", "same pooled brain inputs"
                ).replace(
                    "its stored cognitive correlation",
                    "its protein–cognitive correlation",
                )
            if fig == 6:
                revised_caption = (
                    revised_caption.replace(
                        "Ten original fold/run readings from the matched two-run re-inference",
                        "Fold-level accuracy estimates from two technical runs",
                    )
                    .replace(
                        "A's one-run donor evaluation and B's matched two-run evaluation use separate inference outputs.",
                        "A uses mixed-precision donor-level evaluation; B uses two full-precision scoring runs.",
                    )
                    .replace(
                        "Bars retain stored within-fold Fisher 95% intervals",
                        "Bars show within-fold Fisher 95% intervals",
                    )
                    .replace(
                        "Their rosters/windows differ",
                        "Their donor sets and visit windows differ",
                    )
                )
            r[anchor] = revised_caption
            if revised_caption != raw_caption:
                caption_overrides[str(anchor)] = {
                    "source_path": str(path.relative_to(ROOT)),
                    "source_sha256": sha(path),
                    "source_text": raw_caption,
                    "proposed_text": revised_caption,
                    "reason": "Reader-facing wording and exact evaluation scope; source measurements and encodings unchanged.",
                }
        else:
            pending.append(fig)
    if pending and not args.allow_pending_captions:
        raise SystemExit("Final source-bound captions required: " + str(pending))
    for caption_anchor in [188]:
        if caption_anchor in r:
            r[caption_anchor] = (
                r[caption_anchor]
                .replace("Bands are null spread rather than confidence intervals. ", "")
                .replace(
                    "same cached pooled brain expression inputs",
                    "same pooled brain expression inputs",
                )
                .replace(
                    "These are descriptive contributions, with no gene-wise test.",
                    "Transcript contributions are descriptive.",
                )
            )
    # Semantic table-family tokens preserve scientific identity before root numbering.
    r = {i: table_tokens(t.strip()) for i, t in r.items()}
    for entry in ins:
        entry["text"] = table_tokens(entry["text"])
    for i, t in original.items():
        new = table_tokens(t)
        if new != t and i not in r:
            r[i] = new
    # Plural callouts are converted explicitly; order follows their actual mention.
    for i, t in r.items():
        r[i] = (
            t.replace(
                "Tables S5 and S6",
                "{{TABLE:tissue_benchmarks}} and {{TABLE:tissue_accuracy}}",
            )
            .replace(
                "Tables S1 and S3",
                "{{TABLE:cohort_characteristics}} and {{TABLE:annotation_purity}}",
            )
            .replace(
                "Tables S8 and S9",
                "{{TABLE:expression_zeroing}} and {{TABLE:software_seeds}}",
            )
        )
    r = {i: t for i, t in r.items() if t != original[i]}
    virtual = []
    paragraph_order = list(original)
    for entry in moves:
        paragraph_order.remove(entry["paragraph"])
        paragraph_order.insert(
            paragraph_order.index(entry["after"]) + 1, entry["paragraph"]
        )
    for i in paragraph_order:
        text = original[i]
        if i in deletions:
            continue
        virtual.append({"key": str(i), "baseline_paragraph": i, "text": r.get(i, text)})
        for entry in sorted(
            [x for x in ins if x["after"] == i], key=lambda x: x["order"]
        ):
            virtual.append({"key": entry["key"], "after": i, "text": entry["text"]})
    before = Counter(c["token"] for c in controls)
    after = Counter(
        re.findall(r"\{\{CIT:\d+:\d+\}\}", "\n".join(x["text"] for x in virtual))
    )
    if before != after:
        raise SystemExit(
            f"Native citation discrepancy: missing{before - after}, repeated{after - before}"
        )
    for a in anchors:
        if a["paragraph"] in r and (a["has_math"] or a["has_hyperlink"]):
            raise SystemExit(
                "Span-aware native operation required at " + str(a["paragraph"])
            )
    discussion = [v for v in virtual if v.get("baseline_paragraph") in range(72, 78)]
    assert len(discussion) == 6 and len(controls) == 50
    methods_h2 = [
        a["paragraph"]
        for a in anchors
        if a["style"] == "Heading2" and 78 < a["paragraph"] < 180
    ]
    assert methods_h2 == [79, 96, 108, 114, 130, 143, 156, 165, 173]
    for i in [24, 35, 45, 52, 58, 70, 182, 184, 186, 188, 190, 192]:
        if i in CAPTION_ANCHORS.values() and i in [CAPTION_ANCHORS[x] for x in pending]:
            continue
        if len(r.get(i, original[i]).split()) > 260:
            raise SystemExit("Caption exceeds260 at" + str(i))
    spec = {
        "schema": "framework_editorial_spec_v1",
        "date": "2026-10-06",
        "status": "PROVISIONAL_CAPTIONS_PENDING"
        if pending
        else "SOURCE_BOUND_FULL_SPEC",
        "baseline_sha256": BASELINE,
        "master_write": False,
        "title_decision": "Retain approved current title exactly",
        "revisions": {str(i): t for i, t in sorted(r.items())},
        "insertions": ins,
        "moves": moves,
        "deletions": deletions,
        "deletion_reasons": {
            "68": "Original clinical-discrimination content is source-preservingly reconstructed in67; retaining68 would duplicate it."
        },
        "new_citations": [],
        "citation_movements": [
            {
                "token": c["token"],
                "from": c["paragraph"],
                "to": next(v["key"] for v in virtual if c["token"] in v["text"]),
            }
            for c in controls
            if next(v["key"] for v in virtual if c["token"] in v["text"])
            != str(c["paragraph"])
        ],
        "native_preservation": {
            "frontmatter_exact": list(range(1, 13)),
            "title_exact": True,
            "citation_controls_exact_once": 50,
            "omml_paragraphs_exact": [83, 93, 98, 116, 125, 132, 134, 136],
            "hyperlink_nodes_exact": True,
            "existing_bibliography_source_objects_exact": True,
            "caption_first_line_indent": 0,
            "discussion_paragraphs": 6,
            "methods_h2": methods_h2,
            "methods_h3": 0,
        },
        "caption_inputs": {
            str(CAPTION_ANCHORS[f]): {
                "path": str(p.relative_to(ROOT)),
                "sha256": sha(p),
                "words": len(r[CAPTION_ANCHORS[f]].split()),
            }
            for f, p in caption_inputs.items()
            if p.exists()
        },
        "supplementary_caption_inputs": {
            key: {
                "path": path,
                "sha256": sha(ROOT / path),
                "source_text": (ROOT / path).read_text().strip(),
                "proposed_caption_sha256": hashlib.sha256(
                    r[int(key)].encode()
                ).hexdigest(),
                "words_before_display_resolution": len(r[int(key)].split()),
            }
            for key, path in (
                manifest.get("supplementary_caption_paths", {})
                if args.captions_manifest
                else {}
            ).items()
        },
        "pending_caption_figures": pending,
        "caption_editorial_overrides": caption_overrides,
        "figure_anchors": {
            str(f): {
                "image_paragraph": IMAGE_ANCHORS[f],
                "caption_paragraph": CAPTION_ANCHORS[f],
            }
            for f in range(1, 7)
        },
        "table_families": TABLES,
        "supplementary_families": SUPFIG_FAMILIES,
        "supplementary_family_ids": SUPFIG_IDS,
        "supplementary_family_to_display": {
            "gene_evidence": 1,
            "annotation_context": 2,
            "attribution_controls": 3,
            "input_controls": 4,
            "myeloid_sensitivity": 5,
            "clinical_references": 6,
        },
        "table_caption_anchors": {
            family: 194 + number - 1 for number, family in TABLES.items()
        },
        "virtual_order": [v["key"] for v in virtual],
        "resolved_caption_label_policy": "Root uses full SupplementaryFigure/Table labels in caption paragraphs; body callouts use context-appropriate short/full labels after semantic family resolution.",
        "apply_instructions": [
            "Capture all50existingnativecitationSDTs before any paragraph edit; each currenttoken is used exactly once.",
            "Apply insertions sharing an original anchor in increasing explicit order by chaining new nodes, or iterate each anchor group inreverse order with addnext. A simple forward addnext loop reverses the opening paragraphs.",
            "Root resolves semantic TABLEfamily tokens consistently in body, captions, workbook display labels and provenance, from first mention.",
            "Use incomingd6paragraph objects; insertions do not change original object references.",
            "Leave nativeequations, hyperlinks, bibliography, source objects and authorfrontmatter exact.",
            "Do not flatten protected native paragraphs or restore obsolete notes/images/captions.",
            "Set allfigure/tablecaptionfirst-lineindents tozero; preserve authorscurrent paragraph styles elsewhere.",
            "Root validates newnumeric source/occurrencebindings, finalcaptions/images and nine tablefamilies before nativeapply.",
        ],
        "source_pins": {
            "proposal": {
                "path": "docs/plans/2026-10-06-framework-led-manuscript-reframing-proposal.md",
                "sha256": sha(
                    ROOT
                    / "docs/plans/2026-10-06-framework-led-manuscript-reframing-proposal.md"
                ),
            },
            "cohort_demographics": {
                "path": "docs/manuscript/framework_cohort_demographics.json",
                "sha256": sha(
                    ROOT / "docs/manuscript/framework_cohort_demographics.json"
                ),
            },
            "decline_summary": {
                "path": "outputs/canonical/decline_arm_two_seed_score.json",
                "sha256": sha(
                    ROOT / "outputs/canonical/decline_arm_two_seed_score.json"
                ),
            },
        },
        "unselected_display_families": [
            "21-donorcomplete-bintrajectorymainpanel",
            "136×136RNApairmatrixmainpanel",
            "RNAtranscriptdecompositionmainpanel relocated to retainedmyeloidsensitivity supplement",
            "rawfoundation-versus-fullperformancepanels",
        ],
        "scientific_execution": False,
    }
    dump(WORK / "spec.json", spec)
    dump(WORK / "incoming_anchors.json", anchors)
    dump(WORK / "incoming_citation_controls.json", controls)
    dump(WORK / "virtual_paragraphs.json", virtual)
    (WORK / "full_virtual_candidate.txt").write_text(
        "\n\n".join(v["text"] for v in virtual) + "\n"
    )
    (WORK / "full_virtual_candidate.md").write_text(
        "\n\n".join(
            "<!-- currentanchor " + v["key"] + " -->\n" + v["text"] for v in virtual
        )
        + "\n"
    )
    (WORK / "proposed_replacements.md").write_text(
        "\n\n".join(
            "### Currentparagraph " + str(i) + "\n\n" + t for i, t in sorted(r.items())
        )
        + "\n"
    )
    families = []
    for v in virtual:
        for family in re.findall(r"\{\{TABLE:([^}]+)\}\}", v["text"]):
            if family not in families:
                families.append(family)
    dump(
        WORK / "semantic_callout_map.json",
        {
            "table_family_first_mentions": families,
            "supplementary_family_first_mentions": list(
                dict.fromkeys(
                    f
                    for v in virtual
                    for f in re.findall(r"\{\{SUPFIG:([^}]+)\}\}", v["text"])
                )
            ),
            "supplementary_family_ids": SUPFIG_IDS,
            "supplementary_family_to_display": spec["supplementary_family_to_display"],
            "proposed_family_to_display": {f: k + 1 for k, f in enumerate(families)},
            "main_figure_anchors": spec["figure_anchors"],
            "methods_headings": {str(i): original[i] for i in methods_h2},
            "current_native_citation_movements": spec["citation_movements"],
        },
    )
    print(
        json.dumps(
            {
                "spec": str(WORK / "spec.json"),
                "replacements": len(r),
                "insertions": len(ins),
                "citation_controls": len(controls),
                "pending_captions": pending,
                "table_first_mentions": families,
            }
        )
    )


if __name__ == "__main__":
    main()
