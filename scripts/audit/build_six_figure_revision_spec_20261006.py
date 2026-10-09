"""Build a citation-aware six-figure editorial specification; never write Word.

This is artifact composition only. It reads the approved baseline, source-bound
caption contracts and the writing-standard register. It runs no scientific fit,
prediction, permutation or test. Root owns native apply and source validation.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, W, _text

WORK = ROOT / ".scratchpad/six_figure_revision_20261006/manuscript_spec"
REPORT = ROOT / "docs/results/2026-10-06-six-figure-manuscript-editorial-review.md"
BASELINE = "1f41a4c6cd4c7e6ed801a441a6731c7f46ce1cfa54a3b039ac008e03b3b97d70"
F235 = ROOT / ".scratchpad/six_figure_revision_20261006/figures_f2_f3_f5"
F46 = ROOT / ".scratchpad/six_figure_revision_20261006/figures_f4_f6"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def compose_revisions(original: dict[int, str]) -> dict[int, str]:
    r: dict[int, str] = {}
    r[14] = (
        "Cognition varies among people carrying Alzheimer's disease pathology. We investigated which neuronal "
        "expression profiles relate to this variation and which brain molecular information is represented in "
        "blood collected during life. In 516 donors of the Religious Orders Study and Rush Memory and Aging "
        "Project (ROSMAP), ResDec-MHE integrated population-average and individual-nucleus expression, "
        "communication features, pathology and donor data with a foundation model. Nested cognitive predictions "
        "gave pooled R² 0.4266. A sparse mapped group enriched for SST, NPY and NOS1 in the dorsolateral prefrontal "
        "input source ranked among the leading three for expression dependence in five technical runs. Seven "
        "broader neuronal populations carried gene-association evidence exceeding donor-reassignment references. "
        "SHISA6 and GRM8 expression were associated with more positive cognition–pathology slopes in medial "
        "and caudal ganglionic-eminence interneurons, respectively; HES4 expression covaried with cognition after pathology adjustment in "
        "corticothalamic and 6b neurons. Source-specific cellular mixtures and regional expression "
        "profiles in an independent brain cohort contextualized these relationships. In 136 paired donors, monocyte RNA had its strongest "
        "same-person correspondence with microglial RNA across 31 brain populations, with a mean correlation "
        "advantage of 0.0209. Serum metabolome profiles predicted ten of 67 measured brain proteins in 194–195 separately "
        "scored donors; VGF also related positively to pathology-adjusted cognition. Serum predicted this "
        "cognitive level at r 0.3897 in 194 held-out ROSMAP donors outside the tissue-modelling cohort. These findings nominate "
        "population-resolved neuronal hypotheses and selected brain "
        "molecular relationships accessible through ante-mortem assays.")
    r[16] = original[16]
    r[17] = (
        "We asked which neuronal expression profiles inform cognitive prediction, how their genes relate to "
        "pathology and cognition, and which blood measurements correspond to brain RNA, brain proteins and "
        "cognitive variation. Ageing cohorts describe cognitive resilience through regression residuals or "
        "quantile matching, applied to cognitive level or decline {{CIT:17:0}}. Interpretation depends on the "
        "outcome and pathology measurements used {{CIT:17:1}}. Here cognitive resilience denotes cognition "
        "after adjustment for measured neuropathologies.")
    r[18] = (
        "Prior cellular studies connect resilience to both population abundance and molecular state. "
        "Expression of genes associated with protective rare variants is enriched in inhibitory SST and PVALB subclusters {{CIT:18:0}}, and "
        "bulk-tissue estimates implicate PVALB-positive neuronal proportions {{CIT:18:1}}. Separating maintained "
        "cognition at high pathology from low pathology at advanced age implicates astrocytes in the former "
        "phenotype and excitatory neurons with oligodendrocyte precursors in the latter {{CIT:18:2}}. "
        "Multiregion chromatin analyses link resilience to epigenomic integrity and vulnerable excitatory "
        "populations {{CIT:18:3}}, while regulatory analyses across 687 donors identify a glial programme at "
        "comparable neuropathological burden {{CIT:18:4}}. Comparing population expression, gene relationships "
        "and pathology-defined outcomes can locate the cellular information represented by these different "
        "measurements.")
    r[19] = original[19]
    r[20] = (
        "Cell-type prediction studies have combined held-out evaluation with gene and cell attribution "
        "{{CIT:20:0}}. A predictor retaining population-average and individual-nucleus expression can be "
        "interrogated at both levels. Setting a population's expression input to zero measures the information "
        "a fitted model uses alongside its remaining inputs. Partial association, mediation and interaction "
        "procedures estimate different relationships among measured expression, pathology and cognition "
        "{{CIT:20:1}}. Their comparison separates populations influential in prediction from populations "
        "carrying observed gene relationships and identifies concrete targets for cellular investigation.")
    r[21] = (
        "Measurements collected during life provide access to selected brain molecular relationships. "
        "Ante-mortem profiles have predicted brain-derived resilience signatures {{CIT:21:0}}, and plasma "
        "markers associate with autopsy pathology {{CIT:21:1}}. A cerebrospinal-fluid model of cognitive "
        "impairment has yielded a plasma signature that partly recapitulates its synaptic-protein biomarker "
        "{{CIT:21:2}}. Paired blood and brain measurements can identify donor-linked RNA correspondence and "
        "prediction of measured brain proteins. Repeated cognitive assessments then establish the cognitive "
        "level and sampling interval to which those accessible measurements relate.")
    r[22] = (
        "We combined two Religious Orders Study and Rush Memory and Aging Project (ROSMAP) "
        "single-nucleus RNA sequencing (snRNA-seq) resources {{CIT:22:0}} in a shared "
        "cell-type vocabulary {{CIT:22:1}}, giving 516 donors with expression, cognition and neuropathology "
        "(Table S1). ResDec-MHE integrates a foundation model with learned molecular summaries. We compared "
        "its cellular expression dependence with a mixed-method gene-association consensus and examined "
        "signed gene relationships with pathology and cognition. Markers, native annotations and "
        "Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD) regional data {{CIT:22:2}} characterized "
        "source and anatomical context. SEA-AD and PsychAD's Mount Sinai brain-bank collection "
        "provided independent tissue comparisons. Paired monocyte–brain RNA and serum–brain protein measurements "
        "tested molecular correspondence, followed by assay-specific cognitive predictions and longitudinal "
        "comparisons. Brain, blood and combined-input models provided separately trained routes for these "
        "questions (Fig. 1).")
    r[26] = "Cellular expression information in cognitive prediction"
    r[27] = (
        "We modelled the global cognitive composite nearest death in 516 ROSMAP donors. ResDec-MHE combined "
        "selected expression features with learned summaries of population-average expression, individual "
        "nuclei and communication, conditioned on pathology and donor characteristics (Fig. 1B; Methods, "
        "Tissue prediction and statistical evaluation). Donors scored in the nested accuracy evaluation "
        "entered neither fitting nor training-epoch selection. Pooling two technical initializations' "
        "out-of-fold predictions gave R² 0.4266. Cellular interrogation used separately defined checkpoints "
        "selected on their scored fold. We compared the information used by these models with observed "
        "expression relationships involving pathology and cognition (Fig. 1C).")
    r[28] = "Neuronal expression relationships with pathology and cognition"
    r[29] = (
        "Setting one population's pooled and regional mean expression to zero quantified the fitted "
        "encoder's dependence on those inputs. The foundation prediction and other inputs, including "
        "individual nuclei, population presence and communication, remained available. Among the 16 "
        "populations present in the median modelling donor, five-run mean R² changes ranged from −0.00108 "
        "to 0.01512 (Fig. 2A; Methods, Cell-population expression dependence and attribution).")
    r[30] = (
        "A sparse mapped group ranked among the leading three in all five technical runs, with ranks "
        "1, 1, 2, 1 and 2, despite median sampling of two nuclei per donor. Its DLPFC input component was "
        "enriched for SST, NPY and NOS1, and native annotations classified 70.09 percent of its pooled "
        "nuclei as neuronal. We characterize its source-specific expression and composition below. Across "
        "500 donor resamples, population ordering correlated with the full-data ordering at Spearman "
        "0.5735, compared with −0.0147 after outcome shuffling.")
    r[31] = (
        "Observed gene relationships nominated a broader set of neuronal populations. Partial association "
        "after linear pathology adjustment, mediation and two pathology-by-expression interaction "
        "procedures contributed to a mixed-method consensus over the same 516 donors. Robust rank "
        "aggregation combined their statistical support, with genes counted at Storey q below 0.10 "
        "(Fig. S1; Table S2; Methods, Expression associations with pathology and cognition). Deep-layer "
        "intratelencephalic neurons carried 225 consensus genes, medial ganglionic eminence (MGE) interneurons 164, deep-layer "
        "corticothalamic and 6b neurons 137, upper-layer intratelencephalic neurons 128 and caudal ganglionic eminence (CGE) interneurons "
        "67. Counts correlated with median nuclei per donor at Spearman 0.7314 across the 16 present "
        "populations.")
    r[32] = (
        "Seven neuronal populations exceeded their own donor-reassignment references on both gene-count "
        "and tenth-smallest-p summaries: CGE and MGE interneurons, LAMP5-LHX6 and Chandelier cells, "
        "deep-layer corticothalamic and 6b, deep-layer intratelencephalic, deep-layer near-projecting and "
        "upper-layer intratelencephalic neurons. Reassignment retained complete "
        "expression profiles, population-absence values and sampling-depth distributions while breaking "
        "alignment with the clinical table; all four methods and their gene eligibility were recomputed. "
        "Median nuclei ranged from 36 to 1,037 among the seven, overlapping astrocytes at 519 and "
        "oligodendrocytes at 540. The smallest gene-level rank-aggregation p was 3.65 × 10−7 in "
        "corticothalamic and 6b neurons (Methods, Expression associations with pathology and cognition).")
    r[33] = (
        "Signed estimates identified distinct gene–population relationships. SHISA6 in MGE interneurons "
        "and HES4 in corticothalamic and 6b neurons had consensus q 0.0243 and 0.0212. Greater SHISA6 "
        "expression accompanied a more positive cognition–pathology slope in the mean model, with "
        "product-term coefficient 0.6431 and 95% heteroskedasticity-robust interval [0.2290, 1.0572]. GRM8 in CGE interneurons "
        "had coefficient 1.5399 [0.6756, 2.4042] and mean-method q 0.0279. HES4's strongest constituent "
        "evidence was positive covariation with cognition after separate linear pathology adjustment, "
        "with residual-product statistic T 4.6339. Figure 2B compares the mean interaction for these "
        "three genes across all seven supported neuronal populations, rescaled to one population-specific "
        "expression SD. The raw donor observations show the pathology and cognitive range underlying "
        "the SHISA6/MGE and HES4/corticothalamic–6b comparisons (Fig. 2C,D). Original scales, intervals "
        "and all four procedures are retained in Table S2.")
    r[36] = "Source and regional context of cognition-related expression"
    r[37] = (
        "The sparse group's molecular profile depended on the RNA-input source. Its measured mean "
        "expression is shown for 327 DLPFC-only, 70 multiregion-only and 40 overlapping-component donors "
        "carrying the group (Fig. 3A). In DLPFC-only donors, it led population expression on SST and NPY "
        "in 82.6 percent and on NOS1 in 80.4 percent, each at median rank one. PVALB, VIP and LAMP5 "
        "leadership was 3.4, 2.8 and 6.7 percent. Multiregion-only SST leadership was 1.4 percent, an "
        "81.1-point source difference. Restricting expression perturbation and scoring to the 405 "
        "DLPFC-only dataset-component donors retained the group's leading-three ranking in all five runs.")
    r[38] = (
        "Native annotations showed that the shared label contained different cellular mixtures in the "
        "two resources: 912 assigned nuclei from DLPFC and 17,715 from the multiregion source (Fig. 3B; "
        "Fig. S2; Table S3). The donor-level marker profiles therefore characterize a mapped population "
        "whose biological composition varies by source. In SEA-AD, its modal native subclass was Sst "
        "Chodl, with 72.1 percent modal-subclass share in prefrontal cortex. The mapped group led SST "
        "expression in most carrying donors across nine regions, including 95.1 percent in superior "
        "temporal, 94.7 percent in middle temporal and 93.8 percent in prefrontal cortex. Hippocampal SST "
        "was undetected in 76.5 percent (Fig. 3C). Microglial CSF1R leadership was 97.5 percent in "
        "hippocampus, providing a marker comparison on that regional input.")
    r[39] = (
        "Population-average molecular profiles were broadly similar across ROSMAP and SEA-AD. After "
        "gene-wise centering across populations within each cohort, median regional Spearman correlations "
        "ranged from 0.74 to 0.96; the sparse SST/NPY/NOS1-enriched group gave 0.87 (Methods, "
        "Cell-population expression dependence and attribution). Expression-dependence ordering changed "
        "more substantially: mean ROSMAP–SEA-AD agreement was −0.0762, compared with 0.3415 across "
        "ROSMAP retrainings and 0.5735 under donor resampling. Related molecular profiles thus occurred "
        "alongside different population orderings in the transported predictor.")
    r[40] = (
        "Annotation resolution also changed apparent marker leadership. Under the native ROSMAP "
        "partition, SST and NPY leadership was 90.1 and 94.1 percent across 322 carrying donors. SST "
        "leadership relative to the partition's mean equal-choice chance was 64.8, compared with 11.1 "
        "under the shared taxonomy. Recoding ROSMAP shared labels by modal SEA-AD subclasses gave SST "
        "and NPY leadership of 65.0 and 68.6 percent (Methods, Cell-population "
        "expression dependence and attribution). These comparisons locate the marker-enriched "
        "component within the sampling and annotation systems used to measure it.")
    r[41] = (
        "Gene–pathology relationships varied across anatomical and cognitive contexts. We compared "
        "unpooled standardized mean-interaction estimates for SHISA6/MGE, HES4/corticothalamic–6b and "
        "GRM8/CGE in ROSMAP and the three SEA-AD regions with existing interaction fits (Fig. 3D). SHISA6 and "
        "GRM8 point estimates were negative in DFC and positive in MTG and MEC; HES4 estimates were "
        "positive in ROSMAP and all three regions. SEA-AD used its co-pathology-adjusted last-visit outcome, while "
        "ROSMAP used raw global cognition. In the full stored gene-sign comparison, agreement above "
        "region-specific permutation references was 0.1942 in MTG and 0.2026 in MEC, at p 0.0280 and "
        "0.0210 in 81 and 78 donors. DFC gave 0.2338 at p 0.1878 in 77 donors. Control-population "
        "contrasts ranged from 0.0194 to 0.0909, with smallest p 0.3377 (Methods, Expression associations "
        "with pathology and cognition).")
    r[42] = (
        "Encoder attribution provided a separate cross-cohort population comparison (Fig. S3). "
        "LAMP5-LHX6 and Chandelier cells contributed positively to population-ordering agreement in "
        "all 30 zero-reference region–method combinations, at mean margin 0.0588. Their donor-mean "
        "integrated-gradients contribution was 0.0255, positive in nine of ten regions, using unrescaled "
        "attribution magnitudes. Controls either permuted gene identities within each expression row "
        "or independently generated feature values matching each population–gene mean and variance. "
        "Both recovered each method's leading population in seven of eight readouts across the full "
        "ROSMAP roster, with other model inputs retained. Expression reference and retained model "
        "information therefore contribute to these attribution rankings (Methods, Cell-population "
        "expression dependence and attribution).")
    r[43] = (
        "Full-framework cognitive transport used five frozen ROSMAP fold models separately in each "
        "of ten SEA-AD regions, with 31–81 scored donors per region. The 50 stored model–region "
        "Spearman correlations ranged from 0.1804 to 0.5521; absolute R² values were negative "
        "on the external cognitive scale (Table S3). Regions share donors, and the five "
        "estimates within each region reuse its scoring roster. In PsychAD, transported "
        "foundation-component predictions ranked 762 Mount Sinai donors at 0.5789 against oriented "
        "clinical dementia rating and at 0.3380 against its pathology-adjusted residual (Methods, "
        "External cohort and longitudinal tissue analyses).")
    r[46] = "Donor-linked correspondence between peripheral and central RNA"
    r[47] = (
        "Paired assays allowed direct comparison of peripheral and brain molecular measurements. "
        "Serum metabolome, lipidome and oxylipin panels, plasma proteins and monocyte RNA were matched "
        "to the brain-expression cohort. Of the 516 modelling donors, 348 carried at least one raw "
        "assay and 346 carried analyzable blood inputs. Each comparison retained its own measurement "
        "and scoring roster (Table S4; Methods, Molecular assays and cross-tissue comparisons).")
    r[48] = (
        "Circulating monocyte and brain microglial RNA shared a donor-linked expression component in "
        "136 paired donors. After sex, age and measurement-depth adjustment, across-gene correlations "
        "over 1,633 shared expressed genes were higher for same-donor than different-donor pairs, with "
        "mean difference 0.0209 (Fig. 4A,B). Microglia had the largest matching difference across 31 "
        "brain populations, exceeding the population-search reference at p 0.001. Using all 1,714 "
        "shared genes retained its leading position, with difference 0.0195 (Fig. 4D; Fig. S4).")
    r[49] = (
        "The donor distributions established the scale of this correspondence. The adjusted "
        "monocyte–microglia matching advantage was smaller than the paired brain-input "
        "oligodendrocyte–microglia reference, whose mean advantage was 0.1959 (Fig. 4B). "
        "These measurements characterize a distributed peripheral–central "
        "relationship with substantial between-donor overlap.")
    r[50] = (
        "The transcript-level decomposition identified HLA-DQA2, HLA-DRB5 and HLA-DQB1 among "
        "the largest absolute contributions to the observed matching advantage (Fig. 4C).")
    r[53] = "Serum-accessible brain proteins and cognitive relationships"
    r[54] = (
        "Serum metabolome profiles predicted ten of 67 targeted brain proteins after sex adjustment and "
        "Benjamini–Hochberg correction. Fitting and scoring pools contained 250 modelling-cohort "
        "donors and 195 ROSMAP donors outside that cohort, respectively; each protein used its available measurements. The ten supported "
        "proteins used 194–195 scoring donors and included VGF, SYN1, SYT1 and SV2B (Fig. 5A; Methods, "
        "Molecular assays and cross-tissue comparisons). Across all 67 proteins, serum predictability "
        "and protein association with pathology-adjusted cognition formed a joint molecular comparison "
        "on disjoint donor rosters.")
    r[55] = (
        "VGF supplied a positive connection on both axes. The serum metabolome predicted measured brain VGF at "
        "r 0.1985 and Benjamini–Hochberg q 0.03889 in 195 ROSMAP donors outside the tissue-modelling cohort. In a separate "
        "487-donor roster, measured post-mortem VGF correlated with the original out-of-fold "
        "pathology-adjusted cognitive target at r 0.2695, rising to 0.2831 after demographic and "
        "post-mortem covariate adjustment (Fig. 5B). Network and mouse work previously nominated VGF "
        "as an AD regulator {{CIT:50:0}}. SYT12 also had positive positions on both axes, while "
        "SYN1, SYT1 and SV2B occupied different cognitive positions. The all-protein display "
        "retains positive, near-zero and negative associations (Fig. 5A).")
    r[56] = (
        "Combined-input comparisons tested how the measured assays entered cognitive prediction "
        "(Fig. S5; Methods, Blood and brain-protein inputs to prediction models). A separately "
        "trained blood encoder retained autopsy pathology and donor covariates in 272 donors with "
        "at least two assays. Its mean within-fold raw-cognition Spearman correlation was 0.3382, "
        "with excess 0.3612 [0.2540, 0.4806] over its label-shuffled arm; pathology-adjusted excess "
        "was 0.0603 [−0.0089, 0.1296]. A blood foundation predictor gave pathology-adjusted "
        "correlation 0.3111; adding the encoder changed it by −0.1189 [−0.2331, −0.0077]. "
        "Supplementary routing maps retain the run-specific assay allocation and separate "
        "population and assay marginals.")
    r[59] = "Cognitive level, sampling interval and subsequent change"
    r[60] = (
        "Standalone circulating-assay predictors related to pathology-adjusted cognitive level "
        "in ROSMAP donors outside the tissue-modelling cohort. The serum metabolome gave Pearson r 0.3897 in "
        "194 donors; lipidome gave 0.2393 in 155, oxylipins 0.1916 in 192, plasma proteins 0.1242 "
        "in 710 and monocyte RNA −0.1599 in 107 (Table S4; Methods, Molecular assays and "
        "cross-tissue comparisons). Each assay's pathology adjustment and predictor were fitted "
        "on its own modelling-cohort donors.")
    r[61] = original[61]
    r[62] = (
        "Tissue scores related to cognitive assessments obtained years before death. Twenty-one "
        "donors contributed visits in all eight historical lag bins (Fig. 6A); "
        "the full analysis used 3,975 dated visits. Raw correlations were 0.6591 three to five "
        "years before death and 0.6373 five to seven years earlier. Holding cognition at death "
        "fixed gave partial correlations from 0.1480 in the second year to 0.3067 in the third "
        "to fifth years (Fig. 6B; Methods, External cohort and longitudinal tissue analyses). "
        "These partials quantify earlier cognitive variation associated with the tissue score "
        "after accounting for its terminal prediction target.")
    r[63] = (
        "Historical relationships also varied with pathology measured at death. In its highest "
        "third, tissue predictions correlated with earlier pathology-adjusted cognition from "
        "0.5508 in the final year to 0.4414 ten to fifteen years earlier; in the lowest third, "
        "correlations declined from 0.2759 to 0.0371 across those windows. These pathology-stratified "
        "comparisons complement the full-cohort timing analysis (Methods, External cohort and "
        "longitudinal tissue analyses).")
    r[64] = (
        "Serum and tissue scores were then compared on the same historical donors. Figure 6D "
        "uses the original serum-score cohort of 253 donors, retaining the available donors "
        "in each lag bin and adjusting both score–cognition relationships for cognition at "
        "death. Both measurements carried earlier cognitive relationships, with different "
        "lag profiles and uncertainty. Matching the donor roster connects the serum and "
        "brain-derived measurements within each historical interval (Methods, Longitudinal "
        "and clinical assay comparisons).")
    r[65] = (
        "A separate serum analysis related draw-to-death interval to pathology-adjusted cognitive "
        "level in 441 donors. The standardized prediction-by-interval coefficient was −0.1198, "
        "with 95% interval [−0.2114, −0.0283] and p 0.0104. Descriptive correlations declined from "
        "0.4383 for draws a median 1.70 years before death to 0.2158 at 6.23 years. Restricting "
        "intervals to below ten years retained 426 donors and gave coefficient −0.0736 "
        "[−0.1608, 0.0136] (Fig. 6C; Methods, Longitudinal and clinical assay comparisons).")
    r[66] = (
        "Two separate serum evaluations examined cognitive change after collection. In 86 "
        "held-out donors, the level-trained score correlated with endpoint-excluded cognitive "
        "slopes at r 0.2380, with permutation p 0.0149 and Bonferroni-adjusted p 0.0448 across "
        "three assay comparisons. A distinct 175-donor roster and post-draw window gave partial "
        "r 0.1138, p 0.1394 after adjustment for cognition at draw, age, sex, education and "
        "visit count (Fig. 6E). The two estimates have different conditioning, visit windows "
        "and donor composition (Methods, Longitudinal and clinical assay comparisons).")
    r[67] = original[67]
    r[68] = original[68]
    r[72] = (
        "Population-resolved expression and paired peripheral assays identified complementary "
        "molecular relationships with cognitive variation. The sparse SST/NPY/NOS1-enriched "
        "DLPFC group consistently influenced the tissue predictor, while seven broader "
        "neuronal populations carried observed gene associations involving cognition and "
        "global AD pathology. Signed SHISA6, HES4 and GRM8 estimates gave concrete "
        "population–gene hypotheses. Source and regional comparisons located these profiles "
        "within their cellular and anatomical context. Monocyte correspondence with microglial "
        "RNA and serum prediction of selected brain proteins extended the investigation to "
        "molecular measurements obtained during life. Together, the findings connect neuronal "
        "expression hypotheses with defined peripheral–brain relationships and cognitive timing.")
    r[73] = (
        "The neuronal findings motivate complementary studies of molecular state and cellular "
        "identity. Prior ROSMAP work associated SST abundance with cognition and HES4 "
        "expression in excitatory neurons with resilience {{CIT:73:0}}; the present HES4 "
        "partial association localizes an expression hypothesis to corticothalamic and "
        "6b neurons. Intratelencephalic populations in the consensus also accord with prior "
        "resilience signatures {{CIT:73:2}}. The sparse group's SST/NPY/NOS1 profile "
        "motivates comparison with nitric-oxide-synthase neurons reported to be relatively "
        "preserved in some neocortical and hippocampal compartments {{CIT:73:1}}. SHISA6/MGE "
        "and GRM8/CGE mean interactions add receptor-function questions. Experiments in "
        "hippocampal neurons identified Shisa6 as an AMPA-receptor auxiliary protein affecting "
        "receptor localization and synaptic responses {{CIT:73:3}}, while mouse thalamocortical "
        "experiments linked mGlu8 perturbation to excitatory transmission and sensorimotor "
        "activity {{NEWCIT:Nabit2024Grm8}}. These experimental contexts suggest synaptic "
        "processes to test in the human neuronal populations carrying the expression relationships.")
    r[74] = (
        "Source and anatomical variation refine the cellular hypotheses. The sparse group's "
        "DLPFC marker enrichment and source-dependent native mixtures identify the components "
        "that cellular or spatial measurements should resolve. SST leadership across nine "
        "SEA-AD regions and agreement of centered population profiles support comparison "
        "of related molecular identities. SHISA6 and GRM8 changed sign in DFC, whereas HES4 point estimates remained "
        "positive in ROSMAP and all three regions. The three regional fits used SEA-AD's "
        "separately adjusted cognitive outcome and overlapping donors. Model reliance "
        "also changed across cohorts, and attribution leaders were recovered under "
        "gene-permuted and moment-matched inputs with other information retained. "
        "The observed gene relationships therefore provide the direct molecular hypotheses "
        "for regional follow-up, with the model readouts specifying how the fitted predictor "
        "used its available inputs.")
    r[75] = (
        "Peripheral correspondence was selective across RNA and protein measurements. "
        "Monocytes shared a donor-linked expression component most apparent in microglia; "
        "its matching advantage was modest against the paired brain-input reference. "
        "HLA transcript contributions identify components of the paired expression "
        "measurement for targeted myeloid follow-up. Serum metabolome profiles predicted "
        "selected measured brain proteins, whose cognitive associations varied across "
        "the full protein panel. VGF connected positive serum predictability with positive "
        "pathology-adjusted cognitive association on disjoint donor rosters. VGF is a "
        "neuropeptide precursor, and its overexpression partially rescued memory impairment "
        "and neuropathology in an AD mouse model {{CIT:75:0}}. The human measurements "
        "motivate identifying the serum analytes that carry its brain-abundance signal "
        "and testing whether those molecular relationships recur across people and over time.")
    r[76] = (
        "Timing determines the cognitive context of a molecular comparison. Cognitive "
        "loss accelerates near the end of life {{CIT:76:0}}, and tissue scores related "
        "to earlier cognition even after accounting for the terminal composite. Serum metabolome predictions "
        "related to attained pathology-adjusted level and showed weaker correspondence "
        "for more distant draws. The below-ten-year sensitivity had a product-term "
        "estimate closer to zero and its interval included zero. The positive endpoint-excluded "
        "and smaller covariate-adjusted serum slope associations came from different rosters and visit windows. "
        "Adding serum to cognition "
        "at collection changed level-prediction correlation by 0.0002, and adjusted "
        "slope and conversion comparisons left prospective increment unresolved. "
        "These results support molecular characterization alongside the cognitive "
        "information available when blood is collected.")
    r[77] = (
        "The cellular and peripheral findings define tractable biological tests. "
        "Spatial or single-cell studies can locate the cognition-related information "
        "within the SST/NPY/NOS1-enriched component of the mixed mapped group. "
        "Population-specific perturbations can test SHISA6 and GRM8 receptor-function "
        "hypotheses and the HES4 expression relationship under measured pathology. "
        "Regional studies can examine the conditions under which their signed "
        "relationships recur. Repeated blood and cognitive sampling linked to "
        "characterized brain tissue can determine whether the RNA and protein "
        "correspondence changes with sampling interval and adds information beyond "
        "concurrent clinical assessment.")

    # Retain scientific procedures and mathematical paragraphs. These bounded edits
    # reconstruct new displays and remove work-history phrasing, not algorithms.
    r[89] = original[89].replace("(Fig. S2).", "(Fig. 3B; Fig. S2).")
    r[90] = (
        "Figure 1 illustrates stored expression inputs from one ROSMAP donor: fifteen present "
        "population-average rows and twenty-four astrocyte nuclei on the same thirty-two genes. "
        "Genes were selected by input variance without cognitive or pathology outcomes. "
        "Population means used all available nuclei within each population; the individual-nucleus "
        "matrix retained its actual cells. Both displays use the same linear cividis expression scale. "
        "Learned-summary glyphs are schematic, with columns representing learned features.")
    r[100] = original[100].replace("The encoder combines averaged cell-type expression", "The encoder combines population-average expression")
    r[105] = original[105].replace(
        "Twenty-two established methods were run on the same donors, the same folds and the same feature tensors, as the extended benchmark comparison.",
        "Extended benchmarks compared twenty-two established methods on the same donors, frozen folds and feature tensors.")
    r[107] = (
        "The whole-pipeline null reassigned cognitive scores across donors before fifty "
        "refits, including feature selection, the tabular base and encoder. Pathology variables, "
        "population composition and communication graphs stayed fixed. An inference-only control "
        "instead reassigned outcomes with predictions fixed and is identified separately. Add-one "
        "permutation p-values use the number of draws reaching the observed statistic; fifty draws "
        "give the minimum attainable p of one in fifty-one.")
    r[109] = original[109].replace(
        "The DFC framework-scoring roster comprised 77 donors:",
        "The DFC scored roster comprised 77 donors:")
    r[109] = r[109].replace(
        ", and a permutation null over 2,000 draws of the outcome gave the p", "")
    r[110] = (
        "Transferred scores were evaluated for rank agreement and absolute calibration on each "
        "cohort's cognitive scale. Ten-region SEA-AD full-framework results retain their frozen "
        "ROSMAP fold-model identity and per-region input and scored donor counts (Table S3). "
        "Each stored value describes one transported full-composite fold model. The reported "
        "range spans the fifty model–region estimates. Region estimates remain separate "
        "because donors overlap.")
    r[111] = (
        "PsychAD's Mount Sinai brain-bank collection supplied DLPFC snRNA-seq for 762 evaluated "
        "donors without ROSMAP overlap. Primary diagnoses included AD, other neurological and "
        "psychiatric disorders, and controls; primary diagnosis was unavailable for 124. Older "
        "ages used the provider's censored oldest-age category. Nuclei were mapped with the "
        "same reference taxonomy and configuration, and mean expression used the fixed brain "
        "gene panel before normalization. The evaluated foundation-component transport used "
        "the original fold-0 top-2000 expression features, dropping unmeasured genes from both "
        "labelled training-donor context and scoring-donor matrices. Its raw target was the "
        "seven-level clinical dementia rating, oriented toward better cognition. The residual "
        "target adjusted that rating for PsychAD Braak stage and CERAD score; the corresponding "
        "ROSMAP context used its pathology-adjusted target. The negative control reassigned the "
        "ROSMAP training target and refitted transport over 200 draws. These are target-matched "
        "component evaluations on the measurements available in each cohort.")
    r[112] = original[112] + (
        " The complete-bin trajectory display shows all recorded visits at lags from "
        "zero to below twenty-two years for the twenty-one tissue-intersection donors, "
        "coloured by their cached two-run tissue prediction (Fig. 6A).")
    r[115] = original[115].replace(
        "In silico ablation sets one cell type's feature block to zero at inference and re-scores the same donors, with no refitting anywhere in the pipeline.",
        "Prediction-time expression zeroing sets one population's pooled and regional expression blocks to zero with fitted weights fixed and scores the same donors.")
    r[118] = (
        "The residual-arm intervention recomputes the encoder after expression zeroing and adds "
        "the unchanged foundation prediction. It supplies the Results population orderings, "
        "scored as composite R² against raw cognition. Base-arm controls recompute the foundation "
        "prediction while retaining the encoder; whole-model controls recompute both components. "
        "Five training seeds share the frozen donor folds. Their ranks and zeroing effects "
        "represent technical initialization variation; donor-resampling uncertainty is reported "
        "separately (Fig. 2A).")
    r[119] = (
        "The arithmetic reference divided scoring-fold-selected accuracy by the number "
        "of median-present populations. Table S8 compares it with measured expression-zeroing "
        "costs and detectable drops, calculated from each population's fold standard deviation "
        "at eighty percent power.")
    r[122] = original[122] + (
        " Figure 3A shows the stored normalized-log mean expression of eleven markers for every "
        "carrying donor, with source components separated and recorded zero values retained. "
        "Figure 3C shows the within-donor leading fraction for five markers in each SEA-AD "
        "region; its eligible counts concern marker-bearing input populations and differ from "
        "the cognitive-scoring rosters.")
    r[141] = (
        "Two graded statistics evaluated each population's consensus support against donor "
        "reassignment. The first counted genes below the fixed absolute rank-aggregation p "
        "threshold corresponding to the observed arm's q cutoff. The second used minus log10 "
        "of its tenth-smallest rank-aggregation p. Both decision rules were fixed on the "
        "observed arm before reading reassignment draws. A population met the criterion when "
        "none of twenty draws reached its observed value on either statistic, giving an "
        "add-one p floor of one in twenty-one. The fixed threshold preserves graded "
        "comparison when global q calibration yields no discoveries in a reassigned arm.")
    r[142] = (
        "Figure 2B displays one mean-model estimand for SHISA6, HES4 and GRM8 across all seven "
        "supported neuronal populations. Gene selection contrasts the two population-resolved "
        "examples already nominated by the mixed consensus with a receptor-function candidate "
        "carrying supported CGE mean interaction. The product-term coefficient and its HC3 "
        "interval were multiplied by that gene's sample expression SD (ddof = 1) across all "
        "516 fitted donors, including recorded population-absence entries. The display "
        "therefore expresses pathology-slope change for one-SD higher expression while "
        "retaining the original cognition and pathology scales. Symbols use this method's "
        "global Storey q. Figure 2C,D plots the original raw pathology and cognitive "
        "observations, shaded by exact normalized-log expression and marked by source "
        "component and population-input presence. The supplementary four-procedure display "
        "retains the same twenty-one focal gene–population pairs, showing each original "
        "method-specific Storey q and the separately decoded rank-aggregation consensus q. "
        "Unavailable original method q entries remain unavailable. Table S2 retains "
        "all original signed estimates, intervals and method coverage (Fig. S1).")
    r[143] = original[143] + (
        " Figure 3D uses the stored standardized mean-model fits for three focal gene–population "
        "pairs in ROSMAP, DFC, MTG and MEC. Cognition, pathology and expression were independently "
        "standardized within each cohort before fitting. Points are unpooled product-term "
        "coefficients, and bars span one stored HC3 standard error. This regional display is "
        "separate from the full gene-sign concordance and permutation comparison.")
    r[150] = original[150].replace(
        "targeted brain proteins are already centered on a log scale",
        "targeted brain proteins are provider-normalized log2 light/heavy peptide abundance ratios, median-centred within the source normalization")
    r[152] = original[152] + (
        " For Figure 5, protein–cognition associations use the original out-of-fold "
        "co-pathology-adjusted cognitive target on modelling-cohort donors with protein "
        "measurements; VGF has 487 observations. The raw scatter shows measured VGF and "
        "that cross-fitted target, coloured by measured global pathology. Its displayed "
        "correlation is the unadjusted protein–residual correlation, distinct from the "
        "covariate-adjusted VGF analyses.")
    r[153] = original[153].replace("Serum prediction of targeted brain proteins", "Serum metabolome prediction of targeted brain proteins").replace(
        "used pools of 250 fitting donors and 195 outside-cohort scoring donors.",
        "used 250 modelling-cohort fitting donors and 195 ROSMAP scoring donors outside that cohort.") + (
        " Figure 5A includes every one of the 67 proteins, joining each sex-adjusted "
        "outside-cohort serum-prediction correlation to its unadjusted within-cohort "
        "protein–cognitive-target correlation. The two axis rosters are disjoint. "
        "Filled marks identify serum-prediction BH q below 0.05; protein labels illustrate "
        "contrasting cognitive associations within the complete measured panel.")
    r[154] = original[154] + (
        " The paired roster's brain input-source components comprised 113 DLPFC-only "
        "donors, fifteen multiregion-only donors and eight contributing both components. "
        "The oligodendrocyte–microglia reference uses these donors' pooled cached brain "
        "expression inputs.")
    r[157] = (
        "Historical serum/tissue comparisons used the original 253-donor serum-score "
        "cohort, with both scores evaluated on the same available donors in each lag "
        "bin. The serum score was the out-of-fold ridge prediction of co-pathology-adjusted "
        "cognition; tissue predictions averaged two nested raw-cognition technical runs. "
        "The nearest cognitive visit inside each original bin was selected. Prediction "
        "and earlier cognition were separately residualized against cognition at death "
        "within each fold, and available correlations were averaged on the Fisher-z scale "
        "with stored within-fold Fisher intervals (Fig. 6D).")
    r[158] = original[158].split(" The larger plasma comparison")[0].replace(
        "at least three remaining visits and a span of at least one year.",
        "at least three remaining visits and a span of at least one year (Fig. 6E).")
    r[159] = original[159].replace(
        "Interval thirds were descriptive displays.",
        "Pooled Pearson correlations within interval thirds were descriptive displays.") + (
        " Figure 6C compares stored full-roster results with the sensitivity restricted "
        "to intervals below ten years. Each roster was divided into three equal-size "
        "interval groups, with its actual median interval and descriptive correlation "
        "retained. The standardized product-term coefficient and stored 95% interval "
        "are reported for each roster.")
    r[164] = original[164] + (
        " The 175-donor slope roster and strictly-post-draw visit window differ from "
        "the 86-donor endpoint-excluded evaluation; their estimates are displayed "
        "separately (Fig. 6E).")
    r[169] = original[169].replace("Figure 5's", "Figure S5's")
    r[171] = original[171].replace("Figure S5 scores raw", "Figure S5B scores raw")
    r[172] = original[172].replace("Figure 5 displays", "Figure S5C,D display")
    r[172] = r[172].split(" The exploratory association with prediction gain")[0]
    r[182] = (
        "Supplementary Figure 1 | Constituent gene-association evidence for the focal neuronal pairs. "
        "All twenty-one combinations of SHISA6, HES4 and GRM8 with the seven supported neuronal "
        "populations shown in Figure 2B. The four columns show original method-specific Storey "
        "q-values for partial association, mediation, mean product-term interaction and "
        "inter-quantile interaction. A separately labelled column shows robust-rank-aggregation "
        "consensus q. Grey entries indicate unavailable original method q-values. Colour "
        "encodes the displayed q scale; local labels and threshold symbols decode support. "
        "All procedures use the same 516 modelling donors, observed cognition and global "
        "pathology. Constituent procedures estimate different relationships. The mean "
        "interaction is the one estimand displayed with direction in Figure 2B. Table S2 "
        "retains all 148,335 gene–population results, method coverage, original signed "
        "estimates and intervals. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; "
        "CGE/MGE, caudal/medial ganglionic eminence.")
    r[188] = original[188].replace(
        "within the same nuclei preparations", "from the same cached brain expression inputs").replace(
        "This reference shares preparation-level depth/composition and measures a different relationship from two tissues sampled at different times.",
        "The brain reference shares the cached input construction and donor roster; peripheral and brain measurements were collected at different times.").replace(
        ", not confidence intervals", "")
    r[190] = (
        "Supplementary Figure 5 | Blood-input function and assay routing. A) Blood encoders retain "
        "autopsy pathology and donor covariates in 272 donors with at least two assays. Raw-cognition "
        "and pathology-adjusted correlations are differences from matched label-shuffled arms. "
        "Marks are four-run-averaged fold differences; bars are bootstrap 95% intervals over five folds. "
        "B) Eight raw-cognition input/control contrasts score 516 donors, with 346 blood-covered "
        "or 487 donors carrying selected reaction monitoring (SRM) brain proteins. Composite-trained arms add the fixed foundation "
        "prediction. Local labels identify column, conditioning, token, alignment and synthetic "
        "target controls and their comparators. The positive control supplies standardized "
        "co-pathology-adjusted cognition in assay slots, retaining coverage masks. B intervals "
        "are 95%: all seven non-token rows use two-stage fold-and-donor cluster bootstrap; "
        "platform tokens use a t procedure over four technical-run means. Alignment uses "
        "final-epoch checkpoints; other neural contrasts "
        "use scored-fold selection. C) Real-minus-content-shuffled blood-key attention at "
        "sixteen population-query positions, for gene/communication and nucleus queries "
        "in Runs A/B/C/E (seeds 42/21/67/2000). Columns average five recorded folds. D) Assay-key allocation "
        "contrasts averaged over gene/communication queries. C/D use separately labelled "
        "symmetric scales and signs and are separate marginals. Fold blood coverage is "
        "69/67/65/68/77. Platform summaries retain absent-platform zeros; query positions "
        "include absent populations. Keys are standardized full-panel predictions of "
        "co-pathology-adjusted cognition; their first-stage pathology fit used all "
        "assay-covered modelling donors. Runs share donor folds. Signature and control "
        "construction are specified in Methods. IT/NP/CT, intratelencephalic/near-projecting/"
        "corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence.")
    r[196] = (
        "Supplementary Table 3 | Input-source annotation, regional cohort scope and transported "
        "cognitive prediction. The annotation block retains the sixteen median-present "
        "superclusters. Purity is the share of assigned nuclei carrying the modal native "
        "label, separately for each input-source component and SEA-AD; neuronal shares "
        "use source-native class annotations. Native vocabularies differ in depth, and "
        "percentages count nuclei. A distinct regional block records input and scored "
        "donor counts, cognitive context and fifty stored full-composite predictions: "
        "five frozen ROSMAP fold models in each of ten SEA-AD regions. Spearman "
        "correlation and R² retain their model and regional scope. Overlapping donors "
        "remain separate by region; each region's five estimates reuse its donor roster. Source paths "
        "and exact prediction hashes identify the recorded evaluations.")
    r[179] = original[179].replace(
        "Random seeds are set for Python, NumPy and PyTorch at the top of every entry point, and the fold assignment, the gene panel and the cell-type roster are read from files, for reproducible input definitions.",
        "Training and resampling routines use their recorded seeds; fold assignments, gene panels and population rosters are read from files.")
    return r


def main() -> None:
    master = ROOT / "docs/manuscript/manuscript.docx"
    if sha(master) != BASELINE:
        raise SystemExit("Baseline changed; re-anchor rather than apply this specification.")
    WORK.mkdir(parents=True, exist_ok=True)
    doc = Docx(master)
    original: dict[int, str] = {}
    anchors = []
    controls = []
    for i, node in enumerate(doc.paras):
        raw = _text(node)
        value = raw
        for j, control in enumerate(node.iter(W + "sdt")):
            if control.find(W + "sdtPr/" + W + "citation") is not None:
                token = "{{CIT:" + str(i) + ":" + str(j) + "}}"
                shown = _text(control)
                value = value.replace(shown, token, 1)
                controls.append({"token": token, "baseline_paragraph": i, "shown": shown})
        original[i] = value
        if i <= 202:
            anchors.append({"paragraph": i, "text": raw, "tokenized_text": value,
                            "text_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                            "has_math": bool(node.xpath(".//m:oMath", namespaces=node.nsmap)),
                            "has_hyperlink": any(True for _ in node.iter(W + "hyperlink"))})
    revisions = {i: t for i, t in compose_revisions(original).items() if t != original[i]}
    cap_inputs = {
        24: ROOT / ".scratchpad/figure_rethink_20261005/figure1_concept/caption.txt",
        35: F235 / "figure2.caption.txt", 45: F235 / "figure3.caption.txt",
        52: F46 / "figure4_rna_caption.txt", 58: F235 / "figure5.caption.txt",
        70: F46 / "figure6_timing_caption.txt",
    }
    for i, path in cap_inputs.items():
        revisions[i] = path.read_text().strip()
        if i == 35:
            revisions[i] = revisions[i].replace(
                "A) Raw-cognition composite R² loss after prediction-time expression zeroing, with TabPFN held fixed.",
                "A) Raw-cognition composite R² loss after zeroing pooled and regional encoder population means. "
                "The TabPFN prediction, nucleus profiles, population presence and communication inputs remain fixed.")
        if i == 45:
            revisions[i] = revisions[i].replace("DFC, dorsolateral frontal;", "DFC, dorsolateral prefrontal cortex;")
        if len(revisions[i].split()) > 260:
            raise SystemExit(f"Caption {i} exceeds author maximum.")
    for i in [182, 184, 186, 188, 190, 192]:
        if len(revisions.get(i, original[i]).split()) > 260:
            raise SystemExit(f"Supplementary caption {i} exceeds author maximum.")
    metadata = json.loads((F235 / "literature_sources.json").read_text())
    native_meta = {
        "Tag": "Nabit2024Grm8", "SourceType": "JournalArticle",
        "authors": [[a["family"], a["given"]] for a in metadata["authors"]],
        "Title": metadata["title"], "JournalName": metadata["journal"],
        "Year": str(metadata["year"]), "Volume": metadata["volume"],
        "Issue": metadata["issue"], "Pages": metadata["article_number"], "DOI": metadata["doi"],
    }
    meta_path = WORK / "Nabit2024Grm8_native_metadata.json"
    dump(meta_path, native_meta)
    deletions = [140]  # Duplicate of the complete reassignment procedure in N139/N141.
    insertions = [{
        "key": "rna_figure_display_reconstruction", "after": 155, "template": 155,
        "text": (
            "Figure 4A retains the full adjusted 136-by-136 monocyte–microglia matrix in "
            "original donor order. Each donor's matching advantage is its diagonal entry "
            "minus its mean across the other 135 brain donors; Figure 4B shows their "
            "empirical cumulative distribution. The oligodendrocyte–microglia reference "
            "uses the same cached brain expression inputs, donors, adjustment and 1,633 genes. Figure 4C decomposes "
            "the original Pearson matching advantage into transcript-level contributions. "
            "Adjusted monocyte and microglial donor expression vectors were centred across the 1,633 genes and "
            "divided by their individual Euclidean norms. For each gene, the monocyte vector entry was "
            "multiplied by the same-donor microglial entry minus the mean entry of the "
            "other 135 microglial donors, then averaged across all 136 donors. Summing "
            "the gene terms yields the mean matching advantage. The display selects "
            "the sixteen largest absolute contributions, retaining signs and gene names "
            "and expressing each term as a percentage of the original total gap; "
            "the complete gene contributions accompany the figure source data. "
            "Figure 4D retains all 31 population mean gaps for both original gene sets.")
    }]
    moves = [{"paragraph": 65, "after": 63}]
    order = list(original)
    order.remove(65)
    order.insert(order.index(63) + 1, 65)
    virtual = {}
    for i in order:
        t = original[i]
        if i not in deletions:
            virtual[i] = revisions.get(i, t)
        for entry in insertions:
            if i == entry["after"]:
                virtual[str(i) + "a"] = entry["text"]
    old_tokens = Counter(c["token"] for c in controls)
    new_tokens = Counter(re.findall(r"\{\{CIT:\d+:\d+\}\}", "\n".join(virtual.values())))
    if old_tokens != new_tokens:
        raise SystemExit(f"Citation control discrepancy: {old_tokens - new_tokens}; {new_tokens - old_tokens}")
    # Never rewrite mixed math/hyperlink nodes as ordinary paragraphs.
    for a in anchors:
        if a["paragraph"] in revisions and (a["has_math"] or a["has_hyperlink"]):
            raise SystemExit(f"Span-aware operation required at N{a['paragraph']:03d}.")
    spec = {
        "schema": "six_figure_editorial_spec_v1", "date": "2026-10-06",
        "baseline_sha256": BASELINE, "master_write": False,
        "title_decision": "Retain the approved, source-correct title exactly.",
        "revisions": {str(i): text for i, text in sorted(revisions.items())},
        "insertions": insertions, "moves": moves, "deletions": deletions,
        "deletion_reasons": {"140": "Redundant standalone reassignment sentence; N139 retains full refitting/eligibility procedure and N141 retains twenty draws."},
        "new_citations": [{"key": "Nabit2024Grm8", "metadata_path": str(meta_path.relative_to(ROOT)),
                           "metadata_sha256": sha(meta_path), "shown": "[76]", "paragraph": 73}],
        "citation_movements": [{"token": "{{CIT:50:0}}", "from": 50, "to": 55,
                                "reason": "VGF biological context follows the new protein Results unit."}],
        "native_preservation": {
            "frontmatter_exact": list(range(1, 13)), "title_exact": True,
            "citation_controls_exact_once": len(controls),
            "omml_paragraphs_exact": [83, 93, 98, 116, 125, 132, 134, 136],
            "hyperlink_nodes_exact": True, "all_existing_bibliography_source_objects_exact": True,
            "template": "Retain each paragraph pPr and source-native formatting; use original controls from a pre-edit pool.",
        },
        "caption_inputs": {str(i): {"path": str(p.relative_to(ROOT)), "sha256": sha(p),
                                     "proposed_caption_sha256": hashlib.sha256(revisions[i].encode()).hexdigest(),
                                     "words": len(revisions[i].split())} for i, p in cap_inputs.items()},
        "caption_editorial_overrides": {"35": "A explicitly zeroes pooled/regional encoder means and retains foundation prediction, nuclei, presence and communication; scientific operation unchanged."},
        "figure_replacements": {
            "23": ".scratchpad/figure_rethink_20261005/figure1_concept/concept_word6p5in.png",
            "34": str((F235 / "figure2.png").relative_to(ROOT)),
            "44": str((F235 / "figure3.png").relative_to(ROOT)),
            "51": str((F46 / "figure4_rna.png").relative_to(ROOT)),
            "57": str((F235 / "figure5.png").relative_to(ROOT)),
            "69": str((F46 / "figure6_timing.png").relative_to(ROOT)),
        },
        "apply_instructions": [
            "Root must write a new baseline-locked edit_gate/docx_lib apply. Do not reuse the 250-baseline writer.",
            "Capture all existing native citation SDTs before modifying any paragraph. Reuse every control exactly once by original token.",
            "Move original N050 VGF control to N055; add the one verified Nabit source/citation through native bibliography APIs.",
            "Do not flatten OMML, citation fields, hyperlinks or the bibliography field. Keep all protected frontmatter.",
            "Delete original N140 only after anchoring; it is a procedure duplicate with no citation/equation. Retain six Discussion paragraphs and nine Methods H2 headings; create no H3 or Supplementary Notes.",
            "Refresh source/numeric bindings for every new display quantity, roster and scope statement; original values must not be silently replaced.",
            "Synchronize root-owned Supplementary Figure 5 image/caption with relocated routing and all text pointers before apply.",
            "Keep existing six supplementary figures and nine table captions; harmonize new panel coverage and first mentions without adding a seventh figure.",
            "Extend gene italic formatting to GRM8 and HLA-DQA2/HLA-DRB5/HLA-DQB1 (and actual other gene symbols), keep measured protein labels roman, restore true superscript exponents and R².",
            "Set captions to zero first-line indent, at most 260 words; inspect real Word-width pages rather than infer layout from package PASS.",
        ],
        "source_questions_for_root": [
            "All-ten SEA full-model evidence: bind the fifty exact model-wise metrics, scored Ns31–81, rho endpoints0.1804/0.5521 and negative R² statement to the appended Table S3 block. No ensemble statistic is supplied here.",
            "PsychAD repaired full predictions remain outside this spec until target-matched native results are audited; do not promote historical mixed-target output.",
            "Supply final S5 panel/caption contract, update S1/S2 coverage if needed, and harmonize nine supplementary tables.",
            "Verify the reported encoder fusion paragraph against actual implementation; this spec retains the established algorithm rather than redesigning it.",
            "Verify new source-normalized SRM scale phrase, RNA reference/gene-contribution denominators and all new display-derived scalar bindings.",
        ],
        "editorial_omissions": [
            {"baseline": 33, "quantity": "SHISA6 quantile coefficient difference −0.8589, interval [−1.4344, −0.2833], q 0.1593",
             "disposition": "Retained in complete constituent diagnostics/Table S2; mean interaction and HES4 partial association carry main claim."},
            {"baseline": 55, "quantity": "Exploratory routing r 0.5250/p 0.0377; token 0.0028 interval [−0.0112,0.0169]; representation −0.0036 [−0.0446,0.0379]",
             "disposition": "The exploratory scatter is omitted without a retained biological claim and remains in source records. Functional token/representation values remain in existing S5 and Methods."},
            {"baseline": 56, "quantity": "Per-run routing signs and model marginals",
             "disposition": "Relocated to existing S5; no biological coupling claim."},
            {"baseline": 64, "quantity": "346-donor blood-stack earliest partial 0.2701 versus tissue 0.1737, median lag 7.44 years",
             "disposition": "Separate recorded stack analysis remains available in source records/Methods; new F6D is correctly the 253-donor serum cohort."},
            {"baseline": 43, "quantity": "Older DFC rho0.460 interval[0.263,0.640]/R²−2.48",
             "disposition": "Superseded in current main narrative by the completed all-ten-region full-model protocol; older protocol remains an explicitly distinct historical source record."},
        ],
        "new_numeric_binding_candidates": [
            {"paragraph": 33, "values": ["1.5399", "0.6756", "2.4042", "0.0279"],
             "source": "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference/interaction_term_de/per_ct_gene.csv",
             "row": {"cell_type": "CGE interneuron", "gene": "GRM8"},
             "fields": ["beta_interaction", "beta_interaction_ci_lo_95", "beta_interaction_ci_hi_95", "q_storey"],
             "exact_values": [1.5398889083447922, 0.6755936317119474, 2.404184184977637, 0.027914877616380226],
             "note": "Exact source row and headers independently read; q_per_ct_bh0.065681 is a distinct field and is not the reported Storey q."},
            {"paragraph": 38, "values": ["912", "17715"], "source": str((F235 / "panel_contract.json").relative_to(ROOT)),
             "selector": "main[number=3].panel_source_data.B (native-source assigned nucleus counts)"},
            {"paragraph": 43, "values": ["31", "81", "50", "0.1804", "0.5521"],
             "source": ".scratchpad/figure_rethink_20261005/cohorts/seaad_existing_full_model_metrics.csv",
             "selectors": "Scored Ns LEC31/MTG81; rho HIP fold3=0.18041725936462777; MTG fold4=0.5520551038843722; ten regions×five models=50. All stored R² fields negative."},
            {"paragraph": 49, "values": ["0.1959"],
             "source": "outputs/canonical/modalities_snapshot/peripheral_vs_central_myeloid.json",
             "selector": "arm_a_donor_identity.stages.demographics_and_technical_removed.brain_to_brain_reference.observed.gap0.1959"},
            {"paragraphs": [50, "155a"], "values": "HLA-DQA2/HLA-DRB5/HLA-DQB1 transcript contributors; top16 absolute terms; all1633 terms sum to original gap",
             "source": str((F46 / "figure4_rna_contract.json").relative_to(ROOT)),
             "note": "Original Pearson algebra only; no gene-specific tests or mechanistic inference. All term/rank values retained in builder sidecar."},
            {"paragraph": 154, "values": ["113", "15", "8"],
             "source": "Root/hook_history input-source roster audit of the136 paired cached inputs",
             "note": "DLPFC-only/multiregion-only/both resource components. These source identities do not establish one physical RNA preparation."},
            {"paragraphs": [65, 70, 159], "values": ["426", "-0.0736", "-0.1608", "0.0136"],
             "source": "outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json",
             "selector": "stored interval<10-year sensitivity"},
            {"paragraphs": [24, 90], "values": ["15", "24", "32"],
             "source": ".scratchpad/figure_rethink_20261005/matrices/",
             "selector": "final variance32 present_population_matrix/nucleus_matrix exact arrays and matrix report"},
            {"paragraphs": [52, 70, 182, 190], "values": "All new caption/local numerical strings",
             "source": "Pinned builder contracts and original source manifests; root owns numeric-ledger occurrences"},
        ],
        "authorization_and_execution": "Artifact composition only; no master/source-array mutation, fits, forwards, nulls or tests.",
    }
    dump(WORK / "spec.json", spec)
    dump(WORK / "baseline_anchors.json", anchors)
    dump(WORK / "citation_controls.json", controls)
    (WORK / "proposed_paragraphs.md").write_text(
        "# Complete replacement text\n\nBaseline: " + BASELINE + "\n\n" +
        "\n\n".join(f"## N{i:03d}\n\n{t}" for i, t in sorted(revisions.items())) + "\n\n" +
        "\n\n".join(f"## Insert after N{e['after']:03d}\n\n{e['text']}" for e in insertions) + "\n")
    (WORK / "full_virtual_manuscript.md").write_text(
        "# Full virtual manuscript (native controls shown as tokens)\n\n" +
        "\n\n".join((f"N{i:03d}" if isinstance(i, int) else "N" + i) + " " + t for i, t in virtual.items()) + "\n")
    coverage = build_rule_review()
    dump(WORK / "rule_coverage.json", coverage)
    changes = [{"paragraph": i, "baseline": original[i], "proposed": revisions[i]} for i in sorted(revisions)]
    dump(WORK / "revision_readback.json", {"revisions": changes, "moves": moves,
         "insertions": insertions, "deletions": deletions, "ordered_virtual_anchors": list(virtual)})
    write_report(spec, coverage)
    if sha(master) != BASELINE:
        raise SystemExit("Master changed during artifact generation.")
    print(json.dumps({"status": "SPEC_GENERATED_REVIEW_ONLY", "baseline_sha256": BASELINE,
                      "replacement_paragraphs": len(revisions), "old_citations_preserved_once": len(controls),
                      "new_citations": 1, "captions": spec["caption_inputs"],
                      "rule_statuses": dict(Counter(x["status"] for x in coverage["primary_rules"])),
                      "spec": str(WORK / "spec.json")}, ensure_ascii=False))


def build_rule_review() -> dict:
    previous = json.loads((ROOT / "docs/results/2026-10-05-reviewer-revision-independent-style.json").read_text())
    # Reuse only the stable rule identities/titles, never the old PASS verdicts.
    specific = {
        "GOV": "N017/N022/N027/N072 organize one cellular-to-peripheral cognitive question; N033/N041/N049/N055/N066 retain distinct quantities and source scopes.",
        "ARC": "F1 framework → F2 cellular/gene evidence → F3 source/regional context → F4 RNA correspondence → F5 protein/cognition bridge → F6 timing; N022/N072 mirror this dependency graph. N065 moves after N063, aligning F6 body A/B→C→D→E.",
        "ABS": "N014 reconstructs the question, 516-donor model context, cellular nominations, RNA136/0.0209, protein10/67 and separately scored cognition194/r0.3897; no coherent-full PsychAD or prognostic benefit claim.",
        "INT": "N016–N021 establish variation at pathology, cellular measurement differences and accessible molecular correspondence; N022 commits to the six evidence jobs without a benchmark-centered promise.",
        "RES": "N029–N033 distinguish model reliance, mixed consensus and one mean interaction; N037–N043 separate source/region/cohort scope; N048–N055 retain paired versus disjoint assays and exact RNA transcript contributions; N062–N068 separate historical/level/prospective outcomes.",
        "DIS": "N072 answer; N073 neuronal biological context; N074 source/regional constraints; N075 RNA/protein synthesis; N076 temporal/clinical scope; N077 concrete biological tests. Exactly six paragraphs.",
        "MET": "Nine existing H2 subsections reconstruct cohorts/preprocessing/models/associations/assays/timing; N090/N122/N142/N143/N152–N155/insert155a/N157–N159 add exact new display definitions without new fits/tests or H3.",
        "CAP": "N024/N035/N045/N052/N058/N070 are complete builder captions ≤260 words; source/technical/donor/gene units and scale distinctions decoded locally. Nine native table captions remain.",
        "PAR": "N031 mixed consensus, N033 signed examples, N037 source expression, N038 native mixtures/regional markers, N048 donor-linked gap, N049 reference scale, N054 all-protein access, N055 VGF bridge and N066 two prospective estimates each have an intellectual job.",
        "SEN": "Whole replacement prose read for visible actions, explicit comparisons and material qualification; N033/N041/N049/N066 carry uncertainty with evidence, without disclaimer tails. No length or short-share target used.",
        "TER": "N017 defines resilience, N029 defines zeroing, N031 defines mixed consensus, N033 defines mean interaction, N048 defines paired correspondence and N055 names measured VGF. Population-average/input genes versus learned feature summaries stay distinct.",
        "EPI": "N033/N041 are associations; N073 separately names hippocampal and mouse thalamocortical experimental contexts; N042 attribution controls retain other inputs; N043 component/protocol scope; N066 distinct rosters/windows; N077 proposes causal tests rather than claims their result.",
        "VIS": "Actual F1 and new F2–F6 renders viewed. F2B signed one-SD rescaling, F3 source distributions/regional standardization, F4 full pair matrix/gap distributions/exact gene decomposition, F5 disjoint axes/raw donor observations, F6 actual visits/lag/roster distinctions; native Word placement remains root review.",
        "AUT": "Evidence graph and actual builder panel contracts guided prose; Results/Methods and six Discussion jobs composed before final Abstract/title alignment. Spec preserves title after comparing biological alternatives.",
        "AGT": "Read complete primary and ordered MD corpus/direct PI comments. Specification preserves citation controls/equations/frontmatter; source-bound builder contracts supply figure quantities. No scientific fits, master writes or arbitrary style scores.",
    }
    needs = {
        "MET-03": "Root must close all-ten external rosters and updated cohort table binding; PsychAD new full target-matched evaluation remains outside supplied evidence.",
        "MET-06": "Statistical definitions retained; root must independently bind all new display quantities and exact external protocol/source scopes before native publication.",
        "MET-07": "N176 still contains author repository access placeholder; intentional author item must be completed for reproducibility.",
        "CAP-04": "Nine existing table captions retained; root owns new panel/table mapping and source ledger readback.",
        "VIS-03": "F2B magnitude is shown but HC3 intervals reside in Table S2/sidecar; F3D shows one HC3SE, explicitly decoded; F6E source has no stored interval. New estimation was not authorized.",
        "VIS-05": "Accessible cividis/sequential/diverging semantics read at source dimensions; builders' final Word-width/CVD verification and actual native layout remain pending.",
        "VIS-06": "Palette semantics are truthful within figures; root must inspect final cross-figure biology/model/assay colour agreement in the native set.",
        "VIS-08": "Actual source shapes, presence marks and full observations are exposed; F3A dense points overlap and F4 fine matrix is a distribution overview. Verify their physical Word rendering.",
        "VIS-10": "Caption contracts decode all panels; native physical legibility/caption placement still requires real final Word pages.",
        "AGT-03": "Scalar fidelity is retained for quoted old values; new display/reference quantities and relocated/omitted narrative numbers require root source/number-ledger closure.",
        "ARC-03": "Main-text/F1–F6 alignment is complete in the spec; final root S5, table mappings and external scope reconciliation are pending.",
        "ARC-04": "Old main routing pointers repaired to S5; root must close actual S5 composition/caption so retained marginal summaries are not orphans.",
        "CAP-05": "Local encoding decoded; real cross-figure/native visual closure belongs to final apply review.",
        "AGT-02": "Only new functional GRM8 claim independently checked in primary Nabit2024; existing SHISA6/VGF checks retained. All other literature citations preserved, not newly support-certified.",
    }
    matrix = []
    for old in previous["primary_rule_coverage"]:
        rid = old["id"]
        family = rid.split("-")[0]
        status = "PARTIAL" if rid in needs else "PASS"
        if rid == "MET-07":
            status = "PARTIAL"
        if rid == "AGT-02":
            status = "NEEDS_SOURCE"
        scope = specific[family]
        if rid in needs:
            scope += " " + needs[rid]
        matrix.append({"id": rid, "title": old["title"], "normative_status": old["normative_status"],
                       "status": status, "evidence_and_scope": scope,
                       "verification_kind": "semantic proposed text" if family != "VIS" else "actual staged renders / native pending",
                       "qualification": "Applies to the cited proposed surface; no whole-quality, citation-support or causal-validity certification."})
    md_specific = {
        "MD-J01": "N140 duplicate reassignment sentence deleted; N033/N041/N055/N066 endings retain quantitative or interpretive information.",
        "MD-J02": "N077 ends on repeated-sampling/clinical assessment test; redundant programme wrapper removed. N072–N076 endings have biological/scope jobs.",
        "MD-J03": "N033 mixed evidence versus single estimand; N038 donor marker profile versus native nucleus mixture; N041 two cohorts with three SEA regions; N055 disjoint rosters.",
        "MD-J05": "Old quoted scalars retained; GRM8/rank/reference/all-ten metric range and new captions are listed for root source/number binding.",
        "MD-J07": "N017 resilience, N029 zeroing, N031 MGE/CGE expansion, N033 robust interval/one-SD rescaling, N048 matched-gap definition reduce clinical decoding cost.",
        "MD-J09": "N033 gene relationships share one comparison job; N055 VGF axes are separately stated; N066 distinguishes rosters/windows/conditioning.",
        "MD-J10": "Results headings name cellular/gene, source/regional, RNA, protein and timing questions; no routing/mechanism claim exceeds saved evidence.",
        "MD-J12": "N090 gives current display recipe, N107 null construction, N118 interventions and N141 decision rules; pipeline repair history belongs in audit records.",
        "MD-J13": "No padding or paragraph/sentence size target used; six Discussion jobs and caption maximum are explicit current author constraints.",
        "MD-J15": "Main routing removed to S5; constituent quantile example and obsolete DFC protocol omitted from main, with source dispositions recorded.",
        "MD-J16": "N056 retains negative encoder addition; N065 retains full/sensitivity coefficient intervals; N066/N067 retain unresolved prospective comparisons.",
        "MD-J17": "Qualifications are placed at N033/N041/N043/N049/N066/N076; no recurring sentence-end causality disclaimer or limitation paragraph.",
        "MD-J18": "N017/N022/N072 state actual neuronal/peripheral contribution; N073/N075 synthesize receptor and protein biological questions.",
        "MD-J23": "N031 observed genes follows reliance; N037 source profiles leads to mixture/regional context; N048 paired RNA precedes N054 protein prediction; N060 level precedes timing.",
        "MD-J25": "Scientific question appears at N017 and contracted at N022; methods remain subordinate to the biological investigation.",
        "MD-J26": "Exactly six Discussion paragraphs, nine H2 Methods, twenty-one focal gene pairs, ten-region/five-model SEA block and distinct136/253/441/426/86/175 rosters.",
        "MD-J27": "No all-ten gene-fit, coherent-full PsychAD, causal-neuron or prognostic-benefit universal claim; statements name measured cohort and target scope.",
        "MD-J28": "N018 prior studies serve abundance/state/outcome distinctions; N073 literature serves specific neuronal hypotheses, not an unconnected survey.",
        "MD-J29": "N033/N041/N049/N055/N065/N066 supply observed direction/magnitude; no announcement substitutes for evidence.",
        "MD-J30": "N033 coefficients/intervals, N038 nucleus counts, N043 model–region metrics, N049 mean RNA reference advantage and N066 slopes have named units.",
        "MD-PI01": "Clinical terms and cognitive timing lead; nucleus/assay conditioning details reside in Methods/captions.",
        "MD-PI02": "N072–N077 follow observed evidence and bounded experimental context; hypotheses remain questions to test.",
        "MD-PI03": "N020 motivates prediction/association comparison; N021 accessible correspondence; N022 evidence order; N047 paired-assay transition.",
        "MD-PI04": "Population-average expression, learned feature summaries, global AD pathology, pathology-adjusted cognitive level and component transport retain precise names.",
        "MD-PI05": "Each Results unit names measurement, target, donor count and comparison; actual units differ explicitly across source nuclei/paired RNA/protein-level axes/timing.",
        "MD-PI08": "Parenthetical local main/S/table pointers preserved and revised to correct panel jobs; native bold style remains root apply.",
        "MD-PI09": "Current author overrides older four-paragraph preference with exactly six Discussion paragraphs.",
        "MD-PI10": "SEA source/regional evidence is separated from internal ROSMAP interpretation; no fabricated repaired full PsychAD result.",
        "MD-PI11": "No unsupported novelty/superiority claim; Discussion ends on concrete biological tests.",
        "MD-PI12": "N014 provides nested model context and RNA/protein/level magnitudes; N017 defines operational resilience.",
        "MD-PI13": "Punctuation expresses scientific comparisons; headings and Results transitions do not rely on decorative constructions.",
        "MD-PI14": "Source/outcome/time constraints stated once at the claim; six Discussion jobs integrate them without caveat stacking.",
        "MD-LLM01": "Syntactic diversity judged in full prose; descriptive sentence/paragraph/short-share geometry targets explicitly overridden and not scored.",
        "MD-LLM02": "Read for generic/inflated diction as a prose defect class; no mechanical banned-word count used.",
        "MD-LLM03": "N077 fact-free final wrapper and N140 repeat removed; scientific outcomes carry transitions.",
        "MD-LLM04": "No repeated not-a-mechanism/not-a-biomarker identity prose. Actual contrasts and inference boundaries are stated through measured quantities.",
        "MD-LLM05": "Whole replacements read for stacked possibility/caveat clauses; source/outcome constraints remain local.",
        "MD-LLM06": "Prediction reliance/observed association/experimental receptor context remain distinct; historical level versus future slope/conversion decoded.",
        "MD-README01": "Approved biological evidence jobs chosen before writing prose; artifact-only scope follows current author authorization.",
        "MD-README02": "Complete observations and biological propositions lead over performance/control inventories.",
        "MD-README03": "Primary integrity rules, direct PI applicability and current author overrides explicitly separated.",
    }
    md_source = {"MD-J04", "MD-J06", "MD-J08"}
    md_partial = {"MD-J05", "MD-J31", "MD-PI06", "MD-PI07", "MD-PI08"}
    register = []
    for old in previous["md_applicability_defect_class_register"]:
        entry = {k: old[k] for k in ("id", "source", "direction", "applicability")}
        rid = old["id"]
        evidence = md_specific.get(rid, "Whole proposed text and actual staged main-figure renders read as a defect class; root retains source/native integration responsibility.")
        status = "NEEDS_SOURCE" if rid in md_source else "PARTIAL" if rid in md_partial else "PASS"
        if rid == "MD-PI09":
            status = "NA"
            entry["author_override"] = "Current author explicitly requires six Discussion paragraphs."
        if rid == "MD-LLM07":
            status = "NA"
            evidence = "Publisher-specific AI disclosure policy is not established in this editorial spec; no disclosure-policy assertion or recommendation supplied."
        entry.update({"status": status, "evidence_and_scope": evidence,
                      "register_note": "Applicability and defect-class direction; not a normative-rule count or quality score."})
        register.append(entry)
    return {
        "primary_source_sha256": "905ed95d7ef8c2067ca12d17e096dc7a9318b145e6225f44dea9590efdc2c764",
        "primary_rules": matrix, "md_applicability_defect_class_register": register,
        "ordered_corpus": [
            "/host/milan/tank/Joon/writing-style/README.md",
            "/host/milan/tank/Joon/writing-style/Scientific_Manuscript_Writing_and_Editing_Standard.docx (complete extraction)",
            "/host/milan/tank/Joon/writing-style/yasser-iturria-medina.md",
            "/host/milan/tank/Joon/writing-style/yasser-sources/his-edits/v8–v11-his-comments.txt",
            "/host/milan/tank/Joon/writing-style/joon-hong-editing.md",
            "/host/milan/tank/Joon/writing-style/llm-speak.md",
        ],
        "author_overrides": ["one paper", "six Discussion paragraphs", "six main biological figures",
            "at most six supplementary figures", "Figure 1 A–C with no results and four BioRender slots",
            "nine Methods H2 / no H3", "captions ≤260 words / zero indent",
            "no default raw foundation-versus-full comparison panels", "no caveat spam / negative-identity prose",
            "no sentence/paragraph/short-share targets"],
        "semantic_vs_mechanical": "Native-control token multiplicity and caption counts are mechanical subsets. Biology-led order, idea flow, inference precision and readers' decoding cost are semantic judgments. Author constraints override descriptive preferences, never source fidelity.",
    }


def write_report(spec: dict, coverage: dict) -> None:
    rows = "\n".join(f"| {r['id']} | {r['status']} | {r['evidence_and_scope']} |" for r in coverage["primary_rules"])
    text = f"""# Six-figure manuscript editorial review and complete revision spec

The proposed article now follows six biological evidence jobs: framework, neuronal/gene relationships, source/regional context, paired RNA correspondence, serum-accessible brain proteins and cognition, and cognitive timing. The full replacement text and complete virtual manuscript are in [proposed_paragraphs.md]({WORK}/proposed_paragraphs.md) and [full_virtual_manuscript.md]({WORK}/full_virtual_manuscript.md). [spec.json]({WORK}/spec.json) is an apply specification, not a Word edit. The approved title is retained because it remains accurate and readable; an alternative broad molecular title would obscure the prediction and timing scope.

Baseline and unchanged master SHA256: `{BASELINE}`. The specification supplies {len(spec['revisions'])} paragraph replacements, one normal Methods insertion after N155, and deletion of the redundant N140 reassignment sentence, with all {spec['native_preservation']['citation_controls_exact_once']} original citation controls exactly once and one new native GRM8 functional-context citation. The existing VGF Results citation moves from N050 to N055. All eight mathematical paragraphs, hyperlink nodes, frontmatter and old bibliography objects are protected. No model, null, forward prediction or source-array execution was performed.

The consequential editorial defects and their repair classes are:

| ID | Severity | Class / exact scope | Rule and proposed repair |
| --- | --- | --- | --- |
| SEDIT01 | Major | The old F2 count/binary-control panels foregrounded procedure over the biological relationship (N031–N035). | ARC-05/06; RES-03; VIS-01/02. F2 now pairs complete run-wise reliance with signed mean interactions and actual donor observations. N031/N032 preserve mixed-method/control evidence in S1/Table S2. |
| SEDIT02 | Major | Source identity, regional gene relationships and model transport were easy to collapse into one generalization claim (N036–N045). | RES-06; EPI-06; VIS-01. N037–N043 separate donor expression, assigned nuclei, regional marker eligibility, three-region interaction fits and protocol-scoped external prediction. |
| SEDIT03 | Major | RNA matching and protein prediction shared one compressed main unit, concealing their different biological quantities (N046–N052). | ARC-03/05; PAR-01; CAP-03. N048/N049 report matching gap, donor distributions and paired brain-input reference; N050/insert155a give exact transcript contributions. F4 has136 paired donors. N054/N055/F5 separate all67 disjoint-roster protein links and the487-donor VGF cloud. |
| SEDIT04 | Major | Main technical routing displaced the accessible brain-protein/cognitive proposition (N053–N058). | ARC-07/08; RES-04; DIS-01/03. F5 now shows protein-level correspondence and cognition. Detailed routing moves to existing S5; N056 preserves the blood encoder's autopsy-input scope and negative incremental result. |
| SEDIT05 | Major | Changing F6 from stack346 to serum253 and separate86/175 prospective estimates could silently alter comparisons (N064/N066/N070/N157). | RES-06; SEN-08/09; EPI-02; VIS-01. The complete new text names exact rosters, targets and windows; no claim attributes the two prospective estimates' difference solely to conditioning. |
| SEDIT06 | Moderate | Old F1 UMAP illustration procedure and old main routing pointers would be orphaned after replacement (N090/N169/N172). | ARC-04; MET-01/02; CAP-01. N090 reconstructs the real input matrices; routing pointers name S5; all new figure-display recipes sit within existing Methods H2. |
| SEDIT07 | Moderate | Discussion risked repeating panels rather than synthesizing neuronal receptor-function and peripheral molecular questions (N072–N077). | DIS-01/03/06; PAR-01; EPI-03. Six replacements each have a job, connect selected source-qualified functional literature, and end with concrete cellular/regional/repeated-sampling tests. |
| SEDIT08 | Major | Literal same-preparation wording exceeded the mixed-source136-donor cached brain inputs (N049/N075/N154/insert155a/N052/N188). | GOV-01; MET-03/05; EPI-01; CAP-01. Replace the physical-preparation assertion throughout with same cached brain expression inputs / paired brain-input reference. N154 gives113/15/8 DLPFC-only/multiregion-only/both source components. No scientific array or procedure changes. |
| SEDIT09 | Moderate | F6 body described D before C (baseline N064/N065). | ARC-02/03; PAR-04. Move N065 after N063, giving historical A/B, draw-interval C, matched-history D and prospective E without changing science. |

I reconsidered the earlier positive merit judgments of the count/control panels. I placed too much weight on source-faithful decoding and too little on the biological observations available in the saved dimensions. The revision exposes signed relationships, donor distributions, measured transcript contributions, regional heterogeneity and molecular bridges as the scientific evidence.

The principal distinctions are preserved throughout: model reliance versus measured gene association; mixed four-procedure consensus versus one mean interaction; gene columns in input expression versus feature columns in learned summaries; donor profiles versus native nucleus co-expression; all-ten marker/prediction coverage versus three-region gene fits; paired RNA correspondence versus disjoint-roster protein/cognition estimates; cognitive level versus historical correlation versus prospective change. HES4 is presented through its stronger partial association, without implying that its mean interaction meets the displayed q threshold. GRM8's receptor-function context is bounded to the mouse thalamocortical experiments in the primary [Nabit et al. study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11293446/), independently checked on 2026-10-06; it does not supply a human CGE mechanism.

The revised narrative retains meaningful counterevidence close to its claim: regional point-estimate heterogeneity, modest monocyte matching against the brain reference, differing cognitive positions among all67 proteins, negative encoder addition, near-zero serum increment beyond clinical assessment, and unresolved adjusted prospective/conversion comparisons. This is a substantive evidential hierarchy, not caveat stacking. The explicit omission ledger in spec.json records technical or constituent numbers retained in original source/supporting material rather than silently redefining them.

Root should complete these steps in priority order:

1. Bind the all-ten SEA full-model range and labelled Table S3 block, keeping the obsolete DFC-only protocol in historical records. Close target-matched PsychAD scope with the source ledger; no new full PsychAD result is supplied here.
2. Finish actual S5 panel/caption/table mappings, preserving six supplementary figures, the original technical values and nine table captions.
3. Apply through a new baseline-locked native writer; preserve every citation control, mathematical paragraph, source object and hyperlink, and register the one new Nabit citation.
4. Verify new numeric/source bindings and render the actual Word candidate. Caption length/token counts do not certify native legibility or biological validity.

Actual staged F1–F6 images were inspected. The new F2–F6 observations/distributions answer more biological questions than the previous count/control merit argument. Remaining visual judgments include dense overlapping F3A points, the very fine F4 matrix at Word width, F2B intervals provided in the supporting table/sidecar, and unavailable stored prospective intervals in F6E. The caption exposes these quantities honestly; no new estimates were generated to make the figure appear more definitive. Author-owned BioRender artwork and Word bibliography refresh remain intentional author items.

The primary register below covers all103 stable rule IDs. PASS means the cited proposed text or staged surface satisfies that rule within the stated scope; it is not a manuscript quality certificate. PARTIAL records actual remaining source/native integration or intentionally unavailable uncertainty. NEEDS_SOURCE separates preserved citation fields from verified support. The [companion JSON]({WORK}/rule_coverage.json) contains the ordered MD applicability/defect-class register, author overrides and semantic/mechanical distinction. Descriptive prose geometry targets were not applied.

| Rule | Status | Evidence and scope |
| --- | --- | --- |
{rows}

Real strengths are the paired molecule-level questions, retained signed gene estimates, visible donor/source distributions, complete all-protein display and clinically meaningful distinction between attained level and future change. The least confident point is the external full-model reconciliation because the saved older DFC and all-ten model-wise protocols differ; root must close that source binding. The biggest missing biological consideration is whether population-composition and source-linked sampling explain part of the within-population donor expression relationship. The spec names the cellular/spatial tests that address it rather than claiming that model interrogation resolves it. An orthogonal interpretation is shared donor/systemic state producing peripheral–central correspondence; repeated paired sampling and analyte-resolved follow-up can test its contribution.
"""
    REPORT.write_text(text)


if __name__ == "__main__":
    main()
