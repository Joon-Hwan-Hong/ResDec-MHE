"""Compose approved scientific/reader corrections against fresh native anchors.

This writes a reviewable specification, never the Word master. All citations
retain their existing native controls and every scientific number has a source.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, W, _text

BASELINE = "da7203be4886dc7cf0aabfc3b221f2b41e120317fe029c1672c97901fa7a12a7"
WORK = ROOT / ".scratchpad/reader_revision_20261007/native"


def main():
    master = ROOT / "docs/manuscript/manuscript.docx"
    if hashlib.sha256(master.read_bytes()).hexdigest() != BASELINE:
        raise ValueError("Current author master changed; read new anchors first")
    doc = Docx(master)
    original = {}
    for i, p in enumerate(doc.paras):
        q = copy.deepcopy(p)
        text = _text(q)
        for j, sdt in enumerate(q.iter(W + "sdt")):
            if sdt.find(W + "sdtPr/" + W + "citation") is not None:
                text = text.replace(_text(sdt), "{{CIT:" + str(i) + ":" + str(j) + "}}", 1)
        original[i] = text
    rev = {}

    def replace(i, before, after):
        current = rev.get(str(i), original[i])
        if current.count(before) != 1:
            raise ValueError(f"P{i} exact phrase occurs {current.count(before)} times: {before}")
        rev[str(i)] = current.replace(before, after)

    rev["14"] = (
        "Cognition varies among people carrying Alzheimer's disease pathology. We developed a machine-learning framework to predict cognition from cell-type-resolved brain gene expression or blood molecular profiles collected during life and examine the information contributing to those predictions. Brain models integrate population-average expression, individual-nucleus profiles and expression-derived cell-to-cell communication. In 516 Religious Orders Study and Rush Memory and Aging Project donors, nested cognitive prediction achieved pooled R² 0.4266. Population perturbations implicated a mapped group with an SST, NPY and NOS1-enriched dorsolateral prefrontal component. Complementary expression analyses identified cognition–pathology relationships in seven neuronal populations. Higher SHISA6 and GRM8 expression accompanied weaker negative pathology–cognition associations in distinct interneuron populations, while HES4 related positively to cognition after global-pathology adjustment. Cognitive rank associations extended across ten SEA-AD regions and to clinical dementia ratings in 762 PsychAD donors (Spearman ρ 0.5773), including their pathology-adjusted outcome (ρ 0.3157). An application combining measurements from five blood-assay platforms with autopsy pathology and donor information predicted cognition in 272 donors (ρ 0.3382). In 136 paired donors, monocyte RNA corresponded most strongly to microglial RNA among 31 brain populations. Serum metabolome profiles predicted ten of 67 measured brain proteins, including VGF, whose abundance related positively to pathology-adjusted cognition. A separate serum predictor estimated this cognitive level in 194 donors outside the tissue-modelling sample (r 0.3897). Molecular applications to historical decline connected these readouts with cognitive trajectories. The framework links cognitive prediction to specific neuronal hypotheses and measured brain–blood molecular correspondence, supporting studies of the cellular and circulating information associated with cognitive resilience."
    )
    replace(14, "across ten SEA-AD regions", "across ten Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD) regions")
    replace(22, "Brain, blood and combined-input applications linked cognitive prediction to cellular interrogation; measured gene and paired-assay analyses examined molecular relationships with pathology, cognition and sampling time (Fig. 1).",
            "Brain, blood and combined-input applications linked cognitive prediction to cellular interrogation. Independent anatomical and clinical applications examined the framework across cohorts, while measured gene and paired-assay analyses connected molecular profiles with pathology, cognition and sampling time (Fig. 1).")
    replace(27, "These seven sampled sites map to six model region slots.",
            "Both frontal inputs share the prefrontal group, giving six broad brain regions.")
    replace(33, "(Fig. 3C,D)", "(Fig. 3D,E)")
    replace(33, "We compared this expression dependence with measured gene relationships involving pathology and cognition.",
            "These perturbations locate information used by the predictor. We next examined measured expression, pathology and cognition to identify gene-level relationships within the neuronal populations.")
    replace(34, "Partial association after pathology adjustment, mediation and two expression-by-pathology interaction procedures contributed",
            "These observed-data analyses combined partial association after pathology adjustment, mediation and two expression-by-pathology interaction procedures")
    # Preserve the original function of the verb after changing the lead-in.
    replace(34, "procedures to a mixed-method", "procedures in a mixed-method")
    replace(34, "These observed-data analyses combined", "We combined")
    replace(40, "(Fig. 3A,B;", "(Fig. 3C;")
    replace(41, "Marker profiles located the SST/NPY/NOS1-enriched group within the independent anatomical data.",
            "We examined marker expression and native annotations in SEA-AD to characterize the focal mapped group across brain regions.")
    replace(41, "Hippocampal SST was undetected in 76.5 percent", "Hippocampal SST was undetected in 76.5 percent of its seventeen carrying donors, whose median sampling depth was one assigned nucleus")
    replace(42, "(Fig. 3D)", "(Fig. 3E)")
    replace(42, "(Fig. 3C)", "(Fig. 3D)")
    replace(43, "the focal SST/NPY/NOS1-enriched group gave 0.87", "the focal mapped group gave 0.87")
    replace(44, "HES4 estimates were positive in ROSMAP and all three regions", "the HES4/corticothalamic–6b mean-interaction estimates were positive in ROSMAP and all three regions")
    rev["45"] = (
        "To examine whether cross-cohort model readouts retained population-specific expression information, we compared attribution orderings under matched expression controls (Fig. S3). LAMP5-LHX6 and Chandelier cells contributed positively in all 30 zero-reference region–method comparisons, with mean contribution 0.0588. Using the ROSMAP training-donor mean as the expression reference gave an integrated-gradients contribution of 0.0255, positive in nine of ten regions. Scrambling gene identities or matching expression means and variances each retained the original leading population in seven of eight readouts, with other model inputs available. The persistence under both controls identifies an attribution ordering supported by those retained inputs and expression structure; the measured gene analyses supply the gene-specific cognition–pathology evidence (Methods, Cell-population expression dependence and attribution)."
    )
    replace(46, "(Methods, External", "(Fig. 3A,B; Methods, External")
    replace(57, "After sex, age and measurement-depth adjustment", "After sex, age-at-death and measurement-depth adjustment")
    replace(60, "The paired assays thus connect a measured brain protein with both circulating molecular information and pathology-adjusted cognitive variation.",
            "A separate prediction-based comparison across 487 donors found that scores from the 67-protein brain panel remained associated with pathology-adjusted cognition after accounting for the tissue-expression score (partial r 0.1438, permutation p 0.005; Table S5). These paired-assay and conditional-score relationships identify complementary molecular measurements of cognitive variation.")
    replace(64, "We trained the framework directly", "In an exploratory scored-fold-selected application, we trained the framework directly")
    replace(64, "Figure 6A displayed", "Figure 6A displays")
    rev["68"] = (
        "We also compared level-trained blood scores with the cohort's separately constructed pathology-adjusted historical-decline measure. Within-fold correlations gave Spearman ρ 0.2083 for serum metabolome scores in 248 donors and 0.1632 for the combined five-platform blood score in 321 donors, with permutation p 0.0015 and 0.0045 (Fig. S6A; Table S6). This exploratory correspondence connects circulating profiles with a second cognitive outcome in the assay-covered discovery sample. Clinical measurements supplied the reference for interpreting attained-level prediction. On 271 matched donors, prediction of pathology-adjusted cognitive level gave mean fold R² 0.3424 using cognition measured near three years before death, compared with 0.1321 for the separately trained pathology-adjusted tissue model. In outside-cohort two-stage comparisons, serum changed prediction correlation by 0.0002 beyond cognition at collection in 186 donors, and targeted brain proteins added 0.0111 beyond the selected prior assessment in 333 (Fig. S6B,C; Methods, Longitudinal and clinical assay comparisons)."
    )
    rev["72"] = (
        "This study connects cellular expression relationships with measured brain–blood molecular correspondence in cognitive resilience. SHISA6 and GRM8 expression accompanied weaker negative pathology–cognition associations in distinct interneuron populations, while HES4 related positively to cognition after global-pathology adjustment. Independent regional and clinical applications extended cognitive ordering across brain sites and cohorts. Paired assays connected monocyte profiles preferentially with microglial RNA and serum metabolome profiles with selected brain proteins, including VGF. A framework retaining population, nucleus and assay information made these molecular questions accessible within the same prediction design. The resulting gene–population and cross-tissue relationships define specific hypotheses about the molecular information accompanying cognitive variation at measured pathology."
    )
    replace(73, "the present positive conditional associations extend the HES4 relationship across the supported neuronal populations, including excitatory and inhibitory populations.",
            "the present HES4 associations, conditional on global AD pathology, span the supported excitatory and inhibitory populations.")
    replace(74, "SST marker-expression profiles across nine regions and similar centered population-expression profiles locate a related molecular identity across brain sites.",
            "SST marker-expression profiles across nine regions and similar centered population-expression profiles identify related molecular profiles across brain sites.")
    replace(76, "The directly trained historical-decline model related brain expression to pathology-adjusted rate of cognitive change, whereas level-trained tissue scores tracked earlier cognitive variation conditional on their terminal target.",
            "The exploratory historical-decline application related brain expression to pathology-adjusted rate of cognitive change. Level-trained tissue scores tracked earlier cognitive variation conditional on their terminal target, and level-trained blood scores corresponded with the separately constructed historical-decline measure.")
    replace(80, "a DLPFC snRNA-seq resource {{CIT:80:0}}", "a DLPFC snRNA-seq resource sampled from Brodmann area 9 {{CIT:80:0}}")
    replace(80, "Multiregion sites were frontal pole", "Multiregion sites were frontal pole (Brodmann area 10)")
    replace(80, "The seven sampled sites map to six model region slots, with the two frontal sources sharing the prefrontal slot.",
            "The two frontal sources share one prefrontal group, giving six broad anatomical groups in the model and Figure 1.")
    replace(90, "Lateral atlas-based brains approximate the sampled anatomy with bilateral parcel proxies; ROSMAP frontal pole and its separate DLPFC source use different frontal proxies, while SEA-AD medial and lateral entorhinal sites share the available entorhinal parcel.",
            "Medial views of the right atlas hemisphere approximate cohort coverage with neutral filled parcels and a visible outer outline. The hemisphere illustrates regional anatomy independently of specimen laterality. ROSMAP's prefrontal display combines both frontal sources; SEA-AD medial and lateral entorhinal sites share the available entorhinal parcel. Atlas parcels provide broad anatomical proxies for the source dissections.")
    replace(91, "The zero-centred purple–orange blood scale differs", "The locally decoded zero-centred purple–orange blood scale differs")
    replace(92, "Braak stage {{CIT:92:1}} defines the high-pathology group in the clinical analysis, and the two clinical diagnoses used for stratification are the consensus cognitive diagnosis at death and the last diagnosis recorded before death.",
            "Braak stage {{CIT:92:1}} records neurofibrillary pathology. Cohort summaries retain the consensus cognitive diagnosis at death and the last diagnosis recorded before death.")
    rev["111"] = (
        "Five ROSMAP-trained full-composite models were evaluated separately in each SEA-AD region, retaining each model's prediction vector, donor order and cognitive target. Each regional set of five evaluations reused the same scoring donors; regional estimates remained separate because donor samples overlap. Spearman correlations assessed rank agreement and R² assessed prediction accuracy on the external cognitive scale (Fig. 3C; Table S4). Source anatomical slots and real donor communication inputs were retained; the model's regional input mapping used the prefrontal slot for frontoinsular and primary visual cortex. A separate foundation-component control reassigned ROSMAP cognitive scores before fitting and transport."
    )
    replace(114, "Five model predictions were averaged per donor; Pearson correlation, Spearman correlation and R² were calculated on each saved 762-donor ensemble.",
            "Five model predictions were averaged per donor; Pearson correlation, Spearman correlation and R² were calculated on each saved 762-donor ensemble. Figure 3A,B uses the primary staging-composite predictions, with display jitter confined to the observed rating categories and percentile boxes calculated from those same saved scores.")
    replace(126, "Figure 3C shows", "Figure 3D shows")
    replace(126, "Figure 3D displays", "Figure 3E displays")
    replace(141, "The two quantile fits used", "The product-term and quantile procedures excluded rank-deficient raw designs, designs with a nonfinite condition number or condition number above 1,000, and any non-intercept column with variance below 1 × 10−10. Quantile fitting allowed 5,000 iterations; an iteration-limit warning marked the pair unavailable. The two quantile fits used")
    replace(142, "Rebuilding the consensus without each method in turn returned 941 genes without the interaction term and 591 without the quantile regression, against 910 with all four, and none at all without either of the other two, with each reduced method set recalibrated separately. These counts describe a mixed-method association consensus, while the cell-type ordering survived dropping either product-term fit.",
            "The combination therefore retains the distinct partial-association, mediation and interaction estimands.")
    replace(152, "age and sex covariates", "age-at-death and sex covariates")
    rev["153"] = (
        "Raw serum peak areas were natural-log transformed; SomaScan plasma measurements retained the provider's log10 scale. Targeted brain proteins were provider-normalized log2 light/heavy peptide abundance ratios, median-centred within the source normalization. For each standalone serum/plasma ridge, missing or nonpositive input readings were replaced by half the smallest positive training value for that feature. Serum readings were then transformed; plasma readings retained their supplied scale. Features entered a fit when detected in at least half the training donors and their training standard deviation reached 0.10. Imputation constants, feature masks and standardization were estimated on training donors and applied unchanged to scoring donors."
    )
    replace(156, "protein labels illustrate contrasting cognitive associations within the complete measured panel.",
            "protein labels illustrate contrasting cognitive associations within the complete measured panel. The conditional brain-protein comparison fitted the 67-protein ridge on each outer fold's training donors using training-column mean imputation, finite/nonconstant feature selection and inner cross-validation. Out-of-fold protein scores and saved scored-fold-selected seed-42 tissue scores were compared with the cross-fitted pathology-adjusted cognitive target in 487 donors by partial Pearson correlation. Its original reference used 200 target-only permutations, holding scores fixed, with a one-sided add-one p-value (Table S5).")
    replace(159, "Rows follow processed-read-depth order and columns follow population-mean order.",
            "Population rows follow mean-difference order and donor columns follow processed-read-depth order; the two gene-set means occupy adjacent columns.")
    rev["164"] = (
        "The exploratory historical-decline comparison used level-trained blood scores in the assay-covered modelling donors. A single pathology-adjusted cognitive-level target was fitted across the full 253-donor serum or 346-donor combined-assay roster before the five ridge folds. Serum features used training-fold imputation, natural-log transformation, feature eligibility and standardization. The combined score used five full-panel platform ridges, their inner out-of-fold training predictions and five assay-coverage indicators as ten second-stage ridge inputs. The training-fold target mean was subtracted from each scoring prediction. The Rush Alzheimer's Disease Center (RADC) supplied the historical-decline residual independently of these molecular fits. Within-fold Spearman correlations were averaged on the Fisher-z scale with weights equal to fold sample size minus three; 2,000 within-fold outcome permutations supplied a two-sided add-one p-value. Donors with both measures numbered 248 and 321 (Fig. S6A; Table S6)."
    )
    replace(202, "Timing records use each assay's resolved draw dates; donors with multiple assays occur in multiple rows.",
            "Timing records use each assay's resolved draw dates; donors with multiple assays occur in multiple rows. A separate block retains the conditional brain-protein/tissue-score comparison and its original permutation protocol. The separate fusion comparison records its own target and score construction.")
    replace(203, "technical initializations reuse the frozen donor folds.",
            "technical initializations reuse the frozen donor folds. A separate exploratory blood block reports correspondence with RADC's historical-decline residual, retaining both assay rosters, target construction, all ten fold summaries and the original permutation readouts.")
    split = rev["68"].index("Clinical measurements supplied")
    clinical = rev["68"][split:]
    rev["68"] = rev["68"][:split].rstrip()
    spec = dict(baseline_sha256=BASELINE, revisions=rev,
                insertions=[dict(after=68, template=68, key="clinical_reference", text=clinical)], deletions=[165],
                moves=[dict(paragraph=46, after=39)], new_citations=[])
    # Fail before native composition if any existing citation is lost or duplicated.
    virtual = {i:rev.get(str(i),v) for i,v in original.items() if i not in spec["deletions"]}
    tokens = lambda values: Counter(re.findall(r"\{\{CIT:\d+:\d+\}\}", "\n".join(values)))
    if tokens(original.values()) != tokens(virtual.values()):
        raise ValueError("Original native citation occurrences changed")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "revision_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False)+"\n")
    (WORK / "virtual_prose.txt").write_text("\n".join(f"P{i} {v}" for i,v in virtual.items())+"\n")
    print(json.dumps({"revised_paragraphs":len(rev), "native_citations_preserved":sum(tokens(original.values()).values()),
                      "deletions":spec["deletions"], "moves":spec["moves"], "scientific_runs":0}))


if __name__ == "__main__":
    main()
