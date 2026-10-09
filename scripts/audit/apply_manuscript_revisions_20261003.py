"""Apply artifact-backed reporting and association-consensus revisions to the Word master."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from apply_typography import RAISED, raise_in_runs
from checks import REFUSE, check_numbers, check_style
from docx_lib import Docx, _style, _text
from edit_gate import preview
from review import callout_spans

MASTER = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

REPLACEMENTS = (
    ("Alzheimer's disease pathology is common", "Which cell types a model of cognition relies on and which change what pathology costs are separate questions, and a clinical decision needs a third, from someone still alive.", "We compared the cell populations a model relied on with expression associations involving pathology and cognition, and asked whether blood collected during life could predict cognitive resilience."),
    ("Alzheimer's disease pathology is common", ", and ranked two independent post-mortem cohorts at Spearman 0.460 and 0.5789.", ". The predictor ranked SEA-AD donors at Spearman 0.460, and its tabular component ranked PsychAD donors at 0.5789."),
    ("Alzheimer's disease pathology is common", "Against a comparison holding sampling depth fixed, seven cell types cleared, all neuronal, and the type the model relied on most was not among them.", "A consensus combining partial association, mediation and interaction analyses cleared a sampling-depth-preserving comparison for seven neuronal populations."),
    ("Alzheimer's disease pathology is common", "The cells the model relied on and the cells that changed what pathology costs were different sets.", "Brain expression and ante-mortem serum provided predictions of cognition and its pathology-adjusted component, while different cell populations led predictive reliance and the expression association consensus."),
    ("Alzheimer's disease (AD) pathology", "(Zammit et al., 2024)", "(Zammit et al., 2024)."),
    ("Ageing cohorts quantify", ", and one of those critiques recommends statistical moderation in its place, which is what the cell-type inference below estimates. Fitting one pathology-to-cognition relationship across a cohort assumes that relationship holds in every donor. A donor in whom a given burden costs less cognition than average then has that difference absorbed into the fitted line, where the residual should have kept it. We therefore treat the residual as a target only where a prediction is wanted, which is the ante-mortem arm. The cell-type inference rests instead on moderation, asking whether a cell type alters the slope relating pathology to cognition. Which cells that slope runs through is the practical question, and answering it needs the tissue resolved into the populations it is made of.", ". Statistical moderation asks whether expression changes the slope relating pathology to cognition. We examined cell-type expression through partial association, mediation and interaction analyses, combining their results into an association consensus, while the pathology-adjusted residual was the target of the ante-mortem prediction analyses. These questions require tissue resolved into its cell populations."),
    ("Ageing cohorts quantify", "In this study, we ask which cell populations a model of cognition depends on, whether those populations also moderate the pathology-to-cognition slope, and whether cognitive resilience is reachable from blood drawn while the donor was alive.", "In this study, we asked which cell populations a model of cognition relied on, which carried expression associations with pathology and cognition, and whether blood collected during life could predict cognitive resilience."),
    ("Resolving the tissue more finely", "Each of the five resilience studies above contrasts a cell measure between donors grouped by cognition at a given pathology burden, and none estimates moderation of the pathology-to-cognition slope. A population can therefore lead a model's ranking and still have no bearing on what pathology costs a donor.", "We therefore compared the model's cell-population dependencies with expression associations involving pathology and cognition in the same donors."),
    ("We tested all three questions", "Moderation was estimated separately, and the cell types that survived a comparison holding sampling depth constant were seven neurons and no glia.", "The expression association consensus was estimated separately, and seven neuronal populations cleared its sampling-depth-preserving comparison."),
    ("We tested all three questions", "To our knowledge, this is the first study to estimate both what a model of cognition depends on and what moderates the pathology-to-cognition slope in the same donors, at a granularity that carries the sparse SST- and NPY-expressing population as a cell type in its own right.", ""),
    ("We tested all three questions", "which part of it they carry.", "which part of it they carry. This design connected cell-type-resolved prediction, expression associations with the clinical record, and molecular measurements collected during life in the same cohort."),
    ("A second concern is", "-0.7504 The same reading", "-0.7504. The same reading"),
    ("A second concern is", "at 0.6591 and five to seven years before at 0.6373, against 0.6359 within the last year.", "at 0.6591 across 439 donors and five to seven years before at 0.6373 across 358, against 0.6359 across 365 within the last year."),
    ("Which cell types alter", "Which cell types alter the relationship between neuropathology and cognition is a separate question from what the model uses", "We compared expression associations with neuropathology and cognition against the cell types the model relied on"),
    ("Which cell types alter", "We addressed it with four methods whose results were combined,", "We combined four methods spanning partial association, mediation and interaction tests,"),
    ("Which cell types alter", "The ranking is what that combination supports, since the gene count itself rests on the two of the four that estimate a partial association and a mediated effect", "The consensus ranked these combined expression associations, and its thresholded gene counts depended on which methods were included"),
    ("All four circulating assays", "Those are rank readings on each assay's own held-out donors,", "Those are Pearson correlations on each assay's own held-out donors,"),
    ("Of 67 brain proteins", "Sixty-seven targeted brain proteins added to the full single-nucleus model on the same tissue and the same 487 donors, at a partial r of 0.1438 and z 3.198,", "A score from 67 targeted brain proteins was associated with cognitive resilience after conditioning on the single-nucleus model's prediction across 487 modelling donors, at a partial r of 0.1438 and z 3.198,"),
    ("Of 67 brain proteins", "and the same proteins in the same donors reached r 0.2597 by selected-reaction monitoring against near zero by tandem mass tag.", "and matching the training sample sizes at 188 donors gave a mean r of 0.2597 over 25 subsamples of the targeted panel, against 0.0988 for the discovery proteome measured by tandem mass tag. Each assay retained its own held-out scoring set and protein panel."),
    ("Cognition is predictable", "Cognition is predictable from post-mortem expression, and which cell types carry that prediction is a different question from which cell types change what pathology costs.", "Cell-type-resolved post-mortem expression predicted cognition, and serum collected during life predicted its pathology-adjusted component."),
    ("Cognition is predictable", "Effect modification of the pathology-to-cognition relationship, measured against a comparison that holds each cell type's sampling depth fixed, was cleared by seven cell types and all seven were neuronal.", "The combined expression, pathology and cognition consensus cleared its sampling-depth-preserving comparison for seven neuronal populations."),
    ("Two rankings of the same cell types", "A ranking by effect modification asks whether a cell type changes the slope relating pathology to cognition, which is a product term.", "An interaction term asks whether expression changes the slope relating pathology to cognition."),
    ("Two rankings of the same cell types", "The distinction is established in variable-selection theory, which calls the first prognostic and the second predictive", "Variable-selection theory calls these prognostic and predictive questions, respectively"),
    ("Two rankings of the same cell types", "We found no study that fits such a product term in neuropathology and cell-type expression.", "Here the interaction tests were combined with partial association and mediation, so the consensus ranked a broader set of expression associations."),
    ("Two rankings of the same cell types", "Three designs approach effect modification without estimating it, namely a residual outcome with donors sorted into latent classes, the same outcome with donors in quantile groups, and a decline slope used as a phenotype in its own right", "Prior resilience analyses used residual outcomes with donor groups or a decline slope as the phenotype"),
    ("Two rankings of the same cell types", ", so the pairing is what this design adds.", ". This design compared predictive dependencies with the mixed-method expression consensus in the same donors."),
    ("What these populations do", "Effect modification points at a class.", "The expression association consensus implicated a neuronal class."),
    ("In SEA-AD the sign", "This design keeps donors on a continuous scale and estimates a product term on the slope,", "The ROSMAP cell-type consensus kept donors on a continuous scale and combined association, mediation and interaction analyses,"),
    ("A harmonised ROSMAP atlas", "a slope that is modified", "expression associations with pathology and cognition"),
    ("Blood entered the model at five seams", " Given the ante-mortem panels alone, the same caution held for the architecture itself. A tabular base on their components reached the residual at a rank correlation of 0.3111 across the donors carrying more than one platform, and adding the encoder above that base changed it by -0.1189, with an interval from -0.2331 to -0.0077.", ""),
    ("The field has made these two estimates", "The field has made these two estimates one at a time. This design made both on the same donors, at a granularity that separates a sparse inhibitory population from the subclass it is usually counted inside.", "This study connected cell-type-resolved prediction with expression associations and blood measurements collected during life in the same cohort."),
    ("The field has made these two estimates", "Two rankings of the same cell types answer different questions and give different leaders, so what a model of cognition leans on and what changes the cost of pathology are separate facts about a cell type, and cell types compared at matched sampling depth are what decide which names survive.", "Predictive reliance and the expression association consensus identified different leading populations, with the latter compared against preserved sampling depth."),
    ("The field has made these two estimates", "What that measurement indexes is a donor's attained level of cognition, so it stratifies who is already resilient and leaves forecasting who will decline to a quantity neither assay carries.", "These measurements characterised attained cognition and resilience, and their prospective value depends on improvement over the cognitive assessment available at the same visit."),
    ("Prediction runs in two parts", "by 0.0343 in R2 across 25 paired folds at a combined p of 0.001596.", "by 0.0343 in R2 averaged over the five folds at each of five seeds."),
    ("Two accuracy figures are reported", "The interpretability analyses were computed on models trained under the first rule.", "The interpretability analyses were computed on models trained under the first rule. The stopping rule and aggregation for each accuracy figure are listed together (Supplementary Table 8)."),
    ("Comparisons were made fold by fold", "a paired Wilcoxon signed-rank test", "a one-sided paired Wilcoxon signed-rank test"),
    ("Comparisons were made fold by fold", ". Five paired folds cannot return a two-sided p below one in thirty-two. The per-seed tests are therefore reported in full, and the five seeds are combined by Stouffer's method, converting each seed's one-sided p to a z, summing and dividing by the square root of their number. Multiplicity across the twenty-two baselines was controlled by the Benjamini-Hochberg procedure", ". The alternative was higher model accuracy. Seed-specific tests were reported separately, since all seeds used the same donor folds. Five nonzero paired differences cannot give an exact one-sided p below one in thirty-two. Individual gene and protein analyses used the multiplicity procedure specified in their Methods, including Benjamini-Hochberg"),
    ("Comparisons were made fold by fold", " at a false-discovery rate of 0.05, with Bonferroni reported beside it, with both corrected and uncorrected values given.", " at the threshold stated for each analysis."),
    ("The first three are ordinary least squares", ", so the count rests on the two methods that estimate a partial association and a mediated effect, while the cell-type ordering survives dropping either product-term fit.", ", with each reduced method set recalibrated separately. These counts describe a mixed-method association consensus, while the cell-type ordering survived dropping either product-term fit."),
    ("A count of genes at a threshold", "and the pathology-to-cognition relationship inside which moderation is measured is unchanged because the two outcome variables move together.", "and the relationship between pathology and cognition was unchanged because those clinical variables were kept together."),
    ("A count of genes at a threshold", ", which is the whole estimand.", ", which is what this comparison tests."),
    ("The moderation result was carried", "The moderation result was carried to the external cohort in the regions whose co-pathology measures allow it.", "Interaction-sign concordance was tested in the external cohort's regions with the required co-pathology measures."),
    ("The moderation result was carried", "The reported quantity is the gap between the observed statistic and the distribution its permutation control gives, and every p is exact, which was checked before any floor draw was read.", "The reported quantity was the fraction of evaluable interaction signs agreeing with the fixed ROSMAP signs, minus the median from permutations within pathology strata. P-values were computed from the corresponding finite permutation controls."),
)

HEADINGS = {
    "Cell-type moderation of the pathology-to-cognition relationship": "Cell-type expression associations with pathology and cognition",
    "Moderation consensus across four methods": "Consensus of expression, pathology and cognition associations",
    "Abundance-preserving comparison for moderation": "Abundance-preserving comparison for the association consensus",
    "Moderation beyond the primary consensus": "External and communication interaction analyses",
}

RESULT = (
    "An encoder using the five blood panels together with autopsy pathology and demographic inputs "
    "predicted the cognitive composite at a mean within-fold Spearman correlation of 0.3382 across "
    "272 donors carrying at least two platforms. Its excess over the same architecture trained on "
    "shuffled outcome labels was 0.3612, with an interval from 0.2540 to 0.4806 and positive "
    "differences in all five folds. Against pathology-adjusted cognitive resilience, the excess "
    "was 0.0603 with an interval from -0.0089 to 0.1296. A tabular base on the blood components "
    "reached that residual at a rank correlation of 0.3111, and adding the encoder changed it by "
    "-0.1189, with an interval from -0.2331 to -0.0077. These fits retained their pathology and "
    "demographic inputs throughout (Methods, Blood-panel encoders)."
)
DISCUSSION = (
    "The encoder architecture accommodated the blood panels as its molecular input and predicted "
    "cognition when retrained with those panels, autopsy pathology and demographics. This joint "
    "input design demonstrated that the architecture could process the ante-mortem assays, while "
    "the separate serum models measured prediction from circulating molecules. On the "
    "pathology-adjusted target, the tabular blood predictor carried the stronger reading and "
    "adding the encoder reduced it. The target and the non-molecular inputs therefore define "
    "what each of these approaches contributes to the brain-and-blood comparison."
)
METHODS = (
    "The five blood platforms were also used as the entities of a separately trained encoder. "
    "Each platform's full-rank rotation was fitted on the outer fold's training donors, padded "
    "to the widest platform and accompanied by its coverage mask. Donors carrying at least two "
    "platforms entered the model, because the platform graph needed an edge, giving 272 donors. "
    "The inherited pathology-conditioned attention retained global pathology, amyloid and "
    "tangles, and the prediction head retained APOE, sex, age and their missingness indicators. "
    "The encoder without a tabular base was trained on the cognitive composite and separately "
    "on the pathology-adjusted residual, using five folds and four initialisation seeds. "
    "The checkpoint was selected by validation R2 on the scored fold, and the same selection "
    "rule was used for the outcome-permuted arm. Arm-minus-null Spearman differences were "
    "averaged over seeds within each fold, then intervals were built by resampling the five "
    "folds. A second residual arm added the encoder to a TabPFN base fitted on the blood "
    "components, with the increment measured against that base on the same folds."
)
TABLE_CAPTION = (
    "Supplementary Table 8 | Prediction accuracy, epoch selection and aggregation. Each accuracy "
    "estimate is paired with its source quantity, stopping rule, aggregation and artifact. "
    "The oracle figures are fold means, while the deployable headline pools predictions from "
    "both seeds. Repeated predictions of one donor remain technical reruns."
)


def unique_paragraph(doc: Docx, prefix: str, before: dict[int, str]) -> int:
    matches = [i for i, text in before.items() if text.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"anchor {prefix!r} matched {len(matches)} paragraphs")
    return matches[0]


def edits_for(doc: Docx) -> list[tuple]:
    before = {i: _text(paragraph) for i, paragraph in enumerate(doc.paras)}
    edits = []
    for prefix, old, new in REPLACEMENTS:
        index = unique_paragraph(doc, prefix, before)
        edits.append((index, old[:70], old, new, not new))
    for index, text in before.items():
        for old, new in HEADINGS.items():
            if old in text:
                edits.append((index, "heading/callout: " + old, old, new))
    caption = unique_paragraph(doc, "Figure 5 |", before)
    edits.extend([
        (caption, "separate external interaction panel", "The moderation result carried to the SEA-AD regions", "Interaction-sign concordance in the SEA-AD regions"),
    ])
    return edits


def add_paragraphs(doc: Docx) -> None:
    texts = {i: _text(p) for i, p in enumerate(doc.paras)}
    result_at = unique_paragraph(doc, "Whether the seams had simply", texts)
    doc.add_paragraph("BodyText", RESULT, after=result_at)
    texts = {i: _text(p) for i, p in enumerate(doc.paras)}
    discussion_at = unique_paragraph(doc, "Blood entered the model at five seams", texts)
    doc.add_paragraph("BodyText", DISCUSSION, after=discussion_at)
    texts = {i: _text(p) for i, p in enumerate(doc.paras)}
    methods_at = unique_paragraph(doc, "Blood was offered to the deployed estimator", texts)
    following = methods_at + 1
    while following < len(doc.paras) and _style(doc.paras[following]) != "Heading2":
        following += 1
    heading = doc.add_paragraph("Heading2", "Blood-panel encoders", before=following)
    doc.add_paragraph("BodyText", METHODS, after=heading)
    doc.add_paragraph("BodyText", TABLE_CAPTION)


def format_content(doc: Docx) -> None:
    for index, paragraph in enumerate(doc.paras):
        for first, last in callout_spans(_text(paragraph)):
            doc.bold_span(index, _text(paragraph)[first:last])
    for index, paragraph in enumerate(doc.paras):
        if _text(paragraph) in {RESULT, METHODS}:
            while raise_in_runs(doc, paragraph, RAISED[0]):
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    doc = Docx(MASTER)
    edits = edits_for(doc)
    if not preview(doc, edits, LEDGER, ROOT):
        raise SystemExit("edit preview refused; master unchanged")
    for label, text in [("blood result", RESULT), ("blood discussion", DISCUSSION),
                        ("blood methods", METHODS), ("supplement caption", TABLE_CAPTION)]:
        failures = [f for f in check_style(text) + check_numbers(text, LEDGER, ROOT)
                    if f.severity == REFUSE]
        if failures:
            raise SystemExit(f"{label}: {failures}; master unchanged")
        print("ADD", label, text)
    if args.dry_run:
        print("Dry run complete; master unchanged.")
        return
    for index, _, old, new, *deletion in edits:
        doc.edit(index, old, new, allow_restyle=bool(deletion and deletion[0]))
    add_paragraphs(doc)
    format_content(doc)
    doc.save()
    print("Saved", MASTER)


if __name__ == "__main__":
    main()
