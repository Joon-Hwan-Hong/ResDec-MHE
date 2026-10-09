"""Preview/apply the authorized one-paper editorial revision through the Word library.

Default execution previews the revision without changing the master. A temporary
candidate is saved through Docx.save and discarded to exercise the full guards.
Root reviews the claim/field map and executes --apply after the owners finish.
Scientific estimators, input matrices and result artifacts are never executed or
modified here. Governing rules: GOV01/02, ARC01/03/08, RES06/07/08, DIS01/04,
MET01/05/06, CAP01/03, VIS01/03/10 and AGT03/06; current author instructions
permit six substantive Discussion paragraphs in this one paper.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
import itertools

from checks import REFUSE, check_numbers, check_style
from docx_lib import CHECKED_STYLES, OM, SP, Docx, EditRefused, W, _style, _text
from edit_gate import preview
from review import callout_spans

MASTER = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = MASTER.parent / "number_ledger.json"
BASELINE_SHA256 = "71bfca3906b232eb7c1d2d4cbff7937cab3a5de5e504dd3a17685bd9c8af98d9"
DEFAULT_MANIFEST = (
    ROOT / "outputs/canonical/manuscript_figures/panel_caption_source_map.json"
)
CITE = re.compile(r"\{\{C:(\d+):(\d+)\}\}")
# These gene symbols carry native italics in the source manuscript. VGF names
# the measured protein here, and hyphenated population names retain roman type.
GENE_SYMBOLS = (
    "SST",
    "NPY",
    "NOS1",
    "PVALB",
    "VIP",
    "LAMP5",
    "PLP1",
    "CSF1R",
    "VAMP2",
    "SCN3B",
    "NEGR1",
    "SNAP25",
    "CNTNAP5",
    "MT-ND2",
    "NPY2R",
    "RELN",
    "APOE",
)
GENE_PATTERN = re.compile(
    r"(?<![\w-])(?:" + "|".join(map(re.escape, GENE_SYMBOLS)) + r")(?![\w-])"
)


def citation_nodes(paragraph):
    return [
        node
        for node in paragraph.iter(W + "sdt")
        if node.find(W + "sdtPr/" + W + "citation") is not None
    ]


def integrity(doc):
    return {
        "citations": Counter(
            etree.tostring(n, method="c14n", exclusive=True)
            for p in doc.paras
            for n in citation_nodes(p)
        ),
        "math": Counter(
            etree.tostring(n, method="c14n", exclusive=True)
            for n in doc.doc.iter(OM + "oMath")
        ),
    }


class Revision:
    """Construct paragraphs while relocating each native citation control intact."""

    def __init__(self, doc, manifest):
        self.doc = doc
        self.source = list(doc.paras)
        self.manifest = manifest
        self.fields = {
            (i, j): copy.deepcopy(node)
            for i, p in enumerate(self.source)
            for j, node in enumerate(citation_nodes(p))
        }
        self.relocations = []
        self.blocks = []
        self.claims = []

    def original(self, index):
        node = copy.deepcopy(self.source[index])
        for j, field in enumerate(citation_nodes(node)):
            run = etree.Element(W + "r")
            text = etree.SubElement(run, W + "t")
            text.text = f"{{{{C:{index}:{j}}}}}"
            field.getparent().replace(field, run)
        return _text(node)

    def edited(self, index, replacements=()):
        text = self.original(index)
        for before, after in replacements:
            if text.count(before) != 1:
                raise ValueError(f"P{index}: expected one span {before!r}")
            text = text.replace(before, after, 1)
        mapping = self.manifest.get("callout_map", {})
        if mapping:
            pattern = "|".join(
                re.escape(k) for k in sorted(mapping, key=len, reverse=True)
            )
            text = re.sub(pattern, lambda match: mapping[match[0]], text)
        return text

    def plain(self, text, style="BodyText", source=15, claim=None):
        paragraph = etree.Element(W + "p")
        donor = next(p for p in self.source if _style(p) == style)
        properties = donor.find(W + "pPr")
        if properties is not None:
            paragraph.append(copy.deepcopy(properties))

        # Only parenthetical Supplement references are shortened; running names stay full.
        def short(match):
            interior = re.sub(r"Supplementary Table (\d+)", r"Table S\1", match[1])
            interior = re.sub(r"Supplementary Figure (\d+)", r"Fig. S\1", interior)
            return "(" + interior + ")"

        text = re.sub(r"\(([^()]*)\)", short, text)
        text = text.replace("prefrontal-only component", "DLPFC-only dataset component")
        text = text.replace(
            "prefrontal-only donors", "donors from the DLPFC-only dataset component"
        )
        last = 0
        for match in CITE.finditer(text):
            self._runs(paragraph, text[last : match.start()])
            key = tuple(map(int, match.groups()))
            field = self.fields[key]
            paragraph.append(copy.deepcopy(field))
            self.relocations.append(
                {
                    "source_paragraph": key[0],
                    "field": key[1],
                    "destination": claim or text[:65],
                }
            )
            last = match.end()
        self._runs(paragraph, text[last:])
        self.blocks.append(paragraph)
        if claim:
            self.claims.append(
                {
                    "claim": claim,
                    "original_paragraph": source,
                    "new_text": _text(paragraph),
                }
            )
        return paragraph

    @staticmethod
    def _runs(paragraph, text):
        offset = 0
        for start, end in callout_spans(text):
            Revision._run(paragraph, text[offset:start])
            Revision._run(paragraph, text[start:end], bold=True)
            offset = end
        Revision._run(paragraph, text[offset:])

    @staticmethod
    def _run(paragraph, text, bold=False):
        if not text:
            return
        formats = []
        for match in re.finditer(r"\bR(2)\b", text):
            formats.append((*match.span(1), "superscript"))
        for match in re.finditer(r"×\s*10([−-]\d+)", text):
            formats.append((*match.span(1), "superscript"))
        for match in re.finditer(r"\bin silico\b", text, re.IGNORECASE):
            formats.append((*match.span(), "italic"))
        for match in GENE_PATTERN.finditer(text):
            formats.append((*match.span(), "italic"))
        boundaries = sorted({0, len(text)} | {x for a, b, _ in formats for x in (a, b)})
        for start, end in itertools.pairwise(boundaries):
            run = etree.SubElement(paragraph, W + "r")
            active = {kind for a, b, kind in formats if a <= start and end <= b}
            if bold or active:
                properties = etree.SubElement(run, W + "rPr")
                if bold:
                    etree.SubElement(properties, W + "b")
                if "italic" in active:
                    etree.SubElement(properties, W + "i")
                if "superscript" in active:
                    etree.SubElement(properties, W + "vertAlign").set(
                        W + "val", "superscript"
                    )
            node = etree.SubElement(run, W + "t")
            node.set(SP, "preserve")
            node.text = text[start:end]

    def keep(self, index):
        self.blocks.append(copy.deepcopy(self.source[index]))

    def heading(self, text, level=2):
        self.plain(text, f"Heading{level}")

    def figure(self, number):
        record = next(x for x in self.manifest["main"] if x["number"] == number)
        picture = self.plain("", "BlockText")
        caption = self.plain(
            record["caption"], "BodyText", claim=f"Figure {number} decoding"
        )
        return picture, caption, record

    def finish(self):
        body = self.doc.doc.find(W + "body")
        section = body.find(W + "sectPr")
        for child in list(body):
            if child is not section:
                body.remove(child)
        for node in self.blocks:
            body.insert(len(body) - int(section is not None), node)
        self.doc.paras = list(self.doc.doc.iter(W + "p"))


INTRODUCTION = [
    (
        6,
        (
            "Alzheimer's disease (AD) pathology is common in the ageing brain, and cognition varies among people carrying it. "
            "An autopsy series of 1,079 donors found neuropathology in 94 percent, with AD pathology "
            "accounting for about half of cognitive loss on average and 22 to 100 percent in individual "
            "donors {{C:6:0}}. Cognitive resilience describes maintained cognition in the presence of "
            "pathology and has been proposed as a therapeutic target complementary to pathology treatment "
            "{{C:6:1}}."
        ),
    ),
    (
        7,
        (
            "We asked which cell populations a model of cognition depends on, which populations show "
            "expression associations involving pathology and cognition, and whether serum collected "
            "during life predicts pathology-adjusted cognition. Ageing cohorts operationalize cognitive "
            "resilience through regression residuals or quantile matching, applied to cognitive level or "
            "rate of decline {{C:7:0}}. The construction and interpretation of these measures have been "
            "criticized {{C:7:1}}. Here cognitive resilience is the continuous residual after measured "
            "neuropathologies are regressed out of cognition. Cell-type-resolved single-nucleus RNA "
            "sequencing (snRNA-seq) lets us compare expression dependence with partial association, "
            "mediation and interaction analyses in the same donors."
        ),
    ),
    (
        8,
        (
            "Prior studies nominate different cellular correlates of resilience. Expression of genes "
            "associated with protective rare variants is enriched in inhibitory subclusters expressing "
            "SST and PVALB {{C:8:0}}, while proportions "
            "estimated from bulk tissue implicate PVALB-positive neurons {{C:8:2}}. Analyses separating "
            "resilience from resistance implicate astrocytes in maintained cognition at high pathology "
            "and excitatory neurons with oligodendrocyte precursors in low pathology at advanced age "
            "{{C:8:1}}. Multiregion chromatin analyses associate resilience with epigenomic integrity "
            "and the abundance of vulnerable excitatory populations {{C:8:3}}. Regulatory analyses "
            "across 687 donors implicate a glial programme separating resilient and demented donors "
            "at comparable neuropathological burden {{C:8:4}}."
        ),
    ),
    (
        9,
        (
            "The cellular resolution of a measurement determines which populations can be identified. "
            "Marker-defined inhibitory subclasses include SST, VIP, PVALB and LAMP5 populations "
            "{{C:9:0}}. Expression from a sparse population is averaged with other cells when they "
            "share a broader label. Histological studies reported relative sparing of neurons expressing "
            "nitric oxide synthase in some neocortical and hippocampal compartments {{C:9:1}}, with loss "
            "and other changes reported in entorhinal cortex, hippocampus and additional regions "
            "{{C:9:2}}. These observations motivate comparison of molecularly characterized populations "
            "across regions and annotation systems."
        ),
    ),
    (
        10,
        (
            "A population associated with an outcome and a population used by a predictor answer "
            "different questions. Prediction and explanation have distinct criteria {{C:10:0}}, as do "
            "clinical prognostic markers and markers of treatment benefit {{C:10:1}}. In the Religious "
            "Orders Study and Rush Memory and Aging Project (ROSMAP), education "
            "was associated with cognitive level and did not buffer the pathology-to-cognition association "
            "{{C:10:2}}. Predictors can also use shortcuts {{C:10:3}}; a bacterial phenotype model retained "
            "accuracy after known causal variants were excluded {{C:10:4}}. We therefore compare "
            "cell-population dependence of a predictor with gene-level expression associations involving "
            "pathology and cognition."
        ),
    ),
    (
        11,
        (
            "Measurements collected during life connect these molecular questions to clinical assessment. "
            "Brain-derived molecular profiles of resilience have been predicted from ante-mortem "
            "measurements {{C:11:0}}, and plasma markers associate with autopsy pathology {{C:11:1}}. "
            "A cerebrospinal-fluid model of cognitive impairment has also yielded a plasma surrogate "
            "{{C:11:2}}. We examine direct prediction of pathology-adjusted cognitive level from serum, "
            "association with cognitive change after the draw, and improvement over the cognitive "
            "assessment available at that visit."
        ),
    ),
    (
        12,
        (
            "We combined two ROSMAP snRNA-seq resources {{C:12:0}} into a shared whole-brain cell-type "
            "vocabulary {{C:12:1}}, giving 516 donors with expression, cognition and neuropathology. "
            "We evaluated prediction, expression zeroing and a mixed-method association consensus, "
            "then assessed transport to the independent Seattle Alzheimer's Disease Brain Cell Atlas "
            "(SEA-AD) {{C:12:2}} and PsychAD. Serum, "
            "plasma and monocyte measurements were available in 348 modelling donors, with additional "
            "assay donors used for held-out evaluation. Repeated cognitive assessments enabled separate "
            "comparisons of attained level, historical rate and change from the blood draw onward "
            "(Fig. 1)."
        ),
    ),
]


DISCUSSION = [
    (
        "This study identified cell-resolved and circulating molecular correlates of cognitive level and its component after adjustment for neuropathology. Expression-based predictors ranked donors by cognition in ROSMAP and independent cohorts. Different neuronal populations led the model's expression dependence and the consensus of partial association, mediation and interaction analyses. Serum collected during life predicted pathology-adjusted cognition in donors outside the modelling cohort."
    ),
    (
        "The sparse population expressing SST, NPY and NOS1 produced one of the largest prediction "
        "changes when its expression was zeroed in ROSMAP. Somatostatin populations have also been "
        "associated with cognition in prior ROSMAP work involving overlapping donors {{C:76:1}}. "
        "This expression profile provides a transcriptomic candidate for comparison with historical "
        "observations of relative sparing of neurons expressing nitric oxide synthase {{C:76:0}}. "
        "Its marker enrichment extended across SEA-AD regions. LAMP5-LHX6 and Chandelier cells appeared "
        "in cross-cohort attribution contrasts and among the seven neuronal populations exceeding "
        "their sampling-depth-preserving association comparison. VGF supplied a separate, previously "
        "nominated post-mortem brain-protein correlate {{C:90:0}}."
    ),
    (
        "Cognitive level and rate of change capture different aspects of a donor's trajectory. "
        "Cognitive loss accelerates near the end of life {{C:89:0}}, so the assessment nearest death "
        "samples a different window from earlier levels and longitudinal slopes. A tissue model "
        "trained directly on historical pathology-adjusted decline ranked 468 donors at a two-seed "
        "Spearman correlation of 0.2459 under scoring-fold checkpoint selection. In the subgroup "
        "defined by high pathology at death, the level-trained tissue prediction remained associated "
        "with pathology-adjusted cognition more than ten years earlier."
    ),
    (
        "Serum collected during life carried information about autopsy-defined pathology-adjusted cognition and subsequent cognitive change. A model trained on that cognitive level was associated with the rate from the draw onward at unadjusted r = 0.2380 in 86 held-out donors after the final assessment was excluded. Corresponding plasma and lipidome associations were undetected on their own scoring sets. Serum associations with strictly post-draw slope and incident dementia were undetected in analyses adjusting for cognition at draw and donor characteristics. For pathology-adjusted cognitive level, adding serum to the global cognitive composite measured at the draw increased prediction correlation by 0.0002 across 186 held-out donors. A separate serum classifier distinguished the clinical diagnoses among donors later found to carry Braak stage IV to VI pathology at death."
    ),
    (
        "Training used one cohort, and external tests supported donor ordering with poor absolute calibration; PsychAD evaluated the tabular predictor. The sparse population's identity varied between source annotations, and its expression-removal ranking was unresolved in SEA-AD. Expression zeroing measured dependence in a model retaining cell-type presence and communication inputs. Donor resampling assessed ranking variability, and donor reassignment supplied a sampling-depth-preserving reference for expression associations. Blood integration produced undetected accuracy changes at the tested components. The positive blood-encoder cognition result used joint blood, autopsy-pathology and demographic inputs; standalone assay ridges evaluated circulating measurements."
    ),
    (
        "The study's strength is the donor-level comparison of cell-type expression, predictive dependence and pathology-adjusted cognition, connected to ante-mortem assays and independent cohort evidence. Native-annotation analyses and sampling-depth-preserving comparisons in independent cohorts would test which neuronal findings generalize. Independent prospective studies should validate whether serum improves prediction of cognitive change beyond the global cognitive composite obtained at the blood draw."
    ),
]


# Each tuple names an existing evidence family; all estimates retain their original
# source contract unless the approved review documents a factual correction.
RESULTS = [
    (
        "Prediction of cognitive phenotypes from post-mortem expression",
        [
            (
                15,
                (
                    "We modelled the global cognitive composite nearest death in 516 ROSMAP donors, "
                    "450 sampled only in prefrontal cortex. Each donor contributed cell-type expression "
                    "profiles, sampled nuclei and communication features. A tabular predictor supplied a "
                    "base prediction, and an encoder added a prediction of its training residual, using "
                    "expression together with three pathology variables and APOE, sex and age metadata "
                    "(Fig. 1B; Methods, Prediction model, training and evaluation). This encoder residual "
                    "is the difference between observed cognition and the base prediction. Cognitive "
                    "resilience is a separate outcome, the residual after cognition is regressed on measured "
                    "neuropathologies (Fig. 1C; Methods, Outcome variables and the resilience target). "
                    "With the checkpoint selected within the training portion of each frozen fold, the "
                    "hybrid achieved pooled out-of-fold R2 0.4266 over two seeds. The tabular base achieved "
                    "0.4229 (Fig. 2A)."
                ),
            ),
            (
                16,
                (
                    "The matched nested comparison with TabPFN-2.6 gave a mean fold margin of 0.0026 "
                    "at p 0.80. Four residual-target variants gave margins from -0.0052 to -0.0380, with "
                    "none resolved by their paired tests (Table S7). Scoring-fold checkpoint selection gave "
                    "a seed-42 fold mean of 0.4550. Full benchmark, sample-size and domain comparisons "
                    "are reported with their own stopping rules and seed aggregations (Fig. S1; Tables S4 "
                    "and S8). The five-seed benchmark uses the same frozen donor folds at every seed "
                    "(Methods, Baselines and statistical comparison)."
                ),
            ),
            (
                19,
                (
                    "To test generalization, we applied the ROSMAP predictor to 77 SEA-AD prefrontal donors. The tabular base ranked them at Spearman 0.441 [0.244, 0.619] and the hybrid at 0.460 [0.263, 0.640], both at p 0.0005 from 2,000 outcome permutations. The tabular base trained on shuffled ROSMAP scores gave 0.019 [-0.229, 0.247] (Fig. 2B). Absolute calibration was poor, with R2 -1.83 and -2.48; recalibration within SEA-AD gave 0.158 and 0.161 (Methods, Transfer to the SEA-AD cohort)."
                ),
            ),
            (
                20,
                (
                    "For a second independent test, the tabular predictor was transported to 762 PsychAD "
                    "donors from the Mount Sinai collection. Their 6,320,459 nuclei were mapped under the "
                    "same reference and configuration, with mean assignment confidence 0.9765. The shared "
                    "feature set retained 1,904 of the deployed 2,000 features. Against the oriented clinical "
                    "dementia rating, rank correlation was 0.5789, and against its pathology-adjusted residual "
                    "it was 0.3380 (Fig. 2C). The residual estimate was 4.71 standard deviations above a "
                    "200-draw context-label permutation null with standard deviation 0.0716. Within the "
                    "320 donors with a primary AD diagnosis it was 0.3427. The contrast with 128 donors "
                    "with other primary causes and little AD pathology gave a Fisher-z difference of 0.2012 "
                    "against a detectable 0.2959 (Methods, Transfer to the PsychAD cohort)."
                ),
            ),
            (
                21,
                (
                    "Reverse transport evaluated the tabular base with the same deployed feature space. "
                    "A SEA-AD context of 77 donors ranked 516 ROSMAP donors at Spearman 0.4122, compared "
                    "with 0.4295 in the forward direction from a context of 412. Both reached the floor of "
                    "their 200-draw context-label permutation controls. Absolute calibration was poor in "
                    "both directions, with R2 -0.5235 and -3.4116 (Methods, Transfer to the SEA-AD cohort)."
                ),
            ),
            (
                24,
                (
                    "We assessed technical associations with cognitive prediction using separate control "
                    "matrices. The 92-column technical and compositional block predicted cognition at "
                    "R2 -0.0013 and model output at 0.0696. A technical-only block augmented with "
                    "mitochondrial and ribosomal fractions increased target prediction from -0.0096 to "
                    "0.0013, the latter above its own permutation reference (Fig. 2F). A separate "
                    "technical block of 63 columns predicted cell-type expression PC1 at R2 0.0436 "
                    "to 0.7587, compared with -0.0051 to 0.0386 from age, sex and education "
                    "(Fig. S2A; Methods, Technical and compositional covariates)."
                ),
            ),
            (
                25,
                (
                    "ROSMAP contributed 3,975 dated cognitive visits from the modelling donors. The "
                    "prediction correlated with cognition three to five years before death at 0.6591 in "
                    "439 donors and five to seven years before death at 0.6373 in 358, compared with "
                    "0.6359 in 365 during the final year. Holding the death composite fixed gave partial "
                    "correlations from 0.1480 in the second year to 0.3067 in the third to fifth years "
                    "(Fig. 2D). Against the earliest assessment, a median 7.36 years before death, the "
                    "partial correlation was 0.1319 against a detectable 0.1231. Against historical rate "
                    "in 468 donors it was -0.0434 against a detectable 0.1292; the death composite itself "
                    "correlated with that rate at -0.7504 (Fig. S5A; Methods, Prediction against cognition "
                    "before death)."
                ),
            ),
            (
                25,
                (
                    "We also compared the prediction with earlier cognition adjusted using pathology "
                    "measured at death, within fixed thirds of that death-time burden. In the high-burden "
                    "third, correlations ranged from 0.5508 during the final year to 0.4414 ten to fifteen "
                    "years earlier, exceeding each group's detectable effect across seven scored intervals. "
                    "In the low-burden third they fell from 0.2759 to 0.0371. Residual spread narrowed "
                    "with lag, from 1.0861 to 0.5761 in the high-burden third (Fig. 2E)."
                ),
            ),
            (
                None,
                (
                    "A separate tissue model was trained directly on historical pathology-adjusted "
                    "rate of change in the 468 donors with an eligible cognitive slope. Checkpoints were "
                    "selected on each scored fold. Across seeds 42 and 21, the ten fold-seed estimates "
                    "had positive R2, with mean 0.0698 and Fisher-z Spearman 0.2459. The seed-42 "
                    "retraining permutation control is reported separately from this two-seed aggregate "
                    "(Fig. S6A; Table S7; Methods, Outcome variables and the resilience target)."
                ),
            ),
        ],
    ),
    (
        "Cell-population expression dependence, identity and transport",
        [
            (
                28,
                (
                    "We tested cell-population dependence by setting one cell type's pooled and per-region expression profiles to zero at prediction time and scoring the same donors. The base prediction remained fixed for the residual-arm comparisons (Fig. 1D; Methods, In silico ablation). Whole-model costs correlated with the number of selected features per type at Spearman 0.8118. Residual-arm costs correlated oppositely, at -0.5500, p 0.0273 across the 16 median-present types. Residual-arm costs were baseline-minus-zeroed R2 for the raw cognitive composite."
                ),
            ),
            (
                32,
                (
                    "The sparse SST- and NPY-expressing population, with median two nuclei per modelling donor, ranked among the leading three in all five training seeds, with ranks 1, 1, 2, 1 and 2. Mean expression-zeroing costs across cell types ranged from -0.00108 to 0.01512 in R2 (Fig. 3A). Across 500 donor resamples, the ordering correlated with the full-data ordering at Spearman 0.5735, compared with -0.0147 after outcome shuffling (Methods, Stability and adversarial checks on the ordering)."
                ),
            ),
            (
                33,
                (
                    "When the model was trained on pathology-adjusted cognition, the same population "
                    "had ranks 1, 1, 1, 2 and 1 over five seeds. LAMP5-LHX6 and Chandelier cells entered "
                    "the leading three once, compared with three times for the composite, and a "
                    "fibroblast population entered it five times compared with none. Rank correlations "
                    "with median nuclei per donor ranged from -0.7412 to -0.8265 "
                    "(Methods, Stability and adversarial checks on the ordering)."
                ),
            ),
            (
                34,
                (
                    "To characterize the sparse SST- and NPY-expressing population, we ranked each donor's cell types by marker expression. Among 327 of the 405 donors in the DLPFC-only dataset component carrying its cells, it led on SST in 82.6 percent, NPY in 82.6 percent and NOS1 in 80.4 percent, at median rank one. PVALB, VIP and LAMP5 leadership was 3.4, 2.8 and 6.7 percent (Fig. 3B). In the multiregion-only component, SST leadership was 1.4 percent, a difference of 81.1 points. Among donors with detectable markers, leadership was 100.0 percent for SST, 99.6 for NPY and 93.9 for NOS1. The same procedure gave VIP leadership of 97.3 percent for caudal ganglionic eminence (CGE) interneurons, PLP1 leadership of 99.5 percent for oligodendrocytes and CSF1R leadership of 100.0 percent for microglia (Methods, Marker identity and planted-signal recovery)."
                ),
            ),
            (
                29,
                (
                    "We tested recovery by adding a target-correlated signal to sparse and dense "
                    "populations and retraining. At two of three sparse planting strengths, the planted "
                    "type ranked first at 12.5 and 14.9 standard deviations above the other types. "
                    "At the third it ranked third, at 1.44 standard deviations and 0.52 times the "
                    "observed span. Astrocytes, with median 519 nuclei per donor, never ranked above "
                    "fifth and had a maximum distance of 0.08 standard deviations (Fig. 3C; Fig. S3C)."
                ),
            ),
            (
                36,
                (
                    "We restricted expression zeroing to the 405 donors present only in the DLPFC dataset component. Both this perturbation and cohort-wide zeroing were scored on those same 405 donors. The sparse population remained among the leading three in all five seeds and first in three. Costs were 0.00209, 0.01846, 0.01082, 0.03672 and 0.00547, compared with 0.00267, 0.01782, 0.01045, 0.03409 and 0.00849 when all 516 donors' expression rows were zeroed (Fig. 3D). Random subsets of this size gave top-three frequencies from 0.967 to 1.000."
                ),
            ),
            (
                41,
                (
                    "We applied the marker comparison to the ten SEA-AD regions. The sparse SST- and NPY-expressing population led on SST in nine regions, including 95.1 percent of superior temporal, 94.7 percent of middle temporal and 93.8 percent of prefrontal donors, followed by 89.6 percent in medial entorhinal and 64.1 percent in angular gyrus. Hippocampal SST was undetected in 76.5 percent, while the microglial CSF1R control led in 97.5 percent (Fig. S4A)."
                ),
            ),
            (
                42,
                (
                    "Expression-removal ordering transported to SEA-AD at mean Spearman -0.1080, "
                    "compared with 0.3415 across ROSMAP retrainings. The reference for a 16-type "
                    "ordering had mean -0.0012 and standard deviation 0.2609 (Fig. 3E). At a "
                    "native-label purity threshold, a whole-model accuracy-difference measure reached "
                    "0.3700, while residual-arm rank transport remained -0.0293 across nine types. "
                    "The sparse population ranked fifteenth of sixteen for profile agreement and "
                    "was excluded by the restrictions producing that accuracy recovery. Native-label "
                    "marker comparisons gave SST and NPY leadership of 90.1 and 94.1 percent across "
                    "322 ROSMAP donors, with a lift over chance of 64.8 compared with 11.1 under "
                    "the shared taxonomy; SEA-AD subclass labels gave 65.0 and 68.6 percent "
                    "(Methods, Transfer to the SEA-AD cohort)."
                ),
            ),
        ],
    ),
    (
        "Cell-type expression associations with pathology and cognition",
        [
            (
                47,
                (
                    "We tested gene expression against cognition and pathology in the 516 modelling "
                    "donors, combining partial association, mediation and two interaction methods "
                    "into a consensus (Fig. 1E; Methods, Consensus of expression, pathology and "
                    "cognition associations). Deep-layer intratelencephalic neurons had 225 consensus "
                    "genes, medial ganglionic eminence (MGE) interneurons 164, deep-layer corticothalamic and 6b neurons 137, "
                    "upper-layer intratelencephalic neurons 128 and CGE interneurons 67. Each exceeded "
                    "the largest count from twenty donor-reassignment draws (Fig. 4A). Across the "
                    "16 present cell types, counts correlated with median nuclei at Spearman 0.7314."
                ),
            ),
            (
                48,
                (
                    "Each donor's whole expression profile was reassigned to another clinical record, "
                    "preserving each cell type's sampling depth, undetected fraction and method "
                    "coverage. All four methods were recomputed for every draw (Methods, Abundance-preserving "
                    "comparison for the association consensus). Seven of the 16 present types exceeded "
                    "their own reference on both graded statistics: CGE and MGE interneurons, "
                    "LAMP5-LHX6 and Chandelier cells, deep-layer corticothalamic and 6b, deep-layer "
                    "intratelencephalic, deep-layer near-projecting and upper-layer intratelencephalic "
                    "neurons. None of the five glial or four remaining populations met that criterion "
                    "(Fig. 4B). Median nuclei ranged from 36 to 1,037 among the seven, overlapping "
                    "astrocytes at 519 and oligodendrocytes at 540. The strongest gene-level association "
                    "was in corticothalamic and 6b neurons, at p 3.65 × 10−7 on median 60 nuclei; "
                    "near-projecting neurons followed on median 36 nuclei."
                ),
            ),
            (
                49,
                (
                    "A separate product-term analysis compared expression/pathology interaction signs "
                    "with SEA-AD. Excess sign concordance over region-specific permutation references "
                    "was 0.1942 in middle temporal gyrus (81 donors, p 0.0280), 0.2026 in medial "
                    "entorhinal cortex (78 donors, p 0.0210) and 0.2338 in prefrontal cortex (77 donors, "
                    "p 0.1878; Fig. 4C). The corresponding reference medians and 95th percentiles were "
                    "0.734/0.919 and 0.690/0.875 in the first two regions. The regions share donors "
                    "and are reported separately. The excess over a control set of cell types ranged "
                    "from 0.0194 to 0.0909, with smallest p 0.3377. Composition-adjusted communication "
                    "interaction tests did not localize the relationship to directed ligand-receptor "
                    "channels; a single middle-temporal component accounted for 54 percent of channel "
                    "variance (Methods, External and communication interaction analyses)."
                ),
            ),
            (
                43,
                (
                    "We compared cross-cohort attribution agreement with gene-label permutation references. Under a zero attribution reference, LAMP5-LHX6 and Chandelier cells had positive contributions in all 30 region-method cells, with mean margin 0.0588 compared with 0.0285 for the next population. Its abundance correlation was 0.0882, p 0.7452. The donor-mean reference gave aggregate margin 0.0109, positive in a minority of regions. Under that reference, LAMP5-LHX6 and Chandelier cells' integrated-gradients contribution was 0.0255, positive in nine of ten regions on median 47 nuclei, compared with 0.0220 for oligodendrocytes and 0.0180 for astrocytes. Contribution versus abundance was 0.1706 (Fig. 4D; Fig. S4B). Structureless inputs reproduced attribution rankings in both cohorts and the leading type in seven of eight methods (Fig. S3; Methods, Gene-level attribution of the prediction)."
                ),
            ),
        ],
    ),
    (
        "Measurements collected during life and tissue-protein context",
        [
            (
                53,
                (
                    "We modelled cognitive resilience from four circulating assays and a monocyte "
                    "transcriptome, fitting on modelling-cohort assay donors and scoring donors "
                    "outside that cohort. Within the 516 modelling donors, 348 carried an assay: "
                    "253 a serum metabolome, 252 oxylipins, 214 a lipidome, 173 a plasma proteome "
                    "and 141 a monocyte transcriptome. Dated draws preceded death by median "
                    "3.00 years in 343 donors (Fig. 1F; Table S3). Each assay retains its own "
                    "fitting and scoring population (Methods, Ante-mortem assays and clinical analyses)."
                ),
            ),
            (
                54,
                (
                    "Held-out Pearson correlations with cognitive resilience were 0.3897 for the "
                    "serum metabolome (194 donors), 0.2393 for the lipidome (155), 0.1916 for "
                    "oxylipins (192) and 0.1242 for plasma proteomics (710). The monocyte estimate "
                    "was -0.1599 in 107 donors against a detectable 0.2680 (Fig. 5A). Calibration "
                    "differed: serum R2 was 0.1245, oxylipins -0.0005 and plasma -0.1412 "
                    "(Table S3). Plasma-covered modelling donors had cognition 0.53 standard "
                    "deviations below the 343 without it, p 3.0 × 10−9."
                ),
            ),
            (
                56,
                (
                    "Serum predicted ten of 67 targeted post-mortem brain proteins after correction in 195 donors outside the modelling cohort (Fig. 5C). The serial mediation through brain protein was undetected, and plasma/brain correspondence for the same molecules was undetected in 462 donors. The 67-protein out-of-fold SRM score correlated with cognitive resilience conditional on the cached best-epoch single-nucleus model prediction in 487 modelling donors, at partial r 0.1438 and z 3.197 (Methods, Blood-to-brain and cross-assay analyses). At matched training size 188, twenty-five SRM subsamples gave mean r 0.2597 compared with 0.0988 for the discovery proteome. Each retained its own panel and scoring set. Across 62 proteins measured by both mass-spectrometry platforms, median agreement was r 0.1653 and VGF was second-highest at 0.6429."
                ),
            ),
            (
                57,
                (
                    "VGF in post-mortem SRM brain tissue correlated with cognitive resilience from r 0.2695 unadjusted to 0.2831 after age, sex, post-mortem interval, education and APOE4 adjustment in 487 donors (Fig. 5B). Prior network and mouse work nominated VGF as an AD regulator {{C:57:0}}. VGF's correspondence with cell-type expression-removal ordering was Spearman 0.2941, p 0.2688 across 16 types. CGE interneurons ranked sixth for removal and second for VGF; VGF versus global pathology burden was r -0.2929."
                ),
            ),
            (
                68,
                (
                    "On the 346 donors carrying analyzable blood assays, we compared molecular "
                    "predictions with earlier cognitive level and historical rate, holding cognition "
                    "at death fixed. The five-platform score correlated with earliest cognition "
                    "at partial r 0.2701, a median 7.44 years before death, compared with 0.1737 "
                    "for the tissue prediction on the same donors. Against rate, the blood partial "
                    "was 0.0014 in 317 donors with eligible slopes, against a detectable 0.1568; "
                    "the level comparison's detectable correlation was 0.1501 (Fig. 5D; Fig. S5B)."
                ),
            ),
        ],
    ),
    (
        "Temporal, clinical and model-integration comparisons",
        [
            (
                None,
                (
                    "We assessed the level-trained serum predictor against change from the blood "
                    "draw onward, excluding the final assessment from each slope. Among 86 held-out "
                    "donors with at least three remaining dated assessments over at least one year, "
                    "Pearson r was 0.2380, z 2.231 and permutation p 0.0149. Bonferroni correction "
                    "over the three circulating-assay comparisons gave 0.0448. Corresponding plasma "
                    "and lipidome estimates were 0.0099 in 423 donors and 0.0652 in 66 (Fig. 6D; "
                    "Fig. S6C). These score–slope associations were unadjusted for cognition at draw "
                    "(Methods, Ante-mortem assays and clinical analyses)."
                ),
            ),
            (
                67,
                "In a larger post-draw plasma evaluation, 528 of 710 held-out donors had three or more visits from their draw onward. Plasma predictions correlated with rate at 0.0179 against a detectable 0.1217. The global cognitive composite at the draw correlated with rate at 0.2626 in the 527 donors carrying that assessment (Fig. 6D).",
            ),
            (
                67,
                "A separate serum evaluation adjusted the post-draw slope comparison for cognition at the draw, age, sex, education and visit count. In 175 donors the partial correlation was 0.1138, p 0.1394, against a detectable 0.2160 (Fig. 6D). Among 213 donors cognitively normal at draw, a serum signature evaluated against subsequent dementia conversion had hazard ratio 0.8618 [0.6530, 1.1372], p 0.2931, across 45 events. Adding it to age, sex, education and cognition at draw changed the C-index from 0.7046 to 0.7123, with likelihood-ratio p 0.2919 (Fig. S6E).",
            ),
            (
                64,
                (
                    "We trained separate serum logistic classifiers to distinguish cognitively normal donors from donors with dementia in the autopsy-defined Braak stage IV to VI stratum. The five-fold serum AUC was 0.6415 [0.5610, 0.7249] in 209 donors. In 113 donors carrying both measurements, the diagnosis-trained serum classifier had AUC 0.7083 and the cached nested tissue prediction of raw global cognition had AUC 0.8665; their paired difference was 0.1575, p 0.013 (Fig. 6A; Methods, Ante-mortem assays and clinical analyses)."
                ),
            ),
            (
                65,
                (
                    "Adding the serum classifier score to the tissue-score diagnostic model gave likelihood-ratio p 0.0224 in those 113 donors. Score agreement was Spearman 0.2800 compared with 0.1860 from the shared-quantity reference. The excess was 0.0940 [-0.0516, 0.2397]. The recorded operating point flagged 27 donors, 12.9 percent, including 11 cognitively normal donors, with observed enrichment 1.61 fold (Fig. S7A). Demographic predictors had AUCs 0.4647, 0.4946 and 0.5383, and their joint model 0.4502 [0.3601, 0.5432]. Tangle density had AUC 0.7691 in the wider 209-donor stratum (Fig. S7B)."
                ),
            ),
            (
                65,
                (
                    "To compare molecular prediction with prior cognitive assessment, we used "
                    "the global cognitive composite nearest three years before death, accepting "
                    "the selected visit when it was at least one year earlier. On 271 matched "
                    "scoring donors, mean fold R2 was 0.3424 for that cognitive predictor and "
                    "0.1321 for the cached scoring-fold-selected seed-42 tissue predictor, both "
                    "evaluated against pathology-adjusted cognitive level (Fig. 6B). In a separate "
                    "held-out two-stage comparison, serum added 0.0002 in correlation over the "
                    "global cognitive composite at its draw visit across 186 donors; post-mortem "
                    "SRM added 0.0111 across 333 donors using the nearest-three-year assessment "
                    "(Fig. 6C; Methods, Ante-mortem assays and clinical analyses)."
                ),
            ),
            (
                60,
                (
                    "We supplied the five-platform blood signature to the tissue predictor at "
                    "five model components. Appending it to the tabular base raised R2 by 0.0203; "
                    "content and whole-record permutations gave 0.0222 and 0.0144. The content "
                    "contrast was -0.0019 [-0.0116, 0.0065]. Platform tokens gave a four-seed "
                    "contrast of 0.0028 [-0.0112, 0.0169], and contrastive pairing gave -0.0036 "
                    "[-0.0446, 0.0379]. A synthetic outcome-containing block raised R2 by "
                    "0.1526 [0.0925, 0.2164] in all five folds (Fig. 6E). The full control, "
                    "conditioning and targeted-brain-panel estimates are reported in Fig. S8 "
                    "(Methods, Ante-mortem assays as model inputs)."
                ),
            ),
            (
                63,
                (
                    "A separately trained encoder using blood panels, autopsy pathology and "
                    "demographics predicted raw global cognition at mean within-fold Spearman "
                    "0.3382 in 272 donors carrying at least two assays. Its excess over a "
                    "label-shuffled arm was 0.3612 [0.2540, 0.4806], positive in all five folds. "
                    "For pathology-adjusted cognition, the excess was 0.0603 [-0.0089, 0.1296]. "
                    "A blood tabular base reached that residual at 0.3111; adding the encoder "
                    "changed it by -0.1189 [-0.2331, -0.0077] (Fig. S9; Methods, Blood-panel "
                    "encoders)."
                ),
            ),
        ],
    ),
]


METHOD_EDITS = {
    105: [
        (
            "Rebuilding on either cohort's own vocabulary costs no data. Every barcode joins, and the alternative pseudobulk tensors are already written for seven rosters, among them ROSMAP's own state annotation at ninety-five levels, the SEA-AD subclass recode at fifteen, and the multiregion resource's subclass and subtype tiers at thirty-four and sixty-seven. The feature producer takes the cell-type column and the roster as arguments and passes both to the tensor writer, so a native partition is a configuration change followed by one retraining run. Every result here sits on the shared supercluster partition.",
            "Marker comparisons were also made under native annotation vocabularies, including ROSMAP's ninety-five-state partition, SEA-AD's fifteen-subclass recode and the multiregion resource's thirty-four-subclass and sixty-seven-subtype tiers. Prediction and expression-association results in this manuscript use the shared supercluster partition.",
        )
    ],
    108: [
        (
            "which stipulates how a quantity was built and settles nothing about whether the residual is resilience itself",
            "the operational outcome used for the assay predictions",
        )
    ],
    111: [
        (
            "The first Results section takes the composite as its target and the ante-mortem sections take this residual.",
            "The primary tissue predictor targets the cognitive composite. Residual-target variants, the historical decline model and each assay comparison are identified by their own targets.",
        )
    ],
    113: [
        (
            "Inside each fold, a tabular foundation model, TabPFN {{C:113:0}}, in the TabPFN-2.6 release rather than the later TabPFN-3 {{C:113:1}}, was fitted on the 2,000 features that gradient-boosted trees ranked most important among that fold's training donors, which reads the training donors as an input and returns a prediction with no gradient training of its own. Its prediction was then held fixed.",
            "Inside each fold, the tabular foundation model TabPFN-2.6 {{C:113:0}} was fitted on the 2,000 features that gradient-boosted trees ranked most important among that fold's training donors. TabPFN reads the training donors as input and returns predictions without gradient training of its own. Its prediction was then held fixed. TabPFN-3 is a subsequent release {{C:113:1}}.",
        )
    ],
    115: [
        (
            "Training on a residual asks the encoder only for the part of cognition the tabular model misses, so its margin over that model is small by construction. A baseline comparison therefore has to be made on the margin, since the composite accuracy is dominated by the base.",
            "The encoder target is the difference between cognition and the training-only out-of-fold base prediction. The combined prediction adds the encoder output to the fixed base. The incremental comparison evaluates that addition.",
        )
    ],
    118: [
        (
            "Five random seeds were run and every figure below is aggregated across them, with the five folds of a seed trained in parallel across two graphics cards.",
            "The main expression-dependence analysis used five training seeds. Nested accuracy used two seeds, selected-epoch references may use seed 42 alone, and the blood encoder used four seeds; each result states its aggregation. The five folds of a seed were trained in parallel across two graphics cards.",
        )
    ],
    119: [
        (
            "which is the model's ceiling and flatters any model with an epoch axis",
            "the scored-fold-selected estimate",
        ),
        (
            "which is what a donor outside the study would receive",
            "the nested estimate",
        ),
        (
            "so subtracting one from the other does not give the selection premium",
            "and their difference combines stopping-rule and aggregation changes",
        ),
        (
            "Margins over a baseline use the second figure, since TabPFN has no epoch axis and so receives no selection premium.",
            "The main nested comparison uses the second stopping rule. Scalar premium subtraction in the extended oracle benchmark is a sensitivity calculation.",
        ),
    ],
    122: [
        ("as a confirmatory comparison", "as the extended benchmark comparison"),
        (
            "The three feature sets stand apart, and only the third contains the other two.",
            "The feature sets were expression, composition and their concatenation with graph summaries.",
        ),
    ],
    123: [
        (
            "Comparisons were made fold by fold with a one-sided paired Wilcoxon signed-rank test on the per-fold R2.",
            "Extended oracle benchmark comparisons used a one-sided paired Wilcoxon signed-rank test on per-fold R2. Nested variant/base comparisons in Table S7 used two-sided paired t-tests on the five fold summaries.",
        )
    ],
    125: [
        (
            "and destroys only the pairing of a donor's expression with that donor's cognition",
            "and breaks the pairing of the molecular inputs with cognition",
        ),
        (
            "was also run at a small fraction of the cost and is reported only where the full retraining null was infeasible",
            "was also run and is labelled as an inference-only control where reported",
        ),
    ],
    127: [
        (
            "Every control below varies one property of the problem and holds the rest of the pipeline fixed.",
            "The following controls evaluated cohort size, expression dimensionality and residual expression contrasts.",
        ),
        (
            "A low number would mean the model reads a global tissue-state axis.",
            "The resulting accuracy curve is compared with the full-feature reference.",
        ),
    ],
    128: [
        (
            "Localisation was bounded from two directions.",
            "Prediction-error groups were compared at gene level.",
        ),
        (
            "Per cell type, the accuracy an equal division among the present roster would give was computed and compared against what removing each cell type actually costs, with the drop each cell type could resolve at five folds taken as its own per-fold standard deviation scaled for eighty percent power.",
            "Table S2 retains the arithmetic reference obtained by dividing the oracle accuracy by the number of median-present cell types, alongside measured expression-zeroing costs and their detectable drops. Detectable drops use each type's fold standard deviation at eighty percent power.",
        ),
    ],
    129: [
        (
            "and an effect size is reported beside every contrast because ten correlated comparisons at five folds have little power",
            "with an effect size beside each contrast",
        )
    ],
    131: [
        (
            "A block of 92 donor-level nuisance columns was assembled, and it is enumerated in full below, since a category name can cover a column the block does not hold.",
            "The nuisance target/prediction analysis used 92 technical and compositional columns.",
        ),
        (
            "A separate block therefore adds the mitochondrial and ribosomal expression fractions, computed from the 12 mitochondrial and 4 ribosomal genes in the deployed panel.",
            "The RNA-quality analysis used a separate technical-only block, excluding cell-type composition, then added mitochondrial and ribosomal fractions from the 12 mitochondrial and 4 ribosomal genes in the deployed panel. The cell-type PC1 analysis used a technical block of 63 columns including those quality fractions.",
        ),
        (
            "Post-mortem interval was recorded for 515 of the 516 donors and mean-imputed for the remaining one, and no other column required imputation.",
            "Post-mortem interval was recorded for 515 of the 516 donors. Missing continuous control values were median-filled and the matrices standardized over all donors before cross-validation; the PC1 producer fitted PCA over all donors and held that subspace fixed during outcome shuffling.",
        ),
    ],
    132: [
        (
            "Four regressions were run and are reported apart, because only one of them bears on confounding.",
            "The control outcomes were cognition, model output and the first principal component of each cell type's expression.",
        ),
        (
            "The first predicts the target from the covariate block, and a high value would mean the target itself is a nuisance axis.",
            "The first predicted cognition from the technical and compositional block.",
        ),
        (
            "The second predicts the model's own output, and a high value would mean the output is largely recoverable from handling.",
            "The second predicted the model's output from that block.",
        ),
        (
            "The third predicts the first principal component of each cell type's expression profile, and a high value means the profiles are dominated by handling whether or not the target is.",
            "The third predicted expression PC1 using the separate technical/quality block.",
        ),
        (
            "so the two can be read against each other",
            "as a biological-covariate comparison",
        ),
    ],
    134: [
        (
            "so a selection biased toward abundant genes in abundant cell types cannot register as synaptic enrichment",
            "matching both abundance and cell type",
        ),
        (
            "Dropping either matching term reverses the direction of the answer, so an unmatched background is reported nowhere.",
            "The matched-background result is reported with its empirical comparison.",
        ),
    ],
    136: [
        (
            "It removes a cell type's contribution to the prediction while leaving the cells themselves in the data, differing in that respect from the leave-one-covariate-out of the statistics literature, which refits the model each time.",
            "The perturbation changes pooled and per-region expression inputs with model weights fixed.",
        )
    ],
    138: [
        (
            "A population whose contribution flows mainly through the nucleus-level branch or the communication graph would therefore appear unimportant under this instrument, and nothing reported here excludes that.",
            "The cost quantifies dependence on the expression inputs changed by this perturbation.",
        )
    ],
    139: [
        (
            "Because a per-cell-type composite equals the canonical composite plus that arm's own change, both come from the same forward passes, and the two run opposite to each other across the roster.",
            "Both component changes are computed from the corresponding forward passes. For the composite-trained predictor, the encoder-only intervention is scored as composite R2 against raw cognition with the base fixed; the intervention name identifies which model component changed.",
        ),
        (
            "The chance figure quoted beside a cell type's standing across the five trained models is the probability that any of the cell types present reaches the leading three in all five of five independent uniform orderings, computed exactly rather than by a union bound. The five orderings share donors and abundance structure and are therefore not independent, so that figure bounds how surprising the standing is and is not a p value.",
            "The five training seeds share frozen donor folds. Their observed ranks and expression-zeroing effects are reported separately from donor-resampling uncertainty.",
        ),
    ],
    140: [
        (
            "so a cost measured in one group of donors could in principle have arisen in another group's cells",
            "making batch context relevant to group-restricted perturbation",
        ),
        (
            "Both variants are reported, and agreement between them places the cost in a donor's own tissue.",
            "Both perturbation scopes were scored on the same 405 prefrontal-only donors, using raw-cognition composite R2 with the tabular base fixed.",
        ),
        (
            "405 donors contributing prefrontal cortex alone",
            "405 donors from the DLPFC-only dataset component",
        ),
    ],
    142: [
        (
            "A ranking claims that an order is reproducible, so the ordering was put through a resampling test.",
            "Ordering variability was evaluated by donor resampling.",
        ),
        (
            "so a standing that a subset of that size reaches routinely cannot be read as confirmation",
            "providing a sample-size reference for restricted-donor ranks",
        ),
    ],
    150: [
        (
            "which makes a ranking of genes by absolute attribution a ranking by abundance before any biology is consulted",
            "and scales the gradient integral by the input expression",
        ),
        (
            "A corrected reference was therefore built",
            "A donor-mean reference was built",
        ),
        (
            "with a check that refuses to run when any donor appears in both the reference set and the scored set, since a leaked reference produces a plausible number and no error",
            "using disjoint reference and scoring donors",
        ),
        (
            "The sign of an attribution comes from the gradient and does not inherit the coupling that the magnitude does.",
            "Signs and magnitudes were evaluated separately.",
        ),
        (
            "A ranking under the corrected reference still tracked abundance, so",
            "For the abundance-adjusted gene-list analysis,",
        ),
    ],
    153: [
        (
            "since a quantity peculiar to the cohort a model was fitted on travels forward for that reason alone and only the reverse direction distinguishes the two",
            "as a reciprocal transport comparison",
        ),
        (
            "a single fold rather than the deployed five-fold ensemble, for the same reason",
            "a single-fold estimate matched to that comparison",
        ),
        (
            "the encoder has 2,658,965 distinct parameters and SEA-AD's donor count cannot estimate them",
            "the tabular predictor supplied the reciprocal context-based comparison",
        ),
        (
            "A claim made across regions rests on the consistency of the effect, since the shared donors make any pooled p optimistic by an amount this design cannot quantify.",
            "Regional estimates are reported separately because regions share donors.",
        ),
    ],
    155: [
        (
            "is reported as a margin over a floor and never raw",
            "is reported as agreement relative to a gene-label permutation reference",
        ),
        (
            "so a raw concordance that accrues from both cohorts placing the near-empty cell types last is subtracted away",
            "and provides the reference subtracted from observed agreement",
        ),
        (
            "They are not independent, since the ten regions are ten tissues from one set of donors and the three scorers are variants of one gradient family, so how many of the thirty are positive is a consistency measure and not a test.",
            "The count of positive region-method cells describes consistency across related regions and gradient scorers.",
        ),
    ],
    157: [
        (
            "Donor independence is by construction rather than by exclusion, since every usable donor is drawn from that collection and none is ROSMAP-sourced.",
            "The usable donors come from Mount Sinai and do not overlap ROSMAP.",
        ),
        (
            "Two arms are reported, cognition against the rating and residual against residual",
            "Two tabular transport arms are reported, cognition against the rating and residual against residual",
        ),
        (
            "dropped from context and query alike because a gene nobody measured is not a gene measured at zero",
            "dropped from both the context and query matrices",
        ),
        (
            "as a difference between two correlations rather than as two separate tests",
            "as the difference between two correlations",
        ),
    ],
    159: [
        (
            "Whether a cell type alters the relationship between neuropathology and cognition was tested per cell type and per gene by four methods with gene-level resolution.",
            "Expression associations involving neuropathology and cognition were tested per cell type and gene using partial association, mediation and two interaction methods.",
        )
    ],
    165: [
        (
            "chosen over a bootstrap because a bootstrap of the size these fits allow has an attainable p floor above what a false-discovery correction at this scale requires",
            "as implemented in the inter-quantile comparison",
        )
    ],
    166: [
        (
            "and the four were combined in two ways that fail differently, both implemented here from the published definitions and cross-checked against the reference R packages",
            "and the four were combined using two published procedures implemented here and cross-checked against their reference R packages",
        )
    ],
    168: [
        (
            "Until that is held constant, the ranking above measures abundance.",
            "The donor-reassignment comparison preserves each type's sampling depth.",
        ),
        (
            "since independent permutations would also destroy the dependence between cell types and so change the global Storey calibration for a reason unrelated to abundance",
            "preserving the dependence between cell types",
        ),
        (
            "What the permutation destroys is the correspondence between a donor's expression and that donor's own outcome, which is what this comparison tests.",
            "The permuted correspondence is between a donor's expression and clinical record.",
        ),
    ],
    169: [
        (
            "A comparison built by shuffling the p-value matrix would preserve each cell type's p-value distribution, which is the quantity this comparison has to vary.",
            "Gene-level methods were fitted again on each reassigned expression matrix.",
        ),
        (
            "which establishes that the re-run measures the same thing as the original",
            "as a mechanical reconstruction check",
        ),
    ],
    172: [
        (
            "and an effect is read from its agreement across the three",
            "with one estimate per region",
        )
    ],
    176: [
        (
            "Age at every draw is the age the longitudinal record states for that visit, so the interval rests on a recorded age rather than on an assumption about when visits fell",
            "Draw age was taken from the recorded longitudinal assessment age",
        ),
        (
            "The alternative, age at study baseline plus the visit number, agrees at a Pearson of 0.9987 and places two donors at or after death.",
            "The recorded visit age was used for the reported intervals.",
        ),
    ],
    177: [
        (
            "while the targeted brain panel is already on a log scale and was left as it stands",
            "while targeted brain proteins are already centered on a log scale",
        ),
        (", so no held-out reading informs its own preprocessing", ""),
    ],
    185: [
        ("which needs no model and no proxy", "by within-donor protein correspondence"),
        (
            "and it bounds every cross-assay comparison here, since two assays of one protein set a ceiling on how well any third thing can predict either",
            "providing an empirical assessment of agreement between those instruments",
        ),
    ],
    198: [
        (
            "so a rerun cannot silently redefine them",
            "for reproducible input definitions",
        ),
        (
            "Results were checked across five independently seeded training runs, since scattered addition on a graphics card puts bit-identical reproduction out of reach.",
            "Training-seed replication and donor resampling are specified per analysis. Graphics-card reductions can be numerically nondeterministic.",
        ),
    ],
    104: [
        (
            "The reference taxonomy labels this supercluster Splatter, naming it for the shape its cells make on a two-dimensional embedding rather than for a shared programme, and reports that they share no highly specific, broadly expressed gene module ",
            "The reference taxonomy names this supercluster Splatter for its cells' distribution on a two-dimensional embedding and reports no highly specific, broadly expressed gene module ",
        ),
        (
            ", which is why the Results name it by what its expression profile contains",
            "",
        ),
        (
            "a neuronal share of 98.65 percent or above in both components",
            "a neuronal share of 98.65 percent or above pooled across the two components",
        ),
        (
            "giving this one 70.09 percent",
            "giving the sparse SST- and NPY-expressing population 70.09 percent",
        ),
    ],
    101: [
        (
            "The assignment was drawn once at a fixed seed and frozen in a file that every model here reads, including the classical baselines and the vendored deep-learning baselines, so a paired test over folds is licensed.",
            "The primary tissue models, classical baselines and vendored deep-learning baselines used the same frozen assignment, drawn once at a fixed seed. Paired comparisons used recorded fold summaries.",
        ),
        (
            "The unit of inference is the donor throughout.",
            "The donor is the biological sampling and measurement unit; each analysis states its test aggregation.",
        ),
    ],
    120: [(" No interval reported in this manuscript comes from that head.", "")],
    143: [
        (
            "405 contributing prefrontal cortex alone",
            "405 donors from the DLPFC-only dataset component",
        )
    ],
    145: [("prefrontal-only component", "DLPFC-only dataset component")],
    152: [
        (
            "The negative control trains the same architecture on shuffled ROSMAP scores and transports that, so control and arm differ only in the correspondence between expression and outcome.",
            "The tabular-base negative control was trained on shuffled ROSMAP scores and transported to SEA-AD.",
        )
    ],
}


NEW_METHODS = {
    111: [
        (
            "The historical slope-target model used the 468 donors with eligible dated cognitive "
            "slopes. The rate outcome was residualized on the same fifteen-column pathology "
            "design, and retained donors kept their original fold assignment. Seeds 42 and 21 "
            "were scored from checkpoints selected by fold validation R2. Fold Spearman "
            "correlations were combined through Fisher's transformation; the two-seed score "
            "and the seed-42-only twenty-draw retraining null are reported as separate quantities."
        )
    ],
    150: [
        (
            "An auxiliary batch-top-k sparse autoencoder encoded the model's fused cell-type "
            "representations. For feature 1649, saturation set its activation to the 99th "
            "percentile over pooled cell-type token activations from all folds, including zeros, "
            "before decoding and scoring with the prediction head. Zeroing and lower-percentile "
            "patches were separate modes. Saturation was compared with ten randomly selected "
            "feature controls at the same patch value across five folds. Accuracy differences "
            "were measured against the unpatched encode/decode reconstruction, isolating the "
            "patch from reconstruction error. This intervention measured model representation "
            "dependence (Fig. S3)."
        )
    ],
    178: [
        (
            "For the endpoint-excluded post-draw comparison, assay ridges were fitted to "
            "pathology-adjusted cognitive level on modelling-cohort assay donors and applied "
            "to donors outside that cohort. Cognitive slopes were fitted against recorded age "
            "using visits at or after the draw, with the final assessment excluded, at least "
            "three remaining visits and a span of at least one year. Unadjusted Pearson "
            "score–slope correlations were compared with 200 permutations of the slope; "
            "the one-sided add-one p was corrected over three assay comparisons by Bonferroni. "
            "The reported 0.0448 uses the exact correction 9/201, before rounding. The larger "
            "plasma comparison used its own post-draw window and eligible scoring donors "
            "(Fig. 6D; Fig. S6C)."
        )
    ],
    179: [
        (
            "The prior-assessment benchmark used cogn_global, the global cognitive battery "
            "composite, at the assessment nearest three years before death, accepting the "
            "selected visit when at least one year before death. A cognitive ridge and cached "
            "scoring-fold-selected seed-42 tissue predictions were evaluated on matched "
            "validation donors against the same pathology-adjusted level target. Mean fold "
            "R2 was the aggregation. A separate two-stage assay comparison first fitted that "
            "target on the prior cognitive composite, then fitted the molecular panel to the "
            "training residual and added the second prediction. Serum used cogn_global at "
            "the recorded draw visit; post-mortem SRM used the nearest-three-year assessment "
            "with the one-year acceptance rule. Both stages were fitted on modelling-cohort "
            "assay donors and evaluated on donors outside that cohort. Stage-two penalty "
            "selection used inner cross-validation on training donors (Fig. 6B,C)."
        )
    ],
}


METHOD_REWRITES = {
    178: "Assay ridges were fitted on modelling-cohort donors carrying each assay and scored on assay donors outside that cohort, with Pearson correlation and R2 against pathology-adjusted cognitive level. The plasma post-draw rate comparison used 528 eligible scoring donors from the 710 held-out plasma roster, requiring at least three assessments at or after the draw. Cognition at the draw was evaluated against that rate in its own 527-donor subset. Whole-history comparisons used slopes over the entire dated follow-up after excluding the final assessment. The bulk-brain comparator used ROSMAP dorsolateral prefrontal expression, with 22,985 genes passing its training-only filter, on its own held-out roster. Forty-seven donors had repeated plasma draws separated by median 10.08 years; the same fitted score was applied at both visits. These assay analyses were exploratory. The cohort-provided pathology-adjusted decline outcome was assessed separately using within-fold Spearman correlations combined through Fisher's transformation and outcome permutations within folds.",
    179: "Clinical discrimination contrasted diagnosis code cogdx = 1 with cogdx >= 4 within autopsy Braak stage IV to VI, 53 cognitively normal versus 156 dementia donors, excluding 63 with mild cognitive impairment. A serum LogisticRegression classifier was trained on that binary diagnosis under five-fold evaluation. The 209-donor analysis and 113-donor matched analysis used separately fitted serum classifiers. In the matched comparison, the tissue score was the cached nested prediction of raw global cognition, reused without diagnostic retraining. AUC intervals used donor bootstrap samples. A likelihood-ratio test compared a logistic fit on the tissue score with a fit on both the tissue and serum classifier scores. Four recorded operating points targeted sensitivity or specificity; the reported point had the highest observed enrichment among them. Enrichment is positive predictive value for cognitive normality divided by the stratum prevalence 0.2536.",
    182: "Each donor's nested out-of-fold tissue prediction was averaged over the two seeds sharing that donor's frozen fold. It was compared with cognition in eight lag groups, selecting an observed visit within each group. Correlations were computed within folds and combined through Fisher's transformation. Each lag also reports cognition's correlation with the death composite and the prediction's partial correlation with earlier cognition conditional on the death composite. Prediction and interval cognition were each residualized against an intercept and death cognition within the fold; their residual correlation was computed when both residual standard deviations were positive. Donor counts and detectable effects are reported per lag. Sensitivity comparisons held the scoring roster fixed over available lag intersections; all eight groups shared 13 donors, whose detectable correlation was 0.7094. Earlier cognitive residuals used pathology measured at death, with fixed high/low thirds of that burden and the residual spread reported per lag. Strata with fewer than fifteen donors retain their counts and have no reported correlation. Historical rates were each donor's slope over at least three dated assessments, using years before death for the matched earlier-level/rate comparison.",
    189: "Five model components received the ante-mortem signature. At the tabular base, the signature columns were appended to the expression features. At the encoder conditioning vector, the columns modulated the donor embedding through learned scale and shift initialized to unit scale and zero shift. An auxiliary decoder was trained to recover the signature from the 64-dimensional attended vector. The platform-token model added one token per platform to the key-value sets of both cross-attentions, using learned component projections and platform embeddings. Missing-platform masks excluded absent tokens, while nucleus and expression branch tokens remained available. A contrastive model fitted two projections with symmetric InfoNCE to align the attended vector and blood signature by donor. Donors without assays contributed no blood-related gradient. Batches with fewer than two covered donors had a zero contrastive term.",
    96: "The merged expression object combined a dorsolateral prefrontal snRNA-seq resource {{C:96:0}} with a separately generated multiregion resource {{C:96:1}}. It held 522 donors, with 516 carrying the required nuclei, cell-type assignment and cognitive score for modelling. By dataset source, 405 contributed only the DLPFC resource, 71 only the multiregion resource and 40 both. By anatomical coverage, 450 had prefrontal cortex as the only sampled region. Six donors lacked a usable tensor. The merged object contained 3,913,067 nuclei, including 1,649,672 from the DLPFC resource. Each source's nucleus-quality filtering was retained (Table S1).",
    180: "The adjusted serum slope and conversion analyses used a frozen pathology-adjusted cognitive-level target from the model cache. A serum signature was fitted using RidgeCV in scikit-learn over five coefficient-fitting folds of 253 donors, after imputation, log transformation and standardization constants had been estimated on that full fitting set. Overlapping evaluation donors used their out-of-fold signature prediction; donors outside the fitting set used the average of the five models. The 175-donor slope analysis fitted cognitive composite on age over at least three visits strictly after the draw, then computed partial correlation conditional on cognition at draw, age, sex, education and visit count. The conversion analysis used a Cox proportional-hazards model in statsmodels {{C:180:0}}, with age, sex, education and cognition at draw. It followed 213 initially normal donors, including 124 cross-fitted overlaps and 89 donors outside the signature fitting set, to first dementia diagnosis or the last observed visit. Hazard ratios were per standard deviation of the signature, with Wald intervals. C-index and likelihood-ratio comparisons evaluated the signature's increment over the covariate model; score permutations provided a separate null comparison.",
}


TABLE_CAPTIONS = {
    210: "Supplementary Table 1 | Characteristics of the 516 modelling donors. Demographic, cognitive, neuropathological and assay coverage values are donor-level quantities. Component columns distinguish DLPFC-only dataset-component and multiregion contributors; per-assay counts are in Table S3.",
    211: "Supplementary Table 2 | Expression-zeroing cost for the sixteen median-present cell types scored on 516 modelling donors. Costs are the recorded R2 changes, with each type's fold-based detectable drop and the arithmetic oracle-accuracy/16 reference. These perturbations retain other model inputs. The unit of a row is the cell type.",
    212: "Supplementary Table 3 | Assay coverage, fitting and scoring donors. Rows distinguish modelling-cohort coverage, fitting donors, held-out scoring donors and the covered-minus-uncovered cognitive difference in cohort standard deviations with its two-sided Mann-Whitney p. Monocyte fitting uses the longer-read batch. Timing records use each assay's resolved draw dates; donors with multiple assays occur in multiple rows.",
    213: "Supplementary Table 4 | Tissue baseline and architecture comparisons. Rows identify the model, display name, recorded fold coverage, R2 mean, standard deviation, standard error, mean absolute error and arm. Feature codes A, C and E denote expression, composition and communication/graph summaries, respectively; A+C+E concatenates all three. Mean-only reference rows retain their recorded scope.",
    214: "Supplementary Table 5 | Annotation purity of the sixteen median-present superclusters. Purity is the share of nuclei assigned the modal native label, separately for each source component and SEA-AD. Native vocabularies differ in depth. Neuronal shares use the source-native class annotation; the unit counted for these percentages is the nucleus.",
    215: "Supplementary Table 6 | Current software manifest and configured seeds. Versions describe the environment when the manifest was generated. Result-specific seeds and aggregation appear with their own analyses.",
    216: "Supplementary Table 7 | Residual and alternative cognitive targets. Each row names the target, pathology adjustment, seed sets, stopping rules and recorded accuracy. Paired nested/base p-values use two-sided t-tests on fold R2 summaries. Permutation controls retain their own scored-fold protocol and seed, with twenty- or fifty-draw add-one resolution as recorded. The direct historical-slope row in 468 donors reports its two-seed aggregate separately from the seed-42-only null; technical initializations reuse the frozen donor folds.",
    217: "Supplementary Table 8 | Six canonical tissue efficacy quantities. Each number is paired with its checkpoint-selection rule, aggregation and source artifact. Scored-fold-selected estimates are fold means, while the nested headline pools two initializations' out-of-fold predictions. Donors remain the independent biological unit.",
}


LEGACY_CALLOUT_MAP = {
    "Fig. 1A": "Fig. 1B",
    "Fig. 1B": "Fig. S1A",
    "Fig. 1C": "Fig. S1B",
    "Fig. 1D": "Fig. S1C",
    "Fig. 1E": "Fig. 2B",
    "Fig. 2A": "Fig. S2A",
    "Fig. 2B": "Fig. S2B",
    "Fig. 2C": "Fig. S2C",
    "Fig. 2D": "Fig. 3C",
    "Fig. 3A": "Fig. 3A",
    "Fig. 3B": "Fig. 3B",
    "Fig. 3C": "Fig. S3A",
    "Fig. 3D": "Fig. 3D",
    "Fig. 3E": "Fig. S3B",
    "Fig. 4A": "Fig. S4A",
    "Fig. 4B": "Fig. 3E",
    "Fig. 4C": "Fig. S4B",
    "Fig. 5A": "Fig. 1D,E",
    "Fig. 5B": "Fig. 4A",
    "Fig. 5C": "Fig. 4B",
    "Fig. 5D": "Fig. 4C",
    "Fig. 6A": "Fig. 1F",
    "Fig. 6B": "Fig. 5A",
    "Fig. 6C": "Fig. 5B",
    "Fig. 6D": "Fig. 5C",
    "Fig. 6E": "Fig. 6A",
    "Fig. 6F": "Fig. S7A",
    "Fig. 6G": "Fig. S6B",
}


def supplementary_text(r):
    """Retain extended estimates, controls and citation context with their quantities."""
    return [
        (
            "Extended prediction controls",
            [
                (
                    15,
                    (
                        "The scored-fold-selected seed-42 mean R2 was 0.4550. Fifty full retrainings "
                        "on shuffled cognition gave mean -0.3183, standard deviation 0.0799, z 9.68 "
                        "and p 0.0196. The matched two-seed fold-mean stopping-rule comparison "
                        "measured selection premium 0.0461, with 0.0351 to 0.0658 across five "
                        "other analyses (Table S8)."
                    ),
                ),
                (
                    16,
                    (
                        "The twenty-two-method scored-fold-selected benchmark led at all five seeds, with 70 of 110 comparisons positive in five folds and the remainder in four. Seed-specific p-values were at or below 0.0625 in 101 comparisons; the nine others were the XGBoost variants. Scalar selection-premium subtraction retained positive margins as a sensitivity calculation. Composition-only predictors gave R2 -0.0129 to 0.0367. The raw-cognition TabPFN baseline mean R2 was 0.4189 (Fig. S1A)."
                    ),
                ),
                (
                    17,
                    (
                        "Full-feature ridge R2 was 0.2970. Training subsamples of 100 and 200 "
                        "donors per fold were below the full training sets in all folds; 300 "
                        "and 400 were below in four, with paired p 0.03125 to 0.09375. The "
                        "full-cohort anchor has 412 or 413 training donors per fold (Fig. S1B). "
                        "Model uncertainty was assessed using the tabular base's spread "
                        "(Methods, Prediction model, training and evaluation)."
                    ),
                ),
                (
                    18,
                    (
                        "Domain-specific R2 values were 0.1250 for episodic memory, 0.1024 "
                        "working memory, 0.0770 semantic memory, 0.0601 perceptual speed and "
                        "0.0575 visuospatial ability. Each exceeded its own training "
                        "permutation control. Episodic versus perceptual-speed difference "
                        "was 0.0650, q 0.0116; two other episodic contrasts were 0.0675 "
                        "and 0.0480 (Fig. S1C)."
                    ),
                ),
                (
                    26,
                    (
                        "Reducing expression to 120 principal components remained below "
                        "nine tenths of full-feature ridge accuracy (Fig. S2B). In "
                        "prediction-error groups, the smallest Wilcoxon adjusted p was "
                        "0.3760 across 148,335 cell-type/gene pairs. DESeq2 detected "
                        "eight genes over 47,710 tests in ten sufficiently sampled types. "
                        "SynGO and cellular-component enrichment ratios were 0.851 and "
                        "0.789 versus matched backgrounds, with no fold significant "
                        "(Fig. S2C)."
                    ),
                ),
            ],
        ),
        (
            "Population and attribution diagnostics",
            [
                (
                    35,
                    (
                        "The sparse population's ten leading gene pairings had bootstrap "
                        "inclusion frequency 1.0000 against mean 0.8715. Under "
                        "zero-reference attribution, VAMP2, SCN3B, NEGR1, SNAP25 and "
                        "CNTNAP5 led, with MT-ND2 sixth. Under the donor-mean square-root "
                        "reference, NPY2R led its list (Fig. S3A). Its median prediction "
                        "response was 25.3 times the GPU numerical nondeterminism "
                        "reference. Barcode matching evaluated the missing-row labelling "
                        "hypothesis, and the Poisson depth comparison gave a factor "
                        "of 140. Disease-stage proxy tests were undetected after "
                        "correction. Severe thinning moved costs by 0.64 percent of "
                        "the largest expression-zeroing change."
                    ),
                ),
                (
                    37,
                    (
                        "Attribution magnitude versus abundance had Spearman 0.9410, "
                        "0.9242 and 0.9576 for the composite and two residual targets. "
                        "A donor-mean reference gave 0.1551 for its recorded target; "
                        "nine of the top twenty genes remained mitochondrial and "
                        "Y-linked genes appeared (Fig. S3B). Saturating sparse-autoencoder "
                        "feature 1649 changed R2 by -0.00089 relative to unpatched "
                        "encode/decode reconstruction. Its effect remained within "
                        "twice the random-feature reference spread (Methods, Gene-level "
                        "attribution of the prediction)."
                    ),
                ),
                (
                    41,
                    (
                        "Median-centred expression profiles agreed across ROSMAP and "
                        "SEA-AD at Spearman 0.74 to 0.96, with the sparse population "
                        "at 0.87. Profile agreement versus abundance was 0.1853, "
                        "p 0.4921 in ROSMAP and 0.0412, p 0.8797 in SEA-AD "
                        "(Methods, Transfer to the SEA-AD cohort)."
                    ),
                ),
            ],
        ),
        (
            "Assay and temporal sensitivity comparisons",
            [
                (
                    53,
                    (
                        "The level-trained tissue prediction correlated with the "
                        "cohort-provided pathology-adjusted decline outcome at "
                        "Spearman 0.5516 in 321 donors, z 9.76; the observed "
                        "resilience residual gave 0.7908 and z 14.09. The "
                        "five-platform blood score gave 0.1632 and z 2.88. "
                        "Death cognition correlated with that rate at -0.7476. "
                        "The endpoint-adjusted rate comparisons are in Fig. 5D."
                    ),
                ),
                (
                    54,
                    (
                        "On the shared whole-history window excluding the final "
                        "assessment, bulk-brain predictions correlated with rate "
                        "at 0.3359 in 155 scoring donors and serum at 0.3071 "
                        "in 174, with z 4.12 and 4.18. The paired comparison "
                        "did not resolve a difference. The five-arm line had "
                        "Pearson 0.9746, p 0.0048; serum's residual correlation "
                        "on this roster was 0.3662 (Fig. S6B). Among cognitively "
                        "normal donors, serum residual association was 0.2267 "
                        "in 93 and plasma 0.0429 in 394, with independent-roster "
                        "difference p 0.1082."
                    ),
                ),
                (
                    55,
                    (
                        "The maximum serum association with the encoder's 64 "
                        "attended dimensions was absolute r 0.2357 against the "
                        "family-wise reference 0.2487; the same procedure gave "
                        "0.7456 using tissue. Against cell-type PC1 the maximum "
                        "was 0.2222, compared with null mean 0.192 and standard "
                        "deviation 0.0454. The sex-recovery control gave 0.798 "
                        "(Methods, Blood-to-brain and cross-assay analyses)."
                    ),
                ),
                (
                    56,
                    (
                        "Chromatin accessibility was available in 111 donors "
                        "across six regions. Residual-cognition correlations ranged "
                        "from -0.2019 in middle temporal cortex to 0.0980 in "
                        "entorhinal cortex, below detectable correlations 0.2885 "
                        "to 0.4850. Global pathology predictions gave 0.3441 "
                        "in 92 prefrontal donors and 0.3749 in 31 hippocampal "
                        "donors."
                    ),
                ),
                (
                    58,
                    r.edited(
                        58,
                        [
                            (
                                "Tryptophan metabolism was the leading pathway at q 0.0001, and the signal was broad across it.",
                                "Tryptophan metabolism led the pathway ranking at q 0.0001.",
                            ),
                            (
                                "so that association is spread across the panel rather than concentrated",
                                "under the tested pathway groupings",
                            ),
                        ],
                    ),
                ),
                (
                    59,
                    r.edited(
                        59,
                        [
                            (
                                "One analytic choice reverses that answer.",
                                "Stratification at the outcome visit changed the comparison.",
                            )
                        ],
                    ),
                ),
                (
                    66,
                    r.edited(
                        66,
                        [
                            (
                                "The serum score's value therefore depends on drawing near the time of interest.",
                                "The draw-to-death interaction and timing thirds are reported in Fig. S5C.",
                            )
                        ],
                    ),
                ),
            ],
        ),
        (
            "Extended integration comparisons",
            [
                (
                    61,
                    (
                        "Conditioning on the compressed blood signature changed "
                        "R2 by -0.0160 [-0.0411, 0.0063], with -0.0270 at "
                        "the second seed. The four-seed token contrast was "
                        "0.0028 [-0.0112, 0.0169] and the contrastive pairing "
                        "contrast -0.0036 [-0.0446, 0.0379]. Token-arm "
                        "attention to blood versus gain had Spearman 0.5250 "
                        "across twenty fold-seed runs, permutation p 0.0377 "
                        "(Fig. S8)."
                    ),
                ),
                (
                    62,
                    (
                        "The compressed signature's target correlation was "
                        "0.0372 in 346 covered donors against a detectable "
                        "0.1501; full panels gave 0.1841, z 3.17. Full "
                        "panels supplied as tokens changed R2 by -0.0021 "
                        "[-0.0288, 0.0215] relative to content shuffle. "
                        "Targeted SRM columns raised R2 by 0.0077, with "
                        "content contrast 0.0029 [-0.0083, 0.0122] and "
                        "positive differences in four folds; SRM "
                        "conditioning changed it by -0.0051 "
                        "[-0.0396, 0.0227] (Fig. S8)."
                    ),
                ),
                (
                    86,
                    (
                        "A linear combination of the layers' out-of-fold "
                        "predictions gained 0.0125 in correlation over the "
                        "strongest layer in 487 complete-case donors, "
                        "with interval [-0.0132, 0.0382]. A latent model "
                        "using each donor's available measurements "
                        "scored all 516 donors and gained 0.0094 "
                        "[-0.0306, 0.0491]."
                    ),
                ),
            ],
        ),
        (
            "Analytical and literature context",
            [
                (
                    73,
                    (
                        "Variable-selection frameworks distinguish outcome "
                        "prediction from effect modification {{C:73:0}} "
                        "and place moderation within a taxonomy of "
                        "risk-factor relationships {{C:73:1}}. Prior "
                        "resilience analyses used donor groups or residual "
                        "decline {{C:73:2}}. Cell-type prediction studies "
                        "used held-out performance and gene/cell "
                        "attribution {{C:73:3}}. The current comparison "
                        "separates expression dependence from a mixed "
                        "association consensus."
                    ),
                ),
                (
                    79,
                    (
                        "Published cell-type performance correlated "
                        "with cell count at 0.7782 {{C:79:0}}. "
                        "Excitatory intratelencephalic resilience "
                        "signatures were reported in related work "
                        "{{C:79:1}}, and qualitative counterexample "
                        "comparisons informed the sampling-depth "
                        "discussion {{C:79:2}}. Donor reassignment "
                        "here retains each population's sampling "
                        "properties while refitting the four methods."
                    ),
                ),
                (
                    80,
                    (
                        "A prior ROSMAP analysis ranked 13 "
                        "deconvolved cell types across 940 donors "
                        "grouped as symptomatic, resilient or control "
                        "{{C:80:0}}. The present analyses use "
                        "cell-type expression and continuous "
                        "cognitive measures."
                    ),
                ),
                (
                    81,
                    (
                        "A harmonized atlas describes 2,058 "
                        "donors, including 1,135 ROSMAP and 876 "
                        "from a second cohort {{C:81:0}}. A "
                        "larger prefrontal resource describes "
                        "1,494 donors {{C:81:1}}. Their source "
                        "composition and downstream analyses "
                        "differ from the merged expression object "
                        "used here. Independent-annotation purity "
                        "is reported in Table S5; multiregion "
                        "mapper per-cell confidence was not "
                        "retained for this component."
                    ),
                ),
                (
                    85,
                    (
                        "A serum study of future cognitive "
                        "outcome reported classification and "
                        "described its performance as modest "
                        "{{C:85:0}}. The post-draw, incident "
                        "dementia and cognitive-level comparisons "
                        "here retain their own outcomes."
                    ),
                ),
            ],
        ),
    ]


ABSTRACT = "Cognition varies among people carrying Alzheimer's disease pathology. We compared cell-population dependence of a predictor with expression associations involving pathology and cognition, and tested prediction of cognitive resilience, cognition after adjustment for measured neuropathology, from measurements collected during life. Two single-nucleus resources were harmonized across 516 donors of the Religious Orders Study and Rush Memory and Aging Project (ROSMAP). A hybrid tabular-base-plus-encoder predictor, using expression, pathology and donor metadata, predicted global cognition at nested pooled R2 0.4266. The hybrid ranked 77 Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD) donors at Spearman 0.460, and the tabular predictor ranked 762 PsychAD donors from Mount Sinai at 0.5789. Expression zeroing placed a sparse population expressing SST, NPY and NOS1 among the leading three in five training seeds. A consensus of partial association, mediation and interaction analyses identified seven neuronal populations against a sampling-depth-preserving comparison. The serum metabolome predicted pathology-adjusted cognition at r 0.3897 in 194 held-out donors. Its level-trained score correlated with endpoint-excluded cognitive change from the draw onward at r 0.2380 in 86 held-out donors. Adding serum to cognition measured at the draw increased level-prediction correlation by 0.0002. Brain expression and serum provide molecular correlates of cognitive level and its pathology-adjusted component, while population dependence and gene-level association nominate different neuronal candidates."


def assemble(doc, manifest, *, embed=True):
    r = Revision(doc, manifest)
    if len(r.source) != 218 or _text(r.source[71]) != "Discussion":
        raise ValueError("The reviewed 218-paragraph master anchors have changed")
    images = []
    for i in range(4):
        r.keep(i)
    r.keep(5)
    for source, text in INTRODUCTION:
        r.plain(text, source=source, claim=f"Introduction P{source}")
    images.append(r.figure(1))
    r.heading("Results", 1)
    for number, (heading, paragraphs) in enumerate(RESULTS, 2):
        r.heading(heading)
        for source, text in paragraphs:
            r.plain(text, source=source, claim=f"{heading}: {text[:55]}")
        images.append(r.figure(number))
    r.heading("Discussion", 1)
    for i, text in enumerate(DISCUSSION, 1):
        r.plain(text, claim=f"Discussion job {i}")
    r.keep(94)
    for i in range(95, 209):
        if i in METHOD_REWRITES:
            r.plain(METHOD_REWRITES[i], source=i, claim=f"Methods source/window P{i}")
        elif i in METHOD_EDITS:
            r.plain(
                r.edited(i, METHOD_EDITS[i]),
                _style(r.source[i]),
                source=i,
                claim=f"Methods precision/style P{i}",
            )
        elif i == 197:
            r.plain(
                r.edited(
                    i,
                    [
                        (
                            "Analyses ran under Python",
                            "The current reproducibility environment uses Python",
                        ),
                        (
                            "and the five random seeds are listed in Supplementary Table 6",
                            "and configured seeds are listed in Supplementary Table 6",
                        ),
                    ],
                ),
                source=i,
                claim="Current environment versus historical run metadata",
            )
        elif i == 202:
            r.plain(
                r.original(i) + " We thank the PsychAD Consortium and the Mount Sinai "
                "collection for the PsychAD data used in the external analysis.",
                source=i,
                claim="PsychAD collection credit",
            )
        else:
            r.keep(i)
        for text in NEW_METHODS.get(i, []):
            r.plain(text, source=i, claim=f"Added result-critical Methods after P{i}")
        if i == 196:
            r.plain(
                "PsychAD metadata were obtained from Synapse syn53446136 and snRNA-seq "
                "from syn68554477, with a data-use certificate recorded for each dataset. "
                "These data come from the PsychAD Consortium's Mount Sinai collection.",
                claim="PsychAD access and provenance",
            )
    r.heading("Supplementary results", 1)
    for heading, paragraphs in supplementary_text(r):
        r.heading(heading)
        for source, text in paragraphs:
            r.plain(text, source=source, claim=f"Supplement: {heading} P{source}")
    r.heading("Supplementary Figures", 1)
    for record in manifest["supplementary"]:
        picture = r.plain("", "BlockText")
        caption = r.plain(record["caption"], claim=f"{record['label']} decoding")
        images.append((picture, caption, record))
    r.keep(209)
    for i, caption in TABLE_CAPTIONS.items():
        r.plain(caption, source=i, claim=f"Supplementary table scope P{i}")
    # AUT05: build the Abstract from the completed narrative last.
    abstract = r.plain(ABSTRACT, source=4, claim="Abstract alignment with revised body")
    r.blocks.pop()
    r.blocks.insert(4, abstract)
    r.finish()
    if embed:
        for picture, caption, record in images:
            ppr = picture.find(W + "pPr")
            if ppr is not None and ppr.find(W + "keepNext") is None:
                etree.SubElement(ppr, W + "keepNext")
            doc.insert_image(
                doc.paras.index(picture),
                ROOT / record["path"],
                width_in=record.get("embedding_width_inches", 6.5),
                name=f"Figure {record['label']}",
            )
    for i, p in enumerate(doc.paras):
        if _text(p).startswith("PsychAD metadata were obtained"):
            for identifier in ("syn53446136", "syn68554477"):
                doc.hyperlink_span(
                    i, identifier, f"https://www.synapse.org/#!Synapse:{identifier}"
                )
    return r


def validate_candidate(doc, before):
    after = integrity(doc)
    for key in ("citations", "math"):
        if before[key] != after[key]:
            raise ValueError(f"Native {key} were lost, duplicated or altered")
    refusals = []
    seen = False
    for p in doc.listing():
        if p.style == "Heading1":
            seen = True
        if seen and p.style in CHECKED_STYLES:
            refusals.extend(
                (p.index, f)
                for f in check_numbers(p.prose, LEDGER, ROOT)
                if f.severity == REFUSE
            )
            refusals.extend(
                (p.index, f) for f in check_style(p.prose) if f.severity == REFUSE
            )
    for i, finding in refusals:
        print(f"REFUSE P{i}: {finding}")
    return not refusals


def guarded_save_preview(doc):
    """Exercise the actual package/save guards on a discarded candidate."""
    if doc.skip_review:
        raise ValueError("The guarded preview requires every save-time check")
    preview_root = ROOT / ".scratchpad/editorial_revision_20261003"
    preview_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="guarded-preview-", dir=preview_root
    ) as name:
        folder = Path(name)
        # The existing save API resolves these inputs beside its destination.
        # Links use the real project ledger/library; no checker or data is replaced.
        for filename in ("number_ledger.json", "references.ris"):
            (folder / filename).symlink_to(MASTER.parent / filename)
        doc.save(folder / "candidate.docx")
    print("Full Docx.save preview passed; temporary candidate discarded")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Root-reviewed save to the master"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Explicit read-only preview (default)"
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Preview text while figure rendering finishes",
    )
    parser.add_argument("--figure-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--report", type=Path, help="Optional review record outside the master"
    )
    args = parser.parse_args(argv)
    if args.apply and (args.dry_run or args.text_only):
        parser.error("--apply requires final figures and excludes preview flags")
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise SystemExit(
            "Master changed since the inspected baseline; read current anchors"
        )
    manifest = json.loads(args.figure_manifest.read_text())
    if {r["number"] for r in manifest["main"]} != set(range(1, 7)):
        raise ValueError("Expected exactly the six approved main figure records")
    manifest["callout_map"] = {**LEGACY_CALLOUT_MAP, **manifest.get("callout_map", {})}
    doc = Docx(MASTER)
    before = integrity(doc)
    if not preview(doc, [], LEDGER, ROOT):
        raise SystemExit("Source gate refused before construction")
    revision = assemble(doc, manifest, embed=not args.text_only)
    safe = validate_candidate(doc, before)
    save_preview_passed = False
    if safe:
        try:
            guarded_save_preview(doc)
        except EditRefused as exc:
            print("REFUSE full Docx.save preview:\n" + str(exc))
            safe = False
        else:
            save_preview_passed = True
    report = {
        "baseline_sha256": BASELINE_SHA256,
        "native_citations": sum(before["citations"].values()),
        "native_math": sum(before["math"].values()),
        "discussion_jobs": 6,
        "results_sections": [heading for heading, _ in RESULTS],
        "claims": revision.claims,
        "citation_relocations": revision.relocations,
        "figure_manifest": str(args.figure_manifest),
        "source_checks_passed": safe,
        "guarded_save_preview_passed": save_preview_passed,
        "text_only": args.text_only,
    }
    print("\nFULL CANDIDATE TEXT\n" + doc.text())
    print("\nCLAIM / CITATION MAP\n" + json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.apply:
        if not safe:
            raise SystemExit("Candidate checks refused; master unchanged")
        for record in manifest["main"] + manifest["supplementary"]:
            if (
                record.get("sha256")
                and hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest()
                != record["sha256"]
            ):
                raise SystemExit(f"Figure changed since manifest: {record['label']}")
        doc.save()
        print("Saved", MASTER)
    else:
        print("Preview only; master unchanged")
        if not safe:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
