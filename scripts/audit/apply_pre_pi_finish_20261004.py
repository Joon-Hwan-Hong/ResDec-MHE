"""Preview/apply the authorized pre-PI finish pass without scientific execution.

The default is a guarded temporary Word preview. Root alone invokes --apply.
Stable scientific families are kept as internal reference tokens until the final
first-mention numbers have been derived from the assembled scientific prose.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from checks import REFUSE, check_numbers, check_style
from docx_lib import (
    CHECKED_STYLES,
    Docx,
    EditRefused,
    W,
    _style,
    _text,
)
from edit_gate import preview

PRIOR = ROOT / "scripts/audit/apply_manuscript_editorial_revision_20261003.py"
spec = importlib.util.spec_from_file_location("prior_editorial_helpers", PRIOR)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE_SHA256 = "5552a26b71cd7954758adcf372eedc52473447029cba88cb616ffc19a615cd16"
MANIFEST = ROOT / "outputs/canonical/manuscript_figures/panel_caption_source_map.json"
LEDGER = MASTER.parent / "number_ledger.json"
WORK = ROOT / ".scratchpad/pre_pi_finish_20261004"
FROZEN_MANIFEST = (
    WORK / "baseline/outputs/canonical/manuscript_figures/panel_caption_source_map.json"
)
MAIN_LETTERS = {
    2: {"F": "D", "D": "E", "E": "F"},
    6: {"D": "A", "A": "B", "B": "C", "C": "D", "E": "E"},
}
EXPECTED_MAPS = {
    "supplementary_figures": {
        "1": 1,
        "2": 2,
        "3": 5,
        "4": 6,
        "5": 3,
        "6": 4,
        "7": 7,
        "8": 8,
        "9": 9,
    },
    "supplementary_tables": {
        "1": 1,
        "2": 7,
        "3": 5,
        "4": 3,
        "5": 6,
        "6": 8,
        "7": 2,
        "8": 4,
    },
}
REF = re.compile(
    r"\b(?P<family>Supplementary\s+(?:Figures?|Tables?)|Figs?\.?|Figures?|Tables?)"
    r"\s+(?P<labels>S?\d+[A-F]?(?!\w)(?:(?:\s*[,–-]\s*|\s+(?:and|to|through)\s+)"
    r"(?:S?\d+[A-F]?|(?-i:[A-F]))(?!\w))*)",
    re.IGNORECASE,
)
ITEM = re.compile(r"(?<!\w)(?:S?\d+[A-F]?|(?-i:[A-F]))(?!\w)", re.IGNORECASE)
TOKEN = re.compile(r"\{\{(?P<kind>[SL][FT]):(?P<family>\d+):(?P<panel>[A-F]?)\}\}")


@dataclass
class Block:
    source: int | None = None
    text: str | None = None
    style: str = "BodyText"
    role: str = "prose"
    figure_family: int | None = None
    supplementary: bool = False


class Assembly(prior.Revision):
    def plain(self, text, style="BodyText", source=17, claim=None):
        paragraph = super().plain(
            text,
            "Heading2" if style == "Heading3" else style,
            source=source,
            claim=claim,
        )
        if style == "Heading3":
            paragraph.find(W + "pPr/" + W + "pStyle").set(W + "val", style)
        return paragraph

    @staticmethod
    def _runs(paragraph, text):
        from review import callout_spans

        pieces, offset = [], 0
        for start, end in callout_spans(text):
            pieces.extend([(text[offset:start], False), (text[start:end], True)])
            offset = end
        pieces.append((text[offset:], False))
        # Gene-expression prefixes stay italic; compound population labels and
        # the measured VGF protein stay roman.
        genes = re.compile(
            r"(?<![\w-])(?:"
            + "|".join(map(re.escape, prior.GENE_SYMBOLS))
            + r")(?!\w)(?!-[A-Z])"
        )
        for value, bold in pieces:
            if not value:
                continue
            formats = [(m.start(), m.end(), "italic") for m in genes.finditer(value)]
            formats += [
                (m.start(), m.end(), "italic")
                for m in re.finditer(r"\bin silico\b", value, re.IGNORECASE)
            ]
            formats += [
                (m.start(1), m.end(1), "superscript")
                for m in re.finditer(r"\bR(2)\b", value)
            ]
            formats += [
                (m.start(1), m.end(1), "superscript")
                for m in re.finditer(r"×\s*10([−-]\d+)", value)
            ]
            cuts = sorted({0, len(value)} | {n for a, b, _ in formats for n in (a, b)})
            for start, end in itertools.pairwise(cuts):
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
                node.set(prior.SP, "preserve")
                node.text = value[start:end]


def protect(doc):
    result = prior.integrity(doc)
    result["hyperlinks"] = Counter(
        etree.tostring(n, method="c14n", exclusive=True)
        for n in doc.doc.iter(W + "hyperlink")
    )
    return result


def edited(r, index, replacements):
    text = r.original(index)
    for before, after in replacements:
        if text.count(before) != 1:
            raise ValueError(f"P{index}: expected one exact span {before!r}")
        text = text.replace(before, after, 1)
    return text


def tokenize(text, *, main_letters=True):
    """Type-qualified family tokens prevent cascading renames and preserve panel lists."""

    def reference(match):
        family = match["family"]
        is_table = "table" in family.lower()
        is_long = family.lower().startswith("supplementary")
        last_family = None
        last_supplementary = is_long

        def label(item):
            nonlocal last_family, last_supplementary
            value = item[0]
            parsed = re.fullmatch(r"(S?)(\d+)([A-F]?)", value, re.IGNORECASE)
            if parsed:
                supplementary = (
                    is_long
                    or bool(parsed[1])
                    or (last_family is not None and last_supplementary)
                )
                number, panel = int(parsed[2]), parsed[3].upper()
                last_family, last_supplementary = number, supplementary
                if supplementary:
                    kind = ("L" if is_long else "S") + ("T" if is_table else "F")
                    return f"{{{{{kind}:{number}:{panel}}}}}"
                if is_table:
                    raise ValueError(f"Unexpected main-table reference: {match[0]}")
                panel = (
                    MAIN_LETTERS.get(number, {}).get(panel, panel)
                    if main_letters
                    else panel
                )
                return str(number) + panel
            panel = value.upper()
            if last_family is None:
                raise ValueError("Panel continuation has no figure")
            if not last_supplementary and main_letters:
                panel = MAIN_LETTERS.get(last_family, {}).get(panel, panel)
            return panel

        return family + " " + ITEM.sub(label, match["labels"])

    return REF.sub(reference, text)


def numbers(blocks):
    maps = {"supplementary_figures": {}, "supplementary_tables": {}}
    first = {key: [] for key in maps}
    for position, block in enumerate(blocks):
        if block.role != "prose" or block.style.startswith("Heading"):
            continue
        for token in TOKEN.finditer(block.text or ""):
            namespace = (
                "supplementary_figures"
                if token["kind"].endswith("F")
                else "supplementary_tables"
            )
            family = token["family"]
            if family not in maps[namespace]:
                maps[namespace][family] = len(maps[namespace]) + 1
                first[namespace].append(
                    {
                        "old_family": int(family),
                        "display_number": maps[namespace][family],
                        "block": position,
                        "source_paragraph": block.source,
                    }
                )
    if set(maps["supplementary_figures"]) != set(map(str, range(1, 10))):
        raise ValueError(
            "Every Supplementary figure family must have a prose destination"
        )
    if set(maps["supplementary_tables"]) != set(map(str, range(1, 9))):
        raise ValueError(
            "Every Supplementary table family must have a prose destination"
        )
    if maps != EXPECTED_MAPS:
        raise ValueError(
            f"First mentions changed the owner-approved numbering interface: {maps}"
        )
    return maps, first


def resolve(text, maps):
    def label(token):
        namespace = (
            "supplementary_figures"
            if token["kind"].endswith("F")
            else "supplementary_tables"
        )
        number = maps[namespace][token["family"]]
        return (
            ("S" if token["kind"].startswith("S") else "")
            + str(number)
            + token["panel"]
        )

    return TOKEN.sub(label, text)


def plan(r):
    blocks = []

    def keep(index, *, style=None, role="prose"):
        blocks.append(
            Block(
                index,
                tokenize(r.original(index)),
                style or _style(r.source[index]),
                role,
            )
        )

    def text(value, source=None, *, style="BodyText", role="prose"):
        blocks.append(Block(source, tokenize(value), style, role))

    def edit(index, replacements):
        text(edited(r, index, replacements), index)

    def section(index):
        keep(index, style="Heading3", role="heading")

    def family(title):
        text(title, style="Heading2", role="heading")

    def figure(number, supplementary=False):
        blocks.append(
            Block(role="picture", figure_family=number, supplementary=supplementary)
        )
        blocks.append(
            Block(
                role="figure_caption", figure_family=number, supplementary=supplementary
            )
        )

    text(
        "Cell-type-resolved brain expression and serum metabolomics reveal molecular correlates of cognition and cognitive resilience",
        0,
        style="Title",
        role="frontmatter",
    )
    for i in range(1, 4):
        keep(i, role="frontmatter")
    text(ABSTRACT, 4, role="abstract")
    keep(5, role="heading")
    keep(6)
    keep(7)
    text(INTRODUCTION_8, 8)
    keep(9)
    text(INTRODUCTION_10, 10)
    edit(
        11,
        [
            (
                "We examine direct prediction of pathology-adjusted cognitive level from serum, association with cognitive change after the draw, and improvement over the cognitive assessment available at that visit.",
                "We evaluate serum prediction of pathology-adjusted cognitive level, its association with change after the draw, and its added information beyond cognition measured at that visit.",
            )
        ],
    )
    edit(
        12,
        [
            (
                "giving 516 donors with expression, cognition and neuropathology.",
                "giving 516 donors with expression, cognition and neuropathology (Table S1).",
            )
        ],
    )
    figure(1)
    keep(15, role="heading")
    keep(16, role="heading")
    for i in range(17, 26):
        if i in NARRATIVE_EDITS:
            edit(i, NARRATIVE_EDITS[i])
        else:
            keep(i)
    figure(2)
    keep(28, role="heading")
    for i in range(29, 37):
        edit(i, NARRATIVE_EDITS[i]) if i in NARRATIVE_EDITS else keep(i)
    figure(3)
    keep(39, role="heading")
    for i in range(40, 44):
        if i in NARRATIVE_REWRITES:
            text(NARRATIVE_REWRITES[i], i)
        else:
            keep(i)
    figure(4)
    keep(46, role="heading")
    keep(47)
    keep(48)
    edit(50, NARRATIVE_EDITS[50])
    for value in PROTEIN_RESULTS:
        text(value, 49)
    keep(51)
    figure(5)
    keep(54, role="heading")
    for i in range(55, 63):
        if i in NARRATIVE_REWRITES:
            text(NARRATIVE_REWRITES[i], i)
        elif i in NARRATIVE_EDITS:
            edit(i, NARRATIVE_EDITS[i])
        else:
            keep(i)
    figure(6)
    keep(65, role="heading")
    for i in range(66, 72):
        keep(i)
    keep(72, role="heading")

    family("Cohorts, cell taxonomy and outcome definitions")
    for start, end in ((73, 80), (80, 84), (84, 91)):
        section(start)
        for i in range(start + 1, end):
            edit(i, METHOD_EDITS[i]) if i in METHOD_EDITS else keep(i)

    family("Tissue prediction, evaluation and external transport")
    for start, end in (
        (91, 100),
        (100, 103),
        (103, 105),
        (105, 109),
        (109, 112),
        (112, 114),
        (131, 134),
        (136, 138),
        (163, 165),
    ):
        section(start)
        for i in range(start + 1, end):
            if i == 107:
                continue
            if i in METHOD_REWRITES:
                text(METHOD_REWRITES[i], i)
            elif i in METHOD_EDITS:
                edit(i, METHOD_EDITS[i])
            else:
                keep(i)

    family("Cell-population expression dependence, identity and attribution")
    for start, end in ((114, 120), (120, 123), (123, 126), (126, 131)):
        section(start)
        for i in range(start + 1, end):
            if i in METHOD_REWRITES:
                text(METHOD_REWRITES[i], i)
            elif i in METHOD_EDITS:
                edit(i, METHOD_EDITS[i])
            else:
                keep(i)
            if i == 118:
                text(
                    "Table S2 retains the arithmetic reference obtained by dividing the scoring-fold-selected accuracy by the number of median-present cell types, alongside measured expression-zeroing costs and their detectable drops. Detectable drops use each type's fold standard deviation at eighty percent power.",
                    107,
                )
    text("Expression contrasts by prediction error", style="Heading3", role="heading")
    text(r.original(107).split(" Table S2 retains", 1)[0], 107)
    text(
        "Cross-cohort expression profiles and attribution",
        style="Heading3",
        role="heading",
    )
    for i in (134, 135):
        edit(i, METHOD_EDITS[i]) if i in METHOD_EDITS else keep(i)

    family("Expression associations involving pathology and cognition")
    for start, end in ((138, 147), (147, 151), (151, 154)):
        section(start)
        for i in range(start + 1, end):
            edit(i, METHOD_EDITS[i]) if i in METHOD_EDITS else keep(i)

    family("Circulating assays, tissue proteins and clinical comparisons")
    section(154)
    text(
        "Standalone assay predictors were fitted to pathology-adjusted cognitive level on modelling-cohort donors carrying each assay and evaluated on assay donors outside that cohort. Each panel retained its own fitting and scoring roster.",
        158,
    )
    assay, quantification = r.original(155).split(" The monocyte assay", 1)
    text(assay, 155)
    keep(156)
    text("The monocyte assay" + quantification, 155)
    edit(157, METHOD_EDITS[157])
    text(
        "Assay predictions were evaluated by Pearson correlation and R2 against pathology-adjusted cognitive level.",
        158,
    )
    section(165)
    for value in PROTEIN_METHODS:
        text(value, 169)
    for value in SCAN_AND_REPRESENTATION_METHODS(r):
        text(value, 166)
    keep(167)
    keep(168)
    for value in PATHWAY_AND_CHROMATIN_METHODS(r):
        text(value, 169)
    text(
        "Longitudinal and clinical assay comparisons", style="Heading3", role="heading"
    )
    # P158's remaining comparisons retain their own time windows and panels.
    text(
        "The plasma post-draw" + r.original(158).split(" The plasma post-draw", 1)[1],
        158,
    )
    keep(159)
    for value in CLINICAL_METHODS:
        text(value, 160)
    keep(161)
    keep(162)

    family("Multimodal model inputs, encoders and reproducibility")
    for start, end in ((170, 173), (173, 175), (175, 182)):
        section(start)
        for i in range(start + 1, end):
            if i in METHOD_REWRITES:
                text(METHOD_REWRITES[i], i)
            elif i in METHOD_EDITS:
                edit(i, METHOD_EDITS[i])
            else:
                keep(i)
    for i in range(182, 192):
        if i in AUTHOR_EDITS:
            edit(i, AUTHOR_EDITS[i])
        else:
            keep(i, role="backmatter")
    for i in range(192, 221):
        if i in SUPPLEMENT_EDITS:
            edit(i, SUPPLEMENT_EDITS[i])
        else:
            keep(
                i,
                role="heading"
                if _style(r.source[i]).startswith("Heading")
                else "prose",
            )
        if i == 216:
            text(
                "Clinical prognostic markers and markers of treatment benefit answer distinct questions {{C:10:1}}. Shortcut learning has been described in predictive models {{C:10:3}}. A bacterial phenotype model retained accuracy after known causal variants were excluded {{C:10:4}}.",
                10,
            )
    keep(221, role="heading")
    for family_number in range(1, 10):
        figure(family_number, True)
    keep(240, role="heading")
    for i in range(241, 249):
        value = r.original(i)
        if i == 242:
            value = value.replace(
                "arithmetic oracle-accuracy/16 reference",
                "arithmetic reference from scoring-fold-selected accuracy divided by sixteen",
            )
        if i == 248:
            value = value.replace(
                "Six canonical tissue efficacy quantities",
                "Six tissue-prediction accuracy quantities",
            )
        text(value, i, role="table_caption")
    return blocks


INTRODUCTION_8 = "Prior studies derive cellular correlates of resilience from different measurements and phenotype definitions. Expression of genes associated with protective rare variants is enriched in inhibitory SST and PVALB subclusters {{C:8:0}}, while proportions estimated from bulk tissue implicate PVALB-positive neurons {{C:8:1}}. Analyses separating maintained cognition at high pathology from low pathology at advanced age implicate astrocytes in the former phenotype and excitatory neurons with oligodendrocyte precursors in the latter {{C:8:2}}. Multiregion chromatin analyses connect resilience to epigenomic integrity and the abundance of vulnerable excitatory populations {{C:8:3}}, and regulatory analyses across 687 donors implicate a glial programme at comparable neuropathological burden {{C:8:4}}. These nominations concern cell abundance, molecular state and their relationships to different cognitive and pathological phenotypes."
INTRODUCTION_10 = "A population associated with an outcome and a population used by a predictor answer different questions. Prediction and explanation have distinct criteria {{C:10:0}}. In the Religious Orders Study and Rush Memory and Aging Project (ROSMAP), education was associated with cognitive level and did not buffer the pathology-to-cognition association {{C:10:2}}. We therefore compare cell-population dependence of a predictor with gene-level expression associations involving pathology and cognition."
ABSTRACT = "Cognition varies among people carrying Alzheimer's disease pathology. We asked which brain cell populations carry expression information related to cognition and what information about cognitive resilience, cognition after adjustment for measured neuropathologies, is captured in serum collected during life. Across 516 donors of the Religious Orders Study and Rush Memory and Aging Project (ROSMAP), we compared populations used by a predictor with populations showing expression associations involving pathology and cognition. A predictor combining cell-type expression, pathology and donor metadata predicted global cognition at nested pooled R2 0.4266. Expression zeroing placed a sparse population expressing SST, NPY and NOS1 among the leading three in five training seeds. A consensus of partial association, mediation and interaction analyses identified seven neuronal populations against a sampling-depth-preserving comparison. The combined predictor ranked donors in the independent Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD), and the tabular predictor ranked donors in PsychAD's Mount Sinai cohort. The serum metabolome predicted pathology-adjusted cognition at r 0.3897 in 194 held-out donors. Its level-trained score had an unadjusted correlation of 0.2380 with endpoint-excluded cognitive change from the draw onward in 86 held-out donors. Separate analyses adjusting for cognition at draw and donor characteristics did not detect serum associations with subsequent slope or dementia conversion. Adding serum to cognition measured at the draw increased level-prediction correlation by 0.0002. Brain expression and serum provide molecular correlates of cognitive level and its pathology-adjusted component, while predictive dependence and gene-level association nominate different neuronal populations."

NARRATIVE_EDITS = {
    18: [
        (
            "Full benchmark, sample-size and domain comparisons",
            "Extended benchmark, sample-size and domain comparisons",
        )
    ],
    20: [
        (
            "The shared feature set",
            "The transported tabular predictor used labelled ROSMAP donors as its training context. The shared feature set",
        ),
        (
            "detectable 0.2959",
            "detectable 0.2959, the correlation difference this comparison could resolve at its specified power",
        ),
        ("deployed 2,000 features", "original 2,000 features"),
    ],
    21: [
        (
            "A SEA-AD context of 77 donors",
            "A labelled SEA-AD training context of 77 donors",
        ),
        (
            "Both reached the floor of their 200-draw context-label permutation controls.",
            "Both reached the smallest attainable p in their 200-draw training-label permutation controls.",
        ),
        ("same deployed feature space", "same fixed feature space"),
    ],
    36: [
        (
            "Methods, Transfer to the SEA-AD cohort",
            "Methods, Marker identity and planted-signal recovery; Methods, Cross-cohort expression profiles and attribution",
        )
    ],
    50: [
        (
            "VGF in post-mortem SRM brain tissue",
            "VGF in the post-mortem brain panel measured by selected reaction monitoring (SRM) mass spectrometry",
        )
    ],
    61: [
        (
            "Platform tokens gave",
            "Learned vectors representing each assay, supplied as platform tokens, gave",
        ),
        (
            "contrastive pairing gave",
            "a training objective matching tissue and blood representations from the same donor gave",
        ),
    ],
}
NARRATIVE_REWRITES = {
    40: "We tested gene expression against cognition and pathology in the 516 modelling donors, combining partial association, mediation and two interaction methods into a consensus (Fig. 1E; Methods, Consensus of expression, pathology and cognition associations). Deep-layer intratelencephalic neurons had 225 consensus genes, medial ganglionic eminence (MGE) interneurons 164, deep-layer corticothalamic and 6b neurons 137, upper-layer intratelencephalic neurons 128 and caudal ganglionic eminence (CGE) interneurons 67. Each exceeded the largest count from twenty donor-reassignment draws (Fig. 4A). Across the 16 present cell types, counts correlated with median nuclei at Spearman 0.7314.",
    41: "We asked which populations' associations exceeded what their sampling depth supported when expression and the clinical record were unrelated. Each donor's whole expression profile was reassigned to another clinical record, preserving each cell type's sampling depth, undetected fraction and method coverage. All four methods were recomputed for every draw (Methods, Abundance-preserving comparison for the association consensus). Seven of the 16 present types exceeded their own reference for both the number of genes below the fixed observed-consensus threshold and the tenth-smallest rank-aggregation p: CGE and MGE interneurons, LAMP5-LHX6 and Chandelier cells, deep-layer corticothalamic and 6b, deep-layer intratelencephalic, deep-layer near-projecting and upper-layer intratelencephalic neurons. None of the five glial or four remaining populations met that criterion (Fig. 4B). Median nuclei ranged from 36 to 1,037 among the seven, overlapping astrocytes at 519 and oligodendrocytes at 540. The strongest gene-level association was in corticothalamic and 6b neurons, at p 3.65 × 10−7 on median 60 nuclei; near-projecting neurons followed on median 36 nuclei.",
    43: "We compared the gene-attribution rankings between cohorts under two expression reference profiles: zero expression and the mean expression of training donors. Attribution measures how an input contributes to the encoder's prediction relative to that profile. Cell-type contribution to cross-cohort agreement was the observed-minus-gene-shuffled rank-agreement margin with the type, minus that margin without it. Under the zero reference, LAMP5-LHX6 and Chandelier cells had positive contributions in all 30 region-method cells, with mean margin 0.0588 compared with 0.0285 for the next population. Its Spearman correlation with abundance was 0.0882, p 0.7452. The donor-mean reference gave aggregate margin 0.0109, positive in a minority of regions. Under that reference, LAMP5-LHX6 and Chandelier cells' integrated-gradients contribution was 0.0255, positive in nine of ten regions on median 47 nuclei, compared with 0.0220 for oligodendrocytes and 0.0180 for astrocytes. The Spearman correlation between contribution and abundance was 0.1706 (Fig. 4D; Fig. S4B). A control with structureless inputs reproduced attribution rankings in both cohorts and the leading type in seven of eight methods (Methods, Controls on the predictive signal; Methods, Gene-level attribution of the prediction).",
    59: "Adding the serum classifier score to the tissue-score diagnostic model gave likelihood-ratio p 0.0224 in those 113 donors. Score agreement was Spearman 0.2800. The arithmetic reference, the product of each score's Spearman correlation with the binary diagnosis, was 0.1860; the excess was 0.0940 [-0.0516, 0.2397]. The recorded operating point flagged 27 donors, 12.9 percent, including 11 cognitively normal donors, with observed enrichment 1.61 fold (Fig. S7A). Demographic predictors had marginal AUCs 0.4647, 0.4946 and 0.5383 (Fig. S7B). Their joint model had AUC 0.4502 [0.3601, 0.5432], and tangle density had AUC 0.7691 in the wider 209-donor stratum.",
}
PROTEIN_RESULTS = [
    "Serum predicted ten of 67 targeted post-mortem brain proteins after correction in 195 donors outside the modelling cohort (Fig. 5C). The serial mediation through brain protein was undetected, and plasma/brain correspondence for the same molecules was undetected in 462 donors.",
    "We tested whether the targeted brain-protein score carried information about cognitive resilience beyond the tissue-model prediction. The 67-protein out-of-fold SRM score correlated with cognitive resilience conditional on the cached best-epoch single-nucleus model prediction in 487 modelling donors, at partial r 0.1438 and z 3.197 (Methods, Blood-to-brain and cross-assay analyses). At matched training size 188, twenty-five SRM subsamples gave mean r 0.2597 compared with 0.0988 for the discovery proteome. Each retained its own panel and scoring set.",
    "Across 62 proteins measured by both mass-spectrometry platforms, median agreement was r 0.1653 and VGF was second-highest at 0.6429.",
]

METHOD_EDITS = {
    74: [
        ("merged expression object", "merged expression dataset"),
        ("a usable tensor", "usable model input data"),
    ],
    75: [("expression object", "expression dataset")],
    76: [
        (
            "For donor d",
            "Pseudobulk is the mean normalized log expression within a donor and cell type. For donor d",
        )
    ],
    85: [
        (
            "The model reads three neuropathology variables as the query of its pooling layer",
            "The model receives three additional neuropathology inputs",
        )
    ],
    95: [
        (
            "The encoder reads a donor through two branches that see the same genes at different resolutions.",
            "The encoder combines averaged cell-type expression with individual-nucleus profiles in two branches.",
        ),
        (
            "an attention layer whose query is a projection of the donor's three pathology values pools",
            "an attention layer uses the donor's three pathology values to weight and combine",
        ),
    ],
    102: [
        (
            "The alternative was higher model accuracy.",
            "The Wilcoxon alternative was higher model accuracy.",
        ),
        ("Extended oracle benchmark", "Extended benchmark"),
    ],
    133: [
        (
            "a SEA-AD context ranking the ROSMAP donors",
            "labelled SEA-AD donors supplying the tabular predictor's training context to rank ROSMAP donors",
        ),
        (
            "The reverse was run on the tabular base alone: the tabular predictor supplied the reciprocal context-based comparison.",
            "The reciprocal comparison used the tabular predictor in both directions.",
        ),
        (
            "Absolute values do not transport and rank does, so the ROSMAP result is reported as an R2 and the SEA-AD result as a rank correlation.",
            "Transferred scores were evaluated for rank agreement and absolute calibration.",
        ),
        ("same deployed selection", "same fixed selection"),
    ],
    134: [
        (
            "the ordering the in silico ablation produces",
            "the cell-type expression-zeroing ordering",
        )
    ],
    137: [
        (
            "context and query matrices",
            "labelled training-donor and scoring-donor matrices",
        ),
        ("deployed fold-0 top-2000", "original fold-0 top-2000"),
    ],
    150: [
        (
            "before any floor draw was read",
            "before any donor-reassignment draw was read",
        ),
        ("beside the deployed count", "beside the observed consensus count"),
    ],
    153: [
        (
            "only a ceiling on the number of independent channels is quoted",
            "an upper bound on the number of independent channels is reported",
        )
    ],
    157: [
        (
            "For the circulating assays",
            "For the standalone cognitive-level assay ridges",
        )
    ],
    130: [
        ("(Fig. S3)", "(Supplementary results, Population and attribution diagnostics)")
    ],
    172: [
        ("Two widths were run", "Two signature definitions were used"),
        (
            "holding a treatment that did not happen",
            "retaining the unpermuted donor-assay pairing",
        ),
        (
            "The first two of these seams",
            "The tabular-feature and encoder-conditioning components",
        ),
        (
            "one full-rank rotation per fold",
            "one complete set of rotated features per fold, retaining all components",
        ),
        (
            "a control on what a seam converts into accuracy",
            "a control of the tested model components",
        ),
        (
            "against the deployed arm trained at that same seed",
            "against the original arm trained at that same seed",
        ),
    ],
    118: [
        (
            "The residual arm is the deployed behaviour and the arm behind every ordering claim in the Results.",
            "The residual-arm intervention supplies the cell-type orderings reported in the Results.",
        )
    ],
    129: [
        (
            "Integrated gradients is the deployed scorer",
            "Integrated gradients is the primary attribution method",
        )
    ],
    132: [
        ("deployed ROSMAP labels", "stored ROSMAP labels"),
        ("returned the deployed label", "returned the stored label"),
    ],
    110: [("deployed panel", "fixed gene panel")],
    113: [("deployed panel", "fixed gene panel")],
    122: [("deployed labels", "stored labels")],
}
METHOD_REWRITES = {
    98: "Two accuracy quantities differ in checkpoint selection and fold aggregation. Scoring-fold selection chooses the epoch with the highest accuracy on the donors being scored. Nested evaluation chooses the epoch on an inner split of each outer fold's training donors and scores the untouched outer fold at full size. The seed-42 scoring-fold-selected reference is a five-fold mean; the primary nested estimate pools both seeds' out-of-fold predictions. Their difference therefore combines checkpoint-selection and aggregation changes. A matched stopping-rule contrast uses the mean over seeds of each seed's five-fold mean: 0.4676 for scoring-fold selection against 0.4215 for nested selection. The main nested comparison uses the training-only checkpoint rule. Scalar subtraction of this stopping-rule contrast in the extended benchmark is a sensitivity calculation. Interpretability analyses used models trained with scoring-fold checkpoint selection. Table S8 lists each accuracy quantity's stopping rule and aggregation.",
    164: "Each donor's nested out-of-fold tissue prediction was averaged over the two seeds sharing that donor's frozen fold. It was compared with cognition in eight lag groups, selecting an observed visit within each group. Correlations were computed within folds and combined through Fisher's transformation. Each lag also reports cognition's correlation with the death composite and the prediction's partial correlation with earlier cognition conditional on the death composite. Prediction and interval cognition were each residualized against an intercept and death cognition within the fold; their residual correlation was computed when both residual standard deviations were positive. Donor counts and detectable effects are reported per lag. Sensitivity comparisons held the scoring roster fixed over available lag intersections. The full tissue intersection over all eight lag groups contained 21 donors, with detectable correlation 0.5786. The blood-matched intersection contained 13 donors, with detectable correlation 0.7094. Earlier cognitive residuals used pathology measured at death, with fixed high/low thirds of that burden and the residual spread reported per lag. Strata with fewer than fifteen donors retain their counts and have no reported correlation. Historical rates were each donor's slope over at least three dated assessments, using years before death for the matched earlier-level/rate comparison.",
    171: "The ante-mortem signature was supplied to five model components. At the tabular base, signature columns were appended to expression features. At encoder conditioning, they scaled and shifted the donor representation through learned functions initialized to unit scale and zero shift. An auxiliary decoder recovered the signature from the 64-dimensional attended vector, the learned donor representation combining the cell-type inputs. The platform-token model represented each assay as a learned vector and supplied those vectors to both cross-attention blocks. Missing-platform masks excluded absent assay vectors while nucleus and expression inputs remained available. A contrastive model trained two projections to align tissue and blood representations from the same donor, using symmetric InfoNCE. Donors without assays contributed no blood-related gradient; batches with fewer than two covered donors had a zero contrastive term.",
    174: "The five blood platforms were also used as the input entities of a separately trained encoder. Each platform was transformed into a complete set of rotated features fitted on the outer fold's training donors, retaining all components, padded to the widest platform and accompanied by its coverage mask. Donors carrying at least two platforms entered the model, giving 272 donors. Pathology-conditioned attention retained global pathology, amyloid and tangles, and the prediction head retained APOE, sex, age and their missingness indicators. The encoder without a tabular base was trained on the cognitive composite and separately on the pathology-adjusted residual, using five folds and four initialisation seeds. Its checkpoint was selected by validation R2 on the scored fold, with the same selection rule for the outcome-permuted arm. Arm-minus-null Spearman differences were averaged over seeds within each fold; intervals resampled the five folds. A second residual arm added the encoder to a TabPFN base fitted on blood components, measuring the increment against that base on the same folds.",
}
PROTEIN_METHODS = [
    "VGF protein abundance was related to cognitive resilience by partial Pearson correlation after least-squares adjustment of both variables for age, sex, post-mortem interval, education and APOE ε4 allele dosage, singly and together. Missing covariates were mean-filled over the evaluated cohort. Residualization used LinearRegression in scikit-learn and Pearson correlation used scipy.",
]
CLINICAL_METHODS = [
    "Clinical discrimination contrasted diagnosis code cogdx = 1 with cogdx >= 4 within autopsy Braak stage IV to VI: 53 cognitively normal versus 156 dementia donors, excluding 63 with mild cognitive impairment. The 209-donor and 113-donor serum classifiers were separate diagnosis-trained fits. Within each fold, missing or nonpositive readings were replaced by half the training donors' minimum positive reading. If a feature had no positive training reading, the existing fill value was one. Values were clipped at the existing positive floor 1e-12 before logarithmic transformation; finite, nonconstant logged training features were retained and standardized using training means and standard deviations. The serum logistic classifiers used L2 regularization with C = 0.01 and stratified five-fold splits at seed 42.",
    "The matched tissue score used the cached seed 42 nested prediction of raw global cognition, reused without diagnostic retraining. AUC intervals used donor bootstrap samples. A likelihood-ratio test compared a logistic fit on the tissue score with a fit on tissue and serum-classifier scores. The shared-score arithmetic reference was the product of each score's Spearman correlation with the binary diagnosis; the observed score correlation was compared with that product. Four recorded operating points targeted sensitivity or specificity; the reported point had the highest observed enrichment among them. Enrichment is positive predictive value for cognitive normality divided by the stratum prevalence 0.2536.",
]


def SCAN_AND_REPRESENTATION_METHODS(r):
    first, second = r.original(166).split(
        " Whether the two instruments share a representation", 1
    )
    return [
        first,
        "Agreement with the tissue model's learned representation was assessed using two summaries."
        + second.split(" was asked twice.", 1)[1],
    ]


def PATHWAY_AND_CHROMATIN_METHODS(r):
    original = r.original(169)
    prefix = original.split(" The molecule's", 1)[0]
    pathway, chromatin = original.split(" Pathway structure", 1)[1].split(
        " Chromatin accessibility", 1
    )
    chromatin = chromatin.replace(
        "as every assay above", "as the standalone circulating-assay predictors"
    )
    return [
        prefix + " Pathway structure" + pathway,
        "Chromatin accessibility" + chromatin,
    ]


SUPPLEMENT_EDITS = {
    194: [("measured selection premium", "measured a stopping-rule contrast")],
    195: [
        ("scored-fold-selected benchmark", "scoring-fold-selected benchmark"),
        (
            "Scalar selection-premium subtraction",
            "Scalar stopping-rule-contrast subtraction",
        ),
    ],
}
AUTHOR_EDITS = {
    187: [
        (
            "Contribution roles for J.D., J.A.S., D.A.B. and Y.I.-M. TO BE SUPPLIED, in the taxonomy the target journal uses, with confirmation that every listed author has read and approved the submitted version.",
            "Contribution roles for J.D., J.A.S., D.A.B. and Y.I.-M. TO BE SUPPLIED.",
        )
    ],
    191: [
        (
            "each declare their own competing interests, TO BE SUPPLIED, which no other person can make on their behalf",
            "competing-interest declarations TO BE SUPPLIED",
        )
    ],
}


def assemble(doc, manifest, *, text_only=False):
    doc.edit(
        178,
        "All analysis code, configurations and derived tables are in a public repository at XXXXX.",
        "Repository access information for analysis code, configurations and derived tables: TO BE SUPPLIED.",
        allow_restyle=True,
    )
    r = Assembly(doc, manifest)
    if len(r.source) != 249 or _text(r.source[72]) != "Methods":
        raise ValueError("The inspected master anchors changed")
    blocks = plan(r)
    maps, first = numbers(blocks)
    published_map = {
        str(record["family_number"]): int(record["number"])
        for record in manifest["supplementary"]
    }
    if published_map != maps["supplementary_figures"]:
        raise ValueError("Figure owner map does not match assembled first mentions")
    stable_id_map = manifest.get("supplementary_family_to_number", {})
    if any(
        int(stable_id_map.get(record["family_id"], -1)) != int(record["number"])
        for record in manifest["supplementary"]
    ):
        raise ValueError("Stable figure-family IDs disagree with their display records")
    images = []
    # Each scientific family is sorted by its new display number in the Supplement.
    supplement = [b for b in blocks if b.supplementary]
    offset = next(i for i, b in enumerate(blocks) if b.supplementary)
    end = offset + len(supplement)
    blocks[offset:end] = sorted(
        supplement,
        key=lambda b: (
            maps["supplementary_figures"][str(b.figure_family)],
            b.role != "picture",
        ),
    )
    table_captions = [b for b in blocks if b.role == "table_caption"]
    table_offset = next(i for i, b in enumerate(blocks) if b.role == "table_caption")
    blocks[table_offset:] = sorted(
        table_captions, key=lambda b: maps["supplementary_tables"][str(b.source - 240)]
    )
    for block in blocks:
        if block.role in ("picture", "figure_caption"):
            collection = manifest["supplementary" if block.supplementary else "main"]
            number = (
                maps["supplementary_figures"][str(block.figure_family)]
                if block.supplementary
                else block.figure_family
            )
            record = next(x for x in collection if x["number"] == number)
            if (
                block.supplementary
                and int(record["family_number"]) != block.figure_family
            ):
                raise ValueError(
                    "Display number selected the wrong Supplementary scientific family"
                )
            if block.role == "picture":
                node = r.plain("", "BlockText")
                images.append((node, record))
            else:
                r.plain(
                    record["caption"], claim=f"Figure {record['label']} final decoder"
                )
            continue
        value = resolve(block.text or "", maps)
        source = block.source
        if (
            source is not None
            and source not in REBUILT_SOURCES
            and block.text == tokenize(r.original(source))
        ):
            node = copy.deepcopy(r.source[source])
            if block.style != _style(node):
                node.find(W + "pPr/" + W + "pStyle").set(W + "val", block.style)
            original = _text(node)
            # Change only reference spans in preserved runs, keeping native links/formatting.
            if value != r.original(source):
                for match in reversed(list(REF.finditer(original))):
                    old = match[0]
                    new = resolve(tokenize(old), maps)
                    if old != new:
                        from docx_lib import replace_span

                        if not replace_span(node, old, new):
                            raise ValueError(
                                f"Could not remap native reference in P{source}"
                            )
            r.blocks.append(node)
        else:
            r.plain(
                value,
                block.style,
                source=17 if source is None else source,
                claim=f"Finish P{source}: {block.role}",
            )
    r.finish()
    if not text_only:
        for node, record in images:
            doc.insert_image(
                doc.paras.index(node),
                ROOT / record["path"],
                width_in=record.get("embedding_width_inches", 6.5),
                name=f"Figure {record['label']}",
            )
    return r, maps, first


REBUILT_SOURCES = {
    4,
    8,
    10,
    11,
    12,
    *NARRATIVE_EDITS,
    *NARRATIVE_REWRITES,
    49,
    *METHOD_EDITS,
    *METHOD_REWRITES,
    107,
    155,
    158,
    160,
    166,
    169,
    *SUPPLEMENT_EDITS,
    *AUTHOR_EDITS,
    *range(241, 249),
}


def guarded_save_preview(doc, *, text_only=False):
    if doc.skip_review:
        raise ValueError("Full save guards are required")
    WORK.mkdir(parents=True, exist_ok=True)
    destination = WORK / "candidate"
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ("number_ledger.json", "references.ris"):
        link = destination / filename
        source = MASTER.parent / filename
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != source.resolve():
                raise ValueError(f"Unexpected candidate dependency at {link}")
        else:
            link.symlink_to(source)
    result = destination / (
        "candidate_text_only.docx" if text_only else "candidate.docx"
    )
    doc.save(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.apply and (args.dry_run or args.text_only):
        parser.error("--apply excludes preview flags")
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise SystemExit("The author-reviewed master changed; inspect current anchors")
    doc = Docx(MASTER)
    before = protect(doc)
    if not preview(doc, [], LEDGER, ROOT):
        raise SystemExit("Baseline edit gate refused")
    manifest = json.loads(MANIFEST.read_text())
    r, maps, first = assemble(doc, manifest, text_only=args.text_only)
    if protect(doc) != before:
        raise ValueError("A native citation, equation or hyperlink changed")
    refusals = []
    seen = False
    for p in doc.listing():
        if p.style == "Heading1":
            seen = True
        if seen and p.style in CHECKED_STYLES:
            refusals += [
                (p.index, f)
                for f in check_numbers(p.prose, LEDGER, ROOT)
                if f.severity == REFUSE
            ]
            refusals += [
                (p.index, f) for f in check_style(p.prose) if f.severity == REFUSE
            ]
    for i, finding in refusals:
        print(f"REFUSE P{i}: {finding}")
    save_passed = False
    candidate_path = None
    if not refusals:
        try:
            candidate_path = guarded_save_preview(doc, text_only=args.text_only)
        except EditRefused as exc:
            print("REFUSE actual save preview:\n" + str(exc))
        else:
            save_passed = True
    report = {
        "baseline_sha256": BASELINE_SHA256,
        "maps": maps,
        "first_mentions": first,
        "native_citations": sum(before["citations"].values()),
        "native_equations": sum(before["math"].values()),
        "native_hyperlinks": sum(before["hyperlinks"].values()),
        "citation_relocations": r.relocations,
        "changes": r.claims,
        "primary_normative_rules": 103,
        "text_only": args.text_only,
        "source_checks_passed": not refusals,
        "guarded_save_preview_passed": save_passed,
        "candidate_path": str(candidate_path) if candidate_path else None,
        "bibliography": "OPEN: author-owned generation after editing",
        "author_publication_fields": "OPEN: author/contact/ORCID/contributions/funding/interests/repository route",
    }
    print("\nFULL CANDIDATE TEXT\n" + doc.text())
    print("\nREVIEW RECORD\n" + json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.apply:
        if not save_passed:
            raise SystemExit("Guarded preview refused; master unchanged")
        for record in manifest["main"] + manifest["supplementary"]:
            if (
                hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest()
                != record["sha256"]
            ):
                raise SystemExit(f"Figure changed since manifest: {record['label']}")
        doc.save()
        print("Saved", MASTER)
    else:
        print("Preview only; master unchanged")
        if not save_passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
