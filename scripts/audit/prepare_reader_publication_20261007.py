"""Stage current display captions and source contracts for approved reader revision."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/reader_revision_20261007"
HERE = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, _text


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def captions():
    d = Docx(ROOT / "docs/manuscript/manuscript.docx")
    caps = {key:_text(d.paras[p]) for key,p in ANCHORS.items()}
    caps["figure1"] = (
        "Figure 1 | Inputs, model and scientific readouts. A) ROSMAP combines DLPFC snRNA-seq with the 111-donor multiregion resource across six broad brain regions. PsychAD supplies DLPFC and SEA-AD ten regional inputs. Right-hemisphere medial views use neutral filled atlas parcels as broad sampled-region proxies; A/P indicate anterior/posterior. UMAPs retain provider coordinates and colours for eight broad cell classes. ROSMAP's embedding covers its multiregion source; PsychAD uses the 762-donor input roster. Brain matrices show actual population-average and individual-nucleus normalized log expression on a shared dark-to-light lajolla_r scale. Blood matrices show encoded assay features from sixteen complete-assay ROSMAP donors, standardized independently by feature for display; the local purple–orange key identifies negative, zero and positive values. The three offset serum matrices represent lipids, oxylipins and metabolites; plasma proteins and monocyte RNA are separate. B) The framework combines population profiles, expression-derived cell–cell communication and within-population nucleus information. Blood variants encode assay profiles, and combined-input variants retain both measurement types. Applications use their specified pathology and donor inputs, integrating foundation prediction where prescribed. Brain and blood variants predict cognitive level, with resilience defined as pathology-adjusted cognition; the brain historical-rate application uses its own decline target. C) Schematic cellular/gene, brain–blood correspondence and cognitive-change readouts. OPC, oligodendrocyte precursor."
    )
    caps["figure2"] = caps["figure2"].replace(
        "Signs indicate direction; filled/open circles identify", "Points show signed coefficients and bars the original HC3 95% confidence intervals; filled/open circles identify")
    caps["figure3"] = (WORK / "clinical_f3/candidate/figure3.caption.txt").read_text().strip().replace(
        "Profiles summarize the mapped group, not individual-nucleus coexpression.", "Each point represents one donor's population-average profile.")
    caps["figure4"] = caps["figure4"].replace("Original assay-only Pearson correlations", "Standalone-assay Pearson correlations").replace(
        "monocyte RNA uses the original HiSeq sequencing batch.", "monocyte RNA uses the longer-read HiSeq batch with age-at-death and sex covariates.")
    caps["figure5"] = caps["figure5"].replace(
        "Each row is one of 136 matched donors and each column a mapped brain population.",
        "Rows are 31 mapped brain populations and columns 136 matched donors.").replace(
        "Rows retain library-depth order; columns follow population-mean ordering. Below, means use",
        "Rows follow population-mean order; columns retain library-depth order. Adjacent mean columns use")
    caps["figure6"] = caps["figure6"].replace("Actual seed 42 fold-selected predictions", "Exploratory seed-42 scored-fold-selected historical-rate predictions")
    caps["figure6"] = caps["figure6"].replace("Lag-bin rosters are", "From shortest to longest lag, donor counts are")
    caps["supplementary4"] = caps["supplementary4"].replace(
        "with the seven supported neuronal populations shown", "with the seven supported neuronal populations are shown").replace(
        "Grey entries indicate unavailable original method q-values.", "Crosses identify unavailable original method q-values; outlines mark q<0.10.")
    caps["supplementary3"] = caps["supplementary3"].replace("Sparse-group and astrocyte planting arms.",
        "Focal mapped group and astrocyte planting arms; the DLPFC component is SST/NPY/NOS1-enriched.")
    caps["supplementary8"] = caps["supplementary8"].replace(
        "B/C) Real-minus-content-shuffled attention", "B/C) Focal mapped group denotes the mixed input with an SST/NPY/NOS1-enriched DLPFC component. Real-minus-content-shuffled attention")
    caps["supplementary7"] = (
        "Supplementary Figure 6 | Historical-decline correspondence and clinical reference comparisons. A) Level-trained serum metabolome and combined five-platform blood scores versus the cohort's independently constructed pathology-adjusted historical-decline measure in 248 and 321 discovery donors. Grey points give five within-fold Spearman correlations and black diamonds their n−3-weighted Fisher-z means. Local p values use the original 2,000 within-fold outcome permutations. Each level target was adjusted once across its full assay-covered fitting roster before the ridge folds; these scores differ from the outside-cohort serum score. B) Five paired folds compare the earlier global cognitive composite with a scoring-fold-selected tissue predictor of pathology-adjusted level. The visit is closest to three years before death and retained at lag at least one year. Scoring counts are 52/56/55/53/55, totalling 271. Connectors pair fold estimates on the same donors. C) Four pathology-adjusted-level prediction arms. Serum fits 238/scores 186; SRM fits 256/scores 333. The two-stage increases in r over cognitive assessment are 0.0002 and 0.0111. Lines join recorded analysis conditions; local shapes and colours identify comparators. SRM, selected reaction monitoring."
    )
    for key, caption in caps.items():
        if len(caption.split()) > 260:
            raise ValueError(f"{key} exceeds 260: {len(caption.split())}")
    return caps


ANCHORS = dict(figure1=24, figure2=38, figure3=48, figure4=55, figure5=62, figure6=70,
               supplementary4=186, supplementary2=188, supplementary3=190,
               supplementary8=192, supplementary10=194, supplementary7=196)


def main():
    if sha(ROOT / "docs/manuscript/manuscript.docx") != "da7203be4886dc7cf0aabfc3b221f2b41e120317fe029c1672c97901fa7a12a7":
        raise ValueError("Incoming manuscript changed")
    caps = captions()
    contract = json.loads((HERE / "publication_contract.json").read_text())
    contract.update(version="2026-10-07-scientific-story-reader-revision",
                    design_plan="docs/plans/2026-10-07-scientific-story-and-visual-revision.md",
                    figure1_design_plan="docs/plans/2026-10-07-scientific-story-and-visual-revision.md",
                    reviewer_revision_plan="docs/plans/2026-10-07-scientific-story-and-visual-revision.md",
                    selection_reason="Cell-resolved prediction enables neuronal hypotheses, independent clinical/anatomical applications, measured brain–blood correspondence and cognitive-target/time comparisons.")
    for row in contract["figures"]:
        row["caption"] = caps[row["key"]]
        row["caption_editorial_override"] = "Source-exact approved reader revision; archival renderer caption retained separately."
        if row["key"] == "figure3":
            row["panels"] = dict(A="PsychAD score distributions across observed clinical ratings", B="PsychAD pathology-adjusted clinical outcome and score",
                                 C="All ten SEA-AD regional applications", D="All-donor focal-group sampling distributions", E="Source-resolved donor molecular profiles")
        elif row["key"] == "figure2":
            row["panels"] = dict(A="Population-average expression dependence", B="All twenty-one stored scaled mean interactions and uncertainty",
                                 C="Observed donor cognition/pathology and expression-quartile conditional curves", D="Original gene/population slope contrasts", E="Distinct HES4 partial-association scores")
        elif row["key"] == "figure5":
            row["panels"] = dict(A="All31population×136donor same-person differences and two adjacent mean columns", B="Paired RNA difference distributions",
                                 C="All67protein serum readability and cognitive association", D="All487measuredVGF/cognitive-target observations")
        elif row["key"] == "figure4":
            row["panels"]["C"] = "Standalone assay models, including monocyte age-at-death and sex inputs"
        elif row["key"] == "supplementary7":
            row["panels"]["A"] = "Saved blood-score correspondence with independently constructed historical decline"
        # Staged panel source contracts are completed after all renderer modules close.
        for letter, panel in row["panel_source_contracts"].items():
            panel["figure_estimand_and_decoding"] = row["caption"]
            if letter in row["panels"]:
                panel["contract"] = row["panels"][letter]
        if row["key"] == "figure3" and "E" not in row["panel_source_contracts"]:
            row["panel_source_contracts"]["E"] = copy.deepcopy(row["panel_source_contracts"]["D"])
    write(WORK / "production/caption_overrides.json", caps)
    write(WORK / "production/publication_contract.final.json", contract)
    print(json.dumps({"captions":len(caps), "maximum_caption_words":max(len(c.split()) for c in caps.values()),
                      "publication_contract":str(WORK / "production/publication_contract.final.json")}))


if __name__ == "__main__":
    main()
