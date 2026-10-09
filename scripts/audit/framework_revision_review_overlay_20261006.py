"""Root-owned finite corrections from the four independent manuscript reviews."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/framework_reframing_20261006/implementation"


def apply(spec, virtual):
    spec = copy.deepcopy(spec)
    virtual = copy.deepcopy(virtual)
    original = {
        str(row["paragraph"]): row["tokenized_text"]
        for row in json.loads(
            (WORK / "manuscript_spec/incoming_anchors.json").read_text()
        )
    }
    r = spec["revisions"]
    changes = []

    def replace(i, old, new):
        key = str(i)
        text = r[key] if key in r else original[key]
        if text.count(old) != 1:
            raise ValueError(f"Finite review anchor P{i} changed: {old}")
        r[key] = text.replace(old, new)
        changes.append({"paragraph": i, "old": old, "new": new})

    replace(
        14,
        "and VGF related positively to pathology-adjusted cognition.",
        "and VGF related positively to cognitive resilience, defined here as cognition after adjustment for measured neuropathology.",
    )
    replace(
        14,
        "HES4 expression covaried with cognition after pathology adjustment",
        "HES4 expression covaried with cognition after global-pathology adjustment",
    )
    replace(
        33,
        "The corticothalamic and 6b example gave residual-product statistic T 4.6339 and consensus q 0.0212. Its standardized residual-product association characterizes covariation after separate linear adjustment for global pathology.",
        "HES4 in corticothalamic and 6b neurons also met the mixed-method consensus (q 0.0212).",
    )
    replace(33, "Figure 2C shows", "Figure 2C depicted")
    replace(60, "Figure 6A shows", "Figure 6A displayed")
    replace(38, "most carrying donors", "most donors carrying the mapped population")
    replace(
        38,
        "Microglial CSF1R leadership was 97.5 percent in hippocampus",
        "Microglia had the highest CSF1R expression in 97.5 percent of hippocampal donors",
    )
    replace(
        39,
        "Multiregion-only SST leadership was 1.4 percent.",
        "The group had the highest SST expression in 1.4 percent of multiregion-only donors.",
    )
    replace(
        74,
        "SST marker leadership across nine regions",
        "SST marker-expression profiles across nine regions",
    )
    tails = {
        30: " Its source-specific molecular identity is examined below.",
        32: " The reassignment procedure and its two fixed comparison statistics are specified in Methods.",
        41: "The anatomical and outcome definitions specify where each observed expression relationship was evaluated",
        42: "These reference and input comparisons accompany the biological gene analyses and specify the information represented by the model readouts",
        47: " Each model and comparison retained its own eligible donors.",
        50: " The model-input comparisons and separate population/assay allocation summaries are reported with their targets and control procedures, alongside the directly measured peripheral–brain relationships examined next.",
        65: " These prospective comparisons retain their conditioning and timing definitions separately from the directly trained historical-decline model.",
        155: "Source-component composition of the paired donors is specified above",
    }
    for i, text in tails.items():
        replace(i, text, "")
    for i in [41, 42, 155]:
        r[str(i)] = (
            r[str(i)].replace(".  (", " (").replace(". (", " (").replace("  (", " (")
        )
    replace(
        48,
        "The application demonstrates molecular prediction with assay-level inputs under explicitly defined pathology and donor conditioning.",
        "These assay profiles provide an alternative molecular input to the framework.",
    )
    replace(
        50,
        "blood-only pathology-adjusted target comparison",
        "blood-input comparison of pathology-adjusted cognition",
    )
    replace(
        52,
        "Serum and plasma values retain their corrected full-panel preprocessing",
        "Serum and plasma values use full-panel preprocessing",
    )
    replace(52, "original 76-base sequencing batch", "original HiSeq sequencing batch")
    replace(56, "serum-accessible brain abundance", "serum-predictable brain abundance")
    replace(195, "The four stored method p-values", "The four method p-values")
    replace(
        195,
        "Added fields retain original signed estimates",
        "Columns provide signed estimates",
    )
    replace(
        195, "support counts identify stored p below", "support counts identify p below"
    )
    replace(89, "(Fig. 3B;", "(Fig. 3D;")
    replace(
        105,
        "Extended benchmarks compared twenty-two established methods on the same donors, frozen folds and feature tensors.",
        "Extended benchmarks compared twenty-two reference model configurations on the same donors and frozen folds, using model-specific molecular inputs.",
    )
    replace(
        105,
        "Each classical method was tuned by inner cross-validation on the training folds only.",
        "The classical reference inputs contained expression, composition and communication summaries; they excluded the canonical encoder's pathology and donor-covariate route. Each classical method was tuned by inner cross-validation on the training folds only.",
    )
    replace(
        110,
        "frontoinsular and primary visual inputs used the provider's prefrontal-slot fallback",
        "the model's regional input mapping used the prefrontal slot for frontoinsular and primary visual cortex",
    )
    replace(
        112,
        "Earlier cognitive residuals used pathology measured at death, with fixed high/low thirds of that burden; strata below fifteen donors retained counts without a reported correlation. ",
        "",
    )
    replace(
        76,
        "Subsequent-slope and conversion analyses supplied their own conditioning and visit windows",
        "Post-collection slope analyses used their own conditioning and visit windows",
    )
    replace(178, ", the proportional-hazards model included", "")
    replace(73, "including corticothalamic and 6b neurons", "including excitatory and inhibitory populations")
    replace(192, "Cached nested tissue raw-cognition scores", "Nested tissue raw-cognition scores")
    replace(192, "Bars are stored donor-bootstrap AUC 95% intervals", "Bars show donor-bootstrap AUC 95% intervals")
    replace(192, "Four stored pathology-adjusted-level prediction arms", "Four pathology-adjusted-level prediction arms")
    # Selected timing argument: historical rate → prior level → draw interval →
    # subsequent change → the consequential clinical assessment reference.
    omitted = [63, 66, 67, 157]
    spec["deletions"] = [*spec["deletions"], *omitted]
    spec["moves"] = [*spec["moves"], {"paragraph": 61, "after": 65}]
    replace(
        164,
        "The adjusted serum slope and conversion analyses used",
        "The adjusted serum slope analysis used",
    )
    text = r["164"]
    start = text.index("The conversion analysis used")
    end = text.index("The 175-donor slope donor set", start)
    old = text[start:end]
    r["164"] = text[:start] + text[end:]
    changes.append(
        {
            "paragraph": 164,
            "old": old,
            "new": "",
            "citation_moved": "{{CIT:164:0}} to159, an actually used statsmodels OLS procedure",
        }
    )
    replace(
        159,
        "Draw-to-death dependence was assessed by ordinary least squares",
        "Draw-to-death dependence was assessed by ordinary least squares in statsmodels {{CIT:164:0}}",
    )
    for entry in spec["insertions"]:
        if "paired p 0.8017" in entry["text"]:
            old = entry["text"]
            entry["text"] = old.replace("paired p 0.8017", "paired p 0.80")
            changes.append(
                {
                    "paragraph": entry["key"],
                    "old": "paired p 0.8017",
                    "new": "paired p 0.80",
                    "reason": "Use precision actually stored by the existing paired-comparison artifact.",
                }
            )
            for row in virtual:
                if row["key"] == entry["key"]:
                    row["text"] = entry["text"]
        if "population SD (ddof = 0)" in entry["text"]:
            entry["text"] = entry["text"].replace(
                "population SD (ddof = 0)", "population SD"
            )
            for row in virtual:
                if row["key"] == entry["key"]:
                    row["text"] = entry["text"]
    # Primary method citations were independently verified; algorithms unchanged.
    replace(
        131,
        "a generalized covariance measure test",
        "a generalized covariance measure {{NEWCIT:Shah2020GCM}} test",
    )
    replace(
        138,
        "reached a Storey q below 0.10",
        "reached a Storey q below 0.10 {{NEWCIT:Storey2002FDR}}",
    )
    records = [
        (
            "Shah2020GCM",
            {
                "Tag": "Shah2020GCM",
                "SourceType": "JournalArticle",
                "authors": [["Shah", "Rajen D."], ["Peters", "Jonas"]],
                "Title": "The hardness of conditional independence testing and the generalised covariance measure",
                "JournalName": "The Annals of Statistics",
                "Year": "2020",
                "Volume": "48",
                "Issue": "3",
                "Pages": "1514-1538",
                "DOI": "10.1214/19-AOS1857",
            },
            131,
            "[77]",
        ),
        (
            "Storey2002FDR",
            {
                "Tag": "Storey2002FDR",
                "SourceType": "JournalArticle",
                "authors": [["Storey", "John D."]],
                "Title": "A direct approach to false discovery rates",
                "JournalName": "Journal of the Royal Statistical Society Series B: Statistical Methodology",
                "Year": "2002",
                "Volume": "64",
                "Issue": "3",
                "Pages": "479-498",
                "DOI": "10.1111/1467-9868.00346",
            },
            138,
            "[78]",
        ),
    ]
    for key, data, paragraph, shown in records:
        path = WORK / "citation_metadata" / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
        spec["new_citations"].append(
            {
                "key": key,
                "metadata_path": str(path.relative_to(ROOT)),
                "metadata_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "shown": shown,
                "paragraph": paragraph,
            }
        )
    # Remap panel pointers after removing the repeated old source-S5A.
    for key, text in list(r.items()):
        text = text.replace(
            "{{SUPFIG:input_controls}}B", "{{SUPFIG:input_controls}}A"
        ).replace("{{SUPFIG:input_controls}}C,D", "{{SUPFIG:input_controls}}B,C")
        r[key] = text
    support = json.loads((WORK / "support/support_contract.json").read_text())
    input_row = next(row for row in support["supplementary"] if row["number"] == 8)
    if set(input_row["panels"]) != set("ABC"):
        raise ValueError("Input-support duplicate-panel closure is incomplete")
    input_caption = input_row["caption"].replace(
        "Supplementary Figure 5 |", "{{SUPFIG:input_controls}} |"
    )
    table_families = {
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
    input_caption = re.sub(
        r"\bTable S([1-9])\b",
        lambda m: "{{TABLE:" + table_families[int(m[1])] + "}}",
        input_caption,
    )
    changes.append(
        {
            "paragraph": 190,
            "old": r["190"],
            "new": input_caption,
            "reason": "Actual rerender removes the panel repeated in main Figure4B; retained original BCD become ABC.",
        }
    )
    r["190"] = input_caption
    removed = {str(i) for i in omitted}
    virtual = [
        dict(row, text=r.get(row["key"], row["text"]))
        for row in virtual
        if row["key"] not in removed
    ]
    moved = next(row for row in virtual if row["key"] == "61")
    virtual.remove(moved)
    at = next(i for i, row in enumerate(virtual) if row["key"] == "65")
    virtual.insert(at + 1, moved)
    original_tokens = Counter(
        re.findall(
            r"\{\{CIT:\d+:\d+\}\}",
            "\n".join(
                row["text"]
                for row in json.loads(
                    (WORK / "manuscript_spec/virtual_paragraphs.json").read_text()
                )
            ),
        )
    )
    current_tokens = Counter(
        re.findall(r"\{\{CIT:\d+:\d+\}\}", "\n".join(row["text"] for row in virtual))
    )
    if original_tokens != current_tokens:
        raise ValueError(
            f"Existing citation token discrepancy: {original_tokens - current_tokens}/{current_tokens - original_tokens}"
        )
    spec["root_review_overlay"] = {
        "source": str(Path(__file__).relative_to(ROOT)),
        "changes": changes,
        "omitted_main_paragraphs": omitted,
        "selection_reason": "Retain rate/history/draw-time/post-collection and claim-changing clinical comparisons; ancillary strata/conversion/classifier main prose remains in research records.",
    }
    spec["virtual_order"] = [row["key"] for row in virtual]
    return spec, virtual
