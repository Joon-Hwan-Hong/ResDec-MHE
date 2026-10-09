"""Stage source sampling/marker records in the existing annotation/model table.

Original worksheet cells and unrelated ZIP parts are preserved. Values come
from retained descriptive artifacts; no scientific estimator is executed.
Completed PsychAD reporting is opt-in and requires all20 frozen readings and
all4 stored ensembles with exact input/model/roster identities.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import posixpath
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
M = "{" + NS + "}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
DEFAULT_RARITY = (
    ROOT / ".scratchpad/figure1_refinement_20261007/rarity_reader_audit.json"
)
DEFAULT_DISPLAY = (
    ROOT
    / ".scratchpad/framework_reframing_20261006/implementation/f23/display_data.json"
)
DEFAULT_DEMOGRAPHICS = ROOT / "docs/manuscript/framework_cohort_demographics.json"
DEFAULT_MARKERS = (
    ROOT / "outputs/canonical/interpretability/marker_identity_across_cohorts.json"
)
DEFAULT_REPORTING_BUNDLE = (
    ROOT / "docs/manuscript/reader_refinement_table_blocks_20261007.json"
)
REPORTING_BUNDLE_SHA256 = "cb952a2071dfced6c189ad8122a126ff927bb7486036d73fe430fbed7d6b0bc6"
PUBLISHED_TITLE_SUFFIX = (
    "Input-source annotation, regional scope and full-framework cognitive prediction"
)
LEGACY_TITLE_SUFFIX = (
    "Label purity and native mapping for sixteen median-present superclusters"
)
NUMBERING = ROOT / "docs/manuscript/supplementary_table_numbering.json"
BLOCKS = (
    "ROSMAP RNA source census and modelling-sample contributions",
    "Source-stratum sampling of the focal mapped expression group",
    "SEA-AD regional marker expression ranks in the focal mapped group",
    "SEA-AD regional Microglia positive-control marker ranks",
    "DLPFC reference-assignment bootstrap vote fractions",
)
PSYCH_BLOCK = (
    "PsychAD full-framework evaluation: source-verified corrected native targets"
)
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
SOURCE_NAMES = {
    "dlpfc_only": "DLPFC only",
    "multiregion_only": "Multiregion only",
    "both": "Both RNA sources",
}
PINS = {}


def load_reporting_bundle(path=DEFAULT_REPORTING_BUNDLE, *, expected_sha256=REPORTING_BUNDLE_SHA256):
    """Load reviewed reporting rows, without reopening scientific inputs.

    Source paths inside cells/provenance are historical references, not runtime
    dependencies. The bundle checksum is the review pin; its structure also
    enforces complete source/marker/confidence and four-combination PsychAD scope.
    """
    path = Path(path).resolve()
    raw = path.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError("Reviewed refinement reporting bundle SHA256 changed")
    PINS[str(path)] = actual_sha256
    data = json.loads(raw)
    if (data.get("schema") != "reader-refinement-table-blocks/v1"
            or data.get("scientific_family") != "annotation_purity"
            or data.get("title_suffix") != PUBLISHED_TITLE_SUFFIX):
        raise ValueError("Reporting bundle schema/scientific family/title changed")
    identities = [*BLOCKS, PSYCH_BLOCK]
    blocks = data.get("blocks", [])
    if len(blocks) != 6 or [b.get("identity") for b in blocks] != identities:
        raise ValueError("Reporting bundle must contain all six approved blocks in order")
    if [len(b.get("rows", [])) for b in blocks] != [10, 8, 104, 13, 10, 29]:
        raise ValueError("Reporting bundle retained block rows are incomplete")
    for b in blocks:
        if b["rows"][0] != [b["identity"]] or not all(isinstance(row, list) for row in b["rows"]):
            raise ValueError("Reporting block identity/row representation changed")
        for row in b["rows"]:
            for value in row:
                if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                    raise ValueError("Reporting cell must be retained text or a finite number")
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise ValueError("Reporting bundle contains a nonfinite numeric cell")
    marker_rows = blocks[2]["rows"][2:102]
    if (len(marker_rows) != 100 or {row[1] for row in marker_rows} != set(REGIONS)
            or any(row[0] != "SEA-AD" for row in marker_rows)):
        raise ValueError("Reporting bundle must retain 100 focal marker records")
    controls = blocks[3]["rows"][2:12]
    if (len(controls) != 10 or {row[1] for row in controls} != set(REGIONS)
            or any(row[2:4] != ["Microglia", "CSF1R"] for row in controls)):
        raise ValueError("Reporting bundle must retain ten separate Microglia controls")
    confidence = blocks[4]["rows"][2:7]
    if len(confidence) != 5 or any(row[0] != "DLPFC snRNA-seq" for row in confidence):
        raise ValueError("Reporting bundle must retain five DLPFC confidence summaries")
    psych_rows = blocks[5]["rows"][2:26]
    readings = [r for r in psych_rows if len(r) == 32 and r[4] == "Frozen model"]
    ensembles = [r for r in psych_rows if len(r) == 32 and r[4] == "Five-model mean"]
    combinations = {(r, m) for r in ("raw", "copath") for m in ("composite", "zeros")}
    if (len(readings) != 20 or len(ensembles) != 4
            or {(r[2], r[3], r[5]) for r in readings} != {
                (route, mode, fold) for route, mode in combinations for fold in range(5)}
            or {(r[2], r[3]) for r in ensembles} != combinations):
        raise ValueError("Reporting bundle requires all twenty frozen readings and four ensembles")
    if any(r[1] != "PsychAD" or r[6] != 762 or r[10] != 762 for r in psych_rows):
        raise ValueError("Reporting bundle PsychAD donor/head scope changed")
    if any(len(r) != 32 for r in psych_rows) or len(blocks[5]["rows"][1]) != 32:
        raise ValueError("Reporting bundle must retain the full AA–AF provenance columns")
    numeric, psych = data["regional_marker_records"], data["PsychAD_completed_reporting"]
    genes = ("SST", "NPY", "NOS1", "CHODL", "PVALB", "VIP", "LAMP5", "GAD1", "SLC17A7", "PLP1")
    if (tuple(numeric["marker_genes"]) != genes
            or {(r[1], r[3]) for r in marker_rows} != {(region, gene) for region in REGIONS for gene in genes}):
        raise ValueError("Reporting bundle must retain all ten focal markers in each region")
    if (numeric["marker_rows"] != 100 or numeric["Microglia_CSF1R_positive_control_rows"] != 10
            or numeric["confidence_summary_records"] != 5
            or psych["frozen_readings"] != 20 or psych["ensembles"] != 4
            or psych["scientific_estimates_recomputed"] is not False):
        raise ValueError("Reporting bundle scope metadata is incomplete or changed")
    return data


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def pin(path):
    path = Path(path).resolve()
    PINS[str(path)] = sha(path)
    return path


def js(path):
    return json.loads(pin(path).read_text())


def column_name(index):
    """One-based Excel columns, including AA and later columns."""
    if type(index) is not int or index < 1:
        raise ValueError("Excel column index must be a positive integer")
    result = ""
    while index:
        index, digit = divmod(index - 1, 26)
        result = chr(65 + digit) + result
    return result


def column_index(name):
    if not re.fullmatch(r"[A-Z]+", name):
        raise ValueError("Invalid Excel column name")
    index = 0
    for letter in name:
        index = index * 26 + ord(letter) - 64
    return index


def resolve_sheets(package):
    book = etree.fromstring(package.read("xl/workbook.xml"))
    links = etree.fromstring(package.read("xl/_rels/workbook.xml.rels"))
    targets = {link.get("Id"): link.get("Target") for link in links}
    sheets = []
    for sheet in book.find(M + "sheets"):
        target = targets[sheet.get(R + "id")]
        part = (
            target.lstrip("/")
            if target.startswith("/")
            else posixpath.normpath("xl/" + target)
        )
        sheets.append(
            {
                "name": sheet.get("name"),
                "part": part,
                "relationship": sheet.get(R + "id"),
            }
        )
    if len(sheets) != 9 or {s["name"] for s in sheets} != {
        f"S{i}" for i in range(1, 10)
    }:
        raise ValueError(
            "Incoming workbook must retain all nine existing displayed tables"
        )
    return book, sheets


def cell_value(cell, strings):
    if cell.get("t") == "s":
        return strings[int(cell.findtext(M + "v"))]
    if cell.get("t") == "inlineStr":
        inline = cell.find(M + "is")
        return "" if inline is None else "".join(inline.itertext())
    return cell.findtext(M + "v", "")


def legacy_audit(package, sheets):
    """Read all nine sheets; distinguish labelled PsychAD rows from gene values."""
    strings = []
    if "xl/sharedStrings.xml" in package.namelist():
        strings = [
            "".join(row.itertext())
            for row in etree.fromstring(package.read("xl/sharedStrings.xml"))
        ]
    result = []
    for sheet in sheets:
        matches, numeric_matches, nrows = [], [], 0
        with package.open(sheet["part"]) as source:
            for _, row in etree.iterparse(source, events=("end",), tag=M + "row"):
                nrows += 1
                cells = [
                    {"ref": c.get("r"), "value": cell_value(c, strings)} for c in row
                ]
                psych = any("psychad" in c["value"].lower() for c in cells)
                if psych:
                    matches.append({"row": int(row.get("r")), "cells": cells})
                # The formatted token alone can occur in unrelated gene evidence.
                # Preserve those exact labels in the audit, not as PsychAD claims.
                for c in cells:
                    try:
                        value = float(c["value"])
                    except ValueError:
                        continue
                    if math.isfinite(value) and f"{value:.4f}" == "0.3380":
                        numeric_matches.append(
                            {
                                "row": int(row.get("r")),
                                "cell": c,
                                "row_labels": cells[:3],
                                "explicit_PsychAD_label": psych,
                            }
                        )
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
        result.append(
            {
                **sheet,
                "rows_scanned": nrows,
                "PsychAD_labelled_rows": matches,
                "formatted_0_3380_cells": numeric_matches,
                "exact_legacy_numeric_rows": [
                    v for v in numeric_matches if v["explicit_PsychAD_label"]
                ],
            }
        )
    return result


def source_blocks(rarity_path, display_path, demographics_path, marker_path):
    rarity, display, demog, marker = (
        js(rarity_path),
        js(display_path),
        js(demographics_path),
        js(marker_path),
    )
    if (
        rarity["COMPASS_used"]
        or not rarity[
            "ROSMAP_resources_are_subsources_not_independent_validation_cohorts"
        ]
    ):
        raise ValueError(
            "Source census must describe the actual merged ROSMAP RNA inputs"
        )
    d, m = rarity["source_censuses"]["DLPFC"], rarity["source_censuses"]["multiregion"]
    strata = rarity["deployed_donor_strata"]
    if sum(v["n_all_donors"] for v in strata.values()) != demog["ROSMAP"]["n"]:
        raise ValueError("Source strata do not cover the exact merged modelling roster")
    if (
        sum(v["n_carriers"] for v in strata.values())
        != rarity["deployed_focal_carriers"]
    ):
        raise ValueError(
            "Source-stratum carriers disagree with the merged source record"
        )
    overlap = (
        d["deployed_focal_carrier_donors"]
        + m["deployed_focal_carrier_donors"]
        - rarity["deployed_focal_carriers"]
    )
    if not 0 <= overlap <= strata["both"]["n_carriers"]:
        raise ValueError("Carrier overlap bookkeeping is inconsistent")
    rsha, dsha = sha(rarity_path), sha(demographics_path)
    census = [
        [BLOCKS[0]],
        [
            "RNA input",
            "Scope",
            "Unique donors",
            "Nuclei",
            "Assigned focal-group nuclei",
            "Focal carrier donors",
            "Source record",
            "Source SHA256",
        ],
        [
            "DLPFC snRNA-seq",
            "Complete mapped source",
            d["total_donors"],
            d["total_nuclei"],
            d["focal_nuclei"],
            d["focal_carrier_donors"],
            str(rarity_path),
            rsha,
        ],
        [
            "DLPFC snRNA-seq",
            "Contribution to the 516-donor modelling roster",
            d["deployed_donors"],
            d["deployed_nuclei"],
            d["deployed_focal_nuclei"],
            d["deployed_focal_carrier_donors"],
            str(rarity_path),
            rsha,
        ],
        [
            "111-donor multiregion snRNA-seq",
            "Complete source; all retained in the modelling roster",
            m["total_donors"],
            m["total_nuclei"],
            m["focal_nuclei"],
            m["focal_carrier_donors"],
            str(rarity_path),
            rsha,
        ],
        [
            "Merged ROSMAP RNA object",
            "Complete source object",
            demog["ROSMAP"]["nuclei"]["source_object_donors"],
            demog["ROSMAP"]["nuclei"]["source_object_nuclei"],
            "See separate source rows",
            "See separate source rows",
            str(demographics_path),
            dsha,
        ],
        [
            "Merged ROSMAP RNA object",
            "Exact modelling roster",
            demog["ROSMAP"]["n"],
            demog["ROSMAP"]["nuclei"]["modelling_roster_nuclei"],
            rarity["deployed_focal_total"],
            rarity["deployed_focal_carriers"],
            str(rarity_path),
            rsha,
        ],
        [
            "Donors with both RNA sources",
            "Source availability overlap within the modelling roster",
            strata["both"]["n_all_donors"],
            "",
            "",
            "",
            str(rarity_path),
            rsha,
        ],
        [
            "Focal carriers in both RNA sources",
            "Exact carrier-set inclusion/exclusion: DLPFC carriers + multiregion carriers − merged carriers",
            overlap,
            "",
            "",
            "",
            str(rarity_path),
            rsha,
        ],
        [
            "The two RNA resources contribute to one modelling cohort. Source availability in both resources differs from focal-group cells measured in both resources; source donor counts are not added as independent participants."
        ],
    ]
    sampling = [
        [BLOCKS[1]],
        [
            "Source stratum",
            "All modelling donors",
            "Focal carrier donors",
            "Zero focal rows",
            "Total focal nuclei",
            "Median nuclei, all donors",
            "All-donor Q25",
            "All-donor Q75",
            "All-donor Q90",
            "Carrier Q25",
            "Carrier median",
            "Carrier Q75",
            "Carrier Q90",
            "Donors with at least 50 focal nuclei",
            "Source record",
            "Source SHA256",
        ],
    ]
    for source, source_name in SOURCE_NAMES.items():
        v = strata[source]
        sampling.append(
            [
                source_name,
                v["n_all_donors"],
                v["n_carriers"],
                v["n_zero"],
                v["total_focal_nuclei"],
                v["median_all_donors"],
                *v["all_donor_q25_q75_q90"],
                *v["carrier_nucleus_q25_q50_q75_q90"],
                v["n_with_at_least_50_nuclei"],
                str(rarity_path),
                rsha,
            ]
        )
    branch = rarity["nuclei_branch_scope"]
    sampling.extend(
        [
            [
                "Merged modelling roster",
                demog["ROSMAP"]["n"],
                rarity["deployed_focal_carriers"],
                demog["ROSMAP"]["n"] - rarity["deployed_focal_carriers"],
                rarity["deployed_focal_total"],
                rarity["deployed_focal_median_nuclei_all_donors"],
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                branch["eligible_donors"],
                str(rarity_path),
                rsha,
            ],
            [
                "Individual-nucleus branch",
                f"Original threshold: {branch['required_minimum_nuclei']} nuclei per donor/population; cap {branch['sample_cap']}",
                branch["eligible_donors"],
                f"DLPFC-only eligible donors: {branch['DLPFC_only_eligible']}",
                branch["source"],
            ],
            [
                "Zero rows are included in all-donor summaries. Carrier summaries use donors with at least one assigned nucleus. Population-average profiles and individual-nucleus inputs have different sampling support."
            ],
        ]
    )
    original = display["all_ten_regional_markers"]
    if tuple(original["regions"]) != REGIONS:
        raise ValueError(
            "Displaced regional marker display differs from the original ten-region order"
        )
    source = marker["seaad_by_region"]
    wanted = (
        "SST",
        "NPY",
        "NOS1",
        "CHODL",
        "PVALB",
        "VIP",
        "LAMP5",
        "GAD1",
        "SLC17A7",
        "PLP1",
        "CSF1R",
    )
    lookup = {
        region: {
            gene: (family, value)
            for family in ("target_markers", "negative_markers", "context_markers")
            for gene, value in source[region][family].items()
        }
        for region in REGIONS
    }
    available = [gene for gene in wanted if all(gene in lookup[r] for r in REGIONS)]
    if len(available) < 5:
        raise ValueError("Regional marker records are incomplete")
    for i, region in enumerate(REGIONS):
        if source[region]["n_donors_scored"] != original["n_focal_population_input"][i]:
            raise ValueError("Original regional marker denominator changed")
        for j, gene in enumerate(original["markers"]):
            record = lookup[region][gene][1]
            if (
                record["share_rank_1"] != original["values"][i][j]
                or record["n"] != original["n_focal_population_input"][i]
            ):
                raise ValueError(
                    "Cached full marker records differ from displaced display values"
                )
    rows = [
        [BLOCKS[2]],
        [
            "Cohort",
            "Region",
            "Focus group",
            "Gene",
            "Marker family",
            "Donors with focus input",
            "Marker comparison n",
            "Share rank 1",
            "Median expression rank",
            "Share top 3",
            "Original rank-1 CI95 lower",
            "Original rank-1 CI95 upper",
            "Donors without focus input",
            "Median present populations",
            "Median nuclei backing focus row",
            "Original source record",
            "Source SHA256",
        ],
    ]
    for region in REGIONS:
        for gene in available:
            family, v = lookup[region][gene]
            ci = v.get("rank1_ci95", ["Not stored", "Not stored"])
            rows.append(
                [
                    "SEA-AD",
                    region,
                    "Focal mapped group (reference label Splatter)",
                    gene,
                    family,
                    source[region]["n_donors_scored"],
                    v["n"],
                    v["share_rank_1"],
                    v["median_rank"],
                    v["share_top_3"],
                    *ci,
                    source[region]["n_donors_without_the_focus_row"],
                    source[region]["median_present_cell_types"],
                    source[region]["median_cells_backing_the_row"],
                    str(marker_path),
                    sha(marker_path),
                ]
            )
    rows.extend(
        [
            [
                "Fractions compare each donor's population-average marker expression against other populations present in the same donor. Denominators are donors with focal-population input, separately from the cognitive-scoring roster. All values and intervals are copied from the original retained records."
            ],
            [
                "CSF1R is stored only for the separate Microglia positive control. A focal-group CSF1R comparison is not present in the original record; the ten available focal-group markers are retained."
            ],
        ]
    )
    controls = [
        [BLOCKS[3]],
        [
            "Cohort",
            "Region",
            "Reference population",
            "Marker",
            "Original comparison n",
            "Share rank 1",
            "Median expression rank",
            "Share top 3",
            "Original source record",
            "Source SHA256",
        ],
    ]
    for region in REGIONS:
        control = source[region]["positive_controls"]["Microglia"]
        if control["marker"] != "CSF1R":
            raise ValueError(
                "Original Microglia positive-control marker identity changed"
            )
        controls.append(
            [
                "SEA-AD",
                region,
                "Microglia",
                control["marker"],
                control["n"],
                control["share_rank_1"],
                control["median_rank"],
                control["share_top_3"],
                str(marker_path),
                sha(marker_path),
            ]
        )
    controls.append(
        [
            "These are the separate stored Microglia/CSF1R positive-control comparisons with their own donor denominators, rather than an eleventh focal-group marker."
        ]
    )
    confidence = [
        [BLOCKS[4]],
        [
            "RNA source",
            "Assigned population",
            "Census/model scope",
            "Resource donor count",
            "Assigned nuclei in scope",
            "Nuclei with retained vote fractions",
            "Mean vote fraction",
            "Minimum",
            "P10",
            "P25",
            "Median",
            "P75",
            "P90",
            "Maximum",
            "n below 0.5",
            "n below 0.7",
            "n equal to 1",
            "Retained source field",
            "Original source record",
            "Source SHA256",
        ],
    ]
    summaries = d["supercluster_vote_fraction"]
    for key, label, scope, donors in (
        (
            "focal_full_source",
            "Focal mapped group",
            "Complete mapped DLPFC source",
            d["total_donors"],
        ),
        (
            "focal_deployed_donors",
            "Focal mapped group",
            "DLPFC contribution to the exact 516-donor modelling roster",
            d["deployed_donors"],
        ),
        (
            "all_source_nuclei",
            "All assigned populations",
            "Complete mapped DLPFC source",
            d["total_donors"],
        ),
        (
            "MGE_full_source",
            "MGE interneuron",
            "Complete mapped DLPFC source only",
            d["total_donors"],
        ),
        (
            "LAMP5_full_source",
            "LAMP5-LHX6 and Chandelier",
            "Complete mapped DLPFC source only",
            d["total_donors"],
        ),
    ):
        value = summaries[key]
        confidence.append(
            [
                "DLPFC snRNA-seq",
                label,
                scope,
                donors,
                value["n"],
                value["n"],
                value["mean"],
                *value["quantiles_0_10_25_50_75_90_100"],
                value["n_below_0_5"],
                value["n_below_0_7"],
                value["n_equal_1"],
                "supercluster_bootstrapping_probability",
                str(rarity_path),
                rsha,
            ]
        )
    if m["retained_confidence_fields"]:
        raise ValueError(
            "Multiregion confidence scope changed; review the retained source before comparing it"
        )
    confidence.append(
        [
            "111-donor multiregion snRNA-seq",
            "Focal mapped group",
            "Complete source and modelling contribution",
            m["total_donors"],
            m["focal_nuclei"],
            *(["Not retained"] * 13),
            str(rarity_path),
            rsha,
        ]
    )
    confidence.extend(
        [
            [
                "Vote fractions describe existing marker-subsampling assignment stability. n counts nuclei, not independent donors. Counts below 0.5 and 0.7 are descriptive summaries; no confidence filter or new annotation is applied."
            ],
            [
                "The focal modelling row is restricted to the 445 DLPFC source contributors. MGE, LAMP5-LHX6/Chandelier and all-population reference summaries use the complete 451-donor DLPFC resource. The multiregion source has no retained corresponding per-nucleus confidence field."
            ],
        ]
    )
    return [census, sampling, rows, controls, confidence], {
        "marker_genes": available,
        "marker_rows": len(REGIONS) * len(available),
        "Microglia_CSF1R_positive_control_rows": len(REGIONS),
        "confidence_summary_records": 5,
        "multiregion_confidence_available": False,
        "displaced_display_values_exact": True,
        "carrier_overlap_bookkeeping": {
            "DLPFC_carriers": d["deployed_focal_carrier_donors"],
            "multiregion_carriers": m["deployed_focal_carrier_donors"],
            "merged_carriers": rarity["deployed_focal_carriers"],
            "intersection": overlap,
        },
    }


def npz(path):
    with np.load(pin(path), allow_pickle=True) as source:
        return {name: source[name].copy() for name in source.files}


def completed_psychad_rows(path):
    """Validate complete existing outputs; never calculate a score or ensemble."""
    manifest = js(path)
    run = Path(path).resolve().parent.parent
    prereq = js(run / "prerequisites.json")
    records = manifest["records"]
    routes, modes = ("raw", "copath"), ("composite", "zeros")
    if len(records) != 4 or {(r["route"], r["pathology_mode"]) for r in records} != {
        (a, b) for a in routes for b in modes
    }:
        raise ValueError(
            "PsychAD reporting requires all four completed target/mode ensembles"
        )
    ids = prereq["donor_ids"]
    if (
        len(ids) != 762
        or len(set(ids)) != 762
        or manifest["namespace_decision"] != prereq["namespace_decision"]
    ):
        raise ValueError(
            "Completed PsychAD roster/namespace differs from the source-bound run"
        )
    if (
        prereq["metadata"]["APOE_observed"] != 758
        or prereq["metadata"]["APOE_missing"] != 4
    ):
        raise ValueError(
            "Completed PsychAD metadata does not restore the measured genotypes"
        )
    for source, expected in prereq["source_sha256"].items():
        if sha(pin(source)) != expected:
            raise ValueError(
                "A source-bound PsychAD implementation/reference input changed"
            )
    for source, expected in prereq["large_input_stat_identity"].items():
        stat = Path(source).stat()
        if (
            stat.st_size != expected["size_bytes"]
            or stat.st_mtime_ns != expected["mtime_ns"]
        ):
            raise ValueError("A large source-bound PsychAD input changed")
    graphs_path, target_path = (
        run / "graphs/manifest.json",
        run / "targets/external_targets.npz",
    )
    graphs, targets = js(graphs_path), npz(target_path)
    if graphs["namespace_decision"] != manifest["namespace_decision"]:
        raise ValueError(
            "Completed communication manifest uses a different source namespace"
        )
    if (
        graphs["requested_donor_ids"] != ids
        or not graphs["full_frozen_roster"]
        or len(graphs["records"]) != 762
    ):
        raise ValueError("Completed PsychAD graph roster is not the full exact762")
    if [r["identity"]["donor"] for r in graphs["records"]] != ids or any(
        r["status"] not in ("success_empty", "success_nonempty")
        for r in graphs["records"]
    ):
        raise ValueError(
            "A missing/failed communication cache cannot support reporting"
        )
    if any(
        record["identity"]["namespace_decision"] != manifest["namespace_decision"]
        for record in graphs["records"]
    ):
        raise ValueError(
            "A donor communication cache uses a different source namespace"
        )
    if list(map(str, targets["val_subject_ids"])) != ids:
        raise ValueError("Completed corrected target order differs")
    checkpoints = {(r["route"], r["fold"]): r for r in prereq["checkpoints"]}
    contexts = {(r["route"], r["fold"]): r for r in prereq["contexts"]}
    header = [
        "Programme",
        "Cohort",
        "Target route",
        "Pathology input",
        "Reading",
        "Frozen model fold",
        "Scored donors",
        "Spearman rho",
        "Pearson r",
        "R2",
        "Head context donors",
        "Prediction source",
        "Prediction SHA256",
        "Config source",
        "Config SHA256",
        "Checkpoint source",
        "Checkpoint SHA256",
        "Base source",
        "Base SHA256",
        "Target source",
        "Target SHA256",
        "Communication manifest",
        "Communication SHA256",
        "Metadata aliases",
        "Metadata SHA256",
        "Pseudobulk source",
        "Pseudobulk SHA256",
        "ROSMAP context donors",
        "Context cache",
        "Context SHA256",
        "Namespace decision",
        "Aggregation",
    ]
    rows = [[PSYCH_BLOCK], header]
    summaries = []
    for route in routes:
        for mode in modes:
            record = next(
                r for r in records if (r["route"], r["pathology_mode"]) == (route, mode)
            )
            folder = run / "full" / route / mode
            ensemble_path = folder / "ensemble.npz"
            if (
                Path(record["path"]).resolve() != ensemble_path
                or sha(pin(ensemble_path)) != record["sha256"]
            ):
                raise ValueError("Completed ensemble artifact identity changed")
            ensemble = npz(ensemble_path)
            target = targets["raw" if route == "raw" else "copath"]
            if list(map(str, ensemble["val_subject_ids"])) != ids or not np.array_equal(
                ensemble["y_true"], target
            ):
                raise ValueError("Completed ensemble target/roster mismatch")
            if (
                ensemble["prediction"].shape != (762,)
                or ensemble["fold_composites"].shape != (5, 762)
                or not np.isfinite(ensemble["prediction"]).all()
            ):
                raise ValueError("Incomplete/nonfinite completed ensemble")
            for fold in range(5):
                reading, prediction_path = (
                    js(folder / f"fold{fold}.json"),
                    folder / f"fold{fold}.npz",
                )
                identity = reading["identity"]
                if (
                    identity["route"],
                    identity["pathology_mode"],
                    identity["fold"],
                ) != (route, mode, fold):
                    raise ValueError(
                        "Completed frozen reading is target/mode mismatched"
                    )
                if (
                    identity["donor_ids"] != ids
                    or identity["head_context_n"] != 762
                    or not reading["CCC_keys_attached"]
                    or not reading["one_full762_head"]
                ):
                    raise ValueError(
                        "Completed reading omits the full head/communication contract"
                    )
                if identity["namespace_decision"] != manifest["namespace_decision"]:
                    raise ValueError(
                        "Completed reading uses a different gene namespace"
                    )
                checkpoint, context = (
                    checkpoints[(route, fold)],
                    contexts[(route, fold)],
                )
                weight, config = Path(checkpoint["path"]), Path(checkpoint["config"])
                for source, key, expected in (
                    (weight, "weights_sha256", checkpoint["sha256"]),
                    (config, "config_sha256", checkpoint["config_sha256"]),
                    (target_path, "targets_sha256", sha(target_path)),
                    (graphs_path, "graphs_manifest_sha256", sha(graphs_path)),
                ):
                    if sha(pin(source)) != expected or identity[key] != expected:
                        raise ValueError("Completed reading input/model hash mismatch")
                base_path = run / "base" / route / f"tabpfn_outer_fold{fold}.npz"
                base = js(run / "base" / route / f"fold{fold}.json")
                if (
                    sha(pin(base_path)) != identity["base_sha256"]
                    or base["npz_sha256"] != identity["base_sha256"]
                ):
                    raise ValueError("Completed reading base artifact changed")
                if (
                    base["identity"]["context_ids"] != context["IDs"]
                    or base["identity"]["context_cache_sha256"]
                    != context["cache_sha256"]
                ):
                    raise ValueError(
                        "Completed foundation context differs from original fold"
                    )
                data = npz(prediction_path)
                if (
                    sha(prediction_path) != reading["npz_sha256"]
                    or list(map(str, data["val_subject_ids"])) != ids
                    or not np.array_equal(data["y_true"], target)
                ):
                    raise ValueError("Completed frozen prediction identity changed")
                if (
                    data["composite"].shape != (762,)
                    or not np.isfinite(data["composite"]).all()
                    or not np.array_equal(
                        ensemble["fold_composites"][fold],
                        data["composite"].astype(np.float32),
                    )
                ):
                    raise ValueError(
                        "Completed fold arrays do not match ensemble components"
                    )
                metrics = reading["metrics"]
                if metrics["n_donors"] != 762:
                    raise ValueError("Completed score uses a reduced donor roster")
                aliases = run / "metadata/film_source.csv"
                pseudobulk = run / "substrate/psychad_pseudobulk.npz"
                if (
                    sha(pin(aliases)) != identity["metadata_aliases_sha256"]
                    or sha(pin(pseudobulk)) != identity["pseudobulk_sha256"]
                ):
                    raise ValueError(
                        "Completed source-restored substrate/metadata changed"
                    )
                rows.append(
                    [
                        "Frozen communication-enabled full framework",
                        "PsychAD",
                        route,
                        mode,
                        "Frozen model",
                        fold,
                        metrics["n_donors"],
                        metrics["spearman"],
                        metrics["pearson"],
                        metrics["R2"],
                        identity["head_context_n"],
                        str(prediction_path),
                        reading["npz_sha256"],
                        str(config),
                        identity["config_sha256"],
                        str(weight),
                        identity["weights_sha256"],
                        str(base_path),
                        identity["base_sha256"],
                        str(target_path),
                        identity["targets_sha256"],
                        str(graphs_path),
                        identity["graphs_manifest_sha256"],
                        str(aliases),
                        identity["metadata_aliases_sha256"],
                        str(pseudobulk),
                        identity["pseudobulk_sha256"],
                        len(context["IDs"]),
                        context["cache"],
                        context["cache_sha256"],
                        json.dumps(manifest["namespace_decision"], sort_keys=True),
                        "Single frozen model; original recorded external roster",
                    ]
                )
            metrics = record["metrics"]
            if metrics["n_donors"] != 762 or record["head_context_n"] != 762:
                raise ValueError("Completed ensemble score/head roster changed")
            row = [
                "Frozen communication-enabled full framework",
                "PsychAD",
                route,
                mode,
                "Five-model mean",
                "All five",
                metrics["n_donors"],
                metrics["spearman"],
                metrics["pearson"],
                metrics["R2"],
                record["head_context_n"],
                str(ensemble_path),
                record["sha256"],
            ]
            row += [""] * (len(header) - len(row))
            row[-1] = record["aggregation"]
            rows.append(row)
            summaries.append(
                {
                    "route": route,
                    "pathology_mode": mode,
                    "metrics": metrics,
                    "artifact": str(ensemble_path),
                    "sha256": record["sha256"],
                }
            )
    rows.extend(
        [
            [
                "Raw outcome is oriented native CDR. Co-pathology outcome is the corrected original Braak/CERAD OLS residual; pathology input composite and zero modes retain their source definitions."
            ],
            [
                "All five frozen models reuse the same 762 participants. Stored metrics and four donor-wise model means are copied; no score, statistical test or uncertainty is calculated by this table renderer."
            ],
            [
                "The incoming historical records remain intact. The corrected source-verified framework block records the new full-model evaluations with measured APOE presence coding, real communication and corrected Braak stages."
            ],
        ]
    )
    return rows, {
        "frozen_readings": 20,
        "ensembles": 4,
        "summaries": summaries,
        "scientific_estimates_recomputed": False,
    }


def row_xml(values, number, style=None):
    row = etree.Element(M + "row", nsmap={None: NS}, r=str(number))
    for i, value in enumerate(values, 1):
        cell = etree.SubElement(row, M + "c", r=f"{column_name(i)}{number}")
        if style is not None:
            cell.set("s", style)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value):
                raise ValueError("Nonfinite numeric cell cannot be silently serialized")
            etree.SubElement(cell, M + "v").text = repr(value)
        else:
            cell.set("t", "inlineStr")
            etree.SubElement(etree.SubElement(cell, M + "is"), M + "t").text = (
                "Undefined" if value is None else str(value)
            )
    return etree.tostring(row, encoding="utf-8")


def print_area_bytes(book_bytes, sheet_name, scope, end):
    """Change only the selected Print_Area body; preserve other name bytes."""
    pattern = re.compile(rb"(<definedName\b[^>]*>)(.*?)(</definedName>)", re.DOTALL)
    matches = [
        v
        for v in pattern.finditer(book_bytes)
        if re.search(rb'\bname="_xlnm.Print_Area"', v[1])
        and re.search(rf'\blocalSheetId="{scope}"'.encode(), v[1])
    ]
    if len(matches) != 1:
        raise ValueError(
            "Existing named annotation/model sheet must have one scoped print area"
        )
    match = matches[0]
    new = f"'{sheet_name}'!$A$1:${end}".encode()
    old = match[2].decode()
    return book_bytes[: match.start(2)] + new + book_bytes[match.end(2) :], {
        "before": old,
        "after": new.decode(),
    }


def published_title_for_sheet(sheet_name):
    if not re.fullmatch(r"S[1-9]", sheet_name):
        raise ValueError("Reporting destination must be one of the nine displayed tables")
    return f"Supplementary Table {sheet_name}. {PUBLISHED_TITLE_SUFFIX}"


def published_title(number):
    """Public displayed-number alias used by the normal table pipeline."""
    if type(number) is not int or not 1 <= number <= 9:
        raise ValueError("Displayed table number must be an integer from one to nine")
    return published_title_for_sheet(f"S{number}")


def replace_title_bytes(sheet_bytes, sheet_name):
    """Sanction only A1's family title, retaining other cells and ZIP parts."""
    tree = etree.fromstring(sheet_bytes)
    cell = tree.find(f".//{M}c[@r='A1']")
    if cell is None or cell.get("t") != "inlineStr":
        raise ValueError("Existing annotation-table A1 must be its inline-text title")
    old, new = cell_value(cell, []), published_title_for_sheet(sheet_name)
    display = sheet_name[1:]
    allowed = {
        new,
        f"Supplementary Table {sheet_name}. {LEGACY_TITLE_SUFFIX}",
        f"Supplementary Table {display} | {LEGACY_TITLE_SUFFIX}",
        f"Supplementary Table {sheet_name} | {LEGACY_TITLE_SUFFIX}",
    }
    if old not in allowed:
        raise ValueError("Incoming A1 is not the annotation-family title")
    if old == new:
        return sheet_bytes, {"cell": "A1", "before": old, "after": new, "changed": False}
    pattern = re.compile(rb'<c\b(?=[^>]*\br="A1")[^>]*>.*?</c>', re.DOTALL)
    matches = list(pattern.finditer(sheet_bytes))
    if len(matches) != 1:
        raise ValueError("A1 title cannot be replaced uniquely")
    value = cell.find(f"{M}is/{M}t")
    if value is None or len(cell.find(M + "is")) != 1:
        raise ValueError("Unexpected rich-text A1 title cannot be silently simplified")
    value.text = new
    replacement = etree.tostring(cell, encoding="utf-8", with_tail=False)
    match = matches[0]
    result = sheet_bytes[:match.start()] + replacement + sheet_bytes[match.end():]
    return result, {"cell": "A1", "before": old, "after": new, "changed": True}


def enrich(
    source,
    destination,
    *,
    rarity_path=DEFAULT_RARITY,
    display_path=DEFAULT_DISPLAY,
    demographics_path=DEFAULT_DEMOGRAPHICS,
    marker_path=DEFAULT_MARKERS,
    psychad_manifest=None,
    reporting_bundle=None,
    expected_bundle_sha256=REPORTING_BUNDLE_SHA256,
    sheet_name=None,
):
    PINS.clear()
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or not destination.is_relative_to(ROOT / ".scratchpad"):
        raise ValueError(
            "This table extension must stage separately from the current workbook"
        )
    if destination.exists():
        raise FileExistsError(
            "Choose a new staged candidate; existing workbook is preserved"
        )
    pin(__file__)
    numbering = js(NUMBERING) if sheet_name is None else None
    sheet_name = sheet_name or f"S{numbering['family_to_display']['annotation_purity']}"
    bundle = None
    psych = None
    if reporting_bundle is None:
        blocks, numeric = source_blocks(
            Path(rarity_path), Path(display_path), Path(demographics_path), Path(marker_path))
        if psychad_manifest is not None:
            psych_rows, psych = completed_psychad_rows(Path(psychad_manifest))
    else:
        if psychad_manifest is not None:
            raise ValueError("Use either the reviewed reporting bundle or live completed-source validation")
        bundle = load_reporting_bundle(reporting_bundle, expected_sha256=expected_bundle_sha256)
        blocks = copy.deepcopy([b["rows"] for b in bundle["blocks"][:5]])
        numeric = copy.deepcopy(bundle["regional_marker_records"])
        psych_rows = copy.deepcopy(bundle["blocks"][5]["rows"])
        psych = copy.deepcopy(bundle["PsychAD_completed_reporting"])
        published_title_for_sheet(sheet_name)
    incoming_hash = sha(pin(source))
    with ZipFile(source) as before:
        _book, sheets = resolve_sheets(before)
        sheet = next(s for s in sheets if s["name"] == sheet_name)
        part = sheet["part"]
        old_bytes = before.read(part)
        tree = etree.fromstring(old_bytes)
        old_data = tree.find(M + "sheetData")
        original_rows = [etree.tostring(row, method="c14n") for row in old_data]
        title_change = None
        expected_old_bytes = old_bytes
        if bundle is not None:
            expected_old_bytes, title_change = replace_title_bytes(old_bytes, sheet_name)
            expected_old_data = etree.fromstring(expected_old_bytes).find(M + "sheetData")
            original_rows = [etree.tostring(row, method="c14n") for row in expected_old_data]
        original_text = " ".join(old_data.itertext())
        existing_tokens = [[cell_value(cell, []) for cell in row] for row in old_data]
        present = [
            any(tokens == [title] for tokens in existing_tokens) for title in BLOCKS
        ]
        if present != sorted(present, reverse=True):
            raise ValueError(
                "Existing source blocks do not form the approved append order"
            )
        remaining_blocks = []
        for block, retained in zip(blocks, present):
            if retained:
                indexes = [
                    i for i, tokens in enumerate(existing_tokens) if tokens == block[0]
                ]
                if len(indexes) != 1:
                    raise ValueError("Existing static block title is not unique")
                expected_tokens = [
                    [
                        repr(v)
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                        else "Undefined"
                        if v is None
                        else str(v)
                        for v in row
                    ]
                    for row in block
                ]
                if (
                    existing_tokens[indexes[0] : indexes[0] + len(block)]
                    != expected_tokens
                ):
                    raise ValueError(
                        "Existing static block differs from its current source-bound record"
                    )
            else:
                remaining_blocks.append(block)
        blocks = remaining_blocks
        if psych is not None:
            if PSYCH_BLOCK in original_text:
                raise ValueError("Completed PsychAD block is already present")
            blocks.append(psych_rows)
        if not blocks:
            raise ValueError(
                "No new block to append; workbook already contains this extension"
            )
        last = max(int(row.get("r")) for row in old_data)
        width = max(
            column_index(re.sub(r"\d", "", c.get("r"))) for row in old_data for c in row
        )
        title_style = old_data[0][0].get("s")
        header_style = next(row[0].get("s") for row in old_data if row.get("r") == "3")
        blob, appended = [], []
        for block in blocks:
            last += 2
            for j, values in enumerate(block):
                last += 1
                blob.append(
                    row_xml(
                        values,
                        last,
                        title_style if j == 0 else header_style if j == 1 else None,
                    )
                )
                width = max(width, len(values))
                appended.append({"row": last, "values": values})
        dimension = tree.find(M + "dimension").get("ref")
        end = f"{column_name(width)}{last}"
        changed_sheet = expected_old_bytes.replace(
            b"</sheetData>", b"".join(blob) + b"</sheetData>"
        )
        dim = re.compile(rb'(<dimension\b[^>]*\bref=")([^"]+)(")')
        if len(list(dim.finditer(changed_sheet))) != 1:
            raise ValueError("Worksheet dimension cannot be updated exactly")
        changed_sheet = dim.sub(
            lambda match: match[1] + f"A1:{end}".encode() + match[3], changed_sheet
        )
        scope = next(i for i, s in enumerate(sheets) if s["name"] == sheet_name)
        changed_book, print_change = print_area_bytes(
            before.read("xl/workbook.xml"),
            sheet_name,
            scope,
            f"{column_name(width)}${last}",
        )
        legacy = legacy_audit(before, sheets)
        new_tree = etree.fromstring(changed_sheet)
        if original_rows != [
            etree.tostring(row, method="c14n")
            for row in list(new_tree.find(M + "sheetData"))[: len(original_rows)]
        ]:
            raise ValueError("Original scientific rows changed")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w") as after:
            after.comment = before.comment
            for info in before.infolist():
                payload = (
                    changed_sheet
                    if info.filename == part
                    else changed_book
                    if info.filename == "xl/workbook.xml"
                    else before.read(info.filename)
                )
                after.writestr(copy.copy(info), payload)
    with ZipFile(source) as before, ZipFile(destination) as after:
        if before.namelist() != after.namelist():
            raise ValueError("Workbook package part membership/order changed")
        changed = [
            name for name in before.namelist() if before.read(name) != after.read(name)
        ]
        if set(changed) != {part, "xl/workbook.xml"}:
            raise ValueError(f"Unrelated workbook parts changed: {changed}")
        original_names = [
            etree.tostring(n, method="c14n")
            for n in etree.fromstring(before.read("xl/workbook.xml")).iter(
                M + "definedName"
            )
            if not (
                n.get("name") == "_xlnm.Print_Area"
                and n.get("localSheetId") == str(scope)
            )
        ]
        final_names = [
            etree.tostring(n, method="c14n")
            for n in etree.fromstring(after.read("xl/workbook.xml")).iter(
                M + "definedName"
            )
            if not (
                n.get("name") == "_xlnm.Print_Area"
                and n.get("localSheetId") == str(scope)
            )
        ]
        if original_names != final_names:
            raise ValueError("Other tables' print/name metadata changed")
    if sha(source) != incoming_hash or any(
        sha(path) != value for path, value in PINS.items()
    ):
        raise ValueError(
            "Current workbook or a source artifact changed during table staging"
        )
    return {
        "status": "PASS",
        "sheet_name": sheet_name,
        "resolved_part": part,
        "incoming_sha256": incoming_hash,
        "candidate_sha256": sha(destination),
        "source_inputs": PINS.copy(),
        "changed_parts": changed,
        "old_dimension": dimension,
        "new_dimension": f"A1:{end}",
        "appended_rows": appended,
        "old_rows_and_cells_exact": not (title_change and title_change["changed"]),
        "old_scientific_rows_and_cells_exact": True,
        "old_cells_exact_except_sanctioned_A1": True,
        "sanctioned_original_cell_changes": [title_change] if title_change and title_change["changed"] else [],
        "other_eight_sheets_and_unrelated_parts_exact": True,
        "other_print_scopes_exact": True,
        "print_area_change": print_change,
        "static_blocks_already_present": all(present),
        "regional_marker_records": numeric,
        "PsychAD_completed_reporting": psych,
        "reporting_bundle": None if bundle is None else {
            "path": str(Path(reporting_bundle).resolve()),
            "sha256": expected_bundle_sha256,
            "scientific_family": bundle["scientific_family"],
            "all_six_blocks_retained": True,
            "scientific_inputs_reopened": False,
            "reviewed_provenance": bundle["provenance"],
        },
        "published_title": None if bundle is None else published_title_for_sheet(sheet_name),
        "legacy_all_nine_sheets": legacy,
        "scientific_models_statistics_or_scores_executed": False,
        "legacy_PsychAD_cells_deleted_or_relabelled": False,
    }


def enrich_bundle(source, destination, *, sheet_name=None,
                  reporting_bundle=DEFAULT_REPORTING_BUNDLE,
                  expected_bundle_sha256=REPORTING_BUNDLE_SHA256):
    """Append reviewed published rows using the shared ZIP-preserving writer.

    Only the durable bundle, requested incoming workbook and displayed numbering
    (when sheet_name is omitted) are read. No model/cache/score source is opened.
    """
    return enrich(source, destination, reporting_bundle=reporting_bundle,
                  expected_bundle_sha256=expected_bundle_sha256, sheet_name=sheet_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rarity", type=Path, default=DEFAULT_RARITY)
    parser.add_argument("--display", type=Path, default=DEFAULT_DISPLAY)
    parser.add_argument("--demographics", type=Path, default=DEFAULT_DEMOGRAPHICS)
    parser.add_argument("--markers", type=Path, default=DEFAULT_MARKERS)
    parser.add_argument("--psychad-full-manifest", type=Path)
    args = parser.parse_args()
    record = enrich(
        args.input,
        args.output,
        rarity_path=args.rarity,
        display_path=args.display,
        demographics_path=args.demographics,
        marker_path=args.markers,
        psychad_manifest=args.psychad_full_manifest,
    )
    args.output.with_suffix(".refinement_readback.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "status": record["status"],
                "sheet": record["sheet_name"],
                "marker_rows": record["regional_marker_records"]["marker_rows"],
                "candidate_sha256": record["candidate_sha256"],
                "PsychAD_complete": record["PsychAD_completed_reporting"] is not None,
            }
        )
    )


if __name__ == "__main__":
    main()
