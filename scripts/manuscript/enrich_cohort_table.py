"""Append source-verified cohort summaries without rebuilding the workbook.

Existing cells, styles and unrelated ZIP members remain unchanged. The source
JSON contains descriptive summaries of the actual modelling/query rosters;
this module performs no estimation, imputation or cross-cohort recoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
MARKER = "Actual discovery and independent-cohort donor summaries"
DEFAULT_SUMMARY = ROOT / "docs/manuscript/framework_cohort_demographics.json"
DEFAULT_COVERAGE = ROOT / "outputs/canonical/coverage_selection_by_platform.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iqr(field):
    return f"{field['q1']:.2f}–{field['q3']:.2f}"


def summary_rows(d, coverage):
    """Read the verified summaries verbatim; formatting is display arithmetic."""
    ros, sea, psych = d["ROSMAP"], d["SEA_AD"], d["PsychAD"]
    rnum = ros["fields"]["numeric"]
    rows = [
        [MARKER],
        [
            "Cohort",
            "Donor scope",
            "n donors",
            "Age median, years",
            "Age Q1–Q3, years",
            "Female, n",
            "Male, n",
            "Education median, years",
            "Education Q1–Q3, years",
            "Education missing, n",
            "Cognitive measurement",
        ],
    ]
    rows.append(
        [
            "ROSMAP",
            "Frozen modelling roster",
            ros["n"],
            rnum["age_death"]["median"],
            iqr(rnum["age_death"]),
            ros["fields"]["categorical"]["msex"]["native_categories"]["0"],
            ros["fields"]["categorical"]["msex"]["native_categories"]["1"],
            rnum["educ"]["median"],
            iqr(rnum["educ"]),
            rnum["educ"]["source_missing"],
            "Global cognitive composite; last MMSE",
        ]
    )
    for key, label, n in [
        (
            "source_input",
            "Unique ten-region input donors",
            sea["source_input_unique_donors"],
        ),
        (
            "cognitively_scorable",
            "Unique finite-endpoint donors",
            sea["cognitively_scorable_unique_donors"],
        ),
    ]:
        obj = sea[key]["fields"]
        numeric, categorical = obj["numeric"], obj["categorical"]
        age, education = numeric["Age at Death"], numeric["Years of education"]
        sex = categorical["Sex"]["native_categories"]
        rows.append(
            [
                "SEA-AD",
                label,
                n,
                age["median"],
                iqr(age),
                sex["Female"],
                sex["Male"],
                education["median"],
                iqr(education),
                education["source_missing"],
                "Native CASI/MMSE; harmonized endpoint eligibility differs",
            ]
        )
    age = psych["fields"]["native_censored_age"]["whole_roster_quantiles"]
    sex = psych["fields"]["categorical"]["sex"]["native_categories"]
    rows.append(
        [
            "PsychAD",
            "Exact Mount Sinai transport/query roster",
            psych["n"],
            age["median"]["display"],
            f"{age['q1']['display']:g}–{age['q3']['display']}",
            sex["female"],
            sex["male"],
            "Unavailable",
            "Unavailable",
            psych["fields"]["numeric"]["yearsEducation"]["source_missing"],
            "Native clinical dementia rating",
        ]
    )
    rows.extend(
        [
            [],
            ["RNA measurement scope"],
            ["Cohort", "Scope", "Donors", "Assayed nuclei", "Model-sampled nuclei"],
        ]
    )
    rows.append(
        [
            "ROSMAP",
            "Exact modelling roster",
            ros["n"],
            ros["nuclei"]["modelling_roster_nuclei"],
            "See original input procedure",
        ]
    )
    rows.append(
        [
            "ROSMAP",
            "Original merged source object",
            ros["nuclei"]["source_object_donors"],
            ros["nuclei"]["source_object_nuclei"],
            "Not the modelling roster",
        ]
    )
    rows.append(
        [
            "SEA-AD",
            "Ten regional input builds",
            sea["source_input_unique_donors"],
            sea["nuclei_all_ten_input_region_builds"],
            sea["sampled_nuclei_all_ten_model_branches"],
        ]
    )
    rows.append(
        [
            "PsychAD",
            "Exact query roster",
            psych["n"],
            psych["evaluated_roster_nuclei_seen"],
            psych["evaluated_roster_nuclei_sampled"],
        ]
    )
    rows.extend(
        [
            [],
            ["SEA-AD regional samples; people overlap across regions"],
            [
                "Region",
                "Input donors",
                "Scored donors",
                "Assayed nuclei",
                "Model-sampled nuclei",
            ],
        ]
    )
    for region, item in sea["regions"].items():
        rows.append(
            [
                region,
                item["input_donors"],
                item["scored_donors"],
                item["nuclei_in_source_pseudobulk_build"],
                item["sampled_nuclei_in_model_branch"],
            ]
        )
    rows.append(
        [
            "Regional sample totals",
            sea["regional_input_sample_count"],
            sea["regional_scored_sample_count"],
        ]
    )
    rows.extend(
        [
            [],
            ["Analyzable ante-mortem molecular inputs within the modelling roster"],
            ["Population", "Donors"],
            [
                "At least one analyzable assay",
                coverage["n_donors_carrying_any_platform"],
            ],
            ["No analyzable assay", coverage["n_donors_carrying_none"]],
        ]
    )
    names = {
        "metabolon": "Serum metabolites",
        "baker": "Serum lipids",
        "leiden": "Serum oxylipins",
        "somascan": "Plasma proteins",
        "monocyte": "Monocyte RNA",
    }
    for item in coverage["per_platform"]:
        rows.append([names[item["platform"]], item["n_covered"]])
    rows.append(
        [
            "Donors with at least two analyzable platforms",
            sum(v for k, v in coverage["donors_by_n_platforms"].items() if int(k) >= 2),
        ]
    )
    rows.extend(
        [
            [],
            ["Clinical measurement summaries, within each native instrument"],
            [
                "Cohort/scope",
                "Measurement",
                "n measured",
                "Median",
                "Q1–Q3",
                "Missing, n",
            ],
        ]
    )
    for label, fields, keys in [
        (
            "ROSMAP modelling",
            ros["fields"],
            ["cogn_global", "cts_mmse30_lv", "gpath", "braaksc", "ceradsc"],
        ),
        (
            "SEA-AD input",
            sea["source_input"]["fields"],
            ["Last CASI Score", "Last MMSE Score"],
        ),
        (
            "SEA-AD scored",
            sea["cognitively_scorable"]["fields"],
            ["Last CASI Score", "Last MMSE Score"],
        ),
        ("PsychAD query", psych["fields"], ["CDR"]),
    ]:
        for key in keys:
            field = fields["numeric"][key]
            rows.append(
                [
                    label,
                    key,
                    field["n_finite_numeric"],
                    field["median"],
                    iqr(field),
                    field["source_missing"],
                ]
            )
    rows.extend(
        [
            [],
            ["Native diagnosis/pathology categories; no cross-cohort ordinal recoding"],
            ["Cohort/scope", "Source field", "Category", "n", "Missing in field, n"],
        ]
    )
    for label, fields, keys in [
        ("ROSMAP modelling", ros["fields"]["categorical"], ["cogdx", "dcfdx_lv"]),
        (
            "SEA-AD input",
            sea["source_input"]["fields"]["categorical"],
            ["Cognitive Status", "Braak", "CERAD score"],
        ),
        ("PsychAD query", psych["fields"]["categorical"], ["Braak", "amyCerad"]),
    ]:
        for key in keys:
            field = fields[key]
            for category, n in field["native_categories"].items():
                rows.append([label, key, category, n, field["missing"]])
    for category, n in psych["fields"]["diagnosis"]["Tier1_crossDis_dx"][
        "native_categories"
    ].items():
        rows.append(
            [
                "PsychAD query",
                "Tier1_crossDis_dx",
                category,
                n,
                psych["fields"]["diagnosis"]["Tier1_crossDis_dx"]["missing"],
            ]
        )
    rows.extend(
        [
            [],
            ["Definitions"],
            [
                "Age summaries use actual roster metadata. PsychAD's native90+ category remains right-censored; its upper quartile is90+ and238 donors carry that category."
            ],
            [
                "SEA-AD input/scored summaries describe84/81 unique people. Regional samples overlap; regional sample totals do not count independent people."
            ],
            [
                "Assay rows count usable molecular inputs. The original348-donor availability row is retained;346 have analyzable inputs. Monocyte usable136 differs from availability141."
            ],
            [
                "Cognitive/pathology instruments retain source definitions; PsychAD native CDR categories0/0.5/1/2/3/4/5 are retained. Source-coded diagnostic categories are not assigned a new cross-cohort diagnosis."
            ],
            [
                "Summary quantiles are source-verified descriptive values. RNA input scopes are defined separately from source releases and nucleus sampling."
            ],
            [
                "Source summary: docs/manuscript/framework_cohort_demographics.json; complete joins and per-field missingness are retained there."
            ],
        ]
    )
    return rows


def enrich(
    source: Path,
    destination: Path,
    *,
    summary_path=DEFAULT_SUMMARY,
    coverage_path=DEFAULT_COVERAGE,
    sheet_name="S1",
):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Stage a separate cohort workbook before promotion")
    before = sha(source)
    with ZipFile(source) as package:
        infos = package.infolist()
        comment = package.comment
        parts = {info.filename: package.read(info.filename) for info in infos}
    book = etree.fromstring(parts["xl/workbook.xml"])
    sheets = book.find(M + "sheets")
    sheet = next(s for s in sheets if s.get("name") == sheet_name)
    targets = {
        link.get("Id"): link.get("Target")
        for link in etree.fromstring(parts["xl/_rels/workbook.xml.rels"])
    }
    target = targets[sheet.get(R + "id")]
    part = (
        target.lstrip("/")
        if target.startswith("/")
        else posixpath.normpath("xl/" + target)
    )
    tree = etree.fromstring(parts[part])
    data = tree.find(M + "sheetData")
    if any(MARKER in "".join(row.itertext()) for row in data):
        raise ValueError("Cohort block already present; do not append duplicates")
    originals = [etree.tostring(row, method="c14n") for row in data]
    last = max(int(row.get("r")) for row in data)
    summary = json.loads(Path(summary_path).read_text())
    coverage = json.loads(Path(coverage_path).read_text())
    if summary["ROSMAP"]["n"] != coverage["n_donors"] or summary["ROSMAP"]["n"] != 516:
        raise ValueError("Cohort coverage does not share the actual modelling roster")
    rows = summary_rows(summary, coverage)
    # Reuse the original workbook's header/body styles without changing styles.xml.
    header_styles = [cell.get("s") for cell in data.find(M + "row[@r='3']")]
    body_styles = [cell.get("s") for cell in data.find(M + "row[@r='4']")]
    merges = tree.find(M + "mergeCells")
    if merges is None:
        merges = etree.Element(M + "mergeCells")
        data.addnext(merges)
    for offset, values in enumerate(rows, 3):
        number = last + offset
        row = etree.SubElement(data, M + "row", r=str(number))
        for j, value in enumerate(values):
            styles = (
                header_styles
                if offset == 4
                or (len(values) == 1)
                or values[0] in {"Cohort", "Region", "Population", "Cohort/scope"}
                else body_styles
            )
            attrs = {"r": f"{chr(65 + j)}{number}"}
            if j < len(styles) and styles[j] is not None:
                attrs["s"] = styles[j]
            cell = etree.SubElement(row, M + "c", **attrs)
            if isinstance(value, (int, float)):
                etree.SubElement(cell, M + "v").text = str(value)
            else:
                cell.set("t", "inlineStr")
                etree.SubElement(etree.SubElement(cell, M + "is"), M + "t").text = str(
                    value
                )
        if len(values) == 1:
            etree.SubElement(merges, M + "mergeCell", ref=f"A{number}:M{number}")
    merges.set("count", str(len(merges)))
    final_row = last + len(rows) + 2
    tree.find(M + "dimension").set("ref", f"A1:M{final_row}")
    changes = []
    scope = str(list(sheets).index(sheet))
    defined = book.find(M + "definedNames")
    if defined is not None:
        for item in list(defined):
            if item.get("localSheetId") != scope:
                continue
            if item.get("name") == "_xlnm.Print_Area":
                changes.append(
                    {
                        "name": "Print_Area",
                        "before": item.text,
                        "after": f"'{sheet_name}'!$A$1:$M${final_row}",
                    }
                )
                item.text = changes[-1]["after"]
            elif item.get("name") == "_xlnm.Print_Titles":
                changes.append(
                    {"name": "Print_Titles", "before": item.text, "after": None}
                )
                defined.remove(item)
    assert originals == [
        etree.tostring(row, method="c14n") for row in list(data)[: len(originals)]
    ]
    parts[part] = etree.tostring(tree, encoding="utf-8", xml_declaration=True)
    if changes:
        parts["xl/workbook.xml"] = etree.tostring(
            book, encoding="utf-8", xml_declaration=True
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w") as package:
        package.comment = comment
        for info in infos:
            package.writestr(info, parts[info.filename])
    with ZipFile(source) as old, ZipFile(destination) as new:
        changed = [name for name in old.namelist() if old.read(name) != new.read(name)]
        assert set(changed) == {part, *(["xl/workbook.xml"] if changes else [])}
        assert old.namelist() == new.namelist() and new.testzip() is None
    assert sha(source) == before
    return {
        "status": "PASS_COHORT_SUMMARY_APPEND",
        "incoming_sha256": before,
        "candidate_sha256": sha(destination),
        "resolved_sheet_part": part,
        "sheet_name": sheet_name,
        "appended_rows": len(rows),
        "final_row": final_row,
        "original_cells_styles_and_other_eight_sheets_exact": True,
        "changed_parts": changed,
        "print_metadata": changes,
        "source_summary_sha256": sha(summary_path),
        "source_coverage_sha256": sha(coverage_path),
        "scientific_fit": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    a = p.parse_args()
    result = enrich(a.input, a.output, summary_path=a.summary)
    a.output.with_suffix(".cohort_readback.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))
