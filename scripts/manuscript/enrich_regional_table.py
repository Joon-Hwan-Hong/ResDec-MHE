"""Append existing SEA-AD regional model readings to the named annotation table.

Resolve the displayed sheet through workbook relationships; preserve every old
cell and every other package part. No score or ensemble is recalculated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import posixpath
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
SOURCE = ROOT / "docs/manuscript/seaad_existing_full_model_metrics.csv"
MARKER = "SEA-AD regional full-composite evaluation"


def enrich(source: Path, destination: Path, sheet_name="S3", metrics_path=SOURCE):
    with ZipFile(source) as package:
        parts = {name: package.read(name) for name in package.namelist()}
    book = etree.fromstring(parts["xl/workbook.xml"])
    sheet = next(s for s in book.find(M + "sheets") if s.get("name") == sheet_name)
    links = etree.fromstring(parts["xl/_rels/workbook.xml.rels"])
    target = next(
        link.get("Target") for link in links if link.get("Id") == sheet.get(R + "id")
    )
    part = (
        target.lstrip("/")
        if target.startswith("/")
        else posixpath.normpath("xl/" + target)
    )
    tree = etree.fromstring(parts[part])
    data = tree.find(M + "sheetData")
    if any(MARKER in "".join(row.itertext()) for row in data):
        raise ValueError(
            "Regional block already present; rebuild from its original table source"
        )
    original = [etree.tostring(row, method="c14n") for row in data]
    last = max(int(row.get("r")) for row in data)

    def add(values, number):
        row = etree.SubElement(data, M + "row", r=str(number))
        for i, value in enumerate(values):
            cell = etree.SubElement(row, M + "c", r=f"{chr(65 + i)}{number}")
            if isinstance(value, (int, float)):
                etree.SubElement(cell, M + "v").text = str(value)
            else:
                cell.set("t", "inlineStr")
                etree.SubElement(etree.SubElement(cell, M + "is"), M + "t").text = str(
                    value
                )

    with Path(metrics_path).open() as stream:
        metrics = list(csv.DictReader(stream))
    assert len(metrics) == 50 and len({r["region"] for r in metrics}) == 10
    add(
        [MARKER + "; five frozen model readings on overlapping external donors"],
        last + 3,
    )
    add(
        [
            "Programme",
            "Region",
            "ROSMAP model fold",
            "Input donors",
            "Scored donors",
            "Spearman rho",
            "R2",
            "Anatomical slot",
            "Prediction source",
            "Source SHA256",
        ],
        last + 4,
    )
    for i, record in enumerate(metrics):
        add(
            [
                "Communication-enabled whole-model protocol",
                record["region"],
                int(record["frozen_ROSMAP_model_fold"]),
                int(record["input_donors"]),
                int(record["scored_donors"]),
                float(record["stored_full_composite_spearman"]),
                float(record["stored_full_composite_r2"]),
                record["anatomical_slot"],
                record["prediction_path"],
                record["prediction_sha256"],
            ],
            last + 5 + i,
        )
    add(
        [
            "Models repeat each region's external donors; regions share donors. These are stored model-wise scores, not a new donor-wise ensemble."
        ],
        last + 56,
    )
    add(
        [
            "Full regional input roster and real communication edges. FI/V1C retain the PFC fallback. Older no-communication DFC77 prediction evaluation is separate."
        ],
        last + 57,
    )
    dimension = tree.find(M + "dimension")
    old_dimension = dimension.get("ref")
    # The current named annotation sheet has ten columns; keep its old end column
    # if a future source widens the table.
    old_end = old_dimension.split(":")[-1]
    old_column = "".join(c for c in old_end if c.isalpha())
    old_index = 0
    for c in old_column:
        old_index = old_index * 26 + ord(c) - 64
    dimension.set("ref", f"A1:{old_column if old_index > 10 else 'J'}{last + 57}")
    # Defined names are scoped by display-order index, independently of sheetId
    # or relationship id. Extend this table's export range without affecting the
    # other eight tables, and stop repeating its annotation-only header below.
    defined = book.find(M + "definedNames")
    scope = str(list(book.find(M + "sheets")).index(sheet))
    print_changes = []
    if defined is not None:
        for name in list(defined):
            if name.get("localSheetId") != scope:
                continue
            if name.get("name") == "_xlnm.Print_Area":
                old = name.text
                name.text = f"'{sheet_name}'!$A$1:${old_column if old_index > 10 else 'J'}${last + 57}"
                print_changes.append(
                    {"name": "Print_Area", "before": old, "after": name.text}
                )
            elif name.get("name") == "_xlnm.Print_Titles":
                print_changes.append(
                    {"name": "Print_Titles", "before": name.text, "after": None}
                )
                defined.remove(name)
    if print_changes:
        parts["xl/workbook.xml"] = etree.tostring(
            book, encoding="utf-8", xml_declaration=True
        )
    parts[part] = etree.tostring(tree, encoding="utf-8", xml_declaration=True)
    assert original == [
        etree.tostring(row, method="c14n") for row in list(data)[: len(original)]
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", ZIP_DEFLATED) as package:
        for name, payload in parts.items():
            package.writestr(name, payload)
    with ZipFile(source) as before, ZipFile(destination) as after:
        changed = [
            name for name in before.namelist() if before.read(name) != after.read(name)
        ]
    assert set(changed) == {part, *(["xl/workbook.xml"] if print_changes else [])}, (
        changed
    )
    return {
        "sheet_name": sheet_name,
        "resolved_part": part,
        "old_dimension": old_dimension,
        "new_dimension": dimension.get("ref"),
        "original_cells_exact": True,
        "other_eight_sheets_and_unrelated_package_parts_exact": True,
        "named_table_print_metadata_changes": print_changes,
        "regional_rows": 50,
        "changed_parts": changed,
        "scores_recomputed": False,
        "incoming_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=SOURCE)
    args = parser.parse_args()
    result = enrich(args.input, args.output, metrics_path=args.metrics)
    args.output.with_suffix(".regional_readback.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))
