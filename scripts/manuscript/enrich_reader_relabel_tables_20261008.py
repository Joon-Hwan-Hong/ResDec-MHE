"""Apply the reviewed reader-relabel stage after the clinical reporting extension.

The stage reads one pinned edit bundle and worksheet XML only. It changes the
listed cells, each anchored on its exact incoming value, inserts the two nested
ResDec-MHE benchmark rows beside the scored-fold-selected row and removes the
quantity-ID column of the accuracy table. Source/path columns, hashes and the
stored namespace-decision record keep their identifiers. Every other cell, style, ZIP part and
the complete gene-evidence worksheet are retained byte- or value-exact, and the
readback recomputes the expected sheets independently of the edit path. It never
imports an estimator or opens scientific matrices or prediction caches.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import shutil
import sys
import textwrap
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enrich_reader_clinical_tables_20261007 import (  # noqa: E402
    M, cell_value, column, part_sha, resolve_sheets, sha,
)

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "docs/manuscript/reader_relabel_table_edits_20261008.json"
BUNDLE_SHA256 = "5d4aa3987740ee615e6c913d70c140aab912c098f4c6d1d4331fa9094d4e9a49"
PROTECTED_WORKBOOK_SHA256 = "0592bf91e08d864614161dd97433e34eb11c36061d510f2fc8a1477d85611ded"
DERIVED_NUMBERS = ROOT / "docs/manuscript/derived_numbers.json"
FAMILIES = {"cohort_characteristics": "S1", "expression_zeroing": "S2", "gene_consensus": "S3",
            "annotation_purity": "S4", "assay_rosters": "S5", "alternative_targets": "S6",
            "tissue_benchmarks": "S7", "tissue_accuracy": "S8"}
EDITED = ("cohort_characteristics", "expression_zeroing", "annotation_purity", "assay_rosters",
          "alternative_targets", "tissue_benchmarks", "tissue_accuracy")
ADDRESS = re.compile(r"([A-Z]+)([0-9]+)$")


def col_index(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def split(address):
    match = ADDRESS.match(address)
    if match is None:
        raise ValueError(f"Invalid cell address {address}")
    return match[1], int(match[2])


def finite(value):
    return (isinstance(value, (str, bool, int)) or isinstance(value, float) and math.isfinite(value))


def load_bundle(path=BUNDLE, expected_sha256=BUNDLE_SHA256):
    path = Path(path).resolve()
    if sha(path) != expected_sha256:
        raise ValueError("Relabel bundle differs from its review pin")
    value = json.loads(path.read_text())
    if value.get("schema") != "reader-relabel-table-edits/v1":
        raise ValueError("Unexpected relabel bundle schema")
    if value.get("scientific_scores_models_or_statistics_executed") is not False:
        raise ValueError("Relabel bundle must contain stored reporting only")
    if set(value.get("families", {})) != set(EDITED):
        raise ValueError("Relabel bundle must name exactly the seven edited table families")
    for family, spec in value["families"].items():
        seen = set()
        for item in spec["cells"]:
            if set(item) != {"cell", "old", "new"} or item["cell"] in seen:
                raise ValueError("Each relabel edit names one cell once with old and new values")
            seen.add(item["cell"])
            split(item["cell"])
            if not finite(item["old"]) or not finite(item["new"]) or item["old"] == item["new"]:
                raise ValueError("Relabel edits must be finite, typed and non-trivial")
            if isinstance(item["old"], str) != isinstance(item["new"], str):
                raise ValueError("A relabel edit cannot change a cell between text and number")
            if not isinstance(item["old"], str) and round(float(item["old"]), 4) != item["new"]:
                raise ValueError("Numeric edits are restricted to four-decimal rounding of the stored value")
    bench = value["families"]["tissue_benchmarks"]
    if (bench.get("insert_after_row") != 27 or len(bench.get("inserted_rows", [])) != 2
            or any(len(r) != 8 or not all(finite(v) for v in r) for r in bench["inserted_rows"])):
        raise ValueError("Benchmark table requires the two eight-column nested rows after row 27")
    if value["families"]["tissue_accuracy"].get("remove_column") != "F":
        raise ValueError("Accuracy table removes only its quantity-ID column")
    return value


def check_derived(bundle, derived_path):
    """Bind the inserted nested values to the stored reporting quantities."""
    efficacy = json.loads(Path(derived_path).read_text())["efficacy"]
    bench = bundle["families"]["tissue_benchmarks"]
    for key, row in zip(bench["inserted_row_derived_keys"], bench["inserted_rows"]):
        stored = efficacy[key]["value"]
        if (bundle["derived_values"][key]["stored"] != stored or row[3] != round(stored, 4)
                or row[0] != f"derived_numbers.json: {key}"):
            raise ValueError(f"Inserted nested row differs from derived_numbers.json {key}")
    return {key: efficacy[key]["value"] for key in bench["inserted_row_derived_keys"]}


def cells_of(tree):
    """Map address -> (value, style) for every cell element."""
    return {c.get("r"): (cell_value(c), c.get("s")) for c in tree.iter(M + "c")}


def widths_of(tree):
    widths = {}
    for col in tree.iter(M + "col"):
        for i in range(int(col.get("min")), int(col.get("max")) + 1):
            widths[i] = float(col.get("width"))
    return widths


def merges_of(tree):
    return [m.get("ref") for m in tree.iter(M + "mergeCell")]


def needed_height(text, width):
    """The builder's row-height rule for wrapped text (14 points per line plus 6)."""
    lines = sum(max(1, len(textwrap.wrap(line, max(8, int(width) - 2))))
                for line in str(text or "").split("\n"))
    return 14 * lines + 6


def set_text(cell, text):
    if cell.get("t") != "inlineStr":
        raise ValueError(f"{cell.get('r')} must be an inline-string cell")
    inline = cell.find(M + "is")
    runs = [] if inline is None else list(inline)
    if len(runs) != 1 or runs[0].tag != M + "t":
        raise ValueError(f"{cell.get('r')} must hold one plain text run")
    runs[0].text = text
    if text != text.strip():
        runs[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def set_number(cell, number):
    if cell.get("t") not in (None, "n") or cell.find(M + "v") is None:
        raise ValueError(f"{cell.get('r')} must be a stored numeric cell")
    cell.find(M + "v").text = repr(float(number))


def apply_cells(tree, edits):
    """Change anchored cells; raise any wrapped-text row whose new text needs more height."""
    by_ref = {c.get("r"): c for c in tree.iter(M + "c")}
    rows = {int(r.get("r")): r for r in tree.find(M + "sheetData")}
    widths, merges = widths_of(tree), merges_of(tree)
    heights = {}
    for item in edits:
        cell = by_ref.get(item["cell"])
        if cell is None or cell_value(cell) != item["old"]:
            raise ValueError(f"Relabel anchor {item['cell']} differs from its reviewed incoming value")
        if isinstance(item["new"], str):
            set_text(cell, item["new"])
            letters, number = split(item["cell"])
            span = next((ref for ref in merges if ref.split(":")[0] == item["cell"]), None)
            if span:
                first, last = (col_index(split(a)[0]) for a in span.split(":"))
                width = sum(widths.get(i, 8.43) for i in range(first, last + 1))
            else:
                width = widths.get(col_index(letters), 8.43)
            row = rows[number]
            need = needed_height(item["new"], width)
            if row.get("ht") is not None and need > float(row.get("ht")):
                heights.setdefault(number, {"row": number, "before": row.get("ht")})["after"] = str(need)
                row.set("ht", str(need))
        else:
            set_number(cell, item["new"])
    return [heights[n] for n in sorted(heights)]


def shift_ref(ref, after, by):
    letters, number = split(ref)
    return f"{letters}{number + by if number > after else number}"


def insert_rows(tree, after, values):
    """Insert rows after `after`, styled from the adjacent canonical row and blank reference row."""
    data = tree.find(M + "sheetData")
    rows = list(data)
    template = next(r for r in rows if int(r.get("r")) == after)
    blank = next(c for r in rows for c in r if cell_value(c) == "" and c.get("t") == "inlineStr")
    by = len(values)
    for row in rows:
        number = int(row.get("r"))
        if number > after:
            row.set("r", str(number + by))
            for cell in row:
                cell.set("r", shift_ref(cell.get("r"), after, by))
    position = rows.index(template) + 1
    for k, row_values in enumerate(values, 1):
        number = after + k
        # SubElement inherits the worksheet's default namespace; the row is then moved into place.
        row = etree.SubElement(data, M + "row", {key: template.get(key) for key in template.keys()})
        row.set("r", str(number))
        styles = {split(c.get("r"))[0]: c.get("s") for c in template}
        for j, value in enumerate(row_values, 1):
            ref = f"{column(j)}{number}"
            if value == "":
                cell = copy.deepcopy(blank)
                cell.set("r", ref)
                row.append(cell)
            elif isinstance(value, str):
                cell = etree.SubElement(row, M + "c", r=ref, s=styles[column(j)], t="inlineStr")
                etree.SubElement(etree.SubElement(cell, M + "is"), M + "t").text = value
            else:
                cell = etree.SubElement(row, M + "c", r=ref, s=styles[column(j)], t="n")
                etree.SubElement(cell, M + "v").text = repr(float(value))
        data.insert(position + k - 1, row)
    for merge in tree.iter(M + "mergeCell"):
        merge.set("ref", ":".join(shift_ref(a, after, by) for a in merge.get("ref").split(":")))
    dim = tree.find(M + "dimension")
    dim.set("ref", ":".join(shift_ref(a, after, by) for a in dim.get("ref").split(":")))
    breaks = tree.find(M + "rowBreaks")
    if breaks is not None and any(int(b.get("id")) > after for b in breaks):
        raise ValueError("Row insertion would move a manual page break")


def remove_column(tree, letters, expected):
    """Delete one final column after checking its exact contents."""
    target = col_index(letters)
    present = {c.get("r"): cell_value(c) for c in tree.iter(M + "c") if split(c.get("r"))[0] == letters}
    if present != expected:
        raise ValueError("Removed accuracy column differs from its reviewed contents")
    if any(col_index(split(c.get("r"))[0]) > target for c in tree.iter(M + "c")):
        raise ValueError("Only the final table column can be removed")
    for row in tree.find(M + "sheetData"):
        for cell in list(row):
            if split(cell.get("r"))[0] == letters:
                row.remove(cell)
    previous = column(target - 1)
    for merge in tree.iter(M + "mergeCell"):
        first, last = merge.get("ref").split(":")
        if split(last)[0] == letters and split(first)[0] != letters:
            merge.set("ref", f"{first}:{previous}{split(last)[1]}")
        elif letters in (split(first)[0], split(last)[0]):
            raise ValueError("A merged range starts in the removed column")
    dim = tree.find(M + "dimension")
    first, last = dim.get("ref").split(":")
    if split(last)[0] != letters:
        raise ValueError("Removed column must be the worksheet's final column")
    dim.set("ref", f"{first}:{previous}{split(last)[1]}")


def serialize(original, tree):
    prefix = original[:original.index(b"<worksheet")]
    return prefix + etree.tostring(tree, encoding="utf-8")


def print_area(book_bytes, sheet_name, scope, end):
    pattern = re.compile(rb"(<definedName\b[^>]*>)(.*?)(</definedName>)", re.DOTALL)
    matches = [m for m in pattern.finditer(book_bytes)
               if re.search(rb'\bname="_xlnm.Print_Area"', m[1])
               and re.search(rf'\blocalSheetId="{scope}"'.encode(), m[1])]
    if len(matches) != 1:
        raise ValueError(f"{sheet_name} requires exactly one existing print scope")
    m = matches[0]
    text = f"'{sheet_name}'!$A$1:${end[0]}${end[1]}".encode()
    return (book_bytes[:m.start(2)] + text + book_bytes[m.end(2):],
            {"sheet": sheet_name, "before": m[2].decode(), "after": text.decode()})


def expected_cells(old_tree, spec):
    """Independent expectation: incoming cells with edits, shift, deletion and insertion applied."""
    old = cells_of(old_tree)
    expected = dict(old)
    for item in spec["cells"]:
        expected[item["cell"]] = (item["new"] if isinstance(item["new"], str) else
                                  (int(item["new"]) if float(item["new"]).is_integer() else item["new"]),
                                  old[item["cell"]][1])
    if "insert_after_row" in spec:
        after, by = spec["insert_after_row"], len(spec["inserted_rows"])
        expected = {shift_ref(ref, after, by): v for ref, v in expected.items()}
        styles = {split(ref)[0]: v[1] for ref, v in old.items() if split(ref)[1] == after}
        blank_style = next(v[1] for v in old.values() if v[0] == "")
        for k, values in enumerate(spec["inserted_rows"], 1):
            for j, value in enumerate(values, 1):
                letters = column(j)
                expected[f"{letters}{after + k}"] = (value, blank_style if value == "" else styles[letters])
    if "remove_column" in spec:
        expected = {ref: v for ref, v in expected.items() if split(ref)[0] != spec["remove_column"]}
    return expected


def non_data_c14n(tree, skip=()):
    clone = copy.deepcopy(tree)
    for tag in ("sheetData", *skip):
        for node in clone.findall(M + tag):
            clone.remove(node)
    return etree.tostring(clone, method="c14n")


def verify_sheet(old_bytes, new_bytes, spec, height_changes):
    old_tree, new_tree = etree.fromstring(old_bytes), etree.fromstring(new_bytes)
    if cells_of(new_tree) != expected_cells(old_tree, spec):
        raise ValueError("Relabelled worksheet cells differ from the independent expectation")
    structural = "insert_after_row" in spec or "remove_column" in spec
    skip = ("dimension", "mergeCells") if structural else ()
    if non_data_c14n(old_tree, skip) != non_data_c14n(new_tree, skip):
        raise ValueError("Worksheet layout, columns, views or page setup changed")
    after = spec.get("insert_after_row")
    by = len(spec.get("inserted_rows", []))
    changed_heights = {h["row"]: h["after"] for h in height_changes}
    old_rows = {int(r.get("r")): dict(r.attrib) for r in old_tree.find(M + "sheetData")}
    new_rows = {int(r.get("r")): dict(r.attrib) for r in new_tree.find(M + "sheetData")}
    for number, attrs in old_rows.items():
        moved = number + by if after is not None and number > after else number
        expect = {**attrs, "r": str(moved)}
        if number in changed_heights:
            expect["ht"] = changed_heights[number]
        if new_rows.get(moved) != expect:
            raise ValueError(f"Row attributes changed beyond the recorded height for row {number}")
    if after is not None:
        old_merges = [":".join(shift_ref(a, after, by) for a in ref.split(":")) for ref in merges_of(old_tree)]
        if merges_of(new_tree) != old_merges:
            raise ValueError("Merged ranges were not shifted exactly")
    if "remove_column" in spec:
        letters = spec["remove_column"]
        previous = column(col_index(letters) - 1)
        old_merges = [ref.replace(f":{letters}", f":{previous}") for ref in merges_of(old_tree)]
        if merges_of(new_tree) != old_merges:
            raise ValueError("Merged ranges were not narrowed exactly")
    return {"cells_checked": len(cells_of(new_tree)), "independent_expectation_exact": True}


def enrich_bundle(source, destination, *, expected_source_sha256=None, relabel_bundle=BUNDLE,
                  expected_bundle_sha256=BUNDLE_SHA256, derived_numbers=DERIVED_NUMBERS,
                  sheet_names=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or not destination.is_relative_to(ROOT / ".scratchpad"):
        raise ValueError("Relabel stage must write a separate workbook within project scratch")
    if destination.exists():
        raise FileExistsError("Existing staged workbook is preserved")
    incoming = sha(source)
    if expected_source_sha256 is not None and incoming != expected_source_sha256:
        raise ValueError("Incoming workbook differs from the protected source pin")
    bundle = load_bundle(relabel_bundle, expected_bundle_sha256)
    derived = check_derived(bundle, derived_numbers)
    families = dict(FAMILIES)
    if sheet_names is not None:
        if set(sheet_names) != set(FAMILIES) or len(set(sheet_names.values())) != len(FAMILIES):
            raise ValueError("Relabel stage requires eight distinct scientific-family destinations")
        families = dict(sheet_names)
    pins = {str(source): incoming, str(Path(relabel_bundle).resolve()): expected_bundle_sha256,
            str(Path(__file__).resolve()): sha(__file__),
            str(Path(derived_numbers).resolve()): sha(derived_numbers)}
    payloads, heights, checks, print_changes = {}, {}, {}, []
    with ZipFile(source) as before:
        sheets = resolve_sheets(before)
        paths = {s["name"]: s["part"] for s in sheets}
        scope = {s["name"]: i for i, s in enumerate(sheets)}
        old_parts = {info.filename: part_sha(before, info.filename) for info in before.infolist()}
        book = before.read("xl/workbook.xml")
        for family in EDITED:
            name, spec = families[family], bundle["families"][family]
            original = before.read(paths[name])
            tree = etree.fromstring(original)
            heights[name] = apply_cells(tree, spec["cells"])
            if "insert_after_row" in spec:
                insert_rows(tree, spec["insert_after_row"], spec["inserted_rows"])
            if "remove_column" in spec:
                remove_column(tree, spec["remove_column"], spec["removed_cells"])
            if "insert_after_row" in spec or "remove_column" in spec:
                end = split(tree.find(M + "dimension").get("ref").split(":")[1])
                book, change = print_area(book, name, scope[name], end)
                print_changes.append(change)
            payloads[paths[name]] = serialize(original, tree)
        payloads["xl/workbook.xml"] = book
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w") as after:
            after.comment = before.comment
            for info in before.infolist():
                if info.filename in payloads:
                    after.writestr(copy.copy(info), payloads[info.filename])
                else:
                    with before.open(info.filename) as reader, after.open(copy.copy(info), "w") as writer:
                        shutil.copyfileobj(reader, writer, 1024 * 1024)
    try:
        with ZipFile(source) as before, ZipFile(destination) as after:
            if before.namelist() != after.namelist() or before.comment != after.comment:
                raise ValueError("Workbook ZIP membership/order/comment changed")
            if after.testzip() is not None:
                raise ValueError("Staged workbook failed its CRC check")
            final_parts = {info.filename: part_sha(after, info.filename) for info in after.infolist()}
            changed = [n for n in old_parts if old_parts[n] != final_parts[n]]
            if set(changed) != set(payloads):
                raise ValueError("Unrelated workbook ZIP parts changed")
            gene = paths[families["gene_consensus"]]
            if old_parts[gene] != final_parts[gene]:
                raise ValueError("Complete gene evidence changed")
            for family in EDITED:
                name = families[family]
                checks[name] = verify_sheet(before.read(paths[name]), after.read(paths[name]),
                                            bundle["families"][family], heights[name])
            edited_scopes = {str(scope[c["sheet"]]) for c in print_changes}
            def names(data):
                return [etree.tostring(n, method="c14n")
                        for n in etree.fromstring(data).iter(M + "definedName")
                        if not (n.get("name") == "_xlnm.Print_Area" and n.get("localSheetId") in edited_scopes)]
            if names(before.read("xl/workbook.xml")) != names(after.read("xl/workbook.xml")):
                raise ValueError("Other table print/name metadata changed")
        if any(sha(p) != pin for p, pin in pins.items()):
            raise ValueError("Workbook, renderer, bundle or derived numbers changed during staging")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    cell_changes = [{"sheet": families[f], **item} for f in EDITED for item in bundle["families"][f]["cells"]]
    return {"status": "PASS", "incoming_sha256": incoming, "candidate_sha256": sha(destination),
            "candidate": str(destination), "source_inputs": pins,
            "reviewed_source_bindings": bundle["source_pins_at_build"],
            "changed_parts": changed, "part_sha256_before": old_parts, "part_sha256_after": final_parts,
            "scientific_family_destinations": families,
            "sanctioned_existing_cell_changes": cell_changes,
            "existing_cell_allowlist": [f"{c['sheet']}!{c['cell']}" for c in cell_changes],
            "inserted_rows": {families["tissue_benchmarks"]: {
                "after_row": bundle["families"]["tissue_benchmarks"]["insert_after_row"],
                "rows": bundle["families"]["tissue_benchmarks"]["inserted_rows"],
                "derived_numbers_values": derived}},
            "removed_column": {families["tissue_accuracy"]: bundle["families"]["tissue_accuracy"]["removed_cells"]},
            "row_height_changes": heights, "print_area_changes": print_changes,
            "worksheet_readback": checks, "old_cells_exact_except_allowlist": True,
            "all_nine_sheets_retained": True, "complete_S3_gene_evidence_byte_exact": True,
            "unchanged_zip_parts_byte_exact": True,
            "scientific_models_scores_or_statistics_executed": False,
            "original_scientific_inputs_reopened": False,
            "relabel_bundle": {"path": str(Path(relabel_bundle).resolve()), "sha256": expected_bundle_sha256}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "docs/manuscript/supplementary_tables.xlsx")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-workbook-sha256", default=PROTECTED_WORKBOOK_SHA256)
    args = parser.parse_args()
    result = enrich_bundle(args.workbook, args.output, expected_source_sha256=args.expected_workbook_sha256)
    args.output.with_suffix(".reader_relabel_readback.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "candidate": result["candidate"],
                      "sha256": result["candidate_sha256"], "changed_parts": result["changed_parts"],
                      "cell_changes": len(result["sanctioned_existing_cell_changes"])}))


if __name__ == "__main__":
    main()
