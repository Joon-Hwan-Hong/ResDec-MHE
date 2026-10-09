"""Stage signed original-fit fields beside the unchanged complete Table S2 evidence.

Copies all other workbook members exactly, joins only unique cell-type/gene keys,
and retains the first twelve CSV columns verbatim. No estimand, fit, p/q value or
interval is recomputed. Source missing estimates remain blank.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import posixpath
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile

from lxml import etree
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/reviewer_revision_20261005/tables"
BASELINE = "254950d7536191ee09269371b71bf3bd784d062d20cf0f69c97b0f77f29a80eb"
BOOK = ROOT / "docs/manuscript/supplementary_tables.xlsx"
CSV = ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv"
CSV_BASELINE = "151647c99458548b761775d547059c03fd869987af7b667296113dd0d6ae123a"
FIT = ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
PART = "xl/worksheets/sheet_S9_gene_consensus.xml"
FIELDS = {
    "gcm_independence": ("T_stat", "q_storey", "n_used"),
    "formal_mediation": ("acme", "acme_ci_lo_95", "acme_ci_hi_95", "q_storey", "n_used"),
    "interaction_term_de": ("beta_interaction", "beta_interaction_ci_lo_95",
                            "beta_interaction_ci_hi_95", "q_storey", "n_used"),
    "quantile_regression": ("delta_beta", "delta_beta_ci_lo_95", "delta_beta_ci_hi_95",
                            "q_storey", "n_used"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records(path, required=()):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"cell_type", "gene", *required} <= set(reader.fieldnames or []):
            raise ValueError(f"Original-fit source schema changed: {path}")
        result = {}
        for row in reader:
            key = row["cell_type"], row["gene"]
            if not all(key) or key in result or None in row or any(v is None for v in row.values()):
                raise ValueError(f"Duplicate gene-population source key: {key}")
            result[key] = row
        return result


def cell(ref, value, style=4, text=False):
    if value == "":
        return f'<c r="{ref}" s="{style}"/>'
    if text:
        return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
    return f'<c r="{ref}" s="{style}" t="n"><v>{escape(value)}</v></c>'


def values(row):
    return [((c.findtext("{*}is/{*}t") or "") if c.get("t") == "inlineStr"
             else (c.findtext("{*}v") or "")) for c in row.findall("{*}c")]


def stage(out: Path, *, workbook: Path = BOOK, source_csv: Path = CSV,
          expected_workbook_sha256: str = BASELINE, expected_csv_sha256: str = CSV_BASELINE,
          fit_root: Path = FIT, expected_rows: int = 148335, expected_types: int = 31,
          display_number: int = 2) -> dict:
    """Extend a hash-pinned twelve-field stage using only stored original fits."""
    BOOK, CSV, FIT = Path(workbook).resolve(), Path(source_csv).resolve(), Path(fit_root).resolve()
    if sha(BOOK) != expected_workbook_sha256 or sha(CSV) != expected_csv_sha256:
        raise ValueError("Incoming workbook or complete CSV changed before enrichment")
    out = Path(out).resolve()
    if (not out.is_relative_to(ROOT / ".scratchpad")
            or "baseline" in out.relative_to(ROOT / ".scratchpad").parts):
        raise ValueError("Stage output must remain inside project scratch space")
    if out / BOOK.name == BOOK or out / CSV.name == CSV:
        raise ValueError("Enrichment outputs must be separate from their incoming sources")
    paths = [BOOK, CSV, *[FIT / method / "per_ct_gene.csv" for method in FIELDS]]
    before = {str(path): sha(path) for path in paths}
    out.mkdir(parents=True, exist_ok=True)
    source = {method: records(FIT / method / "per_ct_gene.csv", fields) for method, fields in FIELDS.items()}
    extra = [(method, field, method + "__" + field) for method, fields in FIELDS.items() for field in fields]
    old = records(CSV)
    with CSV.open(newline="") as stream:
        original_fields = next(csv.reader(stream))
    from append_gene_consensus_table import FIELDS as ORIGINAL_FIELDS
    if (tuple(original_fields) != ORIGINAL_FIELDS or len(old) != expected_rows
            or len({k[0] for k in old}) != expected_types):
        raise ValueError("Complete original evidence schema/shape changed")
    rows = []
    ordered_keys = list(old)
    target_csv = out / CSV.name
    missing = {method: 0 for method in FIELDS}
    unavailable = Counter()
    with target_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=original_fields + [x[2] for x in extra])
        writer.writeheader()
        for key, record in old.items():
            row = dict(record)
            for method in FIELDS:
                if key not in source[method]:
                    missing[method] += 1
            for method, field, name in extra:
                value = source[method].get(key, {}).get(field, "")
                if value.lower() in ("nan", "inf", "-inf", ""):
                    unavailable[name] += 1
                    value = ""
                else:
                    try:
                        number = Decimal(value)
                    except InvalidOperation as exc:
                        raise ValueError(f"Non-numeric original field at {key}/{name}") from exc
                    if (not number.is_finite() or
                            (field == "n_used" and (number < 0 or number != int(number))) or
                            (field == "q_storey" and not 0 <= number <= 1)):
                        raise ValueError(f"Invalid stored original field at {key}/{name}")
                row[name] = value
            writer.writerow(row)
            rows.append([row[x[2]] for x in extra])
    with ZipFile(BOOK) as book:
        meta = etree.fromstring(book.read("xl/workbook.xml"))
        sheet = next((s for s in meta.find("{*}sheets") if s.get("name") == f"S{display_number}"), None)
        if sheet is None:
            raise ValueError("Incoming workbook has no mapped gene sheet")
        rid = sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        target = next(r.get("Target") for r in etree.fromstring(book.read("xl/_rels/workbook.xml.rels")) if r.get("Id") == rid)
        PART = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
        raw = book.read(PART)
        styles = None
        for _, row in etree.iterparse(io.BytesIO(raw), tag="{" + NS + "}row"):
            number = int(row.get("r"))
            if number == 12:
                header_style = row.find("{*}c").get("s", "0")
            if number == 13:
                by_ref = {c.get("r"): c.get("s", "0") for c in row.findall("{*}c")}
                styles = {"header": header_style, "number": by_ref["C13"], "scientific": by_ref["D13"]}
                break
        if styles is None:
            raise ValueError("Incoming gene table has no original numeric style cells")
        with (out / "source_gene_sheet.xml").open("wb") as f:
            f.write(raw)
        head, remainder = raw.split(b"<sheetData>", 1)
        _, tail = remainder.rsplit(b"</sheetData>", 1)
        final_col = get_column_letter(12 + len(extra))
        last_row = 12 + expected_rows
        head = head.replace(f'A1:L{last_row}'.encode(), f'A1:{final_col}{last_row}'.encode())
        new_cols = "".join(f'<col min="{i}" max="{i}" width="23" customWidth="1"/>'
                           for i in range(13, 13 + len(extra)))
        head = head.replace(b"</cols>", new_cols.encode() + b"</cols>")
        tail = tail.replace(f':L{last_row}'.encode(), f':{final_col}{last_row}'.encode())
        for i in range(1, 11):
            tail = tail.replace(f':L{i}"'.encode(), f':{final_col}{i}"'.encode())
        target_xml = out / "enriched_gene_sheet.xml"
        with target_xml.open("wb") as output:
            output.write(head + b"<sheetData>")
            count = 0
            for _, row in etree.iterparse(str(out / "source_gene_sheet.xml"), tag="{" + NS + "}row"):
                number = int(row.get("r"))
                if number == 3:
                    row.find("{*}c/{*}is/{*}t").text = (
                        "Original method p and consensus columns are retained. Added fields give signed original-fit estimates, "
                        "95% intervals, method-specific Storey q and fitted donor counts.")
                if number == 4:
                    row.find("{*}c/{*}is/{*}t").text = (
                        "GCM T tests the mean residual product; ACME is the mediated effect with BCa intervals. "
                        "Product-term beta uses HC3 intervals; delta_beta is the 90th-minus-50th-quantile interaction with iid analytic intervals. "
                        "Coefficients retain observed expression, cognition and global-pathology scales.")
                if number == 9:
                    row.find("{*}c/{*}is/{*}t").text = (
                        "Splatter is the sparse mapped group enriched for SST/NPY/NOS1 in the DLPFC input source. "
                        "Blank added fields identify unavailable original fields; signed estimates retain their separate estimands.")
                serialized = etree.tostring(row, encoding="utf-8", with_tail=False)
                if number == 12:
                    add = "".join(cell(f"{get_column_letter(13+i)}12", name.replace("__", "\n"), styles["header"], True)
                                  for i, (_, _, name) in enumerate(extra))
                    serialized = serialized[:-6] + add.encode() + b"</row>"
                elif number >= 13:
                    old_values = values(row)
                    key = old_values[0], old_values[1]
                    if key != ordered_keys[count]:
                        raise ValueError("Worksheet order differs from the complete companion CSV")
                    expected = [old[key][x] for x in original_fields]
                    if old_values != expected:
                        raise ValueError(f"Original spreadsheet values differ from complete CSV at {key}")
                    add = "".join(cell(f"{get_column_letter(13+i)}{number}", value,
                                       styles["number"] if extra[i][1] == "n_used" else styles["scientific"])
                                  for i, value in enumerate(rows[count]))
                    serialized = serialized[:-6] + add.encode() + b"</row>"
                    count += 1
                output.write(serialized)
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
            output.write(b"</sheetData>" + tail)
        if count != len(old):
            raise ValueError("Worksheet row count differs from complete CSV")
        staged = out / BOOK.name
        with ZipFile(staged, "w") as result:
            result.comment = book.comment
            for info in book.infolist():
                if info.filename == PART:
                    with result.open(info, "w") as dest, target_xml.open("rb") as src:
                        while data := src.read(1024 * 1024):
                            dest.write(data)
                else:
                    result.writestr(info, book.read(info.filename))
    # Verify both saved formats against the stored input strings.
    with target_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != original_fields + [x[2] for x in extra]:
            raise ValueError("Saved CSV column order differs from the evidence contract")
        csv_count = 0
        for record in reader:
            if csv_count >= expected_rows:
                raise ValueError("Saved CSV contains extra evidence rows")
            key = record["cell_type"], record["gene"]
            if (key != ordered_keys[csv_count]
                    or [record[x] for x in original_fields] != [old[key][x] for x in original_fields]
                    or [record[x[2]] for x in extra] != rows[csv_count]):
                raise ValueError("Saved CSV evidence strings differ from their original sources")
            csv_count += 1
        if csv_count != expected_rows:
            raise ValueError("Saved CSV row count differs from complete evidence")
    with ZipFile(BOOK) as original, ZipFile(staged) as result:
        if result.testzip() or original.namelist() != result.namelist():
            raise ValueError("Workbook package/CRC failure")
        for part in original.namelist():
            if part != PART and original.read(part) != result.read(part):
                raise ValueError(f"An unrelated workbook member changed: {part}")
        with result.open(PART) as stream:
            seen = 0
            for _, row in etree.iterparse(stream, tag="{" + NS + "}row"):
                if int(row.get("r")) >= 13:
                    vals = values(row)
                    key = vals[0], vals[1]
                    if (seen >= expected_rows or key != ordered_keys[seen]
                            or vals[:12] != [old[key][x] for x in original_fields]
                            or vals[12:] != rows[seen]):
                        raise ValueError("Saved original or added scientific cells changed")
                    seen += 1
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
        if seen != expected_rows:
            raise ValueError("Saved worksheet row count differs from complete evidence")
    if any(sha(Path(path)) != expected for path, expected in before.items()):
        raise ValueError("An enrichment input changed during staging")
    audit = {"status": "PASS_STAGED_SIGNED_EVIDENCE", "source_workbook_sha256": expected_workbook_sha256,
             "source_csv_sha256": expected_csv_sha256, "source_hashes_at_read": before,
             "workbook_sha256": sha(staged), "csv_sha256": sha(target_csv), "rows": seen,
             "columns": 12 + len(extra), "original_twelve_columns_exact": True,
             "other_eight_worksheets_and_all_other_members_exact": True,
             "source_methods": {method: {"path": str(FIT / method / 'per_ct_gene.csv'),
                                         "sha256": before[str(FIT / method / 'per_ct_gene.csv')],
                                         "fields": list(fields), "missing_pair_keys": missing[method]}
                                for method, fields in FIELDS.items()},
             "unavailable_original_fields": dict(unavailable), "gene_sheet_part": PART,
             "inherited_style_ids": styles,
             "enrichment_script_sha256": sha(Path(__file__)), "saved_csv_rows_checked": csv_count,
             "outputs": {"workbook": str(staged), "csv": str(target_csv)},
             "added_fields": [x[2] for x in extra]}
    (out / "signed_evidence_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=WORK)
    parser.add_argument("--workbook", type=Path, default=BOOK)
    parser.add_argument("--csv", type=Path, default=CSV)
    parser.add_argument("--expected-workbook-sha256", default=BASELINE)
    parser.add_argument("--expected-csv-sha256", default=CSV_BASELINE)
    args = parser.parse_args()
    print(json.dumps(stage(args.out_dir, workbook=args.workbook, source_csv=args.csv,
                           expected_workbook_sha256=args.expected_workbook_sha256,
                           expected_csv_sha256=args.expected_csv_sha256), indent=2))


if __name__ == "__main__":
    main()
