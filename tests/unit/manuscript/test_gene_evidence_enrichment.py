"""Small real nine-table stages; no research fits or canonical publication."""

import csv
import importlib.util
import sys
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load(
    ROOT / "tests/unit/manuscript/test_supplementary_table_pipeline.py",
    "original_pipeline_fixture",
)
E = load(
    ROOT / "scripts/manuscript/enrich_gene_evidence_table.py", "enrichment_under_test"
)


@pytest.fixture
def case(monkeypatch):
    gen = P.fixture.__wrapped__(monkeypatch)
    f = next(gen)
    try:
        fit = f["root"] / "original_fits"
        keys = [
            ("Type A", "A2M"),
            ("Type A", "NPY"),
            ("Splatter", "A2M"),
            ("Splatter", "NPY"),
        ]
        for method, fields in E.FIELDS.items():
            p = fit / method / "per_ct_gene.csv"
            p.parent.mkdir(parents=True)
            with p.open("w", newline="") as s:
                writer = csv.DictWriter(s, fieldnames=["cell_type", "gene", *fields])
                writer.writeheader()
                for i, key in enumerate(keys):
                    if method == "formal_mediation" and i == 3:
                        continue
                    values = {
                        k: "4"
                        if k == "n_used"
                        else ".5"
                        if k == "q_storey"
                        else "-0.8588718717307451"
                        for k in fields
                    }
                    if method == "quantile_regression" and i == 2:
                        values["delta_beta_ci_lo_95"] = "nan"
                    writer.writerow(dict(cell_type=key[0], gene=key[1], **values))
        f["fit"] = fit
        f["base"] = f["append"](f["root"] / "base_gene", f["eight"], 2)
        yield f
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def enriched(f):
    return f["builder"].enrich_gene_stage(
        f["base"],
        f["root"] / "enriched",
        2,
        enrichment=lambda out, **kw: E.stage(out, fit_root=f["fit"], **kw),
    )


def test_real_base_then_signed_stage_keeps_thirty_fields_values_and_styles(case):
    f = case
    report = enriched(f)
    assert len(report["columns"]) == 30 and report["readback"]["cells_checked"] == 120
    assert report["new_sheet"] == "S2" and report["signed_evidence"]["columns"] == 30
    assert report["csv_companion_byte_identical"] is False
    assert report["csv_original_twelve_columns_exact"] is True
    assert report["base_gene_evidence_stage"]["csv_companion_byte_identical"] is True
    assert report["output_sha256"]["workbook"] == E.sha(report["outputs"]["workbook"])
    with open(report["outputs"]["csv"], newline="") as s:
        rows = list(csv.DictReader(s))
    with f["source"].open(newline="") as s:
        old = list(csv.DictReader(s))
    for new, original in zip(rows, old):
        assert {k: new[k] for k in original} == original
    assert rows[0]["quantile_regression__delta_beta"] == "-0.8588718717307451"
    assert rows[2]["quantile_regression__delta_beta_ci_lo_95"] == ""
    assert rows[3]["formal_mediation__acme"] == ""
    assert rows[0]["gcm_independence__q_storey"] == ".5"
    b = openpyxl.load_workbook(report["outputs"]["workbook"])
    assert b.sheetnames == [f"S{i}" for i in range(1, 10)]
    assert (
        b["S2"].max_column == 30 and b["S2"]["O13"].style_id == b["S2"]["C13"].style_id
    )
    with (
        ZipFile(f["base"]["outputs"]["workbook"]) as oldbook,
        ZipFile(report["outputs"]["workbook"]) as newbook,
    ):
        for p in oldbook.namelist():
            if p != report["signed_evidence"]["gene_sheet_part"]:
                assert oldbook.read(p) == newbook.read(p)
    assert not (f["root"] / "enriched/backup").exists()


def test_wrong_incoming_hash_refuses_before_stage_files(case):
    f = case
    p = f["root"] / "refuse"
    with pytest.raises(ValueError, match="changed before enrichment"):
        E.stage(
            p,
            workbook=Path(f["base"]["outputs"]["workbook"]),
            source_csv=f["source"],
            expected_workbook_sha256="0" * 64,
            expected_csv_sha256=E.sha(f["source"]),
            fit_root=f["fit"],
            expected_rows=4,
            expected_types=2,
        )
    assert not p.exists()


def test_twelve_column_signed_response_refuses_before_publication(case):
    f = case
    old = f["master"].read_bytes()
    with pytest.raises(ValueError, match="thirty-field"):
        f["builder"].enrich_gene_stage(
            f["base"],
            f["root"] / "invalid",
            2,
            enrichment=lambda *a, **kw: {
                "status": "PASS_STAGED_SIGNED_EVIDENCE",
                "columns": 12,
                "rows": 4,
            },
        )
    assert f["master"].read_bytes() == old


def test_changed_original_fit_during_stage_refuses(case, monkeypatch):
    f = case
    real = E.records
    mutated = False

    def read(path, required=()):
        nonlocal mutated
        result = real(path, required)
        if Path(path).parent.name == "quantile_regression" and not mutated:
            mutated = True
            with Path(path).open("a") as s:
                s.write("\n")
        return result

    monkeypatch.setattr(E, "records", read)
    with pytest.raises(ValueError, match="input changed during staging"):
        enriched(f)
    assert mutated
