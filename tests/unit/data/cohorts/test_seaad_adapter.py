"""Regression tests for the SEA-AD cohort adapter (``src/data/cohorts/seaad.py``).

Pins that ``SeaadCohort`` satisfies the :class:`src.data.cohort.Cohort` Protocol
and reproduces the ROSMAP adapter's positional contract on a PER-REGION,
merged-from-xlsx substrate:

- ``pseudobulk()[1] == subject_ids`` (sorted ``.pt`` stems) and ``array[i]`` is
  the block for ``subject_ids[i]``.
- ``outcome``/``pathology`` return Series indexed by subject id, REINDEXED from
  a ``Donor ID``-indexed ``cohort_df`` (a pseudobulk donor missing a construct
  becomes NaN, never dropped).
- endpoint selection picks the MAX-visit harmonized row; the harmonized
  composite is the z-mean of the four IRT domains; sex encodes Male=1/Female=0;
  neuropath + CPS pathologies wire through their loaders.

All fixtures are tiny synthetic workbooks + ``.pt`` files written to ``tmp_path``;
no real cohort data is touched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.replication.neuropath_composite import (
    build_neuropath_composite,
    load_neuropath_long,
)
from src.data.cohort import Cohort, CohortProvenance, ConstructMeta
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER

REGION = "DFC"
DOMAIN_COLS = ("MEM_E", "EXF_E", "LAN_E", "VSP_E")

# Metadata universe (5 donors). D04 has NO pseudobulk; D05 has pseudobulk but is
# ABSENT from the harmonized workbook (missing-outcome -> NaN test).
META = {
    "D01": {"Age at Death": 80, "Sex": "Male", "PMI": 5.0,
            "Last CASI Score": 90.0, "Last MMSE Score": 28.0},
    "D02": {"Age at Death": 85, "Sex": "Female", "PMI": 6.5,
            "Last CASI Score": 70.0, "Last MMSE Score": 22.0},
    "D03": {"Age at Death": 90, "Sex": "Male", "PMI": 4.0,
            "Last CASI Score": 85.0, "Last MMSE Score": 26.0},
    "D04": {"Age at Death": 78, "Sex": "Female", "PMI": 7.2,
            "Last CASI Score": np.nan, "Last MMSE Score": 30.0},
    "D05": {"Age at Death": 82, "Sex": "Male", "PMI": 3.3,
            "Last CASI Score": 95.0, "Last MMSE Score": 29.0},
}

# Donors carried in the pseudobulk region dir (a subset of META). Sorted -> the
# expected subject_ids order.
PB_DONORS = ["D01", "D02", "D03", "D05"]

# Harmonized ENDPOINT (max-visit) domain values; D03's VSP_E is NaN to exercise
# nanmean over available domains.
ENDPOINT = {
    "D01": {"MEM_E": 4.0, "EXF_E": 3.0, "LAN_E": 2.0, "VSP_E": 1.0},
    "D02": {"MEM_E": 1.0, "EXF_E": 2.0, "LAN_E": 3.0, "VSP_E": 4.0},
    "D03": {"MEM_E": 2.0, "EXF_E": 2.0, "LAN_E": 2.0, "VSP_E": np.nan},
}
# Baseline (visit 0) values: constant per donor, and wildly different from the
# endpoint, so any non-endpoint selection changes the composite and fails.
BASELINE = {"D01": 100.0, "D02": -100.0, "D03": 50.0}
HARMONIZED_DONORS = list(ENDPOINT)  # D05 deliberately excluded

CPS = {"D01": 0.1, "D02": 0.8, "D03": 0.5, "D04": 0.9, "D05": 0.3}

# Neuropath IHC measures (native names the composite builder expects).
M1 = "percent 6e10 dense core plaque area"
M2 = "percent 6e10 diffuse plaque area"
M3 = "percent AT8 positive area"
NEURO = {
    "D01": {M1: 1.0, M2: 2.0, M3: 3.0},
    "D02": {M1: 2.0, M2: 1.0, M3: 4.0},
    "D03": {M1: 3.0, M2: 4.0, M3: 1.0},
    "D05": {M1: 4.0, M2: 3.0, M3: 2.0},
}
NEURO_REGIONS = ["RegA", "RegB"]


def _write_harmonized(path: Path) -> None:
    rows = []
    for donor in HARMONIZED_DONORS:
        # Endpoint row (visit 5) written FIRST, baseline (visit 0) SECOND, so a
        # first/last-row heuristic would pick the wrong one; only max-visit works.
        rows.append({"Donor ID": donor, "visit": 5, **ENDPOINT[donor]})
        rows.append({
            "Donor ID": donor, "visit": 0,
            **{c: BASELINE[donor] for c in DOMAIN_COLS},
        })
    pd.DataFrame(rows).to_excel(path, sheet_name="in", index=False)


def _write_donor_metadata(path: Path) -> None:
    rows = [{"Donor ID": d, **vals} for d, vals in META.items()]
    pd.DataFrame(rows).to_excel(
        path, sheet_name="SEA-AD_Cohort_Metadata", index=False
    )


def _write_cps(path: Path) -> None:
    rows = [{"Donor ID": d, "CPS": v} for d, v in CPS.items()]
    pd.DataFrame(rows).to_excel(path, sheet_name="Gabitto 2024", index=False)


def _write_neuropath(path: Path) -> None:
    rows = []
    for donor, measures in NEURO.items():
        for ri, region in enumerate(NEURO_REGIONS):
            # Region-scaled but positive + donor-distinct so per-region SD != 0.
            scale = 1.0 + 0.5 * ri
            rows.append({
                "Donor ID": donor,
                "brain region": region,
                **{m: v * scale for m, v in measures.items()},
            })
    pd.DataFrame(rows).to_excel(
        path, sheet_name="Travaglini 2026 (multi-region)", index=False
    )


def _make_seaad_fixture(tmp_path: Path, *, seed: int = 0) -> dict:
    """Write synthetic workbooks + per-donor ``.pt`` files; return paths + planted arrays."""
    import torch

    rng = np.random.default_rng(seed)
    n_ct = len(CELL_TYPE_ORDER)
    n_gene = 5

    harmonized_xlsx = tmp_path / "harmonized.xlsx"
    donor_metadata_xlsx = tmp_path / "donor_meta.xlsx"
    cps_xlsx = tmp_path / "cps.xlsx"
    neuropath_xlsx = tmp_path / "neuropath.xlsx"
    _write_harmonized(harmonized_xlsx)
    _write_donor_metadata(donor_metadata_xlsx)
    _write_cps(cps_xlsx)
    _write_neuropath(neuropath_xlsx)

    pseudobulk_root = tmp_path / "pb"
    region_dir = pseudobulk_root / REGION
    region_dir.mkdir(parents=True)
    gene_names = [f"G{i:03d}" for i in range(n_gene)]
    gene_names_npy = pseudobulk_root / "gene_names.npy"
    np.save(gene_names_npy, np.array(gene_names, dtype=object))

    planted = {}
    for donor in PB_DONORS:
        arr = rng.standard_normal((n_ct, n_gene)).astype(np.float64)
        planted[donor] = arr
        torch.save({"pseudobulk": torch.from_numpy(arr)}, region_dir / f"{donor}.pt")

    return {
        "harmonized_xlsx": harmonized_xlsx,
        "donor_metadata_xlsx": donor_metadata_xlsx,
        "cps_xlsx": cps_xlsx,
        "neuropath_xlsx": neuropath_xlsx,
        "pseudobulk_root": pseudobulk_root,
        "precomputed_dir": region_dir,
        "gene_names_npy": gene_names_npy,
        "gene_names": gene_names,
        "planted": planted,
    }


def _make_adapter(paths: dict, *, covariate_cols=None) -> SeaadCohort:
    return SeaadCohort(
        region=REGION,
        precomputed_dir=paths["precomputed_dir"],
        gene_names_npy=paths["gene_names_npy"],
        harmonized_xlsx=paths["harmonized_xlsx"],
        donor_metadata_xlsx=paths["donor_metadata_xlsx"],
        cps_xlsx=paths["cps_xlsx"],
        neuropath_xlsx=paths["neuropath_xlsx"],
        provenance=CohortProvenance(
            annotation_tool_version="1.6.1",
            annotation_config="seaad-reannotation",
            data_date="2026-06-22",
            source_paths={"pseudobulk": str(paths["precomputed_dir"])},
        ),
        outcome_meta={
            "harmonized_composite": ConstructMeta("IRT z-mean", "z", "vs cogn_global"),
            "casi": ConstructMeta("Last CASI", "points", "vs cogn_global"),
            "mmse": ConstructMeta("Last MMSE", "points", "vs cogn_global"),
        },
        pathology_meta={
            "neuropath_gpath_mirror": ConstructMeta("IHC gpath-mirror", "sqrt", "vs gpath"),
            "cps": ConstructMeta("Gabitto CPS", "pseudotime", "not a burden"),
        },
        covariate_cols=["age", "sex", "pmi"] if covariate_cols is None else covariate_cols,
        n_jobs=1,
    )


def _expected_harmonized() -> pd.Series:
    """Reference z-mean composite over ENDPOINT donors (population SD, ddof=0)."""
    df = pd.DataFrame(ENDPOINT).T[list(DOMAIN_COLS)].astype(float)
    z = pd.DataFrame(index=df.index)
    for c in DOMAIN_COLS:
        x = df[c]
        z[c] = (x - x.mean()) / x.std(ddof=0)
    return z.mean(axis=1, skipna=True)


# --------------------------------------------------------------------------- #


def test_adapter_satisfies_protocol(tmp_path):
    """The adapter structurally implements the Cohort Protocol."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    assert isinstance(adapter, Cohort)


def test_pseudobulk_positional_contract(tmp_path):
    """``pseudobulk()`` returns sorted-.pt subject_ids, 31 CTs, the gene panel,
    and ``array[i]`` is the block for ``subject_ids[i]``."""
    paths = _make_seaad_fixture(tmp_path)
    adapter = _make_adapter(paths)
    a_pb, a_subj, a_cts, a_genes = adapter.pseudobulk()

    assert a_subj == PB_DONORS  # sorted .pt stems
    assert a_cts == list(CELL_TYPE_ORDER)
    assert a_genes == paths["gene_names"]
    assert a_pb.shape == (len(PB_DONORS), len(CELL_TYPE_ORDER), len(paths["gene_names"]))
    for i, sid in enumerate(a_subj):
        np.testing.assert_array_equal(a_pb[i], paths["planted"][sid])


def test_endpoint_selection_picks_max_visit(tmp_path):
    """``_endpoint_domains`` returns the MAX-visit (endpoint) row per donor, not
    the baseline visit."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    dom = adapter._endpoint_domains().reindex(HARMONIZED_DONORS)[list(DOMAIN_COLS)]
    expected = pd.DataFrame(ENDPOINT).T[list(DOMAIN_COLS)].astype(float)
    # assert_array_equal treats NaN == NaN as equal (pins the D03 VSP_E NaN too).
    np.testing.assert_array_equal(
        dom.to_numpy(dtype=float), expected.to_numpy(dtype=float)
    )
    # Discriminates against the baseline visit (endpoint MEM_E for D01 is 4, not 100).
    assert dom.loc["D01", "MEM_E"] == 4.0


def test_harmonized_composite_is_zmean(tmp_path):
    """``harmonized_composite`` = per-donor mean of the z-scored endpoint domains,
    hand-checked arithmetic + reference formula; missing donor -> NaN."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    hc = adapter.outcome("harmonized_composite")
    assert hc.index.name == "subject_id"
    assert list(hc.index) == PB_DONORS

    expected = _expected_harmonized()
    for donor in HARMONIZED_DONORS:
        assert np.isclose(hc.loc[donor], expected.loc[donor], atol=1e-9)
    # Hardcoded hand-check of the arithmetic for D01 (ddof=0 z-scores, VSP over
    # the two non-NaN donors) -> composite ~= 0.260853.
    assert np.isclose(hc.loc["D01"], 0.260853, atol=1e-5)

    # Raw endpoint domains are exposed as their own outcomes (pass-through).
    assert adapter.outcome("mem_e").loc["D01"] == 4.0
    assert adapter.outcome("vsp_e").loc["D02"] == 4.0


def test_cognition_covariates_passthrough_and_sex_encoding(tmp_path):
    """casi/mmse/age/pmi pass through; sex encodes Male=1, Female=0."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))

    cov = adapter.covariates()
    assert list(cov.columns) == ["age", "sex", "pmi"]
    assert cov.index.name == "subject_id"
    assert list(cov.index) == PB_DONORS
    assert cov.loc["D01", "age"] == 80
    assert cov.loc["D01", "pmi"] == 5.0
    assert cov.loc["D01", "sex"] == 1.0  # Male
    assert cov.loc["D02", "sex"] == 0.0  # Female

    assert adapter.outcome("casi").loc["D01"] == 90.0
    assert adapter.outcome("mmse").loc["D02"] == 22.0


def test_neuropath_and_cps_pathologies(tmp_path):
    """Neuropath composite matches an independent builder call; CPS passes through."""
    paths = _make_seaad_fixture(tmp_path)
    adapter = _make_adapter(paths)

    independent = build_neuropath_composite(
        load_neuropath_long(paths["neuropath_xlsx"])
    )
    independent.index = independent.index.astype(str)
    neuro = adapter.pathology("neuropath_gpath_mirror")
    assert list(neuro.index) == PB_DONORS
    np.testing.assert_allclose(
        neuro.to_numpy(dtype=float),
        independent.reindex(PB_DONORS).to_numpy(dtype=float),
        equal_nan=True,
    )
    # Composite is a real (non-NaN) value for the donors present in the workbook.
    assert neuro.notna().all()

    cps = adapter.pathology("cps")
    for donor in PB_DONORS:
        assert np.isclose(cps.loc[donor], CPS[donor])


def test_missing_outcome_is_nan_not_dropped(tmp_path):
    """A donor with a pseudobulk .pt but absent from an outcome source stays in
    the Series as NaN (not dropped); its other constructs are unaffected."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    hc = adapter.outcome("harmonized_composite")
    assert "D05" in hc.index  # has a .pt but no harmonized row
    assert np.isnan(hc.loc["D05"])
    # D05 IS present in the metadata + CPS sources, so those are not NaN.
    assert adapter.outcome("casi").loc["D05"] == 95.0
    assert np.isclose(adapter.pathology("cps").loc["D05"], 0.3)


def test_outcome_indexed_by_subject_id(tmp_path):
    """``outcome`` is a Series indexed by subject id in pseudobulk-row order."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    _, subj, _, _ = adapter.pseudobulk()
    casi = adapter.outcome("casi")
    assert casi.index.name == "subject_id"
    assert list(casi.index) == subj


def test_missing_column_raises(tmp_path):
    """Requesting a construct absent from cohort_df raises a clear error."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    with pytest.raises(ValueError, match="not_a_column"):
        adapter.outcome("not_a_column")


def test_covariates_raises_on_missing_configured_column(tmp_path):
    """A configured covariate absent from cohort_df raises (no silent drop)."""
    adapter = _make_adapter(
        _make_seaad_fixture(tmp_path), covariate_cols=["age", "not_a_covariate"]
    )
    with pytest.raises(ValueError, match="not_a_covariate"):
        adapter.covariates()


def _write_config(tmp_path: Path, paths: dict, *, drop_caveat: bool = False) -> Path:
    """Write a seaad.yaml pointing at the synthetic fixture (root = tmp_path)."""
    harmonized_meta = {
        "instrument": "IRT z-mean",
        "units": "z",
        "comparability_caveat": "vs cogn_global",
    }
    if drop_caveat:
        harmonized_meta.pop("comparability_caveat")
    cfg = {
        "name": "seaad",
        "subject_key": "Donor ID",
        "paths": {
            "pseudobulk_root": "pb",
            "gene_names_npy": "gene_names.npy",
            "harmonized_xlsx": str(paths["harmonized_xlsx"]),
            "donor_metadata_xlsx": str(paths["donor_metadata_xlsx"]),
            "cps_xlsx": str(paths["cps_xlsx"]),
            "neuropath_xlsx": str(paths["neuropath_xlsx"]),
        },
        "provenance": {
            "annotation_tool_version": "1.6.1",
            "annotation_config": "seaad-reannotation",
            "data_date": "2026-06-22",
            "taxonomy": "siletti-31",
        },
        "outcomes": {
            "harmonized_composite": harmonized_meta,
            "casi": {"instrument": "Last CASI", "units": "points",
                     "comparability_caveat": "vs cogn_global"},
            "mmse": {"instrument": "Last MMSE", "units": "points",
                     "comparability_caveat": "vs cogn_global"},
        },
        "pathologies": {
            "neuropath_gpath_mirror": {"instrument": "IHC", "units": "sqrt",
                                       "comparability_caveat": "vs gpath"},
            "cps": {"instrument": "CPS", "units": "pseudotime",
                    "comparability_caveat": "not a burden"},
        },
        "covariates": ["age", "sex", "pmi"],
    }
    import yaml

    cfg_path = tmp_path / "seaad.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg_path


def test_from_config_parses_and_builds(tmp_path):
    """``from_config`` resolves per-region paths + provenance + meta, and the
    built adapter loads the region's pseudobulk."""
    paths = _make_seaad_fixture(tmp_path)
    cfg_path = _write_config(tmp_path, paths)
    adapter = SeaadCohort.from_config(cfg_path, region=REGION, root=tmp_path)

    assert adapter.region == REGION
    assert adapter.provenance.annotation_tool_version == "1.6.1"
    assert adapter.provenance.taxonomy == "siletti-31"
    assert adapter.provenance.data_date == "2026-06-22"
    assert adapter.outcome_meta("harmonized_composite").comparability_caveat
    assert adapter.pathology_meta("cps").instrument

    # Path resolution + region wiring actually work end-to-end.
    _, subj, _, genes = adapter.pseudobulk()
    assert subj == PB_DONORS
    assert genes == paths["gene_names"]
    assert list(adapter.covariates().columns) == ["age", "sex", "pmi"]


def test_from_config_missing_caveat_raises(tmp_path):
    """A construct missing its comparability_caveat raises at from_config."""
    paths = _make_seaad_fixture(tmp_path)
    cfg_path = _write_config(tmp_path, paths, drop_caveat=True)
    with pytest.raises(ValueError, match="comparability_caveat"):
        SeaadCohort.from_config(cfg_path, region=REGION, root=tmp_path)


def test_endpoint_uses_last_valid_visit_not_literal_last(tmp_path):
    """The endpoint is the last visit WITH valid cognition, not the literal last.

    A donor whose max-visit row has all-NaN domains but an earlier visit is valid
    must use that earlier valid visit (the RADC proximate-VALID-cognition rule),
    which recovers donors a strict last-visit rule would silently drop.
    """
    paths = _make_seaad_fixture(tmp_path)
    rows = [
        # DX: valid at visit 3, all-NaN at the literal-last visit 9.
        {"Donor ID": "DX", "visit": 3, "MEM_E": 2.0, "EXF_E": 2.0, "LAN_E": 2.0, "VSP_E": 2.0},
        {"Donor ID": "DX", "visit": 9, "MEM_E": np.nan, "EXF_E": np.nan, "LAN_E": np.nan, "VSP_E": np.nan},
        # DY: valid at both; endpoint = its last valid visit (9).
        {"Donor ID": "DY", "visit": 3, "MEM_E": 4.0, "EXF_E": 4.0, "LAN_E": 4.0, "VSP_E": 4.0},
        {"Donor ID": "DY", "visit": 9, "MEM_E": 5.0, "EXF_E": 5.0, "LAN_E": 5.0, "VSP_E": 5.0},
    ]
    pd.DataFrame(rows).to_excel(paths["harmonized_xlsx"], sheet_name="in", index=False)
    dom = _make_adapter(paths)._endpoint_domains()
    assert dom.loc["DX", "MEM_E"] == 2.0  # visit 3, NOT the all-NaN visit 9
    assert dom.loc["DY", "MEM_E"] == 5.0  # last valid visit (9)


def test_no_valid_cognition_gives_nan_composite(tmp_path):
    """A donor with all-NaN domains at EVERY visit gets a NaN composite (dropped
    from the endpoint frame), while donors with valid cognition stay finite."""
    paths = _make_seaad_fixture(tmp_path)
    rows = [
        {"Donor ID": "D01", "visit": 0, "MEM_E": np.nan, "EXF_E": np.nan, "LAN_E": np.nan, "VSP_E": np.nan},
        {"Donor ID": "D01", "visit": 1, "MEM_E": np.nan, "EXF_E": np.nan, "LAN_E": np.nan, "VSP_E": np.nan},
        {"Donor ID": "D02", "visit": 1, "MEM_E": 1.0, "EXF_E": 2.0, "LAN_E": 3.0, "VSP_E": 4.0},
        {"Donor ID": "D03", "visit": 1, "MEM_E": 4.0, "EXF_E": 3.0, "LAN_E": 2.0, "VSP_E": 1.0},
    ]
    pd.DataFrame(rows).to_excel(paths["harmonized_xlsx"], sheet_name="in", index=False)
    hc = _make_adapter(paths).outcome("harmonized_composite")
    assert np.isnan(hc.loc["D01"])  # no valid cognition anywhere
    assert np.isfinite(hc.loc["D02"])  # z-scored over the 2 valid donors
    assert np.isfinite(hc.loc["D03"])


def test_pb_donor_absent_from_metadata_is_nan(tmp_path):
    """A pseudobulk donor with no row in ANY metadata source stays as NaN (never
    a KeyError) across outcome/pathology/covariate."""
    import torch

    paths = _make_seaad_fixture(tmp_path)
    arr = np.zeros((len(CELL_TYPE_ORDER), len(paths["gene_names"])), dtype=np.float64)
    torch.save({"pseudobulk": torch.from_numpy(arr)}, paths["precomputed_dir"] / "DZ.pt")

    adapter = _make_adapter(paths)
    _, subj, _, _ = adapter.pseudobulk()
    assert "DZ" in subj  # has a .pt so it is a subject
    assert np.isnan(adapter.outcome("casi").loc["DZ"])
    assert np.isnan(adapter.pathology("cps").loc["DZ"])
    assert np.isnan(adapter.covariates().loc["DZ", "age"])


def test_outcome_meta_keyerror_for_unconfigured_construct(tmp_path):
    """A served-but-meta-less construct (a raw domain) raises from outcome_meta."""
    adapter = _make_adapter(_make_seaad_fixture(tmp_path))
    assert adapter.outcome("mem_e").loc["D01"] == 4.0  # served as an outcome
    with pytest.raises(KeyError, match="mem_e"):
        adapter.outcome_meta("mem_e")
