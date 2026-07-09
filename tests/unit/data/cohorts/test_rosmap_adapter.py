"""Regression tests for the ROSMAP cohort adapter (``src/data/cohorts/rosmap.py``).

Pins that ``RosmapCohort`` reproduces
``run_cohort_inference._load_inputs``' positional contract EXACTLY: same
subject order, same pseudobulk array, same outcome / pathology values (aligned
by subject id). This is the Phase-0 backward-compat gate: ROSMAP deployed
behavior must not move when the estimand is routed through the cohort
abstraction.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cohort import Cohort, CohortProvenance, ConstructMeta
from src.data.cohorts.rosmap import RosmapCohort
from src.data.constants import CELL_TYPE_ORDER

WT = Path(__file__).resolve().parents[4]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "run_cohort_inference.py"
)


@pytest.fixture(scope="module")
def driver_mod():
    """Import the production driver so we can call the REAL ``_load_inputs``.

    Cleans up the ``sys.path`` entry + ``sys.modules`` registration it adds so
    the import does not leak global state into the rest of the session.
    """
    added_path = str(WT) not in sys.path
    if added_path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location("run_cohort_inference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    prev = sys.modules.get("run_cohort_inference")
    sys.modules["run_cohort_inference"] = module
    spec.loader.exec_module(module)
    try:
        yield module
    finally:
        if prev is not None:
            sys.modules["run_cohort_inference"] = prev
        else:
            sys.modules.pop("run_cohort_inference", None)
        if added_path and str(WT) in sys.path:
            sys.path.remove(str(WT))


def _make_rosmap_fixture(tmp_path: Path, *, n_subj: int = 8, n_gene: int = 4,
                         seed: int = 0) -> dict[str, Path]:
    """Synthetic cohort + pseudobulk mirroring ``_make_inputs``.

    ``n_ct`` MUST equal ``len(CELL_TYPE_ORDER)`` (31): ``_load_inputs`` asserts
    the pseudobulk CT axis matches ``CELL_TYPE_ORDER``, so the adapter and the
    reference are compared on the same shape.
    """
    import torch

    rng = np.random.default_rng(seed)
    n_ct = len(CELL_TYPE_ORDER)
    subject_ids = [f"S{i:04d}" for i in range(n_subj)]
    cohort_df = pd.DataFrame(
        {
            "ROSMAP_IndividualID": subject_ids,
            "cogn_global": rng.standard_normal(n_subj),
            "gpath": rng.uniform(0.1, 4.0, n_subj),
            "amylsqrt": rng.uniform(0.0, 3.0, n_subj),
            "tangsqrt": rng.uniform(0.0, 3.0, n_subj),
            "age_death": rng.uniform(70, 95, n_subj),
            "msex": rng.integers(0, 2, n_subj),
            "educ": rng.integers(8, 21, n_subj),
            "apoe_genotype": rng.choice([33.0, 34.0, 44.0], size=n_subj),
        }
    )
    cohort_parquet = tmp_path / "metadata_cohort_filtered.parquet"
    cohort_df.to_parquet(cohort_parquet, index=False)

    gene_names = [f"G{i:03d}" for i in range(n_gene)]
    gene_names_npy = tmp_path / "gene_names.npy"
    np.save(gene_names_npy, np.array(gene_names, dtype=object))

    precomputed_dir = tmp_path / "precomputed"
    precomputed_dir.mkdir()
    for sid in subject_ids:
        pb = rng.standard_normal((n_ct, n_gene)).astype(np.float64)
        torch.save(
            {"pseudobulk": torch.from_numpy(pb)}, precomputed_dir / f"{sid}.pt"
        )

    return {
        "cohort_parquet": cohort_parquet,
        "gene_names_npy": gene_names_npy,
        "precomputed_dir": precomputed_dir,
    }


def _make_adapter(paths: dict[str, Path]) -> RosmapCohort:
    return RosmapCohort(
        cohort_parquet=paths["cohort_parquet"],
        precomputed_dir=paths["precomputed_dir"],
        gene_names_npy=paths["gene_names_npy"],
        provenance=CohortProvenance(
            annotation_tool_version="1.6.1",
            annotation_config="configs/MapMyCells/config_celltypemapper_ROSMAP.yaml",
            data_date="unspecified",
            source_paths={"cohort_parquet": str(paths["cohort_parquet"])},
        ),
        outcome_meta={
            "cogn_global": ConstructMeta("RADC cogn_global", "z", "reference"),
        },
        pathology_meta={
            "gpath": ConstructMeta("RADC gpath", "sqrt burden", "reference"),
            "amylsqrt": ConstructMeta("RADC amylsqrt", "sqrt", "reference"),
            "tangsqrt": ConstructMeta("RADC tangsqrt", "sqrt", "reference"),
        },
        covariate_cols=["age_death", "msex", "educ", "apoe_genotype"],
        n_jobs=1,
    )


def test_adapter_satisfies_protocol(tmp_path):
    """The adapter structurally implements the Cohort Protocol."""
    adapter = _make_adapter(_make_rosmap_fixture(tmp_path))
    assert isinstance(adapter, Cohort)


def test_adapter_reproduces_load_inputs(tmp_path, driver_mod):
    """The adapter's pseudobulk + subject order + outcome/pathology match the
    deployed ``_load_inputs`` byte-for-byte on the same inputs."""
    paths = _make_rosmap_fixture(tmp_path)
    li_pb, li_cohort_df, li_cts, li_genes = driver_mod._load_inputs(
        cohort_parquet=paths["cohort_parquet"],
        precomputed_dir=paths["precomputed_dir"],
        gene_names_npy=paths["gene_names_npy"],
        n_jobs=1,
    )
    adapter = _make_adapter(paths)
    a_pb, a_subj, a_cts, a_genes = adapter.pseudobulk()

    assert a_subj == li_cohort_df["ROSMAP_IndividualID"].astype(str).tolist()
    assert a_cts == li_cts == list(CELL_TYPE_ORDER)
    assert a_genes == li_genes
    np.testing.assert_array_equal(a_pb, li_pb)

    np.testing.assert_array_equal(
        adapter.outcome("cogn_global").reindex(a_subj).to_numpy(),
        li_cohort_df["cogn_global"].to_numpy(),
    )
    for path_name in ("gpath", "amylsqrt", "tangsqrt"):
        np.testing.assert_array_equal(
            adapter.pathology(path_name).reindex(a_subj).to_numpy(),
            li_cohort_df[path_name].to_numpy(),
        )


def test_outcome_indexed_by_subject_id(tmp_path):
    """``outcome``/``pathology`` are Series indexed by subject id in row order."""
    adapter = _make_adapter(_make_rosmap_fixture(tmp_path))
    _, subj, _, _ = adapter.pseudobulk()
    cogn = adapter.outcome("cogn_global")
    assert cogn.index.name == "subject_id"
    assert list(cogn.index) == subj


def test_missing_pathology_column_raises(tmp_path):
    """Requesting a column absent from the parquet raises a clear error."""
    adapter = _make_adapter(_make_rosmap_fixture(tmp_path))
    with pytest.raises(ValueError, match="not_a_column"):
        adapter.pathology("not_a_column")


def test_from_config_parses_provenance_and_meta():
    """``from_config`` parses ``configs/cohorts/rosmap.yaml`` into provenance +
    construct metadata WITHOUT eagerly loading data (lazy adapter)."""
    cfg = WT / "configs" / "cohorts" / "rosmap.yaml"
    adapter = RosmapCohort.from_config(cfg)
    assert adapter.provenance.annotation_tool_version == "1.6.1"
    assert adapter.provenance.taxonomy == "siletti-31"
    assert adapter.outcome_meta("cogn_global").comparability_caveat
    assert adapter.pathology_meta("gpath").instrument


def test_adapter_matches_load_inputs_on_missing_pt_nan_row(tmp_path, driver_mod):
    """A subject whose ``.pt`` is absent yields an all-NaN pseudobulk row in
    BOTH the adapter and ``_load_inputs`` (identical delegation to
    ``load_pseudobulk_matrix``)."""
    paths = _make_rosmap_fixture(tmp_path)
    missing = sorted(paths["precomputed_dir"].glob("*.pt"))[3]
    missing_sid = missing.stem
    missing.unlink()
    li_pb, li_cohort_df, _, _ = driver_mod._load_inputs(
        cohort_parquet=paths["cohort_parquet"],
        precomputed_dir=paths["precomputed_dir"],
        gene_names_npy=paths["gene_names_npy"],
        n_jobs=1,
    )
    adapter = _make_adapter(paths)
    a_pb, a_subj, _, _ = adapter.pseudobulk()
    # assert_array_equal treats NaN == NaN as equal, so this pins the NaN row too.
    np.testing.assert_array_equal(a_pb, li_pb)
    ridx = a_subj.index(missing_sid)
    assert np.isnan(a_pb[ridx]).all()
    assert np.isnan(li_pb[ridx]).all()


def test_adapter_reproduces_load_inputs_scrambled_order(tmp_path, driver_mod):
    """With a NON-sorted parquet, subject order still follows parquet row order
    (not a sort), and ``reindex`` recovers outcome alignment."""
    paths = _make_rosmap_fixture(tmp_path, seed=5)
    shuffled = (
        pd.read_parquet(paths["cohort_parquet"])
        .sample(frac=1.0, random_state=1)
        .reset_index(drop=True)
    )
    shuffled.to_parquet(paths["cohort_parquet"], index=False)
    li_pb, li_cohort_df, _, _ = driver_mod._load_inputs(
        cohort_parquet=paths["cohort_parquet"],
        precomputed_dir=paths["precomputed_dir"],
        gene_names_npy=paths["gene_names_npy"],
        n_jobs=1,
    )
    adapter = _make_adapter(paths)
    a_pb, a_subj, _, _ = adapter.pseudobulk()
    assert a_subj == li_cohort_df["ROSMAP_IndividualID"].astype(str).tolist()
    np.testing.assert_array_equal(a_pb, li_pb)
    np.testing.assert_array_equal(
        adapter.outcome("cogn_global").reindex(a_subj).to_numpy(),
        li_cohort_df["cogn_global"].to_numpy(),
    )


def test_covariates_returns_configured_columns_indexed_by_subject(tmp_path):
    """``covariates()`` returns exactly the configured columns, indexed by
    subject id in pseudobulk-row order."""
    adapter = _make_adapter(_make_rosmap_fixture(tmp_path))
    cov = adapter.covariates()
    assert list(cov.columns) == ["age_death", "msex", "educ", "apoe_genotype"]
    assert cov.index.name == "subject_id"
    _, subj, _, _ = adapter.pseudobulk()
    assert list(cov.index) == subj


def test_covariates_raises_on_missing_configured_column(tmp_path):
    """A configured covariate absent from the parquet raises (no silent drop)."""
    paths = _make_rosmap_fixture(tmp_path)
    adapter = RosmapCohort(
        cohort_parquet=paths["cohort_parquet"],
        precomputed_dir=paths["precomputed_dir"],
        gene_names_npy=paths["gene_names_npy"],
        provenance=CohortProvenance("1.6.1", "cfg", "unspecified", {}),
        covariate_cols=["age_death", "not_a_covariate"],
        n_jobs=1,
    )
    with pytest.raises(ValueError, match="not_a_covariate"):
        adapter.covariates()
