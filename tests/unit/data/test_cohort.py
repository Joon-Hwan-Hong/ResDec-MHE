"""Tests for the Cohort abstraction (``src/data/cohort.py``).

Verifies the Protocol's load-bearing POSITIONAL contract with a synthetic
in-memory fake cohort: ``pseudobulk()`` row ``i`` belongs to
``subject_ids[i]``, and ``outcome``/``pathology`` Series are indexed by
subject_id so callers align by ``reindex(subject_ids)``, never by a positional
zip of two separate calls. This is the same alignment discipline as ROSMAP's
``run_cohort_inference._load_inputs``, lifted into an interface.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.cohort import Cohort, CohortProvenance, ConstructMeta


class _FakeCohort:
    """Minimal structural implementation of the ``Cohort`` Protocol.

    Built so the positional contract is FALSIFIABLE: pseudobulk row ``i`` is
    filled with the constant ``i``, while the outcome/pathology Series are
    stored in REVERSED subject order. A positional zip of the two calls would
    misalign; only ``reindex(subject_ids)`` recovers the correct pairing.
    """

    def __init__(self, n_subj: int = 4, n_ct: int = 3, n_gene: int = 5) -> None:
        self._subject_ids = [f"D{i}" for i in range(n_subj)]
        self._cell_types = [f"CT{j}" for j in range(n_ct)]
        self._genes = [f"G{k}" for k in range(n_gene)]
        arr = np.empty((n_subj, n_ct, n_gene), dtype=np.float64)
        for i in range(n_subj):
            arr[i, :, :] = float(i)  # row identity == subject index
        self._arr = arr
        rev = list(reversed(self._subject_ids))
        self._cogn = pd.Series({s: 10.0 + int(s[1:]) for s in rev}, name="cogn")
        self._path = pd.Series({s: 100.0 + int(s[1:]) for s in rev}, name="path")

    def outcome(self, name: str) -> pd.Series:
        return self._cogn

    def pathology(self, name: str) -> pd.Series:
        return self._path

    def covariates(self) -> pd.DataFrame:
        return pd.DataFrame(index=pd.Index(self._subject_ids, name="subject_id"))

    def pseudobulk(self):
        return (
            self._arr,
            list(self._subject_ids),
            list(self._cell_types),
            list(self._genes),
        )

    def outcome_meta(self, name: str) -> ConstructMeta:
        return ConstructMeta(
            instrument="fake-cog", units="z", comparability_caveat="synthetic"
        )

    def pathology_meta(self, name: str) -> ConstructMeta:
        return ConstructMeta(
            instrument="fake-path", units="z", comparability_caveat="synthetic"
        )

    @property
    def cell_types(self) -> list[str]:
        return list(self._cell_types)

    @property
    def genes(self) -> list[str]:
        return list(self._genes)

    @property
    def provenance(self) -> CohortProvenance:
        return CohortProvenance(
            annotation_tool_version="1.6.1",
            annotation_config="fake.yaml",
            data_date="2026-07-09",
            source_paths={"pseudobulk": "/dev/null"},
        )


def test_fake_cohort_satisfies_protocol_runtime_check():
    """A structural implementation is recognized by the runtime_checkable
    Protocol (adapters need not subclass ``Cohort``)."""
    assert isinstance(_FakeCohort(), Cohort)


def test_pseudobulk_positional_contract():
    """``array[i]`` belongs to ``subject_ids[i]``; shape is (n_subj, n_ct, n_gene)."""
    coh = _FakeCohort(n_subj=4, n_ct=3, n_gene=5)
    arr, subj_ids, cts, genes = coh.pseudobulk()
    assert arr.shape == (4, 3, 5)
    assert subj_ids == ["D0", "D1", "D2", "D3"]
    assert cts == coh.cell_types
    assert genes == coh.genes
    for i in range(4):
        assert np.all(arr[i] == float(i))  # row i is the constant i


def test_outcome_aligns_by_index_not_position():
    """``outcome()`` is indexed by subject_id; ``reindex(subject_ids)`` aligns
    to the pseudobulk rows even though the Series is stored in reversed order."""
    coh = _FakeCohort(n_subj=4)
    arr, subj_ids, _, _ = coh.pseudobulk()
    cogn = coh.outcome("cogn")
    # Series is NOT already in row order (reversed) -> positional zip misaligns.
    assert list(cogn.index) != subj_ids
    aligned = cogn.reindex(subj_ids).to_numpy()
    np.testing.assert_array_equal(aligned, [10.0, 11.0, 12.0, 13.0])
    for i in range(4):
        assert arr[i, 0, 0] == float(i)
        assert aligned[i] == 10.0 + i


def test_construct_meta_carries_comparability_caveat():
    """``outcome_meta``/``pathology_meta`` return ``ConstructMeta`` with a
    required comparability caveat (enforces no silent construct conflation)."""
    coh = _FakeCohort()
    om = coh.outcome_meta("cogn")
    pm = coh.pathology_meta("path")
    assert isinstance(om, ConstructMeta)
    assert isinstance(pm, ConstructMeta)
    assert om.comparability_caveat  # non-empty
    assert om.instrument
    assert om.units


def test_provenance_fields_and_default_taxonomy():
    """``provenance`` is a ``CohortProvenance`` with the annotation-version the
    P3 gate checks and the default siletti-31 taxonomy the pooling assumes."""
    coh = _FakeCohort()
    prov = coh.provenance
    assert isinstance(prov, CohortProvenance)
    assert prov.annotation_tool_version == "1.6.1"
    assert prov.taxonomy == "siletti-31"  # default
    assert "pseudobulk" in prov.source_paths
