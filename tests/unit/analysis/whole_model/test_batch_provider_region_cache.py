"""The region-wide cohort lookups behind ``build_seaad_region_batch`` run once.

``build_seaad_region_batch`` is called once per donor-chunk (one call per donor on
the gradient phase-B path), and three of its inputs are region-wide rather than
chunk-specific: the cognition outcome, the gpath pathology and the covariate frame.
These tests pin BOTH halves of the hoist:

  * the three cohort reads happen once per cohort, however many chunks are batched;
  * the batch a warm cache produces is byte-identical, tensor by tensor, to the
    batch a cold cache produces.

Fully synthetic and CPU-only: the per-donor ``.pt`` substrate is written into
``tmp_path`` and the cohort is a spy stub, so no SEA-AD data is required.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.analysis.replication.seaad_batch import _N_GENES_CHECKPOINT
from src.analysis.whole_model import batch_provider as mod
from src.data.constants import N_CELL_TYPES

_G = _N_GENES_CHECKPOINT
_REGION = "LEC"
_DONORS = ["D1", "D2", "D3"]
_AGE_MEAN = 85.0
_AGE_STD = 7.0


class SpyCohort:
    """Counts the three region-wide reads ``build_seaad_region_batch`` makes."""

    def __init__(self, donors: list[str], *, offset: float = 0.0) -> None:
        self._donors = list(donors)
        self._offset = float(offset)
        self.outcome_calls = 0
        self.pathology_calls = 0
        self.covariate_calls = 0

    def outcome(self, name: str) -> pd.Series:
        self.outcome_calls += 1
        return pd.Series(
            [0.5 + self._offset + i for i in range(len(self._donors))],
            index=pd.Index(self._donors, name="subject_id"),
            name=name,
        )

    def pathology(self, name: str) -> pd.Series:
        self.pathology_calls += 1
        return pd.Series(
            [0.25 + self._offset + i for i in range(len(self._donors))],
            index=pd.Index(self._donors, name="subject_id"),
            name=name,
        )

    def covariates(self) -> pd.DataFrame:
        self.covariate_calls += 1
        return pd.DataFrame(
            {
                "sex": [float(i % 2) for i in range(len(self._donors))],
                "age": [80.0 + self._offset + i for i in range(len(self._donors))],
            },
            index=pd.Index(self._donors, name="subject_id"),
        )


def write_substrate(tmp_path, donors: list[str] = _DONORS):
    """Write the per-donor pseudobulk / cell-tensor ``.pt`` files the loader reads.

    Returns the ``(pseudobulk_root, cell_tensors_root, liana_root)`` triple. The LIANA
    root is left empty on purpose: a missing parquet yields empty edge tensors, which
    keeps the fixture small and exercises the same collate path.
    """
    pb_root = tmp_path / "pseudobulk"
    ct_root = tmp_path / "cell_tensors"
    liana_root = tmp_path / "liana"
    (pb_root / _REGION).mkdir(parents=True)
    (ct_root / _REGION).mkdir(parents=True)
    liana_root.mkdir(parents=True)
    for i, donor in enumerate(donors):
        rng = np.random.default_rng(i)
        torch.save(
            {
                "pseudobulk": torch.from_numpy(
                    rng.random((N_CELL_TYPES, _G), dtype=np.float32)
                ),
                "cell_type_order": list(mod.CELL_TYPE_ORDER),
                "cell_type_mask": torch.ones(N_CELL_TYPES, dtype=torch.bool),
                "cell_counts": torch.full((N_CELL_TYPES,), 2, dtype=torch.long),
                "region_slot": 3,
            },
            pb_root / _REGION / f"{donor}.pt",
        )
        n_cells = N_CELL_TYPES
        torch.save(
            {
                "cell_data": torch.from_numpy(
                    rng.random((n_cells, _G), dtype=np.float32)
                ),
                "cell_offsets": torch.arange(N_CELL_TYPES + 1, dtype=torch.long),
                "cell_type_order": list(mod.CELL_TYPE_ORDER),
            },
            ct_root / _REGION / f"{donor}.pt",
        )
    return pb_root, ct_root, liana_root


def build(cohort, donors, roots):
    pb_root, ct_root, liana_root = roots
    return mod.build_seaad_region_batch(
        _REGION,
        cohort,
        donors=donors,
        age_mean=_AGE_MEAN,
        age_std=_AGE_STD,
        pseudobulk_root=pb_root,
        cell_tensors_root=ct_root,
        liana_root=liana_root,
    )


def test_region_lookups_run_once_across_donor_chunks(tmp_path):
    roots = write_substrate(tmp_path)
    cohort = SpyCohort(_DONORS)
    for donor in _DONORS:
        build(cohort, [donor], roots)
    assert (cohort.outcome_calls, cohort.pathology_calls, cohort.covariate_calls) == (
        1, 1, 1,
    )


def test_warm_cache_batch_is_identical_to_a_cold_cache_batch(tmp_path):
    roots = write_substrate(tmp_path)
    cohort = SpyCohort(_DONORS)

    cold = build(cohort, _DONORS[:2], roots)
    warm = build(cohort, _DONORS[:2], roots)

    assert set(cold) == set(warm)
    for key, value in cold.items():
        if torch.is_tensor(value):
            assert torch.equal(value, warm[key]), key
        else:
            assert value == warm[key], key


def test_each_cohort_gets_its_own_lookups(tmp_path):
    roots = write_substrate(tmp_path)
    first = SpyCohort(_DONORS)
    second = SpyCohort(_DONORS, offset=10.0)

    a = build(first, _DONORS, roots)
    b = build(second, _DONORS, roots)

    assert not torch.equal(a["cognition"], b["cognition"])
    assert second.outcome_calls == 1
