"""Tests for the shared whole-model artifact schema, and for the roster ORDERS it feeds.

The set of SEA-AD regions is single-sourced in ``src/analysis/whole_model/inputs.py``.
The ORDER is deliberately NOT single-sourced: two drivers have already written committed
json in two different orders, and each file's region blocks are laid out in its own
driver's order. Until now that constraint lived only in a comment, so a reorder would
ship green and silently permute a committed matrix's rows and columns. These tests pin
each literal against the artifact it governs, read back from disk.

``stamp_provenance`` is covered here too, beside the symbol: it writes the cohort-
symmetric run stamps that say which ARM an artifact came from, which is artifact schema
rather than fold ensembling.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.resdec_mhe.resilience_ops import run_base_transport
from scripts.resdec_mhe.whole_model import (
    run_donor_attention_transport,
    run_gradient_trio_transport,
    run_transport_concordance,
)
from src.analysis.whole_model.fold_ensemble import ABSFIRST_ESTIMAND, PRIMARY_ESTIMAND
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    CorruptInputError,
    stamp_provenance,
)

_WORKTREE_ROOT = Path(__file__).resolve().parents[4]
_TRANSPORT_CONCORDANCE_JSON = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/transport_concordance"
    / "transport_concordance.json"
)
_DONOR_ATTENTION_JSON = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/donor_attention_transport"
    / "donor_attention_transport.json"
)


def test_the_roster_is_the_ten_seaad_regions():
    assert len(SEAAD_REGIONS) == 10
    assert len(set(SEAAD_REGIONS)) == 10


@pytest.mark.parametrize(
    "module",
    [run_transport_concordance, run_donor_attention_transport, run_gradient_trio_transport],
)
def test_every_driver_scores_the_same_region_SET(module):
    """Membership is single-sourced even where the order deliberately is not."""
    assert set(module.REGIONS) == set(SEAAD_REGIONS)


def test_base_transport_uses_the_shared_roster():
    assert run_base_transport.SEAAD_REGIONS is SEAAD_REGIONS


# --------------------------------------------------------------------------- #
# the two committed orders
# --------------------------------------------------------------------------- #
def _first_region_matrix_regions(payload: dict) -> list[str]:
    for bracket_block in payload["results"].values():
        for gran_block in bracket_block.values():
            for block in gran_block.values():
                return block["region_matrix"]["regions"]
    raise AssertionError("no region_matrix in the committed transport_concordance.json")


@pytest.mark.skipif(
    not _TRANSPORT_CONCORDANCE_JSON.is_file(),
    reason="committed transport_concordance.json not present in this checkout",
)
def test_shared_roster_order_matches_the_committed_region_matrix():
    committed = _first_region_matrix_regions(
        json.loads(_TRANSPORT_CONCORDANCE_JSON.read_text())
    )
    assert list(SEAAD_REGIONS) == committed, (
        "SEAAD_REGIONS is the row/column order of the committed region_matrix in "
        f"{_TRANSPORT_CONCORDANCE_JSON}. Reordering it silently permutes that matrix's "
        "rows and columns against their labels in every already-published artifact. "
        "Add regions at the end or re-emit the artifact; do not resort this tuple."
    )


@pytest.mark.skipif(
    not _DONOR_ATTENTION_JSON.is_file(),
    reason="committed donor_attention_transport.json not present in this checkout",
)
def test_donor_attention_order_is_alphabetical_as_its_committed_json_is():
    committed = json.loads(_DONOR_ATTENTION_JSON.read_text())["regions"]
    assert run_donor_attention_transport.REGIONS == tuple(sorted(SEAAD_REGIONS))
    assert list(run_donor_attention_transport.REGIONS) == committed, (
        "run_donor_attention_transport.REGIONS is the block order of the committed "
        f"{_DONOR_ATTENTION_JSON}, which is ALPHABETICAL and deliberately differs from "
        "SEAAD_REGIONS. It is derived by sorting so the SET stays single-sourced while "
        "the ORDER stays pinned to that artifact."
    )


def test_corrupt_input_error_is_a_runtime_error():
    """Callers catch it as a read failure, not as a programming error."""
    assert issubclass(CorruptInputError, RuntimeError)
    assert not issubclass(CorruptInputError, ValueError)


# --------------------------------------------------------------------------- #
# the cohort-symmetric run stamps
# --------------------------------------------------------------------------- #
def test_stamp_provenance_seaad_keeps_region():
    summary: dict = {}
    stamp_provenance(summary, cohort="seaad", region="MTG", smoke=False,
                     estimand=PRIMARY_ESTIMAND)
    assert summary == {
        "cohort": "seaad",
        "region": "MTG",
        "input_shuffle": "none",
        "shuffle_seed_rule": None,
        "smoke": False,
        "estimand": "signed_mean_then_abs",
    }


def test_stamp_provenance_nulls_region_off_seaad():
    """--region is accepted but documented as ignored on rosmap, so a stray flag
    must not stamp a region onto an artifact that has none."""
    summary: dict = {}
    stamp_provenance(summary, cohort="rosmap", region="MTG", smoke=True,
                     estimand=ABSFIRST_ESTIMAND)
    assert summary["region"] is None
    assert summary["cohort"] == "rosmap"
    assert summary["smoke"] is True
    assert summary["estimand"] == "abs_first"


def test_stamp_provenance_writes_shuffle_keys_on_an_observed_arm():
    """The floor keys are stamped on EVERY run, so a producer's floor arm changes a
    value rather than introducing a key a consumer's guard must tolerate."""
    summary: dict = {}
    stamp_provenance(summary, cohort="seaad", region="DFC", smoke=False,
                     estimand=PRIMARY_ESTIMAND)
    assert summary["input_shuffle"] == INPUT_SHUFFLE_NONE == "none"
    assert summary["shuffle_seed_rule"] is None


def test_stamp_provenance_records_a_floor_arm():
    """A floor summary must be identifiable from CONTENT, not only from its path."""
    summary: dict = {}
    stamp_provenance(
        summary, cohort="rosmap", region=None, smoke=False,
        estimand=PRIMARY_ESTIMAND, input_shuffle="gene_axis",
        shuffle_seed_rule="np.random.default_rng(fold_index) per shuffle (P-floor)",
    )
    assert summary["input_shuffle"] == "gene_axis"
    assert summary["shuffle_seed_rule"] == (
        "np.random.default_rng(fold_index) per shuffle (P-floor)"
    )


def test_inputs_stays_free_of_numpy_torch_and_captum():
    """The CPU-only consumer imports this module to get the schema without paying for
    a producer's dependencies, and an added import breaks it non-obviously."""
    source = (
        Path(__file__).resolve().parents[4]
        / "src/analysis/whole_model/inputs.py"
    ).read_text()
    for banned in ("import numpy", "import torch", "import captum"):
        assert banned not in source
