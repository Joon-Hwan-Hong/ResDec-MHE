"""Unit tests for the pure agreement logic of ``reannotate_preflight.py``.

These tests exercise ``compute_agreement`` only. They are h5ad-free and
runner-free: synthetic pandas Series indexed by nucleus barcode stand in for
the re-annotated and deployed ``supercluster_name`` labels. The comparison is
exact string match, so tests assert both the overall agreement and the direction
of every confusion pair.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "reannotate_preflight.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("reannotate_preflight", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["reannotate_preflight"] = module
    spec.loader.exec_module(module)
    return module


_MODULE = _load_module()
compute_agreement = _MODULE.compute_agreement
_confidence_stratified = _MODULE._confidence_stratified
_count_comment_lines = _MODULE._count_comment_lines


def _series(values: list[str]) -> pd.Series:
    index = [f"bc-{i}" for i in range(len(values))]
    return pd.Series(values, index=index, dtype=object)


def test_perfect_match():
    labels = ["Astro", "Micro", "Astro", "Oligo", "L6b"]
    assigned = _series(labels)
    deployed = _series(labels)

    result = compute_agreement(assigned, deployed)

    assert result["overall_agreement"] == 1.0
    assert result["n"] == 5
    assert result["confusion_top"] == []
    assert all(ct["agreement"] == 1.0 for ct in result["per_ct"].values())
    assert result["per_ct"]["Astro"]["n"] == 2


def test_planted_mismatches_direction_and_count():
    # 8/10 match; two deployed->assigned swaps, each a distinct pair, count 1.
    deployed = _series(
        ["Astro", "Astro", "Micro", "Micro", "Oligo",
         "Oligo", "L6b", "L6b", "VLMC", "OPC"]
    )
    assigned = _series(
        ["Astro", "Astro", "Micro", "Micro", "Oligo",
         "Oligo", "L6b", "L6b", "Astro", "Micro"]
    )

    result = compute_agreement(assigned, deployed)

    assert result["overall_agreement"] == 0.8
    assert result["n"] == 10

    pairs = {
        (c["deployed"], c["assigned"]): c["count"] for c in result["confusion_top"]
    }
    assert pairs == {("VLMC", "Astro"): 1, ("OPC", "Micro"): 1}


def test_per_ct_mixed_outcomes_fraction():
    # Deployed "Astro" appears 4x: 3 reproduced, 1 flipped to "Oligo" -> 0.75.
    deployed = _series(["Astro", "Astro", "Astro", "Astro", "Micro"])
    assigned = _series(["Astro", "Astro", "Astro", "Oligo", "Micro"])

    result = compute_agreement(assigned, deployed)

    assert result["per_ct"]["Astro"]["n"] == 4
    assert result["per_ct"]["Astro"]["agreement"] == 0.75
    assert result["per_ct"]["Micro"]["agreement"] == 1.0
    assert result["confusion_top"] == [
        {"deployed": "Astro", "assigned": "Oligo", "count": 1}
    ]
    assert result["overall_agreement"] == 0.8


def test_confidence_stratified_boundaries():
    # Boundary values land in the expected bins: [0,0.5), [0.5,0.7), [0.7,0.9),
    # [0.9,1.0] (the last bin is closed on the right so 1.0 is counted).
    conf = pd.Series([0.5, 0.7, 0.9, 1.0])
    agree = np.array([True, True, True, True])

    out = _confidence_stratified(agree, conf)
    bins = out["bins"]

    assert bins["[0.0,0.5)"]["n"] == 0
    assert bins["[0.0,0.5)"]["agreement"] is None
    assert bins["[0.5,0.7)"]["n"] == 1
    assert bins["[0.7,0.9)"]["n"] == 1
    assert bins["[0.9,1.0]"]["n"] == 2


def test_confidence_stratified_agreement_and_means():
    conf = pd.Series([0.2, 0.6, 0.6, 0.8, 1.0, 1.0])
    agree = np.array([True, True, False, True, True, False])

    out = _confidence_stratified(agree, conf)
    bins = out["bins"]

    assert bins["[0.0,0.5)"]["agreement"] == 1.0
    assert bins["[0.5,0.7)"]["agreement"] == 0.5
    assert bins["[0.9,1.0]"]["agreement"] == 0.5
    assert out["mean_deployed_confidence_overall"] == pytest.approx(
        float(np.mean([0.2, 0.6, 0.6, 0.8, 1.0, 1.0]))
    )
    assert out["mean_deployed_confidence_agreements"] == pytest.approx(
        float(np.mean([0.2, 0.6, 0.8, 1.0]))
    )
    assert out["mean_deployed_confidence_disagreements"] == pytest.approx(
        float(np.mean([0.6, 1.0]))
    )


def test_count_comment_lines_ignores_hash_in_cell_id(tmp_path):
    # cell_ids can contain '#'; the header count must key on a LEADING '#' only,
    # not treat '#' anywhere as a comment (which would truncate the cell_id).
    csv = tmp_path / "out.csv"
    csv.write_text(
        "# metadata = output.json\n"
        "# taxonomy hierarchy = [...]\n"
        "# readable taxonomy hierarchy = [...]\n"
        "# algorithm: 'hierarchical'; version: 1.6.1\n"
        "cell_id,supercluster_name\n"
        "231019KelA_PHC1#AAACAGCC-1,Microglia\n"
        "sampleX#BC2-1,Astrocyte\n"
    )

    n = _count_comment_lines(csv)
    assert n == 4

    frame = pd.read_csv(csv, skiprows=n)
    assert list(frame["cell_id"]) == [
        "231019KelA_PHC1#AAACAGCC-1",
        "sampleX#BC2-1",
    ]
    assert list(frame["supercluster_name"]) == ["Microglia", "Astrocyte"]
