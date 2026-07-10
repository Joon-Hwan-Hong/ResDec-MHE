"""Unit tests for the pure functions of ``qc_reannotation.py`` (Task 2.2 QC).

Synthetic, real-data-free: no SEA-AD parquet and no ROSMAP h5ad are touched. A
small per-nucleus DataFrame with hand-known native_subclass / supercluster_name /
donor_id / confidence exercises the concordance (recall/purity with a deliberate
mis-mapping), the native-subclass top-3 ordering, the rare-CT yield thresholds,
and the advisory gate (REVIEW on a primary failure, PASS with a rare-CT sparsity
recorded only as a limitation).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[3]
SCRIPT = WT / "scripts" / "resdec_mhe" / "resilience_ops" / "qc_reannotation.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("qc_reannotation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["qc_reannotation"] = module
    spec.loader.exec_module(module)
    return module


_MODULE = _load_module()
invert_substrate_map = _MODULE.invert_substrate_map
compute_recall_purity = _MODULE.compute_recall_purity
compute_contingency = _MODULE.compute_contingency
native_top3_from_contingency = _MODULE.native_top3_from_contingency
compute_yield = _MODULE.compute_yield
compute_gate = _MODULE.compute_gate
compute_confidence_stats = _MODULE.compute_confidence_stats
EXPECTED_SUBSTRATE = _MODULE.EXPECTED_SUBSTRATE
SUBSTRATE_SUPERCLUSTERS = _MODULE.SUBSTRATE_SUPERCLUSTERS
PRIMARY_SUBSTRATE = _MODULE.PRIMARY_SUBSTRATE

MGE = "MGE interneuron"
CGE = "CGE interneuron"
DEEP = "Deep-layer intratelencephalic"
UPPER = "Upper-layer intratelencephalic"
SPLATTER = "Splatter"


def test_invert_substrate_map_groups_natives_per_supercluster():
    inverse = invert_substrate_map(EXPECTED_SUBSTRATE)
    assert inverse[MGE] == {"Pvalb", "Sst"}
    assert inverse[CGE] == {"Vip", "Lamp5", "Sncg", "Pax6"}
    assert inverse[SPLATTER] == {"Sst Chodl"}
    # Every mapped supercluster is a known substrate supercluster.
    assert set(inverse.keys()).issubset(set(SUBSTRATE_SUPERCLUSTERS))


def _concordance_table() -> pd.DataFrame:
    """MGE with a deliberate false-negative and a deliberate impurity.

    MGE expected natives = {Pvalb, Sst}.
      - Pvalb x3 correctly assigned MGE
      - Pvalb x1 mis-assigned CGE   (false negative -> recall < 1)
      - Sst   x1 correctly assigned MGE
      - Vip   x1 wrongly assigned MGE (impurity -> purity < 1; Vip is a CGE native)
    So for MGE: n_expected_native = 5 (4 Pvalb + 1 Sst), n_assigned = 5
    (3 Pvalb + 1 Sst + 1 Vip), n_correct = 4 => recall = purity = 0.8.
    """
    native = ["Pvalb", "Pvalb", "Pvalb", "Pvalb", "Sst", "Vip"]
    assigned = [MGE, MGE, MGE, CGE, MGE, MGE]
    donor = ["D1", "D1", "D2", "D2", "D1", "D2"]
    conf = [0.9, 0.8, 0.7, 0.6, 0.95, 0.55]
    return pd.DataFrame(
        {
            "native_subclass": native,
            "supercluster_name": assigned,
            "donor_id": donor,
            "supercluster_bootstrapping_probability": conf,
        }
    )


def test_recall_purity_with_deliberate_mismapping():
    table = _concordance_table()
    out = compute_recall_purity(
        table, EXPECTED_SUBSTRATE, SUBSTRATE_SUPERCLUSTERS
    )
    mge = out[MGE]
    assert mge["n_expected_native"] == 5
    assert mge["n_assigned"] == 5
    assert mge["n_correct"] == 4
    assert mge["recall"] == 4 / 5
    assert mge["purity"] == 4 / 5
    assert mge["expected_native_subclasses"] == ["Pvalb", "Sst"]

    # CGE received the stray Pvalb (impurity) and no Vip: purity 0, recall 0,
    # denominators non-zero, so neither is None.
    cge = out[CGE]
    assert cge["n_assigned"] == 1
    assert cge["n_expected_native"] == 1  # the single Vip nucleus
    assert cge["n_correct"] == 0
    assert cge["recall"] == 0.0
    assert cge["purity"] == 0.0

    # A substrate CT with no nuclei on either side yields None (undefined), not
    # a silent 1.0.
    deep = out[DEEP]
    assert deep["n_assigned"] == 0
    assert deep["n_expected_native"] == 0
    assert deep["recall"] is None
    assert deep["purity"] is None


def test_native_top3_ordering_and_tiebreak():
    # Pvalb: MGE x3, CGE x1 -> total 4. L5 IT: Deep x2 then a 3-way tie of n=1
    # across Upper / MGE / CGE broken by name ascending -> CGE before MGE before
    # Upper, and truncated to top 3.
    native = (
        ["Pvalb"] * 3
        + ["Pvalb"]
        + ["L5 IT"] * 2
        + ["L5 IT", "L5 IT", "L5 IT"]
    )
    assigned = (
        [MGE] * 3
        + [CGE]
        + [DEEP] * 2
        + [UPPER, MGE, CGE]
    )
    table = pd.DataFrame(
        {
            "native_subclass": native,
            "supercluster_name": assigned,
            "donor_id": ["D1"] * len(native),
            "supercluster_bootstrapping_probability": [0.9] * len(native),
        }
    )
    contingency = compute_contingency(table)
    top3 = native_top3_from_contingency(contingency)

    pvalb = top3["Pvalb"]
    assert pvalb["n_total"] == 4
    assert [t["supercluster_name"] for t in pvalb["top"]] == [MGE, CGE]
    assert pvalb["top"][0]["fraction"] == 3 / 4
    assert pvalb["top"][1]["fraction"] == 1 / 4

    l5it = top3["L5 IT"]
    assert l5it["n_total"] == 5
    # Deep leads (n=2); the three n=1 ties break by name ascending, and only the
    # first two survive the top-3 truncation.
    assert [t["supercluster_name"] for t in l5it["top"]] == [DEEP, CGE, MGE]
    assert l5it["top"][0]["fraction"] == 2 / 5


def test_yield_below_threshold_for_rare_ct():
    # Rare CT (Splatter): donor D1 has 3 Splatter nuclei, donor D2 has 0 (D2 is
    # present in the region via a non-Splatter nucleus). Thresholds chosen to
    # discriminate: below 1 counts only D2 (0 < 1); below 5 counts both.
    native = ["Sst Chodl", "Sst Chodl", "Sst Chodl", "Pvalb"]
    assigned = [SPLATTER, SPLATTER, SPLATTER, MGE]
    donor = ["D1", "D1", "D1", "D2"]
    table = pd.DataFrame(
        {
            "native_subclass": native,
            "supercluster_name": assigned,
            "donor_id": donor,
            "supercluster_bootstrapping_probability": [0.9, 0.8, 0.7, 0.9],
        }
    )
    out = compute_yield(table, SUBSTRATE_SUPERCLUSTERS, [1, 5])
    splat = out[SPLATTER]
    assert splat["n_donors"] == 2
    assert splat["per_donor_counts"] == {"D1": 3, "D2": 0}
    assert splat["min"] == 0
    assert splat["max"] == 3
    assert splat["below_threshold_counts"]["1"] == 1  # only D2 (0 nuclei)
    assert splat["below_threshold_counts"]["5"] == 2  # both D1 (3) and D2 (0)


def _healthy_per_substrate_ct() -> dict:
    """All substrate CTs coherent and populated; used as the gate PASS base."""
    out = {}
    for ct in SUBSTRATE_SUPERCLUSTERS:
        out[ct] = {
            "recall": 0.95,
            "purity": 0.95,
            "n_expected_native": 100,
            "n_assigned": 100,
            "n_correct": 95,
            "expected_native_subclasses": [],
        }
    return out


def test_gate_pass_with_rare_ct_sparsity_as_limitation():
    per_ct = _healthy_per_substrate_ct()
    # A rare, NON-primary CT (Splatter) with no nuclei: undefined recall/purity
    # and zero on both denominators. This must land in limitations, not REVIEW.
    per_ct[SPLATTER] = {
        "recall": None,
        "purity": None,
        "n_expected_native": 0,
        "n_assigned": 0,
        "n_correct": 0,
        "expected_native_subclasses": ["Sst Chodl"],
    }
    gate = compute_gate(
        per_ct, PRIMARY_SUBSTRATE, SUBSTRATE_SUPERCLUSTERS, 0.70
    )
    assert gate["recommended"] == "PASS"
    assert gate["notes"] == []
    assert any(SPLATTER in reason for reason in gate["limitations"])


def test_gate_review_when_primary_below_threshold():
    per_ct = _healthy_per_substrate_ct()
    # Degrade a PRIMARY CT (MGE) recall below threshold: this must force REVIEW,
    # and MGE must appear in the notes (the REVIEW reasons), not limitations.
    per_ct[MGE]["recall"] = 0.50
    gate = compute_gate(
        per_ct, PRIMARY_SUBSTRATE, SUBSTRATE_SUPERCLUSTERS, 0.70
    )
    assert gate["recommended"] == "REVIEW"
    assert any(MGE in reason for reason in gate["notes"])
    assert all(MGE not in reason for reason in gate["limitations"])


def test_gate_review_when_primary_has_zero_nuclei():
    per_ct = _healthy_per_substrate_ct()
    # A PRIMARY CT with zero assigned nuclei is a presence failure -> REVIEW.
    per_ct[UPPER] = {
        "recall": None,
        "purity": None,
        "n_expected_native": 0,
        "n_assigned": 0,
        "n_correct": 0,
        "expected_native_subclasses": ["L2/3 IT", "L4 IT"],
    }
    gate = compute_gate(
        per_ct, PRIMARY_SUBSTRATE, SUBSTRATE_SUPERCLUSTERS, 0.70
    )
    assert gate["recommended"] == "REVIEW"
    assert any(UPPER in reason for reason in gate["notes"])


def test_confidence_stats_quantiles():
    stats = compute_confidence_stats([0.0, 0.25, 0.5, 0.75, 1.0])
    assert stats["n"] == 5
    assert stats["mean"] == 0.5
    assert stats["median"] == 0.5
    assert stats["quantiles"]["0.5"] == 0.5
    assert stats["quantiles"]["0.1"] == float(
        np.quantile([0.0, 0.25, 0.5, 0.75, 1.0], 0.1)
    )
    # An all-NaN / empty vector yields n=0 and None stats, not a crash.
    empty = compute_confidence_stats([np.nan, np.nan])
    assert empty["n"] == 0
    assert empty["mean"] is None
    assert empty["quantiles"]["0.9"] is None
