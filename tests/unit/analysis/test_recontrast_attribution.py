"""Unit test: re-contrast a per-subject attribution NPZ with new
resilient/vulnerable subject groups (e.g., Bocancea-stratified instead of
the original residual-quartile).

This pins the "subject-id → axis-index → existing helper" glue contract.
The actual statistical machinery is unchanged — `binned_subgroup_ct_importance`
and `binned_subgroup_dge_wilcoxon` from `src.analysis.differential` are the
work-horses; this script just re-uses them with new subject-index sets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.differential import (
    recontrast_attribution_with_subject_groups,
)


def test_recontrast_recovers_injected_ct_signal():
    """Inject a +2 boost in CT 5 for the first 50 subjects (resilient).
    The recontrast must rank CT 5 as the most-significant cell type when the
    splitter assigns those 50 to the resilient group and the rest to vulnerable.
    """
    rng = np.random.default_rng(42)
    n_subj, n_ct, n_gene = 100, 31, 100
    attribution = rng.normal(0, 1, (n_subj, n_ct, n_gene))
    attribution[:50, 5, :] += 2.0  # inject signal in CT 5

    subject_ids = [f"S{i:03d}" for i in range(n_subj)]
    resilient = subject_ids[:50]
    vulnerable = subject_ids[50:]
    ct_names = [f"CT{i}" for i in range(n_ct)]
    gene_names = [f"G{j}" for j in range(n_gene)]

    result = recontrast_attribution_with_subject_groups(
        attribution=attribution,
        subject_ids=subject_ids,
        resilient_ids=resilient,
        vulnerable_ids=vulnerable,
        ct_names=ct_names,
        gene_names=gene_names,
    )

    # result has two DataFrames: ct_importance + dge_wilcoxon
    assert "ct_importance" in result
    assert "dge_wilcoxon" in result

    # CT 5 should be the most-significant CT
    top_ct = result["ct_importance"].sort_values("padj_bh").iloc[0]
    assert top_ct["cell_type"] == "CT5"
    assert top_ct["padj_bh"] < 0.001


def test_recontrast_unknown_subject_ids_raise():
    """If a resilient or vulnerable id is not in the NPZ subject_ids, raise
    rather than silently dropping (catches the Phase-5-style metadata-mismatch
    bug class)."""
    rng = np.random.default_rng(0)
    attribution = rng.normal(0, 1, (10, 5, 4))
    subject_ids = [f"S{i}" for i in range(10)]
    ct_names = [f"CT{i}" for i in range(5)]

    try:
        recontrast_attribution_with_subject_groups(
            attribution=attribution,
            subject_ids=subject_ids,
            resilient_ids=["S0", "S1", "GHOST"],  # GHOST not in NPZ
            vulnerable_ids=["S5", "S6"],
            ct_names=ct_names,
            gene_names=None,
        )
    except KeyError as e:
        assert "GHOST" in str(e)
        return
    raise AssertionError("expected KeyError on unknown subject id")


def test_recontrast_ct_only_shape_no_gene_table():
    """For CT-only attributions (n_subj, n_ct) — e.g., the 5 attention
    methods — gene_names is None and only ct_importance is returned (no
    dge_wilcoxon since there is no gene axis)."""
    rng = np.random.default_rng(1)
    attribution_ct_only = rng.normal(0, 1, (50, 31))  # 2D
    subject_ids = [f"S{i:03d}" for i in range(50)]
    resilient = subject_ids[:25]
    vulnerable = subject_ids[25:]
    ct_names = [f"CT{i}" for i in range(31)]

    result = recontrast_attribution_with_subject_groups(
        attribution=attribution_ct_only,
        subject_ids=subject_ids,
        resilient_ids=resilient,
        vulnerable_ids=vulnerable,
        ct_names=ct_names,
        gene_names=None,
    )
    assert "ct_importance" in result
    assert "dge_wilcoxon" not in result
