"""Smoke test for the Bocancea-recontrast orchestrator.

The orchestrator glues together:
- :func:`subgroup_helpers.bocancea_stratified_split` (subject splitter)
- :func:`differential.recontrast_attribution_with_subject_groups` (per-NPZ recontrast)
- File I/O for input NPZs + metadata + output CSVs

Both underlying helpers have their own unit tests; this smoke test pins
the orchestration contract (input file shapes, output file structure,
no-silent-skip on failure).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.recontrast_orchestrator import recontrast_one_npz


def test_recontrast_one_npz_writes_expected_files(tmp_path):
    """Smoke: orchestrator reads a 3D NPZ, applies Bocancea split from a
    metadata DataFrame, writes ct_importance.csv + dge_wilcoxon.csv to
    out_dir.
    """
    rng = np.random.default_rng(2026)
    n_subj, n_ct, n_gene = 30, 5, 4
    subject_ids = np.array([f"S{i:03d}" for i in range(n_subj)], dtype=object)
    attribution = rng.normal(0, 1, (n_subj, n_ct, n_gene)).astype(np.float32)

    npz_path = tmp_path / "input.npz"
    np.savez(npz_path, subject_ids=subject_ids,
             attributions=attribution, fold=np.zeros(n_subj, dtype=int))

    metadata = pd.DataFrame({
        "ROSMAP_IndividualID": subject_ids,
        "gpath": rng.uniform(0, 1, n_subj),
        "cogn_global": rng.uniform(-1, 1, n_subj),
    })

    out_dir = tmp_path / "out"
    result = recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="attributions",
        metadata_df=metadata,
        id_col="ROSMAP_IndividualID",
        gpath_col="gpath",
        cogn_col="cogn_global",
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir,
    )

    assert (out_dir / "ct_importance.csv").is_file()
    assert (out_dir / "dge_wilcoxon.csv").is_file()
    assert (out_dir / "split_subjects.json").is_file()
    assert "n_resilient" in result
    assert "n_vulnerable" in result
    assert result["n_resilient"] > 0
    assert result["n_vulnerable"] > 0


def test_recontrast_one_npz_2d_npz_skips_dge_wilcoxon(tmp_path):
    """For 2D attribution (CT-only methods like AttnLRP), no dge_wilcoxon.csv
    is written; ct_importance.csv still appears."""
    rng = np.random.default_rng(0)
    n_subj, n_ct = 30, 5
    subject_ids = np.array([f"S{i:03d}" for i in range(n_subj)], dtype=object)
    attr = rng.normal(0, 1, (n_subj, n_ct)).astype(np.float32)

    npz_path = tmp_path / "attn.npz"
    np.savez(npz_path, subject_ids=subject_ids, attribution=attr,
             fold=np.zeros(n_subj, dtype=int))

    metadata = pd.DataFrame({
        "ROSMAP_IndividualID": subject_ids,
        "gpath": rng.uniform(0, 1, n_subj),
        "cogn_global": rng.uniform(-1, 1, n_subj),
    })

    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="attribution",
        metadata_df=metadata,
        id_col="ROSMAP_IndividualID",
        gpath_col="gpath",
        cogn_col="cogn_global",
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=None,
        out_dir=out_dir,
    )
    assert (out_dir / "ct_importance.csv").is_file()
    assert not (out_dir / "dge_wilcoxon.csv").exists()
