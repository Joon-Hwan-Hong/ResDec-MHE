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
    """Smoke: orchestrator reads a 3D NPZ, applies a pre-computed
    resilient/vulnerable split, writes ct_importance.csv + dge_wilcoxon.csv +
    split_subjects.json to out_dir.
    """
    rng = np.random.default_rng(2026)
    n_subj, n_ct, n_gene = 30, 5, 4
    subject_ids = np.array([f"S{i:03d}" for i in range(n_subj)], dtype=object)
    attribution = rng.normal(0, 1, (n_subj, n_ct, n_gene)).astype(np.float32)

    npz_path = tmp_path / "input.npz"
    np.savez(npz_path, subject_ids=subject_ids,
             attributions=attribution, fold=np.zeros(n_subj, dtype=int))

    out_dir = tmp_path / "out"
    result = recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="attributions",
        resilient_ids=[f"S{i:03d}" for i in range(15)],
        vulnerable_ids=[f"S{i:03d}" for i in range(15, 30)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir,
        splitter_name="test_split",
        splitter_params={"foo": "bar"},
    )

    assert (out_dir / "ct_importance.csv").is_file()
    assert (out_dir / "dge_wilcoxon.csv").is_file()
    assert (out_dir / "split_subjects.json").is_file()
    assert "n_resilient" in result
    assert "n_vulnerable" in result
    assert result["n_resilient"] == 15
    assert result["n_vulnerable"] == 15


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

    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="attribution",
        resilient_ids=[f"S{i:03d}" for i in range(15)],
        vulnerable_ids=[f"S{i:03d}" for i in range(15, 30)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=None,
        out_dir=out_dir,
        splitter_name="test_split",
    )
    assert (out_dir / "ct_importance.csv").is_file()
    assert not (out_dir / "dge_wilcoxon.csv").exists()


def test_recontrast_one_npz_multi_output_writes_per_subdir(tmp_path):
    """multi_output dispatch: each named sub-array gets its own subdirectory
    with ct_importance.csv (and dge_wilcoxon.csv where 3D); split_subjects.json
    is written ONCE at the parent out_dir (not duplicated per sub-output)."""
    rng = np.random.default_rng(0)
    n_subj, n_ct = 30, 5
    subject_ids = np.array([f"S{i:03d}" for i in range(n_subj)], dtype=object)

    npz_path = tmp_path / "multi.npz"
    np.savez(npz_path, subject_ids=subject_ids,
             attribution=np.zeros((n_subj, n_ct), dtype=np.float32))

    sub_arrays = {
        "head_0": rng.normal(0, 1, (n_subj, n_ct)).astype(np.float32),
        "head_1": rng.normal(0, 1, (n_subj, n_ct)).astype(np.float32),
        "mean":   rng.normal(0, 1, (n_subj, n_ct)).astype(np.float32),
    }
    out_dir = tmp_path / "out"
    result = recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="attribution",
        resilient_ids=[f"S{i:03d}" for i in range(15)],
        vulnerable_ids=[f"S{i:03d}" for i in range(15, 30)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=None,
        out_dir=out_dir,
        splitter_name="test",
        multi_output=sub_arrays,
    )
    for sub in ("head_0", "head_1", "mean"):
        assert (out_dir / sub / "ct_importance.csv").is_file()
    # split_subjects only at parent
    assert (out_dir / "split_subjects.json").is_file()
    assert not (out_dir / "head_0" / "split_subjects.json").exists()
    assert set(result["sub_results"].keys()) == {"head_0", "head_1", "mean"}


def test_write_provenance_json_round_trip(tmp_path):
    from src.analysis.recontrast_orchestrator import _write_provenance_json
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    path = _write_provenance_json(
        out_dir,
        method="captum_ig",
        splitter_name="BOCANCEA",
        config={"n_perm": 1000, "alpha": 0.05},
        deps={"captum": "0.7.0"},
        lit_citations=[{"pmid": "35879736", "tag": "ESTABLISHED"}],
        runtime_sec=12.34,
    )
    import json as _json
    payload = _json.loads(path.read_text())
    assert payload["method"] == "captum_ig"
    assert payload["splitter"] == "BOCANCEA"
    assert payload["config"] == {"n_perm": 1000, "alpha": 0.05}
    assert payload["deps"] == {"captum": "0.7.0"}
    assert payload["runtime_sec"] == 12.34
    assert "produced_at" in payload
