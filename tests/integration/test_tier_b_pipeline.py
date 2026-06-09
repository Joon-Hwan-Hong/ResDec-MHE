"""End-to-end smoke test for the Tier-B subject-definition recontrast pipeline.

Validates the Task 1-8 wiring on a tiny synthetic NPZ + 1 splitter:
  - recontrast_one_npz writes ct_importance + dge_wilcoxon + provenance.json
  - split_subjects.json at parent dir
  - manifest append_record + query roundtrip

Targets the integration-test gap identified in v3-CO-2 (audit carryover).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.manifest import (
    ManifestRecord,
    append_record,
    config_hash_of,
    query,
)
from src.analysis.recontrast_orchestrator import recontrast_one_npz


def test_tier_b_pipeline_end_to_end_smoke(tmp_path: Path):
    """Synthetic 30-subject + 3-CT + 50-gene NPZ × 1 splitter end-to-end:
    recontrast_one_npz produces all expected files; manifest captures the record."""
    rng = np.random.default_rng(2026)
    n_subj, n_ct, n_gene = 30, 3, 50
    subject_ids = np.array([f"s{i:02d}" for i in range(n_subj)], dtype=object)
    arr = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float32)

    npz_path = tmp_path / "synthetic_attribution.npz"
    np.savez(npz_path, attributions=arr, subject_ids=subject_ids)

    resilient_ids = [f"s{i:02d}" for i in range(15)]
    vulnerable_ids = [f"s{i:02d}" for i in range(15, 30)]

    out_dir = tmp_path / "recontrast_output"
    config = {
        "method": "synthetic_captum_ig",
        "splitter": "BOCANCEA_synthetic",
        "n_resilient": len(resilient_ids),
        "n_vulnerable": len(vulnerable_ids),
    }
    result = recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="attributions",
        resilient_ids=resilient_ids,
        vulnerable_ids=vulnerable_ids,
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir,
        splitter_name="BOCANCEA_synthetic",
        method_label="synthetic_captum_ig",
        config=config,
        deps={"numpy": str(np.__version__)},
        lit_citations=[
            {"pmid": "35879736", "doi": "10.1186/s13195-022-01049-w",
             "tag": "ESTABLISHED"},
        ],
        runtime_sec=0.5,
    )

    # Output files all present.
    assert (out_dir / "ct_importance.csv").is_file()
    assert (out_dir / "dge_wilcoxon.csv").is_file()
    assert (out_dir / "split_subjects.json").is_file()
    assert (out_dir / "provenance.json").is_file()

    # Result schema.
    assert result["n_resilient"] == 15
    assert result["n_vulnerable"] == 15
    assert "default" in result["sub_results"]
    sub = result["sub_results"]["default"]
    assert "n_sig_ct_padj_lt_005" in sub
    assert "n_sig_pairs_padj_lt_005" in sub
    assert "out_paths" in sub

    # Provenance content.
    import json as _json
    prov = _json.loads((out_dir / "provenance.json").read_text())
    assert prov["method"] == "synthetic_captum_ig"
    assert prov["splitter"] == "BOCANCEA_synthetic"
    assert prov["lit_citations"][0]["pmid"] == "35879736"

    # Manifest roundtrip.
    manifest = tmp_path / "manifest.json"
    record = ManifestRecord(
        tier="subject_definition_recontrast",
        splitter="BOCANCEA_synthetic",
        model_target="canonical_synthetic",
        method="synthetic_captum_ig",
        file_type="ct_importance",
        path=str(out_dir / "ct_importance.csv"),
        size_bytes=(out_dir / "ct_importance.csv").stat().st_size,
        config_hash=config_hash_of(config),
        produced_at="2026-05-07T00:00:00Z",
        git_sha="test_sha",
    )
    append_record(manifest, record)
    found = query(manifest, splitter="BOCANCEA_synthetic", method="synthetic_captum_ig")
    assert len(found) == 1

    # CSV content sanity.
    ct_df = pd.read_csv(out_dir / "ct_importance.csv")
    assert "cell_type" in ct_df.columns
    assert len(ct_df) == n_ct

    dge_df = pd.read_csv(out_dir / "dge_wilcoxon.csv")
    assert "cell_type" in dge_df.columns and "gene" in dge_df.columns
    assert len(dge_df) == n_ct * n_gene


def test_tier_b_pipeline_with_full_include_methods(tmp_path: Path):
    """Same end-to-end check, but with ct_importance + dge_wilcoxon + dge_deseq2 +
    wasserstein in include_methods. Validates the 6a-c-b extension paths emit
    every expected file."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 24, 3, 30
    subject_ids = np.array([f"s{i:02d}" for i in range(n_subj)], dtype=object)
    arr = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float32)
    npz_path = tmp_path / "test.npz"
    np.savez(npz_path, attributions=arr, subject_ids=subject_ids)

    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path, attribution_key="attributions",
        resilient_ids=[f"s{i:02d}" for i in range(12)],
        vulnerable_ids=[f"s{i:02d}" for i in range(12, 24)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir, splitter_name="test",
        include_methods=("ct_importance", "dge_wilcoxon", "dge_deseq2", "wasserstein"),
    )
    for f in ("ct_importance.csv", "dge_wilcoxon.csv", "dge_deseq2.csv",
              "wasserstein.csv", "provenance.json", "split_subjects.json"):
        assert (out_dir / f).is_file(), f"missing {f}"
