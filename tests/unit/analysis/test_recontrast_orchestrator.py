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
        assert (out_dir / sub / "provenance.json").is_file()  # per-sub provenance
    # split_subjects only at parent
    assert (out_dir / "split_subjects.json").is_file()
    assert not (out_dir / "head_0" / "split_subjects.json").exists()
    assert set(result["sub_results"].keys()) == {"head_0", "head_1", "mean"}
    # Verify provenance content for one sub-output.
    import json as _json
    prov = _json.loads((out_dir / "head_0" / "provenance.json").read_text())
    for required in ("method", "splitter", "config", "deps", "lit_citations", "produced_at"):
        assert required in prov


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


def test_recontrast_multi_output_with_pre_filtered_subject_ids(tmp_path):
    """SAE-style: multi_output sub-arrays have N_canonical (516-equivalent) rows
    even though the NPZ's subject_ids has more (fold-replicated) rows. The
    orchestrator must use attribution_subject_ids for row alignment."""
    rng = np.random.default_rng(2026)
    # Synthetic NPZ has 12 fold-rows for 6 subjects (each appears twice)
    npz_subject_ids = np.array([f"S{i // 2:02d}" for i in range(12)], dtype=object)

    npz_path = tmp_path / "sae_like.npz"
    np.savez(
        npz_path, subject_ids=npz_subject_ids,
        activations=np.zeros((12, 5, 8), dtype=np.float32),
    )

    # Sub-arrays are PRE-FILTERED to 6-canonical-subject order.
    canonical_ids = [f"S{i:02d}" for i in range(6)]
    n_canonical, n_ct, n_features = 6, 5, 8
    sub_arrays = {
        "sum": rng.normal(0, 1, (n_canonical, n_ct)).astype(np.float32),
        "per_feature": rng.normal(0, 1, (n_canonical, n_ct, n_features)).astype(np.float32),
    }

    out_dir = tmp_path / "out"
    result = recontrast_one_npz(
        npz_path=npz_path,
        attribution_key="activations",
        resilient_ids=canonical_ids[:3],
        vulnerable_ids=canonical_ids[3:],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=None,
        out_dir=out_dir,
        splitter_name="test",
        multi_output=sub_arrays,
        attribution_subject_ids=canonical_ids,
    )
    # Both sub-outputs produced ct_importance.csv. The 'sum' sub-array (2D) has no
    # dge_wilcoxon; the 'per_feature' sub-array has 8 features ≠ gene_names length
    # (gene_names is None here), so dge_wilcoxon is also skipped — that's correct.
    assert (out_dir / "sum" / "ct_importance.csv").is_file()
    assert (out_dir / "per_feature" / "ct_importance.csv").is_file()
    # n_resilient is reported AGAINST the attribution_subject_ids alignment, NOT
    # the NPZ's subject_ids.
    assert result["n_resilient"] == 3
    assert result["n_vulnerable"] == 3


def test_recontrast_multi_output_mixed_ndim_sub_arrays(tmp_path):
    """multi_output with 2D + 3D + 3D-non-gene-aligned sub-arrays in the same
    dict: each gets its own per-sub-array dge_wilcoxon decision based on its
    actual ndim and axis-2 length, not the first sub-array's shape."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 20, 4, 3
    subject_ids = np.array([f"S{i:02d}" for i in range(n_subj)], dtype=object)
    npz_path = tmp_path / "mixed.npz"
    np.savez(npz_path, subject_ids=subject_ids,
             attribution=np.zeros((n_subj, n_ct), dtype=np.float32))

    sub_arrays = {
        "two_d":           rng.normal(0, 1, (n_subj, n_ct)).astype(np.float32),
        "three_d_gene":    rng.normal(0, 1, (n_subj, n_ct, n_gene)).astype(np.float32),
        "three_d_non_gene": rng.normal(0, 1, (n_subj, n_ct, 7)).astype(np.float32),
    }
    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path, attribution_key="attribution",
        resilient_ids=[f"S{i:02d}" for i in range(10)],
        vulnerable_ids=[f"S{i:02d}" for i in range(10, 20)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir, splitter_name="test", multi_output=sub_arrays,
    )
    # 2D: ct_importance only
    assert (out_dir / "two_d" / "ct_importance.csv").is_file()
    assert not (out_dir / "two_d" / "dge_wilcoxon.csv").exists()
    # 3D with axis-2 == n_gene: dge_wilcoxon present
    assert (out_dir / "three_d_gene" / "ct_importance.csv").is_file()
    assert (out_dir / "three_d_gene" / "dge_wilcoxon.csv").is_file()
    # 3D but axis-2 length != n_gene: dge_wilcoxon SKIPPED (not gene axis)
    assert (out_dir / "three_d_non_gene" / "ct_importance.csv").is_file()
    assert not (out_dir / "three_d_non_gene" / "dge_wilcoxon.csv").exists()


def test_recontrast_writes_dge_deseq2_when_requested(tmp_path):
    """include_methods=('ct_importance', 'dge_deseq2') triggers DESeq2 path on
    rescaled |attribution| → unit-max → x10000 → round-to-int counts."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 24, 3, 30
    subject_ids = np.array([f"S{i:02d}" for i in range(n_subj)], dtype=object)
    npz_path = tmp_path / "test.npz"
    np.savez(npz_path, subject_ids=subject_ids,
             attributions=rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float32))
    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path, attribution_key="attributions",
        resilient_ids=[f"S{i:02d}" for i in range(12)],
        vulnerable_ids=[f"S{i:02d}" for i in range(12, 24)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir, splitter_name="test",
        include_methods=("ct_importance", "dge_deseq2"),
    )
    assert (out_dir / "ct_importance.csv").is_file()
    assert (out_dir / "dge_deseq2.csv").is_file()
    df = pd.read_csv(out_dir / "dge_deseq2.csv")
    # pydeseq2 output schema (via src.analysis.de_resilience.deseq2_de):
    # gene, log2_fold_change, lfc_ci_lo, lfc_ci_hi, p_value, padj_fdr, ...
    for col in ("gene", "cell_type", "log2_fold_change", "p_value", "padj_fdr"):
        assert col in df.columns, f"missing expected column {col!r}"
    assert len(df) == n_ct * n_gene  # one row per (CT, gene)


def test_dge_deseq2_uniform_padj_schema_across_sparse_and_dense_cts(tmp_path):
    """When some CTs have <5 res or <5 vul subjects (sparse, fall back to NaN
    rows) and others have >=5 (DESeq2 fast path), the concatenated output must
    have CONSISTENT column names — `padj_fdr` everywhere, no `padj_bh` mix."""
    from src.analysis.differential import binned_subgroup_dge_deseq2
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 24, 3, 5
    counts = rng.integers(0, 100, size=(n_subj, n_ct, n_gene))
    # Force CT 1 to be sparse (zero counts for most subjects → triggers <5
    # nonzero-subject filter, hits the slow-path).
    counts[5:, 1, :] = 0
    df = binned_subgroup_dge_deseq2(
        counts,
        resilient_idx=np.arange(12, dtype=int),
        vulnerable_idx=np.arange(12, 24, dtype=int),
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
    )
    assert "padj_fdr" in df.columns
    assert "padj_bh" not in df.columns  # legacy name should NOT appear
    # Sparse CT rows should be NaN-filled but still present (one row per gene).
    sparse_rows = df[df["cell_type"] == "CT1"]
    assert len(sparse_rows) == n_gene
    assert sparse_rows["padj_fdr"].isna().all()
    # Dense CT rows should have non-NaN p-values (or at most a few NaN from
    # DESeq2's own filtering; majority finite).
    dense_rows = df[df["cell_type"] == "CT0"]
    assert dense_rows["padj_fdr"].notna().sum() >= 1


def test_wasserstein_empty_full_returns_empty_dataframe_with_schema():
    """When return_full=True but no (CT, gene) has >=2 finite samples per group,
    the returned DataFrame is empty BUT has the expected column schema (so
    downstream concatenation/serialization doesn't break)."""
    from src.analysis.resilience_distributional import wasserstein_per_celltype
    arr = np.full((4, 2, 3), np.nan, dtype=np.float32)
    is_resilient = np.array([True, True, False, False])
    df = wasserstein_per_celltype(
        arr, is_resilient=is_resilient,
        cell_type_names=["CT0", "CT1"], gene_names=["G0", "G1", "G2"],
        return_full=True,
    )
    assert len(df) == 0
    for col in ("cell_type", "gene", "wasserstein_1", "n_resilient", "n_vulnerable"):
        assert col in df.columns


def test_recontrast_multi_output_empty_dict_raises():
    """multi_output={} (empty) is treated as caller error — not silently
    no-op."""
    npz_path = tmp_path = Path("/tmp/test_empty_multi.npz")
    rng = np.random.default_rng(0)
    np.savez(npz_path, subject_ids=np.array(["s0", "s1"], dtype=object),
             attribution=rng.standard_normal((2, 3)).astype(np.float32))
    import pytest as _pytest
    with _pytest.raises(ValueError, match="multi_output is empty"):
        recontrast_one_npz(
            npz_path=npz_path, attribution_key="attribution",
            resilient_ids=["s0"], vulnerable_ids=["s1"],
            ct_names=["CT0", "CT1", "CT2"], gene_names=None,
            out_dir=Path("/tmp/test_empty_multi_out"), splitter_name="t",
            multi_output={},
        )


def test_recontrast_writes_ccc_binned_for_square_3d_npz(tmp_path):
    """include_methods=('ccc_binned',) with a per-edge 3D (n_subj, n_ct, n_ct)
    array writes ccc_binned.csv via binned_subgroup_ccc."""
    rng = np.random.default_rng(0)
    n_subj, n_ct = 20, 5
    subject_ids = np.array([f"S{i:02d}" for i in range(n_subj)], dtype=object)
    npz_path = tmp_path / "ccc.npz"
    # Per-edge CCC sub-array shape: (n_subj, n_src_ct, n_tgt_ct)
    np.savez(npz_path, subject_ids=subject_ids,
             attention=rng.standard_normal((n_subj, n_ct, n_ct)).astype(np.float32))
    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path, attribution_key="attention",
        resilient_ids=[f"S{i:02d}" for i in range(10)],
        vulnerable_ids=[f"S{i:02d}" for i in range(10, 20)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=None,  # CCC has no gene axis; ct_importance.csv uses CT-only path
        out_dir=out_dir, splitter_name="test",
        include_methods=("ct_importance", "ccc_binned"),
    )
    assert (out_dir / "ccc_binned.csv").is_file()
    df = pd.read_csv(out_dir / "ccc_binned.csv")
    for col in ("ct_source", "ct_target", "mean_resilient", "mean_vulnerable",
                "p_wilcoxon", "padj_bh"):
        assert col in df.columns
    assert len(df) == n_ct * n_ct  # one row per (src, tgt) pair


def test_recontrast_writes_wasserstein_when_requested(tmp_path):
    """include_methods=('wasserstein',) writes a per-(CT, gene) W-1 distance CSV
    with columns: cell_type, gene, wasserstein_1, n_resilient, n_vulnerable."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 20, 3, 8
    subject_ids = np.array([f"S{i:02d}" for i in range(n_subj)], dtype=object)
    npz_path = tmp_path / "test.npz"
    np.savez(npz_path, subject_ids=subject_ids,
             attributions=rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float32))
    out_dir = tmp_path / "out"
    recontrast_one_npz(
        npz_path=npz_path, attribution_key="attributions",
        resilient_ids=[f"S{i:02d}" for i in range(10)],
        vulnerable_ids=[f"S{i:02d}" for i in range(10, 20)],
        ct_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{j}" for j in range(n_gene)],
        out_dir=out_dir, splitter_name="test",
        include_methods=("wasserstein",),
    )
    assert (out_dir / "wasserstein.csv").is_file()
    df = pd.read_csv(out_dir / "wasserstein.csv")
    for col in ("cell_type", "gene", "wasserstein_1", "n_resilient", "n_vulnerable"):
        assert col in df.columns
    assert (df["wasserstein_1"] >= 0).all()


def test_sae_dispatcher_is_picklable_for_process_pool():
    """C4 fix: _SAEDispatcher (callable class capturing canonical_order) must
    survive a pickle round-trip so it can be sent to ProcessPoolExecutor."""
    import pickle
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from scripts.resdec_mhe.resilience_ops.run_multi_splitter_recontrast import (
        _SAEDispatcher,
    )
    dispatcher = _SAEDispatcher(["s0", "s1", "s2"])
    rehydrated = pickle.loads(pickle.dumps(dispatcher))
    assert rehydrated.canonical_order == ["s0", "s1", "s2"]
