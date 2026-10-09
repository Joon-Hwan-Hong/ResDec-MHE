"""Tests for ``scripts/resdec_mhe/resilience_ops/run_cohort_inference.py``.

Covers:
- ``METHOD_DISPATCH`` contract: all 8 helpers wired with the correct
  ``per_ct_only`` flag.
- ``_broadcast_per_ct_to_per_ct_gene``: per-CT row replicates across
  ``gene_names`` with constant numerics; raises when 'gene' already present.
- ``_wrap_per_ct_helper``: adapter calls helper then broadcasts.
- ``_run_one_method``: end-to-end with a synthetic per-(CT, gene) helper
  (mocked into METHOD_DISPATCH) producing the expected dict structure.
- ``main()``: full driver invocation with synthetic inputs writes
  ``per_ct_gene.csv``, ``stability.csv``, ``provenance.json``, and a
  manifest record under ``tier=cohort_inference``.
- Per-CT path: ``main()`` for a per-CT helper writes ``per_ct.csv`` AND a
  broadcast ``per_ct_gene.csv`` (same effect_size / p across genes within CT).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "run_cohort_inference.py"
)


@pytest.fixture(scope="module")
def mod():
    """Import the driver under a stable module name."""
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location(
        "run_cohort_inference", SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_cohort_inference"] = module
    spec.loader.exec_module(module)
    return module


def _make_inputs(
    tmp_path: Path,
    *,
    n_subj: int = 30,
    n_ct: int = 2,
    n_gene: int = 3,
    seed: int = 0,
) -> dict[str, Path]:
    """Build a synthetic cohort + pseudobulk fixture mirroring the production
    layout (cohort_parquet + precomputed/<sid>.pt + gene_names.npy).
    """
    import torch

    rng = np.random.default_rng(seed)
    subject_ids = [f"S{i:04d}" for i in range(n_subj)]

    # Cohort metadata.
    cohort_df = pd.DataFrame(
        {
            "ROSMAP_IndividualID": subject_ids,
            "cogn_global": rng.standard_normal(n_subj),
            "gpath": rng.uniform(0.1, 4.0, n_subj),
            "age_death": rng.uniform(70, 95, n_subj),
            "msex": rng.integers(0, 2, n_subj),
            "educ": rng.integers(8, 21, n_subj),
            "apoe_genotype": rng.choice([33.0, 34.0, 44.0], size=n_subj),
        }
    )
    cohort_parquet = tmp_path / "metadata_cohort_filtered.parquet"
    cohort_df.to_parquet(cohort_parquet, index=False)

    # gene_names.npy
    gene_names = [f"G{i:03d}" for i in range(n_gene)]
    gene_names_npy = tmp_path / "gene_names.npy"
    np.save(gene_names_npy, np.array(gene_names, dtype=object))

    # Per-subject pseudobulk .pt files (n_ct, n_gene tensors).
    precomputed_dir = tmp_path / "precomputed"
    precomputed_dir.mkdir()
    for sid in subject_ids:
        pb = rng.standard_normal((n_ct, n_gene)).astype(np.float64)
        torch.save({"pseudobulk": torch.from_numpy(pb)},
                   precomputed_dir / f"{sid}.pt")

    return {
        "cohort_parquet": cohort_parquet,
        "gene_names_npy": gene_names_npy,
        "precomputed_dir": precomputed_dir,
    }


def _fake_per_ct_gene_helper(
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Per-(CT, gene) deterministic synthetic helper."""
    pb = np.asarray(pseudobulk)
    n_subj, n_ct, n_gene = pb.shape
    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if gene_names is None:
        gene_names = [f"G{i}" for i in range(n_gene)]
    rows = []
    rng = np.random.default_rng(int(n_subj))
    for ct in cell_type_names:
        for gene in gene_names:
            q = float(rng.beta(0.5, 1.0))
            rows.append(
                {
                    "cell_type": ct,
                    "gene": gene,
                    "effect_size": float(rng.standard_normal()),
                    "effect_sign": 1.0,
                    "p": float(rng.uniform(0, 1)),
                    "q_storey": q,
                    "q_per_ct_bh": q,
                    "n_used": n_subj,
                }
            )
    return pd.DataFrame(rows)


def _fake_per_ct_helper(
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Per-CT-only deterministic synthetic helper (no 'gene' column)."""
    pb = np.asarray(pseudobulk)
    n_subj, n_ct, _ = pb.shape
    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    rows = []
    rng = np.random.default_rng(int(n_subj) + 17)
    for ct in cell_type_names:
        q = float(rng.beta(0.5, 1.0))
        rows.append(
            {
                "cell_type": ct,
                "effect_size": float(abs(rng.standard_normal())),
                "effect_sign": 1.0,
                "p": float(rng.uniform(0, 1)),
                "q_storey": q,
                "q_per_ct_bh": q,
                "n_used": n_subj,
            }
        )
    return pd.DataFrame(rows)


def test_method_dispatch_has_8_methods(mod):
    """Sanity: dispatch table has exactly the 8 plan-prescribed methods."""
    expected = {
        "interaction_term_de", "formal_mediation", "quantile_regression",
        "gcm_independence", "mmd_permutation", "causal_forest",
        "bayesian_hierarchical", "per_gene_cmi",
    }
    assert set(mod.METHOD_DISPATCH) == expected


def test_method_dispatch_per_ct_flags(mod):
    """Per-CT-only flag is True for causal_forest + mmd_permutation only."""
    expected_per_ct = {"causal_forest", "mmd_permutation"}
    for name, (_fn, per_ct_only, _cite) in mod.METHOD_DISPATCH.items():
        assert per_ct_only == (name in expected_per_ct), (
            f"{name}: per_ct_only={per_ct_only}, "
            f"expected {name in expected_per_ct}"
        )


def test_method_dispatch_callables_exist(mod):
    """Each entry's callable must be callable + carry a __name__."""
    for name, (fn, _per_ct, _cite) in mod.METHOD_DISPATCH.items():
        assert callable(fn), f"{name}: not callable"
        assert hasattr(fn, "__name__"), f"{name}: missing __name__"


def test_broadcast_replicates_and_constant(mod):
    """Per-CT input replicated across gene_names with constant numerics
    within each CT row."""
    df = pd.DataFrame(
        {
            "cell_type": ["CT0", "CT1"],
            "effect_size": [0.7, 1.3],
            "effect_sign": [1.0, -1.0],
            "p": [0.05, 0.5],
            "q_storey": [0.10, 0.20],
            "q_per_ct_bh": [0.10, 0.20],
        }
    )
    gene_names = ["G0", "G1", "G2"]
    out = mod._broadcast_per_ct_to_per_ct_gene(df, gene_names=gene_names)
    assert list(out.columns)[:2] == ["cell_type", "gene"]
    assert len(out) == 2 * 3
    # CT0 / G0..G2 share effect_size 0.7
    ct0 = out[out["cell_type"] == "CT0"]
    assert set(ct0["gene"]) == set(gene_names)
    assert (ct0["effect_size"] == 0.7).all()
    assert (ct0["p"] == 0.05).all()
    # CT1 / G0..G2 share effect_size 1.3
    ct1 = out[out["cell_type"] == "CT1"]
    assert (ct1["effect_size"] == 1.3).all()
    assert (ct1["effect_sign"] == -1.0).all()


def test_broadcast_rejects_gene_column(mod):
    """ValueError if input already has 'gene' column."""
    df = pd.DataFrame({"cell_type": ["CT0"], "gene": ["G0"], "p": [0.1]})
    with pytest.raises(ValueError, match="already has a 'gene' column"):
        mod._broadcast_per_ct_to_per_ct_gene(df, gene_names=["G0"])


def test_broadcast_rejects_missing_cell_type(mod):
    """ValueError when 'cell_type' column missing."""
    df = pd.DataFrame({"foo": ["X"], "p": [0.1]})
    with pytest.raises(ValueError, match="missing 'cell_type'"):
        mod._broadcast_per_ct_to_per_ct_gene(df, gene_names=["G0"])


def test_wrap_per_ct_helper_calls_then_broadcasts(mod):
    """Adapter invokes the helper, then broadcasts the result across genes."""
    n_subj, n_ct, n_gene = 30, 3, 4
    pb = np.zeros((n_subj, n_ct, n_gene))
    cohort_df = pd.DataFrame(
        {"ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
         "cogn_global": np.zeros(n_subj),
         "gpath": np.ones(n_subj)}
    )
    gene_names = [f"G{i}" for i in range(n_gene)]
    adapted = mod._wrap_per_ct_helper(_fake_per_ct_helper, gene_names=gene_names)
    out = adapted(pb, cohort_df)
    assert "gene" in out.columns
    assert len(out) == n_ct * n_gene
    assert adapted.__wrapped__ is _fake_per_ct_helper


def test_run_one_method_dispatches_per_ct_gene(mod, monkeypatch):
    """Dispatch for a non-per-CT helper returns dict with main/stability;
    per_ct_native is None."""
    fake_dispatch = {
        "fake_per_ct_gene": (_fake_per_ct_gene_helper, False, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(1)
    pb = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = pd.DataFrame({
        "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
        "cogn_global": rng.standard_normal(n_subj),
        "gpath": rng.uniform(0.1, 4.0, n_subj),
    })
    res, per_ct_native, runtime = mod._run_one_method(
        method="fake_per_ct_gene",
        pseudobulk=pb,
        cohort_df=cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_bootstrap=2,
        q_threshold=0.50,
        n_jobs=1,
        seed=0,
    )
    assert per_ct_native is None
    assert isinstance(runtime, float)
    assert runtime >= 0
    assert set(res.keys()) == {"main", "stability"}
    assert len(res["main"]) == n_ct * n_gene
    assert len(res["stability"]) == n_ct * n_gene


def test_run_one_method_dispatches_per_ct(mod, monkeypatch):
    """Dispatch for a per-CT helper returns per_ct_native (length n_ct) AND
    broadcast main (length n_ct * n_gene)."""
    fake_dispatch = {
        "fake_per_ct": (_fake_per_ct_helper, True, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(2)
    pb = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = pd.DataFrame({
        "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
        "cogn_global": rng.standard_normal(n_subj),
        "gpath": rng.uniform(0.1, 4.0, n_subj),
    })
    res, per_ct_native, runtime = mod._run_one_method(
        method="fake_per_ct",
        pseudobulk=pb,
        cohort_df=cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_bootstrap=2,
        q_threshold=0.50,
        n_jobs=1,
        seed=0,
    )
    assert per_ct_native is not None
    assert len(per_ct_native) == n_ct
    assert "gene" not in per_ct_native.columns
    assert len(res["main"]) == n_ct * n_gene
    assert "gene" in res["main"].columns


def _invoke_main(mod, args_dict, monkeypatch):
    argv = ["run_cohort_inference"]
    for k, v in args_dict.items():
        argv.append(f"--{k}={v}")
    monkeypatch.setattr(sys, "argv", argv)
    return mod.main()


def test_main_writes_outputs_for_per_ct_gene(mod, tmp_path, monkeypatch):
    """End-to-end main() with a per-(CT, gene) helper writes
    per_ct_gene.csv, stability.csv, provenance.json, and 2 manifest
    records (per_ct_gene + stability)."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    fake_dispatch = {
        "fake_per_ct_gene": (_fake_per_ct_gene_helper, False, [
            {"author": "T", "venue": "V", "title": "T", "id": "X"},
        ]),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    # Patch CELL_TYPE_ORDER reference so the n_ct=2 fixture matches.
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])

    rc = _invoke_main(
        mod,
        {
            "method": "fake_per_ct_gene",
            "n-bootstrap": 2,
            "q-threshold": 0.50,
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
        },
        monkeypatch,
    )
    assert rc == 0
    method_dir = out_base / "fake_per_ct_gene"
    assert (method_dir / "per_ct_gene.csv").is_file()
    assert (method_dir / "stability.csv").is_file()
    assert (method_dir / "provenance.json").is_file()
    assert not (method_dir / "per_ct.csv").exists()

    # Manifest contract: 2 records (per_ct_gene + stability).
    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    assert len(records) == 2
    file_types = sorted(r["file_type"] for r in records)
    assert file_types == ["per_ct_gene", "stability"]
    for r in records:
        assert r["tier"] == "cohort_inference"
        assert r["method"] == "fake_per_ct_gene"
        assert Path(r["path"]).is_file()


def test_main_writes_per_ct_for_per_ct_only(mod, tmp_path, monkeypatch):
    """End-to-end main() with a per-CT-only helper writes per_ct.csv AND
    a broadcast per_ct_gene.csv (effect_size constant across genes within
    each CT). 3 manifest records (per_ct_gene + per_ct + stability)."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    fake_dispatch = {
        "fake_per_ct": (_fake_per_ct_helper, True, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])

    rc = _invoke_main(
        mod,
        {
            "method": "fake_per_ct",
            "n-bootstrap": 2,
            "q-threshold": 0.50,
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
        },
        monkeypatch,
    )
    assert rc == 0
    method_dir = out_base / "fake_per_ct"
    assert (method_dir / "per_ct_gene.csv").is_file()
    assert (method_dir / "stability.csv").is_file()
    assert (method_dir / "per_ct.csv").is_file()
    assert (method_dir / "provenance.json").is_file()

    # Broadcast invariant: within each CT, every gene row has the same p.
    broadcast = pd.read_csv(method_dir / "per_ct_gene.csv")
    for ct, group in broadcast.groupby("cell_type"):
        assert group["p"].nunique() == 1, f"{ct}: p varies across genes"
        assert group["effect_size"].nunique() == 1
    per_ct = pd.read_csv(method_dir / "per_ct.csv")
    assert "gene" not in per_ct.columns
    assert len(per_ct) == 2  # n_ct

    # Manifest contract: 3 records.
    records = json.loads(manifest_path.read_text())["records"]
    assert len(records) == 3
    file_types = sorted(r["file_type"] for r in records)
    assert file_types == ["per_ct", "per_ct_gene", "stability"]


def test_main_provenance_has_canonical_schema(mod, tmp_path, monkeypatch):
    """provenance.json carries method, config, deps, lit_citations,
    produced_at (ISO 8601 UTC), runtime_sec."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    fake_dispatch = {
        "fake_per_ct_gene": (_fake_per_ct_gene_helper, False, [
            {"author": "Auth", "venue": "Venue", "title": "T", "id": "ID"},
        ]),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])

    rc = _invoke_main(
        mod,
        {
            "method": "fake_per_ct_gene",
            "n-bootstrap": 1,
            "q-threshold": 0.50,
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
        },
        monkeypatch,
    )
    assert rc == 0
    prov = json.loads(
        (out_base / "fake_per_ct_gene" / "provenance.json").read_text()
    )
    for k in (
        "method", "config", "deps", "lit_citations", "produced_at",
        "runtime_sec",
    ):
        assert k in prov, f"missing key {k} in provenance.json"
    assert prov["method"] == "fake_per_ct_gene"
    assert prov["produced_at"].endswith("Z")  # ISO 8601 UTC
    assert prov["lit_citations"][0]["id"] == "ID"
    assert prov["config"]["n_bootstrap"] == 1
    assert prov["config"]["n_subj"] == 30


def test_main_invalid_method_rejected_by_argparse(mod, tmp_path, monkeypatch):
    """argparse rejects unknown --method values."""
    paths = _make_inputs(tmp_path, n_subj=10, n_ct=2, n_gene=3, seed=0)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    argv = [
        "run_cohort_inference",
        "--method=not_a_real_method",
        f"--cohort-parquet={paths['cohort_parquet']}",
        f"--precomputed-dir={paths['precomputed_dir']}",
        f"--gene-names-npy={paths['gene_names_npy']}",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    # argparse exits 2 on parse error.
    assert exc.value.code == 2


# --------------------------------------------------------------------------- #
# Signature-based kwarg filtering (driver -> helper).                           #
# --------------------------------------------------------------------------- #
def test_filter_kwargs_drops_unaccepted(mod):
    """Filter keeps only the keys the helper signature declares."""

    def _helper(
        pseudobulk,
        cohort_df,
        *,
        cell_type_names=None,
        gene_names=None,
        n_jobs=-1,
    ):
        return pd.DataFrame()

    out = mod._filter_kwargs_for_helper(
        _helper,
        {
            "cell_type_names": ["CT0"],
            "gene_names": ["G0"],
            "n_jobs": 4,
            "seed": 42,             # not declared by _helper -> drop
            "unrelated_kwarg": 99,  # not declared -> drop
        },
    )
    assert out == {
        "cell_type_names": ["CT0"],
        "gene_names": ["G0"],
        "n_jobs": 4,
    }


def test_filter_kwargs_keeps_positional_or_keyword(mod):
    """``POSITIONAL_OR_KEYWORD`` parameters are accepted alongside
    ``KEYWORD_ONLY`` ones — Python's default kind for plain ``foo=1`` args."""

    def _helper_no_star(pseudobulk, cohort_df, n_jobs=-1):
        return pd.DataFrame()

    out = mod._filter_kwargs_for_helper(
        _helper_no_star,
        {"n_jobs": 8, "drop_me": "x"},
    )
    assert out == {"n_jobs": 8}


def test_filter_kwargs_drops_var_keyword(mod):
    """A helper declaring ``**kwargs`` does NOT opt into accepting unknown
    kwargs through this filter — the filter intentionally only respects
    explicit parameter names. Helpers wanting forward-compat absorption
    must opt out of strictness explicitly elsewhere.
    """

    def _helper_with_var_kwargs(
        pseudobulk, cohort_df, *, cell_type_names=None, **kwargs,
    ):
        return pd.DataFrame()

    out = mod._filter_kwargs_for_helper(
        _helper_with_var_kwargs,
        {"cell_type_names": ["CT0"], "extra": "value"},
    )
    assert out == {"cell_type_names": ["CT0"]}


def test_run_one_method_filters_unknown_kwargs(mod, monkeypatch):
    """End-to-end: the driver must not crash even when its kwargs superset
    contains entries the helper does not declare.

    The driver currently builds a superset {cell_type_names, gene_names,
    n_jobs, seed} and filters it through ``_filter_kwargs_for_helper``.
    ``_strict_no_seed_helper`` does NOT accept ``seed``; the driver must
    drop it silently before forwarding."""
    seen_kwargs: list[set[str]] = []

    def _strict_no_seed_helper(
        pseudobulk,
        cohort_df,
        *,
        cell_type_names=None,
        gene_names=None,
        n_jobs=-1,
    ):
        # `seed` is intentionally NOT in this signature; if the driver
        # forwards it, Python will raise TypeError before we get here.
        seen_kwargs.append({"cell_type_names", "gene_names", "n_jobs"})
        return _fake_per_ct_gene_helper(
            pseudobulk, cohort_df,
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            n_jobs=n_jobs,
        )

    fake_dispatch = {"strict_no_seed": (_strict_no_seed_helper, False, [])}
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(0)
    pb = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = pd.DataFrame({
        "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
        "cogn_global": rng.standard_normal(n_subj),
        "gpath": rng.uniform(0.1, 4.0, n_subj),
    })
    res, _, _ = mod._run_one_method(
        method="strict_no_seed",
        pseudobulk=pb,
        cohort_df=cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_bootstrap=2,
        q_threshold=0.50,
        n_jobs=1,
        seed=42,
    )
    assert set(res.keys()) == {"main", "stability"}
    # main + 2 bootstraps -> 3 calls; each one received the filtered set.
    assert len(seen_kwargs) == 3
    assert all(s == {"cell_type_names", "gene_names", "n_jobs"}
               for s in seen_kwargs)


# --------------------------------------------------------------------------- #
# --force / is_stale skip semantics (mirrors Tier-C extract pattern)           #
# --------------------------------------------------------------------------- #
def _run_main_for_force_tests(
    mod, paths, out_base, manifest_path, monkeypatch, *, extra_args=None,
):
    """Helper: invoke main() with the synthetic per-(CT, gene) helper +
    force / no-force toggling.

    Returns the rc int. Used by the four force-related tests below.
    """
    fake_dispatch = {
        "fake_per_ct_gene": (_fake_per_ct_gene_helper, False, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])

    args = {
        "method": "fake_per_ct_gene",
        "n-bootstrap": 2,
        "q-threshold": 0.50,
        "seed": 0,
        "n-jobs": 1,
        "load-jobs": 1,
        "out-base": out_base,
        "manifest-path": manifest_path,
        "cohort-parquet": paths["cohort_parquet"],
        "precomputed-dir": paths["precomputed_dir"],
        "gene-names-npy": paths["gene_names_npy"],
    }
    argv = ["run_cohort_inference"]
    for k, v in args.items():
        argv.append(f"--{k}={v}")
    for extra in extra_args or []:
        argv.append(extra)
    monkeypatch.setattr(sys, "argv", argv)
    return mod.main()


def test_force_flag_overwrites_existing(mod, tmp_path, monkeypatch):
    """existing output + --force -> overwrites without skip.

    First run produces fresh outputs. Second run with --force re-produces
    them; the per_ct_gene.csv must be re-written (mtime changes) and the
    manifest gains an additional pair of records (per_ct_gene + stability).
    """
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    # First run: cold start; emits fresh outputs.
    rc = _run_main_for_force_tests(
        mod, paths, out_base, manifest_path, monkeypatch,
    )
    assert rc == 0
    per_ct_gene_path = out_base / "fake_per_ct_gene" / "per_ct_gene.csv"
    assert per_ct_gene_path.is_file()
    n_records_before = len(json.loads(manifest_path.read_text())["records"])
    mtime_before = per_ct_gene_path.stat().st_mtime_ns

    # Second run: --force; must overwrite + emit a fresh manifest record set.
    # Wait a beat so mtime ns is guaranteed to differ on filesystems with
    # coarse mtime resolution.
    import time as _time
    _time.sleep(0.01)
    rc = _run_main_for_force_tests(
        mod, paths, out_base, manifest_path, monkeypatch,
        extra_args=["--force"],
    )
    assert rc == 0
    assert per_ct_gene_path.is_file()
    mtime_after = per_ct_gene_path.stat().st_mtime_ns
    assert mtime_after >= mtime_before, (
        "per_ct_gene.csv must be rewritten under --force"
    )
    n_records_after = len(json.loads(manifest_path.read_text())["records"])
    # --force appends another batch of records (per_ct_gene + stability).
    assert n_records_after >= n_records_before + 2


def test_no_force_skips_fresh_output(mod, tmp_path, monkeypatch):
    """existing fresh output (config_hash matches) + no --force -> skip.

    Second invocation with identical args must return 0 immediately and
    NOT re-write per_ct_gene.csv (mtime unchanged).
    """
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    rc = _run_main_for_force_tests(
        mod, paths, out_base, manifest_path, monkeypatch,
    )
    assert rc == 0
    per_ct_gene_path = out_base / "fake_per_ct_gene" / "per_ct_gene.csv"
    mtime_before = per_ct_gene_path.stat().st_mtime_ns
    n_records_before = len(json.loads(manifest_path.read_text())["records"])

    # Second invocation with identical args -> should skip.
    rc = _run_main_for_force_tests(
        mod, paths, out_base, manifest_path, monkeypatch,
    )
    assert rc == 0
    mtime_after = per_ct_gene_path.stat().st_mtime_ns
    assert mtime_after == mtime_before, (
        "skip path must not re-write per_ct_gene.csv"
    )
    n_records_after = len(json.loads(manifest_path.read_text())["records"])
    # Skip path adds NO additional manifest records.
    assert n_records_after == n_records_before


def test_no_force_raises_on_existing_no_manifest(mod, tmp_path, monkeypatch):
    """existing output, no manifest record -> FileExistsError.

    Models the case where the user manually placed a stale CSV at the
    output path without a corresponding manifest entry. The script MUST
    refuse to overwrite without explicit --force.
    """
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    # Simulate stale on-disk file with no manifest provenance.
    method_dir = out_base / "fake_per_ct_gene"
    method_dir.mkdir(parents=True, exist_ok=True)
    stale_csv = method_dir / "per_ct_gene.csv"
    stale_csv.write_text("cell_type,gene,p\nfoo,bar,0.5\n")
    # Manifest doesn't exist -> the is_stale skip is also bypassed and we
    # hit the FileExistsError branch.
    assert not manifest_path.is_file()

    with pytest.raises(FileExistsError, match="no fresh manifest record"):
        _run_main_for_force_tests(
            mod, paths, out_base, manifest_path, monkeypatch,
        )


def test_no_force_raises_on_existing_stale_manifest(mod, tmp_path, monkeypatch):
    """existing output + stale manifest record (different config_hash) ->
    FileExistsError.

    Models the case where the user changed args (e.g. n_bootstrap) and
    re-ran without --force; the basis_config hash differs so is_stale is
    True. Without --force we cannot distinguish "stale CSV wrt new args"
    from "I'm about to clobber valid output", so we raise.
    """
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    # First run with n_bootstrap=2.
    rc = _run_main_for_force_tests(
        mod, paths, out_base, manifest_path, monkeypatch,
    )
    assert rc == 0
    # Second run with n_bootstrap=4 (different basis_config hash).
    fake_dispatch = {
        "fake_per_ct_gene": (_fake_per_ct_gene_helper, False, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    argv = [
        "run_cohort_inference",
        "--method=fake_per_ct_gene",
        "--n-bootstrap=4",
        "--q-threshold=0.50",
        "--seed=0",
        "--n-jobs=1",
        "--load-jobs=1",
        f"--out-base={out_base}",
        f"--manifest-path={manifest_path}",
        f"--cohort-parquet={paths['cohort_parquet']}",
        f"--precomputed-dir={paths['precomputed_dir']}",
        f"--gene-names-npy={paths['gene_names_npy']}",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileExistsError, match="no fresh manifest record"):
        mod.main()


# --------------------------------------------------------------------------- #
# Bug 2: --stability-bootstrap (OUTER) / --n-bootstrap deprecation /           #
# inner-bootstrap surfacing into provenance.                                   #
# --------------------------------------------------------------------------- #
def _fake_per_ct_gene_helper_with_inner(
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    n_bootstrap: int = 300,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Per-(CT, gene) fake helper that DECLARES an inner ``n_bootstrap=300``
    default (mirrors quantile_regression) so the inner-bootstrap surfacing
    path is exercised."""
    return _fake_per_ct_gene_helper(
        pseudobulk, cohort_df,
        cell_type_names=cell_type_names, gene_names=gene_names, n_jobs=n_jobs,
    )


def test_inner_bootstrap_registry_matches_helper_defaults(mod):
    """``_inner_bootstrap_for`` reports the REAL leaf-helper defaults so the
    provenance audit value cannot drift from the helper."""
    assert mod._inner_bootstrap_for("quantile_regression") == {"n_bootstrap": 300}
    assert mod._inner_bootstrap_for("formal_mediation") == {"n_bootstrap": 1000}
    assert mod._inner_bootstrap_for("mmd_permutation") == {"n_perm": 1000}
    assert mod._inner_bootstrap_for("per_gene_cmi") == {"n_perm": 100}
    # Analytic-p / posterior methods: no inner resampling.
    assert mod._inner_bootstrap_for("gcm_independence") == {}
    assert mod._inner_bootstrap_for("interaction_term_de") == {}
    assert mod._inner_bootstrap_for("causal_forest") == {}
    assert mod._inner_bootstrap_for("bayesian_hierarchical") == {}


def test_stability_bootstrap_flag_and_inner_in_provenance(
    mod, tmp_path, monkeypatch
):
    """--stability-bootstrap drives the OUTER loop; the INNER bootstrap default
    + backend land in provenance.config and provenance top-level."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    fake_dispatch = {
        "fake_inner": (_fake_per_ct_gene_helper_with_inner, False, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    # The backend map is keyed by real method names; register the fake so the
    # log/provenance lookup resolves (defaults to 'unknown' otherwise).
    monkeypatch.setitem(mod.BACKEND_BY_METHOD, "fake_inner", "loky")

    rc = _invoke_main(
        mod,
        {
            "method": "fake_inner",
            "stability-bootstrap": 3,
            "q-threshold": 0.50,
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
        },
        monkeypatch,
    )
    assert rc == 0
    prov = json.loads(
        (out_base / "fake_inner" / "provenance.json").read_text()
    )
    # OUTER stability count surfaced both as the hash-basis n_bootstrap and the
    # unambiguous stability_bootstrap key.
    assert prov["config"]["n_bootstrap"] == 3
    assert prov["config"]["stability_bootstrap"] == 3
    assert prov["n_bootstrap_actual"] == 3
    # INNER method bootstrap default surfaced (the helper declares n_bootstrap=300).
    assert prov["config"]["inner_bootstrap"] == {"n_bootstrap": 300}
    assert prov["inner_bootstrap"] == {"n_bootstrap": 300}
    assert prov["config"]["backend"] == "loky"


def test_default_stability_bootstrap_zero_end_to_end(mod, tmp_path, monkeypatch):
    """Omitting --stability-bootstrap defaults to 0: the OUTER loop is skipped
    and selection_freq is an all-zeros placeholder (consistent with bayesian)."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    fake_dispatch = {
        "fake_inner": (_fake_per_ct_gene_helper_with_inner, False, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    monkeypatch.setitem(mod.BACKEND_BY_METHOD, "fake_inner", "loky")

    # NOTE: no --stability-bootstrap and no --n-bootstrap -> default 0.
    rc = _invoke_main(
        mod,
        {
            "method": "fake_inner",
            "q-threshold": 0.50,
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
        },
        monkeypatch,
    )
    assert rc == 0
    prov = json.loads(
        (out_base / "fake_inner" / "provenance.json").read_text()
    )
    assert prov["config"]["stability_bootstrap"] == 0
    assert prov["n_bootstrap_actual"] == 0
    # selection_freq all zeros (no outer loop ran).
    stab = pd.read_csv(out_base / "fake_inner" / "stability.csv")
    assert (stab["selection_freq"] == 0.0).all()


def test_deprecated_n_bootstrap_alias_maps_to_stability(
    mod, tmp_path, monkeypatch, caplog
):
    """--n-bootstrap (deprecated) maps to --stability-bootstrap and logs a
    deprecation line."""
    import logging

    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    fake_dispatch = {
        "fake_inner": (_fake_per_ct_gene_helper_with_inner, False, []),
    }
    monkeypatch.setattr(mod, "METHOD_DISPATCH", fake_dispatch)
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    monkeypatch.setitem(mod.BACKEND_BY_METHOD, "fake_inner", "loky")

    with caplog.at_level(logging.WARNING, logger="run_cohort_inference"):
        rc = _invoke_main(
            mod,
            {
                "method": "fake_inner",
                "n-bootstrap": 5,  # deprecated alias
                "q-threshold": 0.50,
                "seed": 0,
                "n-jobs": 1,
                "load-jobs": 1,
                "out-base": out_base,
                "manifest-path": manifest_path,
                "cohort-parquet": paths["cohort_parquet"],
                "precomputed-dir": paths["precomputed_dir"],
                "gene-names-npy": paths["gene_names_npy"],
            },
            monkeypatch,
        )
    assert rc == 0
    # Deprecation warning emitted.
    assert any("DEPRECATED" in rec.message for rec in caplog.records)
    # Alias value flowed through to the OUTER stability count.
    prov = json.loads(
        (out_base / "fake_inner" / "provenance.json").read_text()
    )
    assert prov["config"]["stability_bootstrap"] == 5
    assert prov["n_bootstrap_actual"] == 5


def test_broadcast_equals_wrap_per_ct_helper_main(mod):
    """The single-fit optimization reuses ``_broadcast_per_ct_to_per_ct_gene(
    per_ct_native)`` as the stability wrapper's main; that must equal what the
    old path produced via ``_wrap_per_ct_helper(helper)(...)``. Lock the
    equivalence so a future change to one path can't silently diverge."""
    df_per_ct = pd.DataFrame(
        {
            "cell_type": ["A", "B"],
            "ate": [0.2, -0.1],
            "ate_se": [0.05, 0.04],
            "p": [0.01, 0.2],
            "effect_size": [0.2, 0.1],
            "effect_sign": [1.0, -1.0],
            "q_storey": [0.02, 0.3],
            "q_per_ct_bh": [0.02, 0.3],
        }
    )
    gene_names = ["g0", "g1", "g2"]
    direct = mod._broadcast_per_ct_to_per_ct_gene(df_per_ct, gene_names=gene_names)
    via_adapter = mod._wrap_per_ct_helper(
        lambda *a, **k: df_per_ct, gene_names=gene_names
    )(np.zeros((4, 2, 3)), pd.DataFrame({"x": range(4)}))
    pd.testing.assert_frame_equal(
        direct.reset_index(drop=True), via_adapter.reset_index(drop=True)
    )


# --- the outcome / pathology column seam -------------------------------------
# The moderation package asks which cell types moderate pathology against an
# outcome. Which outcome is a driver-level choice, not a fact about the code, so
# these lock that the choice actually reaches the leaf helper AND that leaving it
# alone changes nothing about the deployed run, staleness hash included.

_RECORDED_HELPER_KWARGS: dict[str, object] = {}


def _recording_helper(
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Per-(CT, gene) helper that records the column names it was handed."""
    _RECORDED_HELPER_KWARGS["outcome_col"] = outcome_col
    _RECORDED_HELPER_KWARGS["pathology_col"] = pathology_col
    # Reading through the recorded names is the point: a driver that passed the
    # names but a frame without them would fail here rather than pass silently.
    _RECORDED_HELPER_KWARGS["outcome_mean"] = float(
        cohort_df[outcome_col].mean()
    )
    return _fake_per_ct_gene_helper(
        pseudobulk,
        cohort_df.rename(
            columns={outcome_col: "cogn_global", pathology_col: "gpath"}
        ),
        cell_type_names=cell_type_names,
        gene_names=gene_names,
        n_jobs=n_jobs,
    )


def test_default_run_hands_the_helper_the_deployed_column_names(mod, monkeypatch):
    """With no flags the helper receives 'cogn_global' / 'gpath', so the deployed
    Figure-2 path is unchanged."""
    _RECORDED_HELPER_KWARGS.clear()
    monkeypatch.setattr(
        mod, "METHOD_DISPATCH", {"rec": (_recording_helper, False, [])}
    )
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(5)
    cohort_df = pd.DataFrame({
        "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
        "cogn_global": rng.standard_normal(n_subj),
        "gpath": rng.uniform(0.1, 4.0, n_subj),
    })
    mod._run_one_method(
        method="rec",
        pseudobulk=rng.standard_normal((n_subj, n_ct, n_gene)),
        cohort_df=cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_bootstrap=0,
        q_threshold=0.50,
        n_jobs=1,
        seed=0,
    )
    assert _RECORDED_HELPER_KWARGS["outcome_col"] == "cogn_global"
    assert _RECORDED_HELPER_KWARGS["pathology_col"] == "gpath"


def test_named_columns_reach_the_leaf_helper(mod, monkeypatch):
    """A retargeted run must reach the LEAF. A driver that accepted the flags and
    dropped them would look identical from the outside and would silently report
    the level-target answer under a decline-target filename."""
    _RECORDED_HELPER_KWARGS.clear()
    monkeypatch.setattr(
        mod, "METHOD_DISPATCH", {"rec": (_recording_helper, False, [])}
    )
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(6)
    slope = rng.standard_normal(n_subj) * 0.15
    cohort_df = pd.DataFrame({
        "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
        "slope_cogn_global_resid_fold0": slope,
        "gpath": rng.uniform(0.1, 4.0, n_subj),
    })
    mod._run_one_method(
        method="rec",
        pseudobulk=rng.standard_normal((n_subj, n_ct, n_gene)),
        cohort_df=cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_bootstrap=0,
        q_threshold=0.50,
        n_jobs=1,
        seed=0,
        outcome_col="slope_cogn_global_resid_fold0",
    )
    assert (
        _RECORDED_HELPER_KWARGS["outcome_col"]
        == "slope_cogn_global_resid_fold0"
    )
    assert _RECORDED_HELPER_KWARGS["outcome_mean"] == pytest.approx(
        float(slope.mean())
    )


def test_load_inputs_names_the_missing_outcome_column(mod, tmp_path):
    """The pre-flight guard reports the CONFIGURED name and fires before the
    pseudobulk load, which is the expensive half."""
    paths = _make_inputs(tmp_path, n_subj=10, n_ct=2, n_gene=3, seed=0)
    with pytest.raises(ValueError, match="slope_cogn_global"):
        mod._load_inputs(
            cohort_parquet=paths["cohort_parquet"],
            precomputed_dir=paths["precomputed_dir"],
            gene_names_npy=paths["gene_names_npy"],
            n_jobs=1,
            outcome_col="slope_cogn_global",
        )


def test_default_run_leaves_the_staleness_basis_untouched(
    mod, tmp_path, monkeypatch
):
    """The manifest record's config for a DEFAULT run carries no outcome_col /
    pathology_col key. Adding them unconditionally would change every already
    computed method's config_hash and force the whole deployed consensus to
    recompute; this is the guard on that."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        mod, "METHOD_DISPATCH", {"rec": (_recording_helper, False, [])}
    )
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    rc = _invoke_main(
        mod,
        {
            "method": "rec",
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
        },
        monkeypatch,
    )
    assert rc == 0
    records = json.loads(manifest_path.read_text())["records"]
    # The hash the historical basis (method / n_bootstrap / q_threshold / seed /
    # n_jobs, and nothing else) would produce. A default run must still land on
    # exactly this value.
    expected_hash = mod.config_hash_of(
        {
            "method": "rec",
            "n_bootstrap": 0,
            "q_threshold": 0.10,
            "seed": 0,
            "n_jobs": 1,
        }
    )
    assert records
    for r in records:
        assert r["config_hash"] == expected_hash
    # Provenance still records the names, so a reader never has to infer the
    # estimand from a key's absence.
    prov = json.loads((out_base / "rec" / "provenance.json").read_text())
    assert prov["config"]["outcome_col"] == "cogn_global"
    assert prov["config"]["pathology_col"] == "gpath"


def test_retargeted_run_enters_the_staleness_basis(mod, tmp_path, monkeypatch):
    """A run against a different outcome column must be STALE against a level
    target artifact at the same path, so the column name enters the hash basis."""
    paths = _make_inputs(tmp_path, n_subj=30, n_ct=2, n_gene=3, seed=0)
    # Add a decline column to the fixture parquet.
    df = pd.read_parquet(paths["cohort_parquet"])
    df["slope_resid_fold0"] = np.linspace(-0.3, 0.3, len(df))
    df.to_parquet(paths["cohort_parquet"], index=False)

    out_base = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        mod, "METHOD_DISPATCH", {"rec": (_recording_helper, False, [])}
    )
    monkeypatch.setattr(mod, "CELL_TYPE_ORDER", ["CT0", "CT1"])
    rc = _invoke_main(
        mod,
        {
            "method": "rec",
            "seed": 0,
            "n-jobs": 1,
            "load-jobs": 1,
            "out-base": out_base,
            "manifest-path": manifest_path,
            "cohort-parquet": paths["cohort_parquet"],
            "precomputed-dir": paths["precomputed_dir"],
            "gene-names-npy": paths["gene_names_npy"],
            "outcome-col": "slope_resid_fold0",
        },
        monkeypatch,
    )
    assert rc == 0
    records = json.loads(manifest_path.read_text())["records"]
    assert records, "no manifest record written"
    level_hash = mod.config_hash_of(
        {
            "method": "rec",
            "n_bootstrap": 0,
            "q_threshold": 0.10,
            "seed": 0,
            "n_jobs": 1,
        }
    )
    decline_hash = mod.config_hash_of(
        {
            "method": "rec",
            "n_bootstrap": 0,
            "q_threshold": 0.10,
            "seed": 0,
            "n_jobs": 1,
            "outcome_col": "slope_resid_fold0",
        }
    )
    assert decline_hash != level_hash
    for r in records:
        assert r["config_hash"] == decline_hash
    prov = json.loads((out_base / "rec" / "provenance.json").read_text())
    assert prov["config"]["outcome_col"] == "slope_resid_fold0"
    # ``extra`` is merged at the payload's top level by write_provenance, so the
    # quick-grep copy lands beside ``config`` rather than under it.
    assert prov["outcome_col"] == "slope_resid_fold0"
    assert prov["pathology_col"] == "gpath"


def test_a_helper_override_the_helper_does_not_declare_raises(mod, monkeypatch):
    monkeypatch.setattr(mod, "METHOD_DISPATCH", {"rec": (_recording_helper, False, [])})
    n_subj = 10
    rng = np.random.default_rng(7)
    cohort_df = pd.DataFrame({
        "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
        "cogn_global": rng.standard_normal(n_subj),
        "gpath": rng.uniform(0.1, 4.0, n_subj),
    })
    with pytest.raises(ValueError, match="does not accept"):
        mod._run_one_method(
            method="rec", pseudobulk=rng.standard_normal((n_subj, 1, 2)), cohort_df=cohort_df,
            cell_type_names=["CT0"], gene_names=["G0", "G1"], n_bootstrap=0, q_threshold=0.5,
            n_jobs=1, seed=0, helper_overrides={"bca_ci": False},
        )
