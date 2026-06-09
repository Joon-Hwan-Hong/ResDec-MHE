"""Tests for src/analysis/cohort_inference/stability.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.cohort_inference.stability import with_stability


def _make_cohort_df(n: int, *, seed: int = 0) -> pd.DataFrame:
    """Build a minimal cohort_df with the columns required by the contract."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(n)],
            "cogn_global": rng.standard_normal(n),
            "gpath": rng.standard_normal(n),
        }
    )


def _fake_method_fn(
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    q_seed_offset: int = 0,
) -> pd.DataFrame:
    """Synthetic ``fit_<method>`` returning per-(CT, gene) DataFrame.

    Q-values are draws from a Beta distribution with the seed offset by
    ``q_seed_offset`` so two bootstraps return different q-values. The
    function uses ``np.random.default_rng`` keyed on (n_subj, q_seed_offset)
    so identical inputs always produce identical outputs.
    """
    pb = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pb.shape
    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if gene_names is None:
        gene_names = [f"G{i}" for i in range(n_gene)]
    rng = np.random.default_rng(int(n_subj) + q_seed_offset * 1009)
    rows = []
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
                }
            )
    return pd.DataFrame(rows)


def _strict_method_fn(
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
) -> pd.DataFrame:
    """All q_storey ≈ 0.05 (between 0.01 and 0.50 thresholds)."""
    pb = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pb.shape
    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if gene_names is None:
        gene_names = [f"G{i}" for i in range(n_gene)]
    rows = []
    for ct in cell_type_names:
        for gene in gene_names:
            rows.append(
                {
                    "cell_type": ct,
                    "gene": gene,
                    "effect_size": 0.1,
                    "effect_sign": 1.0,
                    "p": 0.05,
                    "q_storey": 0.05,
                    "q_per_ct_bh": 0.05,
                }
            )
    return pd.DataFrame(rows)


def test_with_stability_returns_main_and_stability():
    """Wrapper returns dict with both 'main' and 'stability' keys."""
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(0)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj)

    wrapped = with_stability(
        _fake_method_fn,
        n_bootstrap=10,
        q_threshold=0.10,
        n_jobs=1,
        seed=42,
    )
    out = wrapped(pseudobulk, cohort_df)

    assert isinstance(out, dict)
    assert set(out.keys()) == {"main", "stability"}
    assert isinstance(out["main"], pd.DataFrame)
    assert isinstance(out["stability"], pd.DataFrame)

    # Main pass-through must be identical to a direct call.
    expected_main = _fake_method_fn(pseudobulk, cohort_df)
    pd.testing.assert_frame_equal(
        out["main"].reset_index(drop=True),
        expected_main.reset_index(drop=True),
    )

    # Stability table has the documented columns.
    assert list(out["stability"].columns) == [
        "cell_type",
        "gene",
        "selection_freq",
    ]
    # One row per (CT, gene).
    assert len(out["stability"]) == n_ct * n_gene


def test_selection_freq_in_zero_one():
    """All selection_freq values lie in [0, 1]."""
    n_subj, n_ct, n_gene = 40, 3, 4
    rng = np.random.default_rng(1)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=1)

    wrapped = with_stability(
        _fake_method_fn,
        n_bootstrap=20,
        q_threshold=0.10,
        n_jobs=1,
        seed=7,
    )
    out = wrapped(pseudobulk, cohort_df)
    freq = out["stability"]["selection_freq"].to_numpy()
    assert np.all(freq >= 0.0)
    assert np.all(freq <= 1.0)


def test_q_threshold_parameter_respected():
    """Relaxed q_threshold=0.50 yields HIGHER selection_freq than q_threshold=0.01.

    Using ``_strict_method_fn`` which always returns q_storey=0.05:
      - q_threshold=0.50 ⇒ all (CT, gene) "selected" each bootstrap ⇒ freq = 1.
      - q_threshold=0.01 ⇒ no (CT, gene) "selected" each bootstrap ⇒ freq = 0.
    """
    n_subj, n_ct, n_gene = 25, 2, 2
    rng = np.random.default_rng(2)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=2)

    relaxed = with_stability(
        _strict_method_fn,
        n_bootstrap=5,
        q_threshold=0.50,
        n_jobs=1,
        seed=42,
    )(pseudobulk, cohort_df)
    strict = with_stability(
        _strict_method_fn,
        n_bootstrap=5,
        q_threshold=0.01,
        n_jobs=1,
        seed=42,
    )(pseudobulk, cohort_df)

    relaxed_mean = relaxed["stability"]["selection_freq"].mean()
    strict_mean = strict["stability"]["selection_freq"].mean()
    assert relaxed_mean > strict_mean
    # With this synthetic method, the bound is tight: 1.0 vs 0.0.
    assert np.isclose(relaxed_mean, 1.0)
    assert np.isclose(strict_mean, 0.0)


def test_reproducibility_under_fixed_seed():
    """Two runs with same seed produce identical stability output."""
    n_subj, n_ct, n_gene = 30, 2, 3
    rng = np.random.default_rng(3)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=3)

    wrapped = with_stability(
        _fake_method_fn,
        n_bootstrap=10,
        q_threshold=0.10,
        n_jobs=1,
        seed=99,
    )
    out_a = wrapped(pseudobulk, cohort_df)
    out_b = wrapped(pseudobulk, cohort_df)

    pd.testing.assert_frame_equal(
        out_a["stability"].reset_index(drop=True),
        out_b["stability"].reset_index(drop=True),
    )


def test_n_bootstrap_parameter_respected():
    """With n_bootstrap=50, method_fn is called 51 times (50 boots + 1 main)."""
    call_count = {"n": 0}

    def counting_method_fn(
        pseudobulk: np.ndarray,
        cohort_df: pd.DataFrame,
        *,
        cell_type_names: list[str] | None = None,
        gene_names: list[str] | None = None,
    ) -> pd.DataFrame:
        call_count["n"] += 1
        return _fake_method_fn(
            pseudobulk,
            cohort_df,
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            q_seed_offset=call_count["n"],
        )

    n_subj, n_ct, n_gene = 25, 1, 2
    rng = np.random.default_rng(4)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=4)

    wrapped = with_stability(
        counting_method_fn,
        n_bootstrap=50,
        q_threshold=0.10,
        n_jobs=1,
        seed=0,
    )
    out = wrapped(pseudobulk, cohort_df)

    # n_jobs=1 calls inline: one main + 50 bootstrap iterations.
    assert call_count["n"] == 51
    # And the recorded n_bootstrap is reflected on the stability frame's attrs
    # for downstream provenance.
    assert out["stability"].attrs.get("n_bootstrap") == 50


def test_subject_bootstrap_uses_replacement():
    """The wrapper samples n_subj indices WITH replacement per bootstrap.

    We capture the cohort_df slices passed to method_fn in bootstrap iterations
    and assert at least one duplicate ROSMAP_IndividualID appears (with very
    high probability under sampling-with-replacement of n_subj=30 indices).
    """
    captured: list[pd.DataFrame] = []

    def capturing_method_fn(
        pseudobulk: np.ndarray,
        cohort_df: pd.DataFrame,
        *,
        cell_type_names: list[str] | None = None,
        gene_names: list[str] | None = None,
    ) -> pd.DataFrame:
        captured.append(cohort_df.copy())
        return _fake_method_fn(
            pseudobulk,
            cohort_df,
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            q_seed_offset=len(captured),
        )

    n_subj, n_ct, n_gene = 30, 1, 2
    rng = np.random.default_rng(5)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=5)

    wrapped = with_stability(
        capturing_method_fn,
        n_bootstrap=5,
        q_threshold=0.10,
        n_jobs=1,
        seed=11,
    )
    wrapped(pseudobulk, cohort_df)

    # captured[0] is the main pass-through (no bootstrapping). Bootstrap
    # iterations are captured[1:].
    boot_frames = captured[1:]
    assert len(boot_frames) == 5
    # In subject-bootstrap with replacement, every iteration with n_subj >= 20
    # has duplicates with probability essentially 1 (P(no dup) ~ 1e-6 at n=30
    # by birthday-coupon bound). At least one of the 5 iterations must show
    # a duplicate.
    has_dup = False
    for boot_df in boot_frames:
        ids = boot_df["ROSMAP_IndividualID"].tolist()
        # Each bootstrap subset's len equals the cohort length (sample-n_subj).
        assert len(ids) == n_subj
        if len(set(ids)) < n_subj:
            has_dup = True
            break
    assert has_dup


def test_method_fn_kwargs_forwarded():
    """Extra kwargs to wrapped(...) propagate to method_fn for both main and bootstrap."""
    seen_kwargs: list[dict] = []

    def kwarg_capture_method_fn(
        pseudobulk: np.ndarray,
        cohort_df: pd.DataFrame,
        *,
        cell_type_names: list[str] | None = None,
        gene_names: list[str] | None = None,
        custom_kw: int = 0,
    ) -> pd.DataFrame:
        seen_kwargs.append(
            {
                "cell_type_names": cell_type_names,
                "gene_names": gene_names,
                "custom_kw": custom_kw,
            }
        )
        return _fake_method_fn(
            pseudobulk,
            cohort_df,
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            q_seed_offset=len(seen_kwargs),
        )

    n_subj, n_ct, n_gene = 20, 1, 2
    rng = np.random.default_rng(6)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=6)

    wrapped = with_stability(
        kwarg_capture_method_fn,
        n_bootstrap=3,
        q_threshold=0.10,
        n_jobs=1,
        seed=22,
    )
    wrapped(
        pseudobulk,
        cohort_df,
        cell_type_names=["CTa"],
        gene_names=["G_left", "G_right"],
        custom_kw=7,
    )

    assert len(seen_kwargs) == 1 + 3  # 1 main + 3 bootstraps
    for kw in seen_kwargs:
        assert kw["cell_type_names"] == ["CTa"]
        assert kw["gene_names"] == ["G_left", "G_right"]
        assert kw["custom_kw"] == 7


def test_stability_returns_one_row_per_ct_gene_pair():
    """The stability table has exactly n_ct * n_gene rows aligned to (CT, gene).

    Also: cell_type / gene columns match the union of (CT, gene) emitted by
    method_fn across bootstraps; selection_freq for an unseen pair is 0.
    """
    n_subj, n_ct, n_gene = 25, 4, 5
    rng = np.random.default_rng(7)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=7)

    wrapped = with_stability(
        _fake_method_fn,
        n_bootstrap=8,
        q_threshold=0.10,
        n_jobs=1,
        seed=42,
    )
    out = wrapped(pseudobulk, cohort_df)
    stab = out["stability"]
    assert len(stab) == n_ct * n_gene
    # Every CT × gene combination appears exactly once.
    pair_counts = stab.groupby(["cell_type", "gene"]).size()
    assert (pair_counts == 1).all()


def test_n_bootstrap_zero_yields_zero_freq():
    """n_bootstrap=0 ⇒ no bootstrap calls; selection_freq column all zero."""
    n_subj, n_ct, n_gene = 15, 2, 2
    rng = np.random.default_rng(8)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = _make_cohort_df(n_subj, seed=8)

    wrapped = with_stability(
        _fake_method_fn,
        n_bootstrap=0,
        q_threshold=0.10,
        n_jobs=1,
        seed=42,
    )
    out = wrapped(pseudobulk, cohort_df)
    freq = out["stability"]["selection_freq"].to_numpy()
    assert freq.size == n_ct * n_gene
    assert np.all(freq == 0.0)


def test_with_stability_precomputed_main_skips_main_refit():
    """precomputed_main is used as the main result without calling method_fn; at
    n_bootstrap=0 the method is never fit (the per-CT single-fit optimization)."""

    def _boom(pseudobulk, cohort_df, **kwargs):
        raise AssertionError("method_fn was refit despite precomputed_main")

    pre = pd.DataFrame(
        {
            "cell_type": ["A", "A"],
            "gene": ["g0", "g1"],
            "q_storey": [0.5, 0.5],
            "effect_sign": [1.0, 1.0],
        }
    )
    wrapped = with_stability(_boom, n_bootstrap=0, seed=0)
    pseudobulk = np.zeros((6, 1, 2))
    cohort_df = _make_cohort_df(6)
    out = wrapped(pseudobulk, cohort_df, precomputed_main=pre)
    pd.testing.assert_frame_equal(out["main"], pre)
    assert (out["stability"]["selection_freq"] == 0.0).all()


def test_with_stability_precomputed_main_matches_recompute():
    """Passing precomputed_main yields byte-identical main AND a non-trivial,
    byte-identical stability frame vs letting the wrapper recompute the main,
    bootstrap loop included. The method here is keyed on the resample CONTENT
    (not call order), so distinct bootstrap resamples give distinct q-values
    (non-degenerate stability) while the reuse and recompute paths still match —
    the byte-identity that the per-CT single-fit optimization relies on."""

    def _content_method_fn(pseudobulk, cohort_df, **kwargs):
        pb = np.asarray(pseudobulk, dtype=np.float64)
        _, n_ct, n_gene = pb.shape
        rows = []
        for c in range(n_ct):
            for g in range(n_gene):
                q = float(abs(np.tanh(pb[:, c, g].sum())))
                rows.append(
                    {
                        "cell_type": f"CT{c}",
                        "gene": f"G{g}",
                        "effect_size": 0.1,
                        "effect_sign": 1.0,
                        "p": q,
                        "q_storey": q,
                        "q_per_ct_bh": q,
                    }
                )
        return pd.DataFrame(rows)

    rng = np.random.default_rng(1)
    pseudobulk = rng.standard_normal((10, 2, 2))
    cohort_df = _make_cohort_df(10)
    wrapped = with_stability(
        _content_method_fn, n_bootstrap=5, q_threshold=0.5, n_jobs=1, seed=1
    )
    main = _content_method_fn(pseudobulk, cohort_df)
    out_pre = wrapped(pseudobulk, cohort_df, precomputed_main=main)
    out_cmp = wrapped(pseudobulk, cohort_df)
    pd.testing.assert_frame_equal(out_pre["main"], out_cmp["main"])
    pd.testing.assert_frame_equal(out_pre["stability"], out_cmp["stability"])
