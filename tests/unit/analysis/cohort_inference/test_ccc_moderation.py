import numpy as np
import pandas as pd
import pytest
import torch
from src.analysis.cohort_inference.ccc_moderation import (
    _permute_within_strata,
    assemble_channel_matrix,
    build_confounds,
    fit_ccc_channel,
    permutation_null_channel,
)

def _design_inputs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    gpath = rng.standard_normal(n)
    X = rng.standard_normal(n)
    comp_s = rng.standard_normal(n); comp_t = rng.standard_normal(n); size = rng.standard_normal(n)
    return gpath, X, comp_s, comp_t, size, rng

def test_fit_recovers_planted_beta_int():
    gpath, X, comp_s, comp_t, size, rng = _design_inputs()
    true_b = 0.7
    cogn = 1.0 - 0.5*gpath + 0.2*X + true_b*(gpath*X) + 0.3*comp_s + rng.standard_normal(len(X))*0.3
    row = fit_ccc_channel(cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size)
    assert abs(row["beta_int"] - true_b) < 0.1
    assert np.isfinite(row["p_hc3"]) and np.isfinite(row["se_int"])
    assert row["effect_sign"] == 1.0

def test_fit_removes_composition_driven_moderation():
    gpath, _, comp_s, comp_t, size, rng = _design_inputs(seed=1)
    X = 0.8*comp_s + 0.2*rng.standard_normal(len(comp_s))
    cogn = 1.0 - 0.5*gpath + 0.4*comp_s + 0.6*(gpath*comp_s) + rng.standard_normal(len(X))*0.3
    row = fit_ccc_channel(cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size)
    assert abs(row["beta_int"]) < 0.15

def test_fit_ill_conditioned_returns_nan_row():
    gpath, X, comp_s, comp_t, size, _ = _design_inputs()
    X = np.zeros_like(X)
    row = fit_ccc_channel(cogn=gpath.copy(), gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size)
    assert np.isnan(row["beta_int"]) and np.isnan(row["p_hc3"])

def test_fit_too_few_subjects_returns_nan_row():
    gpath, X, comp_s, comp_t, size, _ = _design_inputs(n=40)  # < 50 -> NaN row
    row = fit_ccc_channel(cogn=gpath.copy(), gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size)
    assert np.isnan(row["beta_int"])

def test_fit_ci_brackets_beta_int():
    gpath, X, comp_s, comp_t, size, rng = _design_inputs()
    true_b = 0.7
    cogn = 1.0 - 0.5*gpath + 0.2*X + true_b*(gpath*X) + 0.3*comp_s + rng.standard_normal(len(X))*0.3
    row = fit_ccc_channel(cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size)
    assert np.isfinite(row["ci_lo_95"]) and np.isfinite(row["ci_hi_95"])
    assert row["ci_lo_95"] <= row["beta_int"] <= row["ci_hi_95"]


def _write_liana_parquet(liana_dir, subject_id, rows):
    """Write a one-subject LIANA parquet with the channel-defining columns."""
    cols = ["source", "target", "ligand_complex", "receptor_complex", "lr_means"]
    df = pd.DataFrame(rows, columns=cols)
    df["subject_id"] = subject_id
    df.to_parquet(liana_dir / f"liana_{subject_id}.parquet")


def test_assemble_channel_matrix_impute_weak_rule(tmp_path):
    # s1: both channels detected.
    _write_liana_parquet(
        tmp_path, "s1", [("A", "B", "L1", "R1", 5.0), ("A", "B", "L2", "R2", 3.0)]
    )
    # s2: L1R1 detected; (A,B) pair present so absent L2R2 imputes to 0.
    _write_liana_parquet(tmp_path, "s2", [("A", "B", "L1", "R1", 4.0)])
    # s3: no A->B row at all (A->A present), so both (A,B) channels stay NaN.
    _write_liana_parquet(tmp_path, "s3", [("A", "A", "L1", "R1", 9.0)])
    # s4: content-identical to s2 (only L1R1), so the (A,B) pair is present and
    # absent L2R2 imputes to 0 just as it does for s2.
    _write_liana_parquet(tmp_path, "s4", [("A", "B", "L1", "R1", 6.0)])

    Xwide, n_detected, n_used = assemble_channel_matrix(
        tmp_path, ["s1", "s2", "s3", "s4"], {"A", "B"}
    )

    c_l1r1 = ("A", "B", "L1", "R1")
    c_l2r2 = ("A", "B", "L2", "R2")

    v_l1r1 = Xwide[c_l1r1].tolist()
    assert v_l1r1[:2] == [5.0, 4.0]
    assert np.isnan(v_l1r1[2])
    assert v_l1r1[3] == 6.0

    v_l2r2 = Xwide[c_l2r2].tolist()
    assert v_l2r2[0] == 3.0
    assert v_l2r2[1] == 0.0
    assert np.isnan(v_l2r2[2])
    assert v_l2r2[3] == 0.0

    assert n_detected[c_l1r1] == 3
    assert n_used[c_l1r1] == 3
    assert n_detected[c_l2r2] == 1
    assert n_used[c_l2r2] == 3

    assert Xwide.index.tolist() == ["s1", "s2", "s3", "s4"]


def test_assemble_channel_matrix_raises_on_duplicate_channel(tmp_path):
    # Two rows with the same (source, target, ligand, receptor) for one subject.
    _write_liana_parquet(
        tmp_path, "s1", [("A", "B", "L1", "R1", 5.0), ("A", "B", "L1", "R1", 7.0)]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        assemble_channel_matrix(tmp_path, ["s1"], {"A", "B"})


def _write_pt(pt_dir, subject_id, cell_type_order, counts):
    """Write a one-subject precomputed .pt mirroring the cell_counts schema."""
    torch.save(
        {
            "cell_type_order": list(cell_type_order),
            "cell_counts": torch.tensor(counts, dtype=torch.int64),
        },
        pt_dir / f"{subject_id}.pt",
    )


def test_build_confounds_log1p_counts_and_missing_name_guard(tmp_path):
    # Rsynth2 is missing name "C", which must impute to count 0 -> log1p(0)=0.0.
    _write_pt(tmp_path, "Rsynth1", ["A", "B", "C"], [10, 20, 30])
    _write_pt(tmp_path, "Rsynth2", ["A", "B"], [5, 15])

    conf = build_confounds(tmp_path, ["Rsynth1", "Rsynth2"])

    for col in ("log1p_A", "log1p_B", "log1p_C", "log1p_total"):
        assert col in conf.columns

    assert conf.index.tolist() == ["Rsynth1", "Rsynth2"]

    assert conf.loc["Rsynth1", "log1p_A"] == pytest.approx(np.log1p(10))
    assert conf.loc["Rsynth1", "log1p_B"] == pytest.approx(np.log1p(20))
    assert conf.loc["Rsynth1", "log1p_C"] == pytest.approx(np.log1p(30))
    assert conf.loc["Rsynth1", "log1p_total"] == pytest.approx(np.log1p(60))

    assert conf.loc["Rsynth2", "log1p_A"] == pytest.approx(np.log1p(5))
    assert conf.loc["Rsynth2", "log1p_B"] == pytest.approx(np.log1p(15))
    assert conf.loc["Rsynth2", "log1p_C"] == 0.0
    assert conf.loc["Rsynth2", "log1p_total"] == pytest.approx(np.log1p(20))


def test_null_detects_true_effect():
    gpath, X, comp_s, comp_t, size, rng = _design_inputs(n=300, seed=7)
    # Strong planted gpath*X interaction with X independent of composition.
    cogn = (
        1.0 - 0.5 * gpath + 0.2 * X + 1.2 * (gpath * X)
        + rng.standard_normal(len(X)) * 0.2
    )
    p_perm, n_finite_perm = permutation_null_channel(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
        n_perm=1000, seed=123,
    )
    assert p_perm < 0.01
    assert n_finite_perm > 900


def test_null_uniform_under_no_effect():
    gpath, X, comp_s, comp_t, size, rng = _design_inputs(n=300, seed=0)
    # cogn independent of X: the observed |beta_int| should sit mid-null.
    cogn = 1.0 - 0.5 * gpath + rng.standard_normal(len(X)) * 0.3
    p_perm, n_finite_perm = permutation_null_channel(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
        n_perm=1000, seed=123,
    )
    assert 0.2 < p_perm < 0.8
    assert n_finite_perm > 900


def test_null_preserves_composition_strata():
    # Hand-built strata: within-stratum X multiset is invariant under permutation
    # while across-stratum assignment may change; comp/size arrays untouched.
    x = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0])
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rng = np.random.default_rng(0)
    x_perm = _permute_within_strata(x, strata, rng)

    for lab in (0, 1):
        members = strata == lab
        assert np.array_equal(np.sort(x_perm[members]), np.sort(x[members]))

    # No value crosses a stratum boundary: stratum 0 keeps values < 10.
    assert np.all(x_perm[strata == 0] < 10.0)
    assert np.all(x_perm[strata == 1] >= 10.0)
    # The assignment within at least one stratum actually changed.
    assert not np.array_equal(x_perm, x)
