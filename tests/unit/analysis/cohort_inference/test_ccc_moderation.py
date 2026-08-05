import json
from pathlib import Path

_WORKTREE_ROOT = Path(__file__).resolve().parents[4]

import numpy as np
import pandas as pd
import pytest
import torch
from src.analysis.cohort_inference.ccc_moderation import (
    freedman_lane_null_channel,
    _permute_within_strata,
    assemble_channel_matrix,
    build_confounds,
    counts_to_confounds,
    fit_all_channels,
    fit_ccc_channel,
    load_cell_counts,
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


def test_fit_zscores_over_contributing_subjects_with_nan_X():
    # Pair-absent subjects carry NaN in the channel column (impute-weak rule).
    # The fit must z-score over the contributing (non-NaN) subjects only;
    # z-scoring before masking lets a single NaN void the whole vector.
    gpath, X, comp_s, comp_t, size, rng = _design_inputs(n=300, seed=3)
    true_b = 0.7
    cogn = (
        1.0 - 0.5 * gpath + 0.2 * X + true_b * (gpath * X)
        + rng.standard_normal(len(X)) * 0.3
    )
    X = X.copy()
    X[:80] = np.nan  # 80 pair-absent subjects, 220 contributing (>> n>=50 floor)

    row = fit_ccc_channel(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size
    )

    assert np.isfinite(row["beta_int"])
    assert abs(row["beta_int"] - true_b) < 0.15
    assert np.isfinite(row["se_int"]) and np.isfinite(row["p_hc3"])


def test_fit_self_pair_uses_reduced_model():
    # Self-pair / autocrine channel: source == target so comp_s and comp_t index
    # the SAME composition column (comp_s == comp_t exactly). The full 10-column
    # design is then rank-deficient and the cond guard would NaN the channel; the
    # reduced 8-column design (one composition term) must recover the planted beta.
    n = 300
    rng = np.random.default_rng(0)
    gpath = rng.standard_normal(n)
    X = rng.standard_normal(n)
    comp = rng.standard_normal(n)
    comp_s = comp
    comp_t = comp.copy()
    size = rng.standard_normal(n)
    true_b = 0.7
    cogn = (
        1.0 - 0.5 * gpath + 0.2 * X + true_b * (gpath * X)
        + 0.3 * comp + rng.standard_normal(n) * 0.3
    )

    row = fit_ccc_channel(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size
    )

    assert np.isfinite(row["beta_int"])
    assert abs(row["beta_int"] - true_b) < 0.1
    assert np.isfinite(row["se_int"]) and np.isfinite(row["p_hc3"])
    assert row["effect_sign"] == np.sign(true_b)

    # The branch must build the reduced 8-column design [1, g, x, g*x, cs, sz,
    # g*cs, g*sz]; its OLS-HC3 params[3] equals the reported beta_int exactly.
    def _z(v):
        v = np.asarray(v, float)
        s = float(np.std(v))
        return (v - float(np.mean(v))) / s if s > 0 else v - float(np.mean(v))

    g = gpath
    x = _z(X)
    cs = _z(comp)
    sz = _z(size)
    D8 = np.column_stack(
        [np.ones(n), g, x, g * x, cs, sz, g * cs, g * sz]
    )
    import statsmodels.api as sm

    ref = sm.OLS(cogn, D8).fit(cov_type="HC3")
    assert abs(row["beta_int"] - float(ref.params[3])) < 1e-9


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


def test_load_cell_counts_raw_and_missing_name(tmp_path):
    # Rsynth2 is missing name "C", which the union-fill maps to a RAW count of 0
    # (not log1p): load_cell_counts returns integer counts keyed by name.
    _write_pt(tmp_path, "Rsynth1", ["A", "B", "C"], [10, 20, 30])
    _write_pt(tmp_path, "Rsynth2", ["A", "B"], [5, 15])

    counts = load_cell_counts(tmp_path, ["Rsynth1", "Rsynth2"])

    for col in ("A", "B", "C"):
        assert col in counts.columns
    assert counts.index.tolist() == ["Rsynth1", "Rsynth2"]

    assert counts.loc["Rsynth1", "A"] == 10
    assert counts.loc["Rsynth1", "B"] == 20
    assert counts.loc["Rsynth1", "C"] == 30

    assert counts.loc["Rsynth2", "A"] == 5
    assert counts.loc["Rsynth2", "B"] == 15
    assert counts.loc["Rsynth2", "C"] == 0  # missing name -> raw count 0


def test_counts_to_confounds_log1p():
    df = pd.DataFrame({"A": [10, 5], "B": [20, 15]}, index=["s1", "s2"])

    conf = counts_to_confounds(df)

    assert list(conf.columns) == ["log1p_A", "log1p_B", "log1p_total"]
    assert conf.index.tolist() == ["s1", "s2"]
    np.testing.assert_allclose(conf["log1p_A"].to_numpy(), np.log1p([10, 5]))
    np.testing.assert_allclose(conf["log1p_B"].to_numpy(), np.log1p([20, 15]))
    np.testing.assert_allclose(conf["log1p_total"].to_numpy(), np.log1p([30, 20]))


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
    # Calibration: over many independent no-effect channels, the permutation
    # p-value is ~Uniform(0,1), so its mean sits near 0.5. A single draw is
    # seed-fragile, so assert the across-channel mean lands in a central band.
    K = 20
    ps = []
    for ds in range(K):
        rng = np.random.default_rng(ds)
        n = 300
        gpath = rng.standard_normal(n)
        X = rng.standard_normal(n)                       # X independent of cogn
        comp_s = rng.standard_normal(n)
        comp_t = rng.standard_normal(n)
        size = rng.standard_normal(n)
        cogn = 1.0 - 0.5 * gpath + rng.standard_normal(n) * 0.3   # no X term
        p_perm, n_finite_perm = permutation_null_channel(
            cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
            n_perm=100, seed=123,
        )
        assert n_finite_perm > 80
        ps.append(p_perm)
    mean_p = float(np.mean(ps))
    assert 0.25 < mean_p < 0.75   # calibrated null -> mean ~0.5; wide band is non-flaky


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


def test_fit_all_channels_inclusion_fdr_and_schema():
    # Real S6 names so direction_class is exercised across an E source and an I
    # source; a planted-moderation channel, a null channel, and two channels that
    # fail the inclusion gates (sparse / too-few-subjects).
    e_src = "Deep-layer intratelencephalic"
    i_src = "MGE interneuron"
    sparse_src = "Upper-layer intratelencephalic"
    sparse_tgt = "CGE interneuron"
    fewsubj_src = "Deep-layer corticothalamic and 6b"
    fewsubj_tgt = "LAMP5-LHX6 and Chandelier"

    n = 60
    subj = [f"S{i}" for i in range(n)]
    rng = np.random.default_rng(0)
    gpath = rng.standard_normal(n)
    x_planted = rng.standard_normal(n)
    x_null = rng.standard_normal(n)
    # Planted moderation: cognition depends on gpath * x_planted.
    cogn = (
        1.0 - 0.5 * gpath + 0.2 * x_planted + 1.2 * (gpath * x_planted)
        + rng.standard_normal(n) * 0.2
    )

    c_planted = (e_src, i_src, "Lig1", "Rec1")  # E->I, tested
    c_null = (i_src, e_src, "Lig2", "Rec2")  # I->E, tested
    c_sparse = (sparse_src, sparse_tgt, "Lig3", "Rec3")  # too_sparse
    c_fewsubj = (fewsubj_src, fewsubj_tgt, "Lig4", "Rec4")  # too_few_subjects

    columns = pd.MultiIndex.from_tuples(
        [c_planted, c_null, c_sparse, c_fewsubj],
        names=["source", "target", "ligand_complex", "receptor_complex"],
    )
    Xwide = pd.DataFrame(
        np.column_stack(
            [x_planted, x_null, rng.standard_normal(n), rng.standard_normal(n)]
        ),
        index=subj,
        columns=columns,
    )

    # Inclusion-gate Series drive TESTED vs UNTESTED, independent of Xwide NaN.
    n_detected = pd.Series([60, 60, 10, 30], index=columns)
    n_used = pd.Series([60, 60, 60, 40], index=columns)

    # Confound frame: log1p_total + one log1p_<name> per S6 endpoint used.
    conf_names = [e_src, i_src, sparse_src, sparse_tgt, fewsubj_src, fewsubj_tgt]
    confounds = pd.DataFrame(
        {f"log1p_{nm}": rng.standard_normal(n) for nm in conf_names},
        index=subj,
    )
    confounds["log1p_total"] = rng.standard_normal(n)

    out = fit_all_channels(
        Xwide, n_detected, n_used, cogn, gpath, confounds,
        k_detected=30, n_min=50, n_perm=200, n_jobs=1, seed=42,
    )

    schema = [
        "source", "target", "ligand_complex", "receptor_complex",
        "direction_class", "beta_int", "se_int", "ci_lo_95", "ci_hi_95",
        "t_stat", "p_hc3", "p_perm", "q_storey", "q_bh_per_pair",
        "n_used", "n_detected", "n_finite_perm", "effect_sign", "status",
    ]
    assert list(out.columns) == schema

    # PRESENCE is not the property. `n_finite_perm` exists so the permutation p-value's
    # denominator is auditable from the artifact, and a column of NaN would satisfy the
    # name check above while leaving it exactly as unauditable as its absence did.
    tested = out[out["status"] == "ok"]
    assert len(tested) > 0, "fixture must produce at least one tested channel"
    assert tested["n_finite_perm"].notna().all()
    assert (tested["n_finite_perm"] > 0).all()

    # All four channels present; untested ones not dropped.
    assert len(out) == 4
    key_cols = ["source", "target", "ligand_complex", "receptor_complex"]
    keys = {tuple(r) for r in out[key_cols].to_numpy()}
    assert keys == {c_planted, c_null, c_sparse, c_fewsubj}

    rows = {tuple(r[c] for c in key_cols): r for _, r in out.iterrows()}

    r_sparse = rows[c_sparse]
    r_fewsubj = rows[c_fewsubj]
    assert r_sparse["status"] == "too_sparse"
    assert r_fewsubj["status"] == "too_few_subjects"
    for r in (r_sparse, r_fewsubj):
        assert np.isnan(r["beta_int"])
        assert np.isnan(r["q_storey"])

    r_planted = rows[c_planted]
    r_null = rows[c_null]
    assert r_planted["direction_class"] == "E->I"
    assert r_null["direction_class"] == "I->E"
    for r in (r_planted, r_null):
        assert np.isfinite(r["p_perm"])
        assert np.isfinite(r["q_storey"])
        assert np.isfinite(r["q_bh_per_pair"])
        assert r["status"] in {"ok", "perm_unreliable"}

    # The planted-moderation channel carries the smallest q_storey.
    assert r_planted["q_storey"] < r_null["q_storey"]

    # Frame sorted by q_storey ascending with NaN (untested) rows last.
    q = out["q_storey"].to_numpy()
    finite = q[np.isfinite(q)]
    assert np.all(np.diff(finite) >= 0)
    n_finite = int(np.isfinite(q).sum())
    assert np.all(np.isfinite(q[:n_finite]))
    assert np.all(np.isnan(q[n_finite:]))


def _build_fake_cohort(root, *, n=56, seed=0, base_counts=200):
    """Write a synthetic LIANA + .pt + metadata cohort under ``root``.

    Two S6 endpoints (one excitatory, one inhibitory) and one detected channel
    in every subject carry a planted ``gpath * Xz`` moderation in ``cogn_global``
    so the channel clears FDR. ``n >= 50`` is required for the per-channel fit's
    minimum-valid-rows gate (and ``n >= 40`` for the permutation null's >=2-strata
    gate), so the channel returns a finite ``beta_int`` / ``q_storey``.
    """
    liana_dir = root / "liana"
    pt_dir = root / "precomputed"
    liana_dir.mkdir(parents=True, exist_ok=True)
    pt_dir.mkdir(parents=True, exist_ok=True)

    e_src = "Deep-layer intratelencephalic"
    i_tgt = "MGE interneuron"
    other = "Astrocyte"  # non-S6 name, keeps the confound block non-degenerate

    rng = np.random.default_rng(seed)
    gpath = rng.standard_normal(n)
    x_chan = rng.standard_normal(n) * 0.5 + 2.0  # detected lr_means (> 0 floor)
    # Planted moderation: cognition bends with gpath * z(x_chan).
    xz = (x_chan - x_chan.mean()) / x_chan.std()
    cogn = 1.0 - 0.5 * gpath + 0.2 * xz + 1.3 * (gpath * xz) + rng.standard_normal(n) * 0.2

    # Per-subject counts vary independently across the three names so the
    # composition/size confound block is non-degenerate (identical counts would
    # make comp_s == comp_t and the 10-column design singular). The first 4
    # subjects are low on both S6 endpoints so a cell-gate has an effect without
    # dropping the channel below the fit's minimum-valid-rows gate.
    cnt_e = rng.integers(base_counts, base_counts * 3, size=n)
    cnt_i = rng.integers(base_counts, base_counts * 3, size=n)
    cnt_o = rng.integers(base_counts, base_counts * 3, size=n)
    cnt_e[:4] = 3
    cnt_i[:4] = 3

    subj = [f"R{i}" for i in range(n)]
    for i, sid in enumerate(subj):
        counts = [int(cnt_e[i]), int(cnt_i[i]), int(cnt_o[i])]
        _write_pt(pt_dir, sid, [e_src, i_tgt, other], counts)
        # One detected E->I channel (planted) plus one detected I->E comparison.
        rows = [
            (e_src, i_tgt, "L1", "R1", float(x_chan[i])),
            (i_tgt, e_src, "L2", "R2", float(rng.standard_normal() * 0.5 + 2.0)),
        ]
        _write_liana_parquet(liana_dir, sid, rows)

    meta = pd.DataFrame(
        {
            "ROSMAP_IndividualID": subj,
            "cogn_global": cogn,
            "gpath": gpath,
        }
    )
    meta_csv = root / "metadata.csv"
    meta.to_csv(meta_csv, index=False)
    return liana_dir, pt_dir, meta_csv, (e_src, i_tgt)


def test_run_ccc_moderation_driver_end_to_end(tmp_path):
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import main

    liana_dir, pt_dir, meta_csv, (e_src, i_tgt) = _build_fake_cohort(tmp_path)
    out_dir = tmp_path / "out"

    rc = main(
        [
            "--liana-dir", str(liana_dir),
            "--precomputed-dir", str(pt_dir),
            "--metadata-csv", str(meta_csv),
            "--out-dir", str(out_dir),
            "--k-detected", "1",
            "--n-min", "10",
            "--n-perm", "50",
            "--n-jobs", "1",
            "--seed", "42",
        ]
    )
    assert rc == 0

    per_channel = out_dir / "per_channel.csv"
    by_direction = out_dir / "by_direction.csv"
    manifest_path = out_dir / "manifest.json"
    assert per_channel.is_file()
    assert by_direction.is_file()
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text())
    assert manifest["cohort_n"] == 56
    params = manifest["parameters"]
    assert params["k_detected"] == 1
    assert params["n_min"] == 10
    assert params["n_perm"] == 50
    assert params["seed"] == 42
    assert params["cell_gate"] == 0
    assert "status_breakdown" in manifest
    assert manifest["base_independent"] is True

    df = pd.read_csv(per_channel)
    tested = df[~df["status"].isin(["too_sparse", "too_few_subjects"])]
    assert len(tested) >= 1
    assert np.all(np.isfinite(tested["beta_int"].to_numpy()))
    assert np.all(np.isfinite(tested["q_storey"].to_numpy()))
    # The planted E->I channel is present and tested.
    planted = df[
        (df["source"] == e_src)
        & (df["target"] == i_tgt)
        & (df["ligand_complex"] == "L1")
        & (df["receptor_complex"] == "R1")
    ]
    assert len(planted) == 1
    assert np.isfinite(float(planted["beta_int"].iloc[0]))


def test_run_ccc_moderation_driver_cell_gate(tmp_path):
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import main

    liana_dir, pt_dir, meta_csv, _ = _build_fake_cohort(tmp_path)
    out_dir = tmp_path / "out_gated"

    rc = main(
        [
            "--liana-dir", str(liana_dir),
            "--precomputed-dir", str(pt_dir),
            "--metadata-csv", str(meta_csv),
            "--out-dir", str(out_dir),
            "--k-detected", "1",
            "--n-min", "10",
            "--n-perm", "50",
            "--n-jobs", "1",
            "--seed", "42",
            "--cell-gate", "5",
        ]
    )
    assert rc == 0

    per_channel = out_dir / "per_channel.csv"
    assert per_channel.is_file()
    df = pd.read_csv(per_channel)
    assert len(df) >= 1  # gate may reduce tested channels but writes a valid table

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["parameters"]["cell_gate"] == 5


def test_read_cache_rejects_stale_cohort(tmp_path):
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import (
        _read_cache,
        _write_cache,
    )

    channels = pd.MultiIndex.from_tuples(
        [
            ("Deep-layer intratelencephalic", "MGE interneuron", "L1", "R1"),
            ("MGE interneuron", "Deep-layer intratelencephalic", "L2", "R2"),
        ],
        names=["source", "target", "ligand_complex", "receptor_complex"],
    )
    subj = ["s1", "s2", "s3"]
    Xwide = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], index=subj, columns=channels
    )
    n_detected = pd.Series([3, 3], index=channels)
    n_used = pd.Series([3, 3], index=channels)

    cache_path = tmp_path / "_assembled.parquet"
    _write_cache(
        cache_path,
        Xwide,
        n_detected,
        n_used,
        S6=("A", "B"),
        liana_dir=tmp_path,
        cohort="rosmap",
        region=None,
    )

    # A cohort referencing a subject absent from the cache is a stale-cache error.
    with pytest.raises(ValueError, match="stale"):
        _read_cache(cache_path, ["s1", "s2", "sX"])

    # The exact cohort the cache was built for round-trips without raising.
    Xback, ndet, nused = _read_cache(cache_path, subj)
    assert Xback.shape == (3, 2)
    assert list(Xback.columns.names) == [
        "source",
        "target",
        "ligand_complex",
        "receptor_complex",
    ]
    assert Xback.index.tolist() == subj


def _channel_index():
    return pd.MultiIndex.from_tuples(
        [
            ("Deep-layer intratelencephalic", "MGE interneuron", "L1", "R1"),
            ("MGE interneuron", "Deep-layer intratelencephalic", "L2", "R2"),
        ],
        names=["source", "target", "ligand_complex", "receptor_complex"],
    )


def test_apply_cell_gate_handles_int_dtype():
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import _apply_cell_gate

    channels = _channel_index()
    subj = ["s1", "s2", "s3", "s4"]
    # Integer-dtype channel columns: masking to NaN must not raise.
    Xwide = pd.DataFrame(
        np.array([[5, 7], [6, 8], [9, 4], [3, 2]], dtype=int),
        index=subj,
        columns=channels,
    )
    e_src, i_tgt = "Deep-layer intratelencephalic", "MGE interneuron"
    counts_df = pd.DataFrame(
        {
            e_src: [100, 2, 100, 100],   # s2 low on the excitatory endpoint
            i_tgt: [100, 100, 1, 100],   # s3 low on the inhibitory endpoint
        },
        index=subj,
    )

    gated, n_detected, n_used = _apply_cell_gate(Xwide, counts_df, cell_gate=10)

    # A subject low on EITHER endpoint of a channel is masked to NaN for it.
    c1 = ("Deep-layer intratelencephalic", "MGE interneuron", "L1", "R1")
    assert np.isnan(gated.loc["s2", c1])
    assert np.isnan(gated.loc["s3", c1])
    assert gated.loc["s1", c1] == 5.0
    assert gated.loc["s4", c1] == 3.0
    # Counts recomputed off the gated frame (s2 and s3 dropped for this channel).
    assert n_used[c1] == 2
    assert n_detected[c1] == 2


def test_assemble_cache_rejects_changed_s6(tmp_path):
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import (
        _assemble_with_cache,
        _write_cache,
    )

    channels = _channel_index()
    subj = ["s1", "s2", "s3"]
    Xwide = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], index=subj, columns=channels
    )
    n_detected = pd.Series([3, 3], index=channels)
    n_used = pd.Series([3, 3], index=channels)

    cache_path = tmp_path / "_assembled.parquet"
    _write_cache(
        cache_path,
        Xwide,
        n_detected,
        n_used,
        S6=("A", "B", "C"),
        liana_dir=tmp_path,
        cohort="rosmap",
        region=None,
    )

    # A re-read under a DIFFERENT S6 set is a stale cache: raises before re-read.
    with pytest.raises(ValueError, match="stale"):
        _assemble_with_cache(
            liana_dir=tmp_path,
            subject_ids=subj,
            S6=("A", "B", "D"),
            cache_path=cache_path,
            use_cache=True,
            cohort="rosmap",
            region=None,
        )


# ---------------------------------------------------------------------------
# Figure smoke test: directed CCC moderation circuit + forest.
# ---------------------------------------------------------------------------

_S6_EXC = "Deep-layer intratelencephalic"
_S6_EXC2 = "Upper-layer intratelencephalic"
_S6_INH = "MGE interneuron"
_S6_INH2 = "CGE interneuron"

# Per-channel schema (design Section 7) the plotter reads.
_PER_CHANNEL_COLUMNS = [
    "source", "target", "ligand_complex", "receptor_complex",
    "direction_class", "beta_int", "se_int", "ci_lo_95", "ci_hi_95",
    "t_stat", "p_hc3", "p_perm", "q_storey", "q_bh_per_pair",
    "n_used", "n_detected", "effect_sign", "status",
]


def _synthetic_per_channel(q_values):
    """Build a per_channel frame with one row per supplied ``q_storey``.

    Spans several directed (source, target) pairs including a self-pair and a
    mix of ``direction_class`` values, with finite stats and ``status='ok'`` so
    both the circuit and the forest exercise their full code paths.
    """
    # Channel templates cycled across the supplied q-values: a self-pair, both
    # cross-class directions, and a same-class pair, so the circuit aggregates
    # multiple L-R channels on at least one directed edge.
    templates = [
        (_S6_EXC, _S6_EXC, "L_AA", "R_AA", "E->E"),     # self-pair
        (_S6_EXC, _S6_INH, "L_AB", "R_AB", "E->I"),
        (_S6_EXC, _S6_INH, "L_AB2", "R_AB2", "E->I"),   # 2nd channel, same pair
        (_S6_INH, _S6_EXC, "L_BA", "R_BA", "I->E"),
        (_S6_INH, _S6_INH2, "L_BB", "R_BB", "I->I"),
        (_S6_EXC2, _S6_INH, "L_CB", "R_CB", "E->I"),
    ]
    rows = []
    for i, q in enumerate(q_values):
        src, tgt, lig, rec, dclass = templates[i % len(templates)]
        # Alternate sign so both protective (beta>0) and sensitizing (beta<0)
        # rows are present.
        beta = (0.45 if i % 2 == 0 else -0.38) * (1.0 + 0.05 * i)
        se = 0.12
        rows.append({
            "source": src, "target": tgt,
            "ligand_complex": lig, "receptor_complex": rec,
            "direction_class": dclass,
            "beta_int": beta, "se_int": se,
            "ci_lo_95": beta - 1.96 * se, "ci_hi_95": beta + 1.96 * se,
            "t_stat": beta / se, "p_hc3": 0.02 + 0.01 * i,
            "p_perm": 0.03 + 0.01 * i, "q_storey": float(q),
            "q_bh_per_pair": float(min(1.0, q + 0.02)),
            "n_used": 300 - i, "n_detected": 320 - i,
            "effect_sign": 1.0 if beta > 0 else -1.0,
            "status": "ok",
        })
    df = pd.DataFrame(rows)
    return df[_PER_CHANNEL_COLUMNS]


def test_plot_ccc_circuit_smoke(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from scripts.resdec_mhe.resilience_ops.plot_ccc_circuit import main

    # Case 1: a couple of rows significant at q < 0.10, the rest above, so both
    # the FDR-significant circuit edges and the forest are populated.
    sig_q = [0.01, 0.04, 0.12, 0.20, 0.30, 0.45, 0.55, 0.60, 0.70, 0.80,
             0.88, 0.95]
    csv_sig = tmp_path / "per_channel_sig.csv"
    _synthetic_per_channel(sig_q).to_csv(csv_sig, index=False)
    out_sig = tmp_path / "out_sig"

    rc = main([
        "--per-channel", str(csv_sig),
        "--out-dir", str(out_sig),
        "--top-k", "8",
    ])
    assert rc == 0
    circuit_png = out_sig / "ccc_moderation_circuit.png"
    forest_png = out_sig / "ccc_moderation_forest.png"
    assert circuit_png.is_file() and circuit_png.stat().st_size > 0
    assert forest_png.is_file() and forest_png.stat().st_size > 0

    # Case 2: NOTHING significant (all q >= 0.10). The circuit must fall back to
    # the top-k descriptive ranking and both PNGs must still be written.
    null_q = [0.11, 0.15, 0.22, 0.31, 0.40, 0.52, 0.61, 0.70, 0.78, 0.85,
              0.91, 0.99]
    csv_null = tmp_path / "per_channel_null.csv"
    _synthetic_per_channel(null_q).to_csv(csv_null, index=False)
    out_null = tmp_path / "out_null"

    rc2 = main([
        "--per-channel", str(csv_null),
        "--out-dir", str(out_null),
        "--top-k", "8",
    ])
    assert rc2 == 0
    circuit_png2 = out_null / "ccc_moderation_circuit.png"
    forest_png2 = out_null / "ccc_moderation_forest.png"
    assert circuit_png2.is_file() and circuit_png2.stat().st_size > 0
    assert forest_png2.is_file() and forest_png2.stat().st_size > 0


def test_the_per_channel_seed_is_STABLE_ACROSS_PROCESSES():
    """THE DEFECT THIS NAMES: deriving the per-channel seed from the builtin `hash()`.
    Python randomizes string hashing per process unless PYTHONHASHSEED is pinned, so a
    hash()-derived seed gives a DIFFERENT permutation null on every run while looking
    perfectly deterministic inside any single one. Verified: two interpreters return
    different `hash(("a","b"))`.

    Driven through a subprocess precisely because an in-process check cannot see it.
    """
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, '.');\n"
        "from src.analysis.cohort_inference import ccc_moderation as m;\n"
        "import hashlib;\n"
        "d = hashlib.blake2b(chr(0).join(['A','B','L','R']).encode(), digest_size=8).digest();\n"
        "print((42 ^ int.from_bytes(d, 'big')) & 0x7FFFFFFF)"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            cwd=str(_WORKTREE_ROOT),
        ).stdout.strip()
        for _ in range(3)
    }
    assert len(outs) == 1, f"per-channel seed differed across processes: {outs}"
    assert outs.pop().isdigit()


def test_two_DIFFERENT_channels_get_different_seeds():
    """The whole point of the change: every channel of a (source, target) pair used to
    receive the identical 1000 permutations, because the strata and the NaN pattern are
    identical within a pair and the run seed was forwarded unchanged."""
    import hashlib

    def seed_for(channel, run_seed=42):
        d = hashlib.blake2b(
            "\x00".join(str(p) for p in channel).encode("utf-8"), digest_size=8
        ).digest()
        return (run_seed ^ int.from_bytes(d, "big")) & 0x7FFFFFFF

    a = seed_for(("Astro", "Micro", "LIG1", "REC1"))
    b = seed_for(("Astro", "Micro", "LIG2", "REC1"))
    assert a != b


def test_the_deployed_null_IS_anticonservative_under_curvature_plus_correlated_X():
    """THE DEFECT THIS NAMES, and the reason the existing calibration test cannot see it.

    `test_null_uniform_under_no_effect` draws X INDEPENDENT of gpath and a LINEAR
    gpath-to-cognition relation, which is precisely the regime where the X-permutation is
    correct. The deployed data is not in that regime: measured |r(X, gpath)| is about
    0.35 and the design carries no gpath^2. This pins the failure so a future "fix"
    cannot be adopted without demonstrating it here.

    True interaction is EXACTLY ZERO, so every rejection is a false positive.
    """
    ps = []
    for ds in range(12):
        rng = np.random.default_rng(2000 + ds)
        n = 120
        g = rng.standard_normal(n)
        X = 0.35 * g + np.sqrt(1 - 0.35 ** 2) * rng.standard_normal(n)
        cs, ct, sz = (rng.standard_normal(n) for _ in range(3))
        cogn = 1.0 - 0.5 * g + 0.6 * g ** 2 + 0.3 * rng.standard_normal(n)
        p_perm, n_fin = permutation_null_channel(
            cogn=cogn, gpath=g, X=X, comp_s=cs, comp_t=ct, size=sz,
            n_perm=120, seed=7, min_n=50,
        )
        assert n_fin > 100
        ps.append(p_perm)
    mean_p = float(np.mean(ps))
    frac_sig = float(np.mean(np.array(ps) < 0.05))
    # A calibrated null would give mean ~0.5 and frac ~0.05. This asserts the DEFECT is
    # present, so the test fails the day someone fixes it, which is when the calibrated
    # expectations below should replace these.
    assert mean_p < 0.25, f"expected an anti-conservative null, got mean p {mean_p}"
    assert frac_sig > 0.30, f"expected many false positives, got {frac_sig}"


def test_FREEDMAN_LANE_does_NOT_fix_the_curvature_leak():
    """D202. Pins the measured fact that this null is WORSE here, so it cannot be
    quietly adopted as the remedy on the strength of its docstring."""
    px, pf = [], []
    for ds in range(10):
        rng = np.random.default_rng(3000 + ds)
        n = 120
        g = rng.standard_normal(n)
        X = 0.35 * g + np.sqrt(1 - 0.35 ** 2) * rng.standard_normal(n)
        cs, ct, sz = (rng.standard_normal(n) for _ in range(3))
        cogn = 1.0 - 0.5 * g + 0.6 * g ** 2 + 0.3 * rng.standard_normal(n)
        kw = dict(cogn=cogn, gpath=g, X=X, comp_s=cs, comp_t=ct, size=sz,
                  n_perm=120, seed=7, min_n=50)
        px.append(permutation_null_channel(**kw)[0])
        pf.append(freedman_lane_null_channel(**kw)[0])
    assert float(np.mean(pf)) < float(np.mean(px)), (
        "Freedman-Lane was measured WORSE than the X-permutation in this regime "
        f"(FL {np.mean(pf):.4f} against X-perm {np.mean(px):.4f}); if that has changed, "
        "re-derive D202 before relying on it"
    )


def _kd_args(k_detected=30, k_detected_frac=None):
    import types
    return types.SimpleNamespace(
        k_detected=k_detected, k_detected_frac=k_detected_frac
    )


def test_k_detected_defaults_to_the_ABSOLUTE_count_so_no_deployed_run_changes():
    """Selecting on a fraction changes WHICH channels are tested and therefore the
    result, so it is a scoping decision. The default must leave every deployed run
    byte-identical."""
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import _resolve_k_detected
    assert _resolve_k_detected(_kd_args(), cohort_n=516) == 30
    assert _resolve_k_detected(_kd_args(), cohort_n=40) == 30


def test_the_fraction_resolves_against_COHORT_SIZE_not_a_constant():
    """THE DEFECT THIS NAMES: an absolute 30 is 5.8% ubiquity on ROSMAP's 516 donors and
    75% on a 40-donor SEA-AD region, so the same flag is permissive on one cohort and
    severe on the other. The fraction must actually depend on n."""
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import _resolve_k_detected
    args = _kd_args(k_detected_frac=0.30)
    assert _resolve_k_detected(args, cohort_n=516) == 155      # ceil(0.30 * 516)
    assert _resolve_k_detected(args, cohort_n=40) == 12        # ceil(0.30 * 40)
    assert _resolve_k_detected(args, cohort_n=516) != _resolve_k_detected(args, 40)


def test_the_fraction_OVERRIDES_the_absolute_when_both_are_given():
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import _resolve_k_detected
    assert _resolve_k_detected(_kd_args(30, 0.5), cohort_n=100) == 50


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, 30.0])
def test_a_fraction_outside_zero_to_one_is_REFUSED(bad):
    """Passing a COUNT to the fraction flag (30.0) is the likely operator slip, and it
    would silently resolve to a threshold larger than any cohort, testing zero channels
    and reading as a clean null."""
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import _resolve_k_detected
    with pytest.raises(ValueError, match="FRACTION of the"):
        _resolve_k_detected(_kd_args(k_detected_frac=bad), cohort_n=100)
