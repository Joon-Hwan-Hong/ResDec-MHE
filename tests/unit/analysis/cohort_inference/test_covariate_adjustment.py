"""The four moderation helpers accept an added covariate set, and an empty set is the
unadjusted analysis.

Each test names the wrong implementation it fails on.

1. **No covariate path at all.** ``covariate_cols`` raises ``TypeError`` in the
   pre-change helpers, and the hand-built reference fits below cannot be matched by a
   helper that ignores the columns it was given.
2. **An empty set that is not the old analysis.** The golden file was produced by the
   helpers as they stood BEFORE the covariate path existed (a ``git archive`` of commit
   9814061, ``_covariate_fixture.py`` inputs). Exact frame equality is the bar: the empty
   path builds the same arrays in the same order, so any drift is a code-motion defect,
   not floating-point noise.
3. **Covariates appended in the wrong place.** Every helper reads its target coefficient
   by column index (path at 1, gene at 2, interaction at 3). Covariates placed before those
   columns would return a covariate's coefficient. The reference fits pin each index.
4. **Covariates that are not resampled with the donor.** The mediation bootstrap and
   jackknife refit on resampled rows; a covariate matrix left in the original order pairs
   donor i's outcome with donor j's covariates. The confounder test catches this because
   the adjusted ACME interval then fails to centre near zero.
5. **A confounder that moves nothing.** A covariate correlated with both the tested term
   and cognition must pull each estimate toward zero.
6. **A covariate silently dropped for a helper that does not declare it.** The driver's
   kwarg filter drops unknown names, which would label an unadjusted fit adjusted.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

from src.analysis.cohort_inference import (
    formal_mediation,
    gcm_independence,
    interaction_term_de,
    quantile_regression,
)
from src.analysis.cohort_inference.donor_covariates import build_donor_covariates
from src.analysis.cohort_inference.formal_mediation import fit_formal_mediation
from src.analysis.cohort_inference.gcm_independence import fit_gcm
from src.analysis.cohort_inference.interaction_term_de import fit_interaction_term_de
from src.analysis.cohort_inference.quantile_regression import fit_quantile_regression

from tests.unit.analysis.cohort_inference import _covariate_fixture as fx

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = Path(__file__).parent / "fixtures" / fx.GOLDEN_NAME
HELPERS = (fit_gcm, fit_formal_mediation, fit_interaction_term_de, fit_quantile_regression)


def _golden_frames() -> dict[str, pd.DataFrame]:
    payload = json.loads(GOLDEN.read_text())
    out = {}
    for k, v in payload["frames"].items():
        df = pd.DataFrame(v["records"], columns=v["columns"])
        for c in df.columns:
            if c not in ("cell_type", "gene"):
                df[c] = pd.to_numeric(df[c])
        out[k] = df
    return out


# --- 2. empty set == pre-change output -------------------------------------------------


@pytest.mark.parametrize("empty", [{}, {"covariate_cols": []},
                                   {"covariate_cols": (), "ct_covariate_cols": {}}])
def test_empty_covariate_set_reproduces_pre_change_output_exactly(empty):
    pb, df = fx.make_fixture()
    got = fx.run_all(*HELPERS, pb, df, **empty)
    gold = _golden_frames()
    for method in fx.METHODS:
        g, o = gold[method], got[method].reset_index(drop=True)
        assert list(o.columns) == list(g.columns), method
        for c in g.columns:
            if c in ("cell_type", "gene"):
                assert o[c].tolist() == g[c].tolist(), (method, c)
            else:
                a = o[c].to_numpy(dtype=float)
                b = g[c].to_numpy(dtype=float)
                assert np.array_equal(a, b, equal_nan=True), (method, c, a, b)


def test_golden_is_not_trivially_nan():
    """The identity bar means nothing if the fixture's rows are all NaN."""
    gold = _golden_frames()
    for method in fx.METHODS:
        assert np.isfinite(gold[method]["p"].to_numpy(dtype=float)).all(), method


# --- 1 and 3. adjusted fits equal hand-built full-design references --------------------


def _pair(pb, df, ct=1, g=1):
    return (df["cogn_global"].to_numpy(), df["gpath"].to_numpy(), pb[:, ct, g])


def test_gcm_residualizes_both_sides_on_pathology_plus_covariates():
    pb, df = fx.make_fixture()
    out = fit_gcm(pb, df, n_jobs=1, covariate_cols=["z1", "z2"])
    row = out[(out.cell_type == "CT1") & (out.gene == "G1")].iloc[0]
    y, p, x = _pair(pb, df)
    X = np.column_stack([np.ones_like(p), p, df[["z1", "z2"]].to_numpy()])
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    R = ry * rx
    t = np.sqrt(R.size) * R.mean() / np.sqrt((R * R).mean() - R.mean() ** 2)
    assert row["T_stat"] == pytest.approx(t, rel=1e-10)
    unadj = fit_gcm(pb, df, n_jobs=1)
    assert row["T_stat"] != unadj.loc[row.name, "T_stat"]


def test_mediation_adds_covariates_to_mediator_and_outcome_models():
    pb, df = fx.make_fixture()
    Z = df[["z1", "z2"]].to_numpy()
    y, p, x = _pair(pb, df)
    a, b, c_prime, se_a, se_b = formal_mediation._fit_one_pair(y, p, x, Z)
    m = sm.OLS(x, sm.add_constant(np.column_stack([p, Z]))).fit(cov_type="HC3")
    o = sm.OLS(y, sm.add_constant(np.column_stack([p, x, Z]))).fit(cov_type="HC3")
    assert a == pytest.approx(m.params[1], rel=1e-12)
    assert se_a == pytest.approx(m.bse[1], rel=1e-12)
    assert c_prime == pytest.approx(o.params[1], rel=1e-12)
    assert b == pytest.approx(o.params[2], rel=1e-12)
    assert se_b == pytest.approx(o.bse[2], rel=1e-12)
    out = fit_formal_mediation(pb, df, n_bootstrap=20, n_jobs=1, covariate_cols=["z1", "z2"])
    row = out[(out.cell_type == "CT1") & (out.gene == "G1")].iloc[0]
    assert row["acme"] == pytest.approx(a * b, rel=1e-12)


def test_interaction_appends_covariates_after_the_product_term():
    pb, df = fx.make_fixture()
    out = fit_interaction_term_de(pb, df, n_jobs=1, covariate_cols=["z1", "z2"])
    row = out[(out.cell_type == "CT1") & (out.gene == "G1")].iloc[0]
    y, p, x = _pair(pb, df)
    X = np.column_stack([np.ones_like(p), p, x, p * x, df[["z1", "z2"]].to_numpy()])
    ref = sm.OLS(y, X).fit(cov_type="HC3")
    assert row["beta_interaction"] == pytest.approx(ref.params[3], rel=1e-12)
    assert row["se_interaction"] == pytest.approx(ref.bse[3], rel=1e-12)
    assert row["p"] == pytest.approx(ref.pvalues[3], rel=1e-10)


def test_quantile_appends_covariates_after_the_product_term():
    pb, df = fx.make_fixture()
    out = fit_quantile_regression(pb, df, n_jobs=1, covariate_cols=["z1", "z2"])
    row = out[(out.cell_type == "CT1") & (out.gene == "G1")].iloc[0]
    y, p, x = _pair(pb, df)
    X = np.column_stack([np.ones_like(p), p, x, p * x, df[["z1", "z2"]].to_numpy()])
    hi = QuantReg(y, X).fit(q=0.9, vcov="iid", max_iter=5000)
    lo = QuantReg(y, X).fit(q=0.5, vcov="iid", max_iter=5000)
    assert row["delta_beta"] == pytest.approx(hi.params[3] - lo.params[3], rel=1e-10)
    var = quantile_regression._analytic_var_delta_diff(X, hi.sparsity, lo.sparsity)
    half = row["delta_beta_ci_hi_95"] - row["delta_beta"]
    assert half == pytest.approx(1.959963984540054 * np.sqrt(var), rel=1e-10)


def test_ct_specific_covariates_reach_only_their_population():
    pb, df = fx.make_fixture()
    base = fit_interaction_term_de(pb, df, n_jobs=1)
    adj = fit_interaction_term_de(pb, df, n_jobs=1, ct_covariate_cols={"CT1": ["z1"]})
    ct0 = (base.cell_type == "CT0").to_numpy()
    assert np.array_equal(adj.loc[ct0, "beta_interaction"].to_numpy(),
                          base.loc[ct0, "beta_interaction"].to_numpy())
    assert not np.allclose(adj.loc[~ct0, "beta_interaction"].to_numpy(),
                           base.loc[~ct0, "beta_interaction"].to_numpy())
    with pytest.raises(ValueError, match="unknown cell types"):
        fit_gcm(pb, df, n_jobs=1, ct_covariate_cols={"CTX": ["z1"]})
    with pytest.raises(ValueError, match="missing covariate columns"):
        fit_gcm(pb, df, n_jobs=1, covariate_cols=["nope"])


def test_non_finite_covariate_drops_that_donor():
    pb, df = fx.make_fixture()
    df = df.copy()
    df.loc[10, "z2"] = np.nan
    for fit in (fit_gcm, fit_interaction_term_de, fit_quantile_regression):
        out = fit(pb, df, n_jobs=1, covariate_cols=["z1", "z2"])
        row = out[(out.cell_type == "CT0") & (out.gene == "G0")].iloc[0]
        assert row["n_used"] == fx.N_SUBJ - 1


# --- 5. a confounder moves each estimate toward zero -----------------------------------


def _confounded(seed=3, n=400):
    rng = np.random.default_rng(seed)
    path = rng.gamma(2.0, 0.4, size=n)
    z = rng.normal(size=n)
    noise = rng.normal(scale=0.3, size=n)
    return rng, path, z, noise


def test_confounder_of_partial_association_and_mediation_moves_them_toward_zero():
    """Expression and cognition share only a donor factor Z: given pathology and Z
    they are independent, so the adjusted partial association and the indirect
    effect through expression both collapse toward zero."""
    rng, path, z, noise = _confounded()
    n = path.size
    gene = 0.5 * path + 0.8 * z + noise
    cogn = -0.6 * path + 0.8 * z + rng.normal(scale=0.3, size=n)
    pb = gene.reshape(n, 1, 1)
    df = pd.DataFrame({"cogn_global": cogn, "gpath": path, "z": z})

    g0 = fit_gcm(pb, df, n_jobs=1).iloc[0]
    g1 = fit_gcm(pb, df, n_jobs=1, covariate_cols=["z"]).iloc[0]
    assert g0["T_stat"] > 8 and g0["p"] < 1e-6
    assert abs(g1["T_stat"]) < 3 and abs(g1["T_stat"]) < abs(g0["T_stat"]) / 4

    m0 = fit_formal_mediation(pb, df, n_bootstrap=200, n_jobs=1).iloc[0]
    m1 = fit_formal_mediation(pb, df, n_bootstrap=200, n_jobs=1, covariate_cols=["z"]).iloc[0]
    assert m0["acme"] > 0.1 and m0["acme_ci_pct_lo_95"] > 0
    assert abs(m1["acme"]) < abs(m0["acme"]) / 4
    assert m1["acme_ci_pct_lo_95"] < 0 < m1["acme_ci_pct_hi_95"]


def test_confounder_of_the_product_term_moves_interactions_toward_zero():
    """Cognition depends on a donor factor Z that tracks gpath x expression. The product
    term carries Z's effect until Z enters as a main effect."""
    rng, path, z0, noise = _confounded(seed=5)
    n = path.size
    gene = rng.normal(loc=1.0, scale=0.5, size=n)
    z = path * gene + 0.3 * z0
    cogn = -0.4 * path + 0.9 * z + rng.normal(scale=0.3, size=n)
    pb = gene.reshape(n, 1, 1)
    df = pd.DataFrame({"cogn_global": cogn, "gpath": path, "z": z})

    i0 = fit_interaction_term_de(pb, df, n_jobs=1).iloc[0]
    i1 = fit_interaction_term_de(pb, df, n_jobs=1, covariate_cols=["z"]).iloc[0]
    assert i0["beta_interaction"] > 0.5 and i0["p"] < 1e-6
    assert abs(i1["beta_interaction"]) < abs(i0["beta_interaction"]) / 4


def test_confounder_of_the_inter_quantile_contrast_moves_it_toward_zero():
    """The inter-quantile contrast responds to a covariate whose effect differs between
    quantiles. Location-scale noise that grows with Z makes Q_tau(cogn | Z) linear in Z
    with a tau-dependent slope; Z tracks gpath x expression, so the product term inherits
    that tau-dependent slope until Z enters as a main effect."""
    rng = np.random.default_rng(11)
    n = 1000
    path = rng.gamma(2.0, 0.4, size=n)
    gene = np.abs(rng.normal(loc=1.0, scale=0.5, size=n))
    z = path * gene + 0.3 * np.abs(rng.normal(size=n))
    cogn = -0.4 * path + 0.5 * z + (0.2 + 1.5 * z) * rng.normal(size=n)
    pb = gene.reshape(n, 1, 1)
    df = pd.DataFrame({"cogn_global": cogn, "gpath": path, "z": z})
    q0 = fit_quantile_regression(pb, df, n_jobs=1).iloc[0]
    q1 = fit_quantile_regression(pb, df, n_jobs=1, covariate_cols=["z"]).iloc[0]
    assert q0["delta_beta"] > 0.5 and q0["p"] < 0.01
    assert abs(q1["delta_beta"]) < abs(q0["delta_beta"]) / 2


# --- 6. the driver refuses covariates for a helper that cannot use them ---------------


def _load_driver():
    path = ROOT / "scripts/resdec_mhe/resilience_ops/run_cohort_inference.py"
    spec = importlib.util.spec_from_file_location("run_cohort_inference_cov", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_refuses_covariates_for_a_helper_without_the_path():
    drv = _load_driver()
    pb, df = fx.make_fixture()
    with pytest.raises(ValueError, match="does not accept covariates"):
        drv._run_one_method(
            method="causal_forest", pseudobulk=pb, cohort_df=df,
            cell_type_names=["CT0", "CT1"], gene_names=["G0", "G1", "G2"],
            n_bootstrap=0, q_threshold=0.1, n_jobs=1, seed=42,
            covariate_cols=["z1"],
        )


def test_driver_forwards_covariates_to_the_four_helpers():
    drv = _load_driver()
    pb, df = fx.make_fixture()
    res, _, _ = drv._run_one_method(
        method="interaction_term_de", pseudobulk=pb, cohort_df=df,
        cell_type_names=["CT0", "CT1"], gene_names=["G0", "G1", "G2"],
        n_bootstrap=0, q_threshold=0.1, n_jobs=1, seed=42,
        covariate_cols=["z1", "z2"],
    )
    direct = fit_interaction_term_de(pb, df, n_jobs=1, covariate_cols=["z1", "z2"])
    assert np.array_equal(res["main"]["beta_interaction"].to_numpy(),
                          direct["beta_interaction"].to_numpy())


# --- the covariate builder ------------------------------------------------------------


def test_build_donor_covariates_imputes_pmi_and_codes_source():
    df = pd.DataFrame({
        "ROSMAP_IndividualID": ["a", "b", "c", "d", "e"],
        "age_death": [80.0, 85.0, 95.5, 101.2, 90.0],
        "msex": [0, 1, 0, 1, 0],
        "educ": [12, 16, 18, 14, 20],
        "pmi": [5.0, np.nan, 7.0, 3.0, 9.0],
    })
    assign = {"a": "dlpfc_only", "b": "both", "c": "multiregion_only",
              "d": "dlpfc_only", "e": "both"}
    counts = np.array([[10, 0], [20, 3], [0, 5], [40, 1], [30, 2]], dtype=float)
    out, cols, ct_cols, defs = build_donor_covariates(
        df, component_assign=assign, cell_counts=counts, cell_type_names=["A", "B"])
    assert defs["cov_pmi_z"]["imputed_value_hours"] == 6.0
    # One missing donor: the indicator would be a leverage-1 dummy, so the donor is
    # dropped instead (same estimates, defined HC3) and no indicator column exists.
    assert "cov_pmi_missing" not in cols and "cov_pmi_missing" not in out.columns
    assert np.isnan(out.loc[1, "cov_pmi_z"]) and np.isfinite(out["cov_pmi_z"].drop(1)).all()
    assert out["cov_source_both"].tolist() == [0, 1, 0, 0, 1]
    assert out["cov_source_multiregion_only"].tolist() == [0, 0, 1, 0, 0]
    assert ct_cols == {"A": ["cov_log1p_nuclei_z__ct00"], "B": ["cov_log1p_nuclei_z__ct01"]}
    x = np.log1p(counts[:, 1])
    assert np.allclose(out["cov_log1p_nuclei_z__ct01"], (x - x.mean()) / x.std())
    for c in ("cov_age_death_z", "cov_educ_z"):
        assert abs(out[c].mean()) < 1e-12 and out[c].std(ddof=0) == pytest.approx(1.0)
    df2 = df.copy()
    df2.loc[3, "pmi"] = np.nan
    out2, cols2, _, defs2 = build_donor_covariates(
        df2, component_assign=assign, cell_counts=counts, cell_type_names=["A", "B"])
    assert "cov_pmi_missing" in cols2
    assert out2["cov_pmi_missing"].tolist() == [0, 1, 0, 1, 0]
    assert out2.loc[1, "cov_pmi_z"] == pytest.approx(
        (7.0 - defs2["cov_pmi_z"]["mean_after_imputation"]) / defs2["cov_pmi_z"]["sd_after_imputation"])
    assert abs(out2["cov_pmi_z"].mean()) < 1e-12
    with pytest.raises(ValueError, match="lack a source label"):
        build_donor_covariates(df, component_assign={"a": "both"}, cell_counts=counts,
                               cell_type_names=["A", "B"])


def test_private_per_pair_functions_default_to_unadjusted():
    """The per-pair functions are imported by other producers (SEA-AD pooling, sign
    concordance) without the new argument; their default must stay the old design."""
    pb, df = fx.make_fixture()
    y, p, x = _pair(pb, df, ct=0, g=0)
    a = interaction_term_de._fit_one_pair(ct_name="c", gene_name="g", cogn=y, path=p, gene_vec=x)
    b = interaction_term_de._fit_one_pair(ct_name="c", gene_name="g", cogn=y, path=p,
                                          gene_vec=x, covariates=None)
    assert a == b
    r0 = gcm_independence._ols_residuals(y, p)
    r1 = gcm_independence._ols_residuals(y, p, None)
    assert np.array_equal(r0, r1)


def test_singleton_dummy_and_dropped_donor_give_the_same_estimate():
    """The resolution above rests on an identity: a dummy for one donor reproduces that
    donor exactly, so every other coefficient equals the fit without the donor, while
    HC3 at leverage 1 is undefined."""
    pb, df = fx.make_fixture()
    df = df.copy()
    dummy = np.zeros(fx.N_SUBJ)
    dummy[5] = 1.0
    df["dummy"] = dummy
    df["z1_nan"] = df["z1"].where(dummy == 0)
    y, p, x = _pair(pb, df, ct=0, g=0)
    X = np.column_stack([np.ones_like(p), p, x, p * x, df["z1"], dummy])
    with np.errstate(divide="ignore", invalid="ignore"):
        r_dummy = sm.OLS(y, X).fit(cov_type="HC3")
    a = fit_interaction_term_de(pb, df, n_jobs=1, covariate_cols=["z1_nan"])
    row = a[(a.cell_type == "CT0") & (a.gene == "G0")].iloc[0]
    assert row["n_used"] == fx.N_SUBJ - 1
    assert row["beta_interaction"] == pytest.approx(r_dummy.params[3], rel=1e-9)
    hc0 = sm.OLS(y, X).fit(cov_type="HC0").bse[3]
    keep = dummy == 0
    hc0_drop = sm.OLS(y[keep], X[keep][:, :5]).fit(cov_type="HC0").bse[3]
    assert hc0 == pytest.approx(hc0_drop, rel=1e-9)
