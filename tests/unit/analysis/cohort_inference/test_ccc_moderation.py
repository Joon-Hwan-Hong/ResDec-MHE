import numpy as np
from src.analysis.cohort_inference.ccc_moderation import fit_ccc_channel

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
