"""Tests for src/analysis/cohort_inference/formal_mediation.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from src.analysis.cohort_inference.formal_mediation import fit_formal_mediation


def test_recovers_known_mediation():
    """ACME should be approximately a*b for known a, b. n=300 for stability."""
    rng = np.random.default_rng(0)
    n = 300
    pathology = rng.standard_normal(n)
    gene = 0.6 * pathology + rng.standard_normal(n) * 0.5  # a=0.6
    cogn = 0.3 * pathology + 0.4 * gene + rng.standard_normal(n) * 0.5  # b=0.4, c'=0.3
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(
        pseudobulk, df_input, n_bootstrap=300, seed=0,
    )
    assert len(out) == 1
    expected_acme = 0.6 * 0.4
    assert abs(out["acme"].iloc[0] - expected_acme) < 0.05
    assert abs(out["ade"].iloc[0] - 0.3) < 0.05
    assert out["acme_p"].iloc[0] < 0.05  # significant indirect effect


def test_no_mediation_when_gene_independent():
    """When gene is independent of pathology, ACME ≈ 0; acme_p large."""
    rng = np.random.default_rng(0)
    n = 300
    pathology = rng.standard_normal(n)
    gene = rng.standard_normal(n)  # independent
    cogn = 0.3 * pathology + 0.4 * gene + rng.standard_normal(n) * 0.5
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=300, seed=0)
    assert abs(out["acme"].iloc[0]) < 0.05
    assert out["acme_p"].iloc[0] > 0.05


def test_n_bootstrap_param_respected():
    """Smaller n_bootstrap → noisier CI estimate (higher cross-seed variance)
    than larger n_bootstrap.

    Bootstrap percentile CIs converge to the fixed sampling-distribution
    quantiles as ``n_bootstrap → ∞``. At small ``n_bootstrap`` the estimated
    2.5/97.5 percentiles are sample-extremes of a tiny set of resamples, so
    they fluctuate strongly between RNG seeds (Monte-Carlo error scales as
    ``~1/sqrt(n_bootstrap)``). The CI width across seeds therefore has
    materially larger standard deviation at ``n_bootstrap=10`` than at
    ``n_bootstrap=300``. We compare cross-seed std rather than mean width
    because percentile estimates of the 95% interval at very small N tend to
    UNDERESTIMATE the asymptotic width (the empirical extremes are inside
    the true 95% interval), while the cross-seed variance grows monotonically
    as N shrinks — that's the directionally correct n_bootstrap-respect signal.
    """
    rng = np.random.default_rng(0)
    n = 200
    pathology = rng.standard_normal(n)
    gene = 0.4 * pathology + rng.standard_normal(n) * 0.5
    cogn = 0.3 * pathology + 0.3 * gene + rng.standard_normal(n) * 0.5
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)

    widths_small: list[float] = []
    widths_large: list[float] = []
    for seed in range(20):
        out_small = fit_formal_mediation(
            pseudobulk, df_input, n_bootstrap=10, seed=seed,
        )
        out_large = fit_formal_mediation(
            pseudobulk, df_input, n_bootstrap=300, seed=seed,
        )
        widths_small.append(
            float(
                out_small["acme_ci_hi_95"].iloc[0]
                - out_small["acme_ci_lo_95"].iloc[0]
            )
        )
        widths_large.append(
            float(
                out_large["acme_ci_hi_95"].iloc[0]
                - out_large["acme_ci_lo_95"].iloc[0]
            )
        )
    std_small = float(np.std(widths_small, ddof=1))
    std_large = float(np.std(widths_large, ddof=1))
    assert std_small > std_large, (
        f"expected n_bootstrap=10 to give noisier CI widths than n_bootstrap=300; "
        f"got std(width@10)={std_small:.4f}, std(width@300)={std_large:.4f}"
    )
    # The two regimes must produce non-identical CI widths (basic sanity that
    # the n_bootstrap parameter actually flows through to the percentile
    # computation).
    assert np.std(widths_small) > 0
    assert np.std(widths_large) > 0
    assert not np.allclose(widths_small, widths_large)


def test_effect_size_and_sign_set():
    """effect_size = abs(acme); effect_sign matches sign(acme); p == acme_p."""
    rng = np.random.default_rng(0)
    n = 100
    pathology = rng.standard_normal(n)
    gene = 0.5 * pathology + rng.standard_normal(n) * 0.5
    # Truly negative b: cogn = -0.5 * gene + noise (a > 0, b < 0 ⇒ acme < 0).
    cogn = -0.5 * gene + rng.standard_normal(n) * 0.5
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=200, seed=0)
    assert out["effect_size"].iloc[0] >= 0
    assert abs(out["effect_size"].iloc[0] - abs(out["acme"].iloc[0])) < 1e-9
    # effect_sign mirrors sign(acme); for exactly-zero acme the helper
    # coerces sign to +1 to keep the column non-zero (consensus-aggregator
    # contract).
    expected_sign = (
        np.sign(out["acme"].iloc[0]) if out["acme"].iloc[0] != 0 else 1.0
    )
    assert out["effect_sign"].iloc[0] == expected_sign
    # Negative DGP: confirm effect_sign actually picked up the negative branch.
    assert out["effect_sign"].iloc[0] == -1.0
    pd.testing.assert_series_equal(
        out["p"], out["acme_p"], check_names=False
    )


def test_drops_nan_subjects():
    """NaN in cogn or gpath drops subject; n_used reflects this."""
    rng = np.random.default_rng(0)
    n = 30
    pathology = np.linspace(0, 1, n)
    gene = pathology + 0.1 + rng.standard_normal(n) * 0.3
    cogn = 0.5 * pathology + 0.3 * gene + rng.standard_normal(n) * 0.3
    cogn[3] = np.nan
    cogn[7] = np.nan
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=100, seed=0)
    assert out["n_used"].iloc[0] == n - 2


def test_drops_nan_subjects_in_gpath():
    """NaN in gpath also drops the subject; n_used reflects this."""
    rng = np.random.default_rng(1)
    n = 25
    pathology = np.linspace(0, 1, n).copy()
    gene = pathology + 0.1 + rng.standard_normal(n) * 0.3
    cogn = 0.5 * pathology + 0.3 * gene + rng.standard_normal(n) * 0.3
    pathology[5] = np.nan
    pathology[12] = np.nan
    pathology[20] = np.nan
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=100, seed=0)
    assert out["n_used"].iloc[0] == n - 3


def test_sobel_p_matches_manual_formula():
    """``acme_p_sobel`` matches a manual Sobel z computed from the same OLS fits.

    Builds a fixed-seed DGP, runs the two HC3 OLS regressions outside the
    helper, computes ``z = (a*b) / sqrt(a^2*SE_b^2 + b^2*SE_a^2)`` directly
    from the statsmodels output, and checks the helper agrees within 1e-6.
    """
    rng = np.random.default_rng(2024)
    n = 250
    pathology = rng.standard_normal(n)
    gene = 0.5 * pathology + rng.standard_normal(n) * 0.4
    cogn = (
        0.25 * pathology + 0.35 * gene + rng.standard_normal(n) * 0.5
    )

    # Manual Sobel from HC3 OLS, exactly mirroring the helper's two fits.
    X_m = sm.add_constant(pathology, has_constant="add")
    X_y = sm.add_constant(
        np.column_stack([pathology, gene]), has_constant="add"
    )
    m_fit = sm.OLS(gene, X_m).fit(cov_type="HC3")
    y_fit = sm.OLS(cogn, X_y).fit(cov_type="HC3")
    a = float(m_fit.params[1])
    se_a = float(m_fit.bse[1])
    b = float(y_fit.params[2])
    se_b = float(y_fit.bse[2])
    z_manual = (a * b) / np.sqrt((a * a) * (se_b * se_b) + (b * b) * (se_a * se_a))
    p_manual = float(2.0 * (1.0 - norm.cdf(abs(z_manual))))

    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=50, seed=0)
    p_helper = float(out["acme_p_sobel"].iloc[0])
    assert abs(p_helper - p_manual) < 1e-6, (
        f"helper Sobel p={p_helper:.10f} vs manual={p_manual:.10f}"
    )


def test_rank_deficient_design_returns_nan():
    """Perfect collinearity (gene == pathology) ⇒ ACME / Sobel NaN."""
    rng = np.random.default_rng(3)
    n = 40
    pathology = rng.standard_normal(n)
    gene = pathology  # identical column ⇒ rank-deficient Y-design
    cogn = 0.5 * pathology + rng.standard_normal(n) * 0.5
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=50, seed=0)
    assert len(out) == 1
    for col in (
        "acme",
        "acme_ci_lo_95",
        "acme_ci_hi_95",
        "acme_p",
        "acme_p_sobel",
        "ade",
        "total_effect",
        "prop_mediated",
        "effect_size",
        "effect_sign",
        "p",
    ):
        assert np.isnan(out[col].iloc[0]), f"expected NaN for column {col}"


def test_bca_reduces_to_percentile_when_z0_and_accel_zero():
    from src.analysis.cohort_inference.formal_mediation import _bca_interval
    boot = np.linspace(-1.0, 1.0, 100001)      # symmetric, theta_hat=0 is the median => z0=0
    jack = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # symmetric => skew 0 => accel 0
    lo, hi = _bca_interval(boot, theta_hat=0.0, jack=jack, alpha=0.025)
    pct_lo, pct_hi = np.percentile(boot, [2.5, 97.5])
    assert abs(lo - pct_lo) < 1e-3
    assert abs(hi - pct_hi) < 1e-3


def test_jackknife_acme_length_and_finiteness():
    from src.analysis.cohort_inference.formal_mediation import _jackknife_acme
    rng = np.random.default_rng(0)
    n = 40
    path = rng.normal(size=n)
    gene = 0.5 * path + rng.normal(size=n)
    cogn = 0.3 * path + 0.4 * gene + rng.normal(size=n)
    jack = _jackknife_acme(cogn, path, gene)
    assert jack.shape == (n,)
    assert np.all(np.isfinite(jack))


def test_formal_mediation_has_bca_and_percentile_columns():
    rng = np.random.default_rng(1)
    n = 60
    pb = rng.normal(size=(n, 1, 1))
    df = pd.DataFrame({"cogn_global": rng.normal(size=n), "gpath": rng.normal(size=n)})
    out = fit_formal_mediation(pb, df, n_bootstrap=200, seed=42, n_jobs=1)
    for c in ["acme_ci_lo_95", "acme_ci_hi_95", "acme_ci_pct_lo_95", "acme_ci_pct_hi_95"]:
        assert c in out.columns
    assert np.isfinite(out["acme_p"].iloc[0])
    assert 0.0 <= out["acme_p"].iloc[0] <= 1.0


def test_joblib_parallel_matches_serial():
    """Threaded joblib (n_jobs=2) over multiple (CT, gene) pairs matches n_jobs=1."""
    rng = np.random.default_rng(5)
    n_subj, n_ct, n_gene = 50, 2, 3
    pathology = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = 0.3 * pathology + 0.2 * pseudobulk[:, 0, 0] + rng.standard_normal(n_subj) * 0.5
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})

    out_serial = fit_formal_mediation(
        pseudobulk, df_input, n_bootstrap=100, seed=0, n_jobs=1,
    )
    out_parallel = fit_formal_mediation(
        pseudobulk, df_input, n_bootstrap=100, seed=0, n_jobs=2,
    )
    assert len(out_serial) == n_ct * n_gene
    assert len(out_parallel) == n_ct * n_gene
    assert (out_serial["cell_type"].to_numpy()
            == out_parallel["cell_type"].to_numpy()).all()
    assert (out_serial["gene"].to_numpy()
            == out_parallel["gene"].to_numpy()).all()

    numeric_cols = [
        "acme",
        "acme_ci_lo_95",
        "acme_ci_hi_95",
        "acme_p",
        "acme_p_sobel",
        "ade",
        "total_effect",
        "prop_mediated",
        "effect_size",
        "effect_sign",
        "p",
        "q_storey",
        "q_per_ct_bh",
    ]
    for col in numeric_cols:
        np.testing.assert_allclose(
            out_serial[col].to_numpy(),
            out_parallel[col].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"column {col} differs between serial and threaded n_jobs=2",
        )

    assert (
        out_serial["n_used"].to_numpy()
        == out_parallel["n_used"].to_numpy()
    ).all()


def test_skipping_the_bca_jackknife_leaves_every_other_field_unchanged():
    rng = np.random.default_rng(3)
    n = 80
    path = rng.standard_normal(n)
    pb = (0.5 * path[:, None] + rng.standard_normal((n, 3))).reshape(n, 1, 3)
    df = pd.DataFrame({"cogn_global": 0.4 * pb[:, 0, 0] + rng.standard_normal(n), "gpath": path})
    full = fit_formal_mediation(pb, df, n_bootstrap=100, seed=1, n_jobs=1)
    lean = fit_formal_mediation(pb, df, n_bootstrap=100, seed=1, n_jobs=1, bca_ci=False)
    assert full[["acme_ci_lo_95", "acme_ci_hi_95"]].notna().all().all()
    assert lean[["acme_ci_lo_95", "acme_ci_hi_95"]].isna().all().all()
    rest = [c for c in full.columns if c not in ("acme_ci_lo_95", "acme_ci_hi_95")]
    pd.testing.assert_frame_equal(full[rest], lean[rest])
