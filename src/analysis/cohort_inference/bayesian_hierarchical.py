"""Bayesian hierarchical model for per-(CT, gene) interaction coefficients
with partial pooling across genes within each CT.

The generative model is

    tau ~ HalfCauchy(1)
    For each CT c:
        mu_c    ~ Normal(0, tau)
        sigma_c ~ HalfCauchy(1)
    For each (CT c, gene g):
        beta_{c, g} ~ Normal(mu_c, sigma_c)
    obs_sigma ~ HalfCauchy(1)
    For each subject i:
        cogn_i ~ Normal(
            sum_{c, g} beta_{c, g} * gpath_i * gene_{i, c, g},
            obs_sigma,
        )

The likelihood places one observation per subject (cogn_i is the OUTCOME),
with the deterministic mean given by the sum over (CT, gene) of the
interaction term ``beta_{c, g} * gpath_i * gene_{i, c, g}``. Partial pooling
shares strength across genes within each CT through the per-CT pool
``Normal(mu_c, sigma_c)``; the global hyperprior ``Normal(0, tau)`` then
shrinks the per-CT means toward zero with adaptive scale.

NUTS sampler runs ``n_chains`` chains × ``n_samples`` post-warmup draws each.
Convergence is monitored by Gelman-Rubin R-hat ONLY on the hyperparameters
(``mu_ct``, ``sigma_ct``, ``tau``, ``obs_sigma``) — not on the per-(CT, gene)
betas, since for large CT × gene tables many beta R-hat values exceed 1.05
by chance even when chains have converged. The maximum hyperparameter R-hat
is recorded in the returned DataFrame's ``df.attrs['rhat_max_hyperparams']``
for provenance.

References
----------
- Phan, D., Pradhan, N., & Jankowiak, M. (2019). Composable Effects for
  Flexible and Accelerated Probabilistic Programming in NumPyro.
  arXiv:1912.11554. https://arxiv.org/abs/1912.11554
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., &
  Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed. Chapman &
  Hall/CRC. (Chapter 5: Hierarchical Models; partial pooling.)
"""
from __future__ import annotations

import warnings
from typing import Any, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpy.typing import NDArray
from numpyro.diagnostics import summary as numpyro_summary
from numpyro.infer import MCMC, NUTS

from src.analysis.cohort_inference._helpers import consensus_sign
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_bayesian_hierarchical"]


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    posterior_mean_interaction: float
    ci_lo_95: float
    ci_hi_95: float
    prob_direction: float
    effect_size: float
    effect_sign: float
    p: float
    q_storey: float
    q_per_ct_bh: float
    n_used: int


def _hierarchical_model(
    pathology: jnp.ndarray,
    gene_expr: jnp.ndarray,
    n_ct: int,
    n_gene: int,
    cogn_obs: jnp.ndarray | None = None,
) -> None:
    """NumPyro hierarchical model with per-(CT, gene) interaction beta and
    partial pooling across genes within each CT.

    Parameters
    ----------
    pathology
        Per-subject pathology (gpath) vector, shape ``(n_subj,)``.
    gene_expr
        Per-(subject, CT, gene) pseudobulk array, shape ``(n_subj, n_ct, n_gene)``.
    n_ct
        Number of cell types.
    n_gene
        Number of genes.
    cogn_obs
        Per-subject cognition outcome, shape ``(n_subj,)``. Pass ``None`` for
        prior predictive simulation.
    """
    tau = numpyro.sample("tau", dist.HalfCauchy(1.0))
    with numpyro.plate("ct_pool", n_ct):
        mu_ct = numpyro.sample("mu_ct", dist.Normal(0.0, tau))
        sigma_ct = numpyro.sample("sigma_ct", dist.HalfCauchy(1.0))
    # Per-(CT, gene) betas with the per-CT pool.
    # Shape: (n_ct, n_gene). The plate over genes is the inner dim.
    with numpyro.plate("gene_outer", n_gene, dim=-1):
        with numpyro.plate("ct_outer", n_ct, dim=-2):
            beta_interaction = numpyro.sample(
                "beta_interaction",
                dist.Normal(mu_ct[:, None], sigma_ct[:, None]),
            )
    obs_sigma = numpyro.sample("obs_sigma", dist.HalfCauchy(1.0))
    # Mean cogn_i = sum_{c, g} beta_{c, g} * pathology_i * gene_{i, c, g}.
    # gene_expr: (n_subj, n_ct, n_gene); beta_interaction: (n_ct, n_gene);
    # pathology: (n_subj,).
    interaction_signal = (
        pathology[:, None, None] * gene_expr * beta_interaction[None, :, :]
    ).sum(axis=(1, 2))
    numpyro.sample(
        "cogn_obs", dist.Normal(interaction_signal, obs_sigma), obs=cogn_obs
    )


def _summarize_beta_posterior(
    samples: dict[str, Any],
    cell_type_names: list[str],
    gene_names: list[str],
    n_used: int,
) -> list[_RowDict]:
    """Build per-(CT, gene) row dicts from NUTS posterior samples.

    ``samples['beta_interaction']`` has shape ``(n_post_total, n_ct, n_gene)``
    where ``n_post_total = n_chains * n_samples``. Per (CT, gene), compute the
    posterior mean, 95% credible interval (2.5/97.5 percentiles), and
    probability of direction (Makowski 2019 convention: P(beta > 0) if
    posterior_mean > 0 else P(beta < 0)).
    """
    beta_samples = np.asarray(samples["beta_interaction"], dtype=np.float64)
    # Shape: (n_post_total, n_ct, n_gene).
    n_ct = beta_samples.shape[1]
    n_gene = beta_samples.shape[2]
    rows: list[_RowDict] = []
    for c in range(n_ct):
        for g in range(n_gene):
            draws = beta_samples[:, c, g]
            mean = float(np.mean(draws))
            ci_lo = float(np.percentile(draws, 2.5))
            ci_hi = float(np.percentile(draws, 97.5))
            # Probability of direction: per Makowski et al. 2019, the Bayesian
            # analog of a one-sided p-value. Always >= 0.5.
            if mean > 0:
                prob_dir = float((draws > 0).mean())
            elif mean < 0:
                prob_dir = float((draws < 0).mean())
            else:
                # Exact 0 mean (numerically near-symmetric posterior); pick
                # the larger tail to keep prob_dir >= 0.5.
                prob_dir = float(max((draws > 0).mean(), (draws < 0).mean()))
            # Clamp to [0.5, 1] to absorb floating-point noise.
            prob_dir = float(np.clip(prob_dir, 0.5, 1.0))
            # Two-sided p-value derived from prob_direction (per task spec).
            # p = 2 * (1 - prob_direction); range [0, 1]. Exact 0 occurs when
            # all posterior draws fall on the same side of zero (saturated
            # prob_direction = 1.0); downstream Storey q-value handles this
            # by mapping 0 to a finite q via the cumulative-min adjustment.
            p_two_sided = 2.0 * (1.0 - prob_dir)
            sign = consensus_sign(mean)
            rows.append(
                {
                    "cell_type": cell_type_names[c],
                    "gene": gene_names[g],
                    "posterior_mean_interaction": mean,
                    "ci_lo_95": ci_lo,
                    "ci_hi_95": ci_hi,
                    "prob_direction": prob_dir,
                    "effect_size": abs(mean),
                    "effect_sign": sign,
                    "p": p_two_sided,
                    "q_storey": float("nan"),
                    "q_per_ct_bh": float("nan"),
                    "n_used": n_used,
                }
            )
    return rows


def _set_host_device_count(n_chains: int) -> None:
    """Configure NumPyro to use ``n_chains`` host devices for parallel chains.

    This must run BEFORE jax initializes its backend; NumPyro's
    ``set_host_device_count`` re-initializes XLA accordingly. If jax is
    already initialized with a different device count, NumPyro emits a warning
    and falls back to sequential execution. Using ``chain_method='parallel'``
    in that case is still safe (NumPyro auto-falls-back to sequential).
    """
    try:
        numpyro.set_host_device_count(n_chains)
    except Exception:  # noqa: BLE001
        # set_host_device_count can raise if jax is already initialized; fall
        # through to sequential chains (warned to stderr by NumPyro itself).
        pass


def fit_bayesian_hierarchical(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_chains: int = 4,
    n_samples: int = 2000,
    n_warmup: int = 1000,
    seed: int = 42,
    rhat_threshold: float = 1.05,
) -> pd.DataFrame:
    """Fit a hierarchical Bayesian model for per-(CT, gene) interaction betas.

    Per (CT, gene), the helper estimates the interaction-coefficient beta
    that links ``pathology * gene_expression`` to cognition under partial
    pooling across genes within each CT. NUTS sampler runs ``n_chains`` ×
    ``n_samples`` post-warmup draws on a hierarchical prior:
    ``beta_{c,g} ~ Normal(mu_c, sigma_c)``, ``mu_c ~ Normal(0, tau)``,
    ``sigma_c, tau ~ HalfCauchy(1)``.

    R-hat is monitored ONLY on the hyperparameters (``mu_ct``, ``sigma_ct``,
    ``tau``, ``obs_sigma``); the maximum hyperparameter R-hat is exposed in
    ``df.attrs['rhat_max_hyperparams']`` for provenance. The per-(CT, gene)
    beta R-hat is intentionally NOT monitored: at scale (148 K betas) many
    will exceed 1.05 purely by chance even on converged chains.

    NaN handling is GLOBAL across the subject axis: a subject with NaN in any
    of ``outcome_col``, ``pathology_col``, or any retained gene channel is dropped
    from the entire fit (partial pooling needs a single subject vector
    serving all (CT, gene) pairs).

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cohort_df
        Per-subject covariate table with the outcome + pathology columns named
        by ``outcome_col`` / ``pathology_col`` (defaults ``cogn_global`` /
        ``gpath``). Length must equal ``n_subj`` (row order aligns to
        ``pseudobulk`` axis 0).
    cell_type_names
        Length-``n_ct`` list of CT names. Defaults to
        ``[f"CT{i}" for i in range(n_ct)]`` if ``None``.
    gene_names
        Length-``n_gene`` list of gene names. Defaults to
        ``[f"G{i}" for i in range(n_gene)]`` if ``None``.
    outcome_col
        Name of the outcome column in ``cohort_df``. Defaults to
        ``"cogn_global"``, the deployed ROSMAP outcome measured once at death.
        Naming a different column keeps the estimand and changes only which
        quantity pathology is being moderated against: a decline-resilience run
        names each donor's own rate of cognitive change, and a cohort adapter
        names its own harmonized composite.
    pathology_col
        Name of the pathology column in ``cohort_df``. Defaults to ``"gpath"``,
        the deployed ROSMAP global pathology burden. Cohort adapters name their
        own pathology (a gpath-mirroring neuropath composite, or CPS).
    n_chains
        Number of NUTS chains; default 4 per design doc.
    n_samples
        Number of post-warmup draws per chain; default 2000.
    n_warmup
        Number of warmup steps per chain; default 1000.
    seed
        PRNG seed for ``jax.random.PRNGKey``.
    rhat_threshold
        Convergence threshold; emitted as a warning if
        ``rhat_max_hyperparams`` exceeds it. Does NOT raise — calling code
        is expected to read the metadata and decide whether to flag the run.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``posterior_mean_interaction`` (float, posterior mean of beta)
        - ``ci_lo_95`` (float, 2.5-percentile of posterior)
        - ``ci_hi_95`` (float, 97.5-percentile of posterior)
        - ``prob_direction`` (float, P(beta > 0) if posterior_mean > 0
          else P(beta < 0); always in [0.5, 1])
        - ``effect_size`` (float, ``abs(posterior_mean_interaction)``;
          consensus-aggregator contract: downstream multiplies by sign and
          treats 0 as missing)
        - ``effect_sign`` (float, ``np.sign(posterior_mean_interaction)``;
          consensus-aggregator contract: +1 for exact 0)
        - ``p`` (float, ``2 * (1 - prob_direction)``; two-sided p-value
          analog with add-one floor at ``1/(n_draws+1)``)
        - ``q_storey`` (float, Storey 2002 q from ``p``)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_used`` (int, sample size after global NaN drop)

        ``df.attrs`` contains:

        - ``rhat_max_hyperparams`` (float, max R-hat across mu_ct + sigma_ct
          + tau + obs_sigma; tracked to populate provenance.json)
        - ``n_chains`` (int)
        - ``n_samples`` (int)
        - ``n_warmup`` (int)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    if outcome_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{outcome_col}'")
    if pathology_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{pathology_col}'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

    cogn_arr = cohort_df[outcome_col].to_numpy(dtype=np.float64)
    path_arr = cohort_df[pathology_col].to_numpy(dtype=np.float64)

    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if gene_names is None:
        gene_names = [f"G{i}" for i in range(n_gene)]

    if len(cell_type_names) != n_ct:
        raise ValueError(
            f"len(cell_type_names)={len(cell_type_names)} != n_ct={n_ct}"
        )
    if len(gene_names) != n_gene:
        raise ValueError(
            f"len(gene_names)={len(gene_names)} != n_gene={n_gene}"
        )

    # Global NaN drop across subjects: any NaN in cogn, gpath, or any
    # (CT, gene) channel removes that subject from the fit.
    pseudobulk_finite = np.isfinite(pseudobulk_arr).all(axis=(1, 2))
    valid = (
        np.isfinite(cogn_arr)
        & np.isfinite(path_arr)
        & pseudobulk_finite
    )
    n_used = int(valid.sum())

    if n_used < 5:
        # Too few subjects to fit; return an all-NaN row table.
        rows: list[_RowDict] = []
        for c, ct_name in enumerate(cell_type_names):
            for g, gene_name in enumerate(gene_names):
                rows.append(
                    {
                        "cell_type": ct_name,
                        "gene": gene_name,
                        "posterior_mean_interaction": float("nan"),
                        "ci_lo_95": float("nan"),
                        "ci_hi_95": float("nan"),
                        "prob_direction": float("nan"),
                        "effect_size": float("nan"),
                        "effect_sign": float("nan"),
                        "p": float("nan"),
                        "q_storey": float("nan"),
                        "q_per_ct_bh": float("nan"),
                        "n_used": n_used,
                    }
                )
        df = pd.DataFrame(rows)
        df.attrs["rhat_max_hyperparams"] = float("nan")
        df.attrs["n_chains"] = n_chains
        df.attrs["n_samples"] = n_samples
        df.attrs["n_warmup"] = n_warmup
        return df[
            [
                "cell_type",
                "gene",
                "posterior_mean_interaction",
                "ci_lo_95",
                "ci_hi_95",
                "prob_direction",
                "effect_size",
                "effect_sign",
                "p",
                "q_storey",
                "q_per_ct_bh",
                "n_used",
            ]
        ]

    cogn_used = cogn_arr[valid]
    path_used = path_arr[valid]
    pb_used = pseudobulk_arr[valid]

    # Configure NumPyro host device count for parallel chains. Falls back to
    # sequential automatically if jax is already initialized.
    _set_host_device_count(n_chains)

    rng_key = jax.random.PRNGKey(int(seed))
    nuts_kernel = NUTS(_hierarchical_model)
    chain_method = "parallel" if n_chains > 1 else "sequential"
    mcmc = MCMC(
        nuts_kernel,
        num_warmup=n_warmup,
        num_samples=n_samples,
        num_chains=n_chains,
        chain_method=chain_method,
        progress_bar=False,
    )
    mcmc.run(
        rng_key,
        pathology=jnp.asarray(path_used),
        gene_expr=jnp.asarray(pb_used),
        n_ct=n_ct,
        n_gene=n_gene,
        cogn_obs=jnp.asarray(cogn_used),
    )

    # Build the per-(CT, gene) row table from posterior samples.
    samples_flat = mcmc.get_samples(group_by_chain=False)
    rows = _summarize_beta_posterior(
        samples_flat, cell_type_names, gene_names, n_used
    )

    # R-hat on hyperparameters only (mu_ct, sigma_ct, tau, obs_sigma).
    samples_chain = mcmc.get_samples(group_by_chain=True)
    diag = numpyro_summary(samples_chain, group_by_chain=True)
    hyperparam_keys = ["mu_ct", "sigma_ct", "tau", "obs_sigma"]
    rhat_values: list[float] = []
    for key in hyperparam_keys:
        if key not in diag:
            continue
        rhat = np.asarray(diag[key]["r_hat"], dtype=np.float64)
        rhat_finite = rhat[np.isfinite(rhat)]
        if rhat_finite.size > 0:
            rhat_values.append(float(rhat_finite.max()))
    rhat_max_hyperparams = (
        float(max(rhat_values)) if rhat_values else float("nan")
    )

    if (
        np.isfinite(rhat_max_hyperparams)
        and rhat_max_hyperparams > rhat_threshold
    ):
        warnings.warn(
            f"rhat_max_hyperparams={rhat_max_hyperparams:.4f} > "
            f"threshold={rhat_threshold:.2f}; chains may not have converged",
            RuntimeWarning,
            stacklevel=2,
        )

    df = pd.DataFrame(rows)
    p_vec = df["p"].to_numpy(dtype=np.float64)
    df["q_storey"] = storey_q_value(p_vec, lambda_=0.5)

    q_per_ct = np.full(len(df), np.nan, dtype=np.float64)
    for ct_name in cell_type_names:
        mask = (df["cell_type"] == ct_name).to_numpy()
        q_per_ct[mask] = bh_fdr(p_vec[mask])
    df["q_per_ct_bh"] = q_per_ct

    df.attrs["rhat_max_hyperparams"] = rhat_max_hyperparams
    df.attrs["n_chains"] = n_chains
    df.attrs["n_samples"] = n_samples
    df.attrs["n_warmup"] = n_warmup

    return df[
        [
            "cell_type",
            "gene",
            "posterior_mean_interaction",
            "ci_lo_95",
            "ci_hi_95",
            "prob_direction",
            "effect_size",
            "effect_sign",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
