"""Synthetic fixture shared by the covariate-adjustment tests and their golden file.

Kept free of any project import so the golden values can be produced by the
pre-change helpers (a ``git archive`` of the tree before the covariate path was
added) from the identical inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_SUBJ = 80
N_CT = 2
N_GENE = 3
MEDIATION_BOOTSTRAP = 40
SEED = 7
GOLDEN_NAME = "covariate_identity_golden.json"

# Columns each helper's golden frame is compared on: every column it emits.
METHODS = ("gcm", "mediation", "interaction", "quantile")


def make_fixture() -> tuple[np.ndarray, pd.DataFrame]:
    """(pseudobulk (80, 2, 3), cohort_df) with real pathology/expression structure,
    one NaN expression entry, and two covariate columns that the identity runs ignore."""
    rng = np.random.default_rng(SEED)
    path = rng.gamma(2.0, 0.4, size=N_SUBJ)
    z1 = rng.normal(size=N_SUBJ)
    z2 = rng.normal(size=N_SUBJ)
    pb = np.empty((N_SUBJ, N_CT, N_GENE))
    for c in range(N_CT):
        for g in range(N_GENE):
            pb[:, c, g] = 1.0 + 0.3 * path + 0.4 * z1 * (g + 1) / 3 + rng.normal(scale=0.5, size=N_SUBJ)
    pb[3, 1, 2] = np.nan
    cogn = -0.6 * path + 0.3 * pb[:, 0, 0] * (1 + 0.5 * path) + 0.5 * z1 + rng.normal(scale=0.6, size=N_SUBJ)
    cogn = np.nan_to_num(cogn)
    df = pd.DataFrame({"cogn_global": cogn, "gpath": path, "z1": z1, "z2": z2})
    return pb, df


def run_all(fit_gcm, fit_formal_mediation, fit_interaction_term_de, fit_quantile_regression,
            pb, df, **cov_kwargs) -> dict[str, pd.DataFrame]:
    """Run the four helpers on the fixture with serial workers (deterministic order)."""
    return {
        "gcm": fit_gcm(pb, df, n_jobs=1, **cov_kwargs),
        "mediation": fit_formal_mediation(
            pb, df, n_bootstrap=MEDIATION_BOOTSTRAP, seed=42, n_jobs=1, **cov_kwargs
        ),
        "interaction": fit_interaction_term_de(pb, df, n_jobs=1, **cov_kwargs),
        "quantile": fit_quantile_regression(pb, df, n_jobs=1, **cov_kwargs),
    }
