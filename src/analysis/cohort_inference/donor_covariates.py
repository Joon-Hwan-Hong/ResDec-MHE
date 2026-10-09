"""Donor-level and population-level covariates for the adjusted moderation tests.

The four moderation procedures (GCM partial association, mediation, product-term
interaction, inter-quantile regression) condition only on global pathology. A
positive partial association in every neuronal population is also what one
shared donor-level factor would produce, so this module builds the adjustment set
those procedures can add as main effects:

- ``cov_age_death_z``: age at death, standardized. Read from the cohort table
  built from the project ``metadata.csv``, which carries exact ages above 90;
  ``ROSMAP_clinical.csv`` censors them to the string "90+" and must not be used.
- ``cov_msex``: sex indicator (1 male), as coded in the cohort table.
- ``cov_educ_z``: years of education, standardized.
- ``cov_pmi_z`` and ``cov_pmi_missing``: post-mortem interval, with a missing
  value imputed at the median of the observed donors before standardizing, and
  an indicator marking the imputed donors. When exactly ONE donor is missing,
  the indicator is a single-donor dummy: OLS and quantile fits reproduce that
  donor exactly (leverage 1, residual 0), so it contributes nothing to any other
  coefficient, and HC3 divides its zero residual by ``1 - h = 0``, which returns
  an infinite or arbitrary standard error. The indicator model's estimates are
  then exactly those of the fit without that donor (and its HC0 covariance is
  identical), so in that case the donor's ``cov_pmi_z`` is set to NaN and no
  indicator column is emitted: the helpers' finite-row mask drops the donor,
  which realizes the indicator model with the undefined HC3 term at its limit
  of zero. With two or more missing donors the indicator is kept.
- ``cov_source_multiregion_only`` and ``cov_source_both``: input-source
  indicators against the DLPFC-only reference, from the per-donor component map.
- ``cov_log1p_nuclei_z__ct<j>``: log1p of the donor's assigned nucleus count in
  population ``j``, standardized within that population. This one is a property
  of the population's expression profile, so it is returned per cell type.

Sequencing batch is not included: the multiregion component records no batch,
so it is undefined for the multiregion-only donors.

Continuous columns are standardized with the mean and population SD (ddof 0)
over the donors supplied. Standardizing changes only the covariates' own
coefficients and the conditioning of the design, never the adjusted coefficient
of a named term.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = ["SOURCE_LEVELS", "build_donor_covariates", "load_component_assign"]

# Reference level first; one indicator for each of the other two.
SOURCE_LEVELS: tuple[str, ...] = ("dlpfc_only", "multiregion_only", "both")


def load_component_assign(path) -> dict[str, str]:
    """``{donor_id: source label}`` from ``loco_donor_component_map.json`` (key ``assign``)."""
    import json
    from pathlib import Path

    return {str(k): str(v) for k, v in json.loads(Path(path).read_text())["assign"].items()}


def _zscore(x: NDArray) -> tuple[NDArray, float, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd == 0.0:
        raise ValueError("cannot standardize a constant covariate")
    return (x - mu) / sd, mu, sd


def build_donor_covariates(
    cohort_df: pd.DataFrame,
    *,
    component_assign: Mapping[str, str],
    cell_counts: NDArray,
    cell_type_names: Sequence[str],
    id_col: str = "ROSMAP_IndividualID",
) -> tuple[pd.DataFrame, list[str], dict[str, list[str]], dict]:
    """Append the adjustment columns to a copy of ``cohort_df``.

    Parameters
    ----------
    cohort_df
        Cohort table in pseudobulk row order, carrying ``age_death``, ``msex``,
        ``educ``, ``pmi`` and ``id_col``.
    component_assign
        ``{donor_id: one of SOURCE_LEVELS}`` for every donor.
    cell_counts
        ``(n_subj, n_ct)`` assigned nucleus counts in the same row order.
    cell_type_names
        Length-``n_ct`` population names, in ``cell_counts`` column order.

    Returns
    -------
    (frame, covariate_cols, ct_covariate_cols, definitions)
        ``frame`` is the augmented copy; ``covariate_cols`` the donor-level
        column names; ``ct_covariate_cols`` ``{cell_type: [column]}``; and
        ``definitions`` a JSON-serializable record of every column's source,
        transformation, scale and coverage.
    """
    df = cohort_df.reset_index(drop=True).copy()
    n = len(df)
    counts = np.asarray(cell_counts, dtype=np.float64)
    if counts.shape != (n, len(cell_type_names)):
        raise ValueError(
            f"cell_counts shape {counts.shape} != ({n}, {len(cell_type_names)})"
        )
    if not np.all(np.isfinite(counts)) or (counts < 0).any():
        raise ValueError("cell_counts must be finite and non-negative")

    defs: dict[str, dict] = {}
    for src, col in (("age_death", "cov_age_death_z"), ("educ", "cov_educ_z")):
        x = pd.to_numeric(df[src], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{src} has {int((~np.isfinite(x)).sum())} missing values")
        z, mu, sd = _zscore(x)
        df[col] = z
        defs[col] = {"source": src, "transform": "z-score (ddof 0)",
                     "mean": mu, "sd": sd, "n_observed": int(n)}

    sex = pd.to_numeric(df["msex"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isin(sex, (0.0, 1.0))):
        raise ValueError("msex must be coded 0/1 for every donor")
    df["cov_msex"] = sex
    defs["cov_msex"] = {"source": "msex", "transform": "indicator, 1 = male",
                        "n_male": int(sex.sum()), "n_female": int(n - sex.sum())}

    pmi = pd.to_numeric(df["pmi"], errors="coerce").to_numpy(dtype=np.float64)
    miss = ~np.isfinite(pmi)
    median = float(np.median(pmi[~miss]))
    pmi_filled = np.where(miss, median, pmi)
    z, mu, sd = _zscore(pmi_filled)
    singleton = int(miss.sum()) == 1
    if singleton:
        z = np.where(miss, np.nan, z)
    df["cov_pmi_z"] = z
    if not singleton:
        df["cov_pmi_missing"] = miss.astype(np.float64)
    defs["cov_pmi_z"] = {
        "source": "pmi (hours)",
        "transform": "missing imputed at the observed median, then z-score (ddof 0)",
        "imputed_value_hours": median, "mean_after_imputation": mu,
        "sd_after_imputation": sd, "n_observed": int((~miss).sum()),
        "n_imputed": int(miss.sum()),
        "imputed_donors": df.loc[miss, id_col].astype(str).tolist(),
    }
    if singleton:
        defs["cov_pmi_z"]["singleton_missing_resolution"] = (
            "one donor missing: a missingness indicator would give that donor leverage 1, "
            "an exact fit, and an undefined HC3 term (0/0). Its estimates equal those "
            "without the donor, so the donor's cov_pmi_z is NaN and the helpers drop it "
            "(n_used 1 lower); no indicator column is emitted."
        )
    else:
        defs["cov_pmi_missing"] = {"source": "pmi", "transform": "indicator, 1 = imputed",
                                   "n_one": int(miss.sum())}

    ids = df[id_col].astype(str).tolist()
    missing_ids = [d for d in ids if d not in component_assign]
    if missing_ids:
        raise ValueError(f"{len(missing_ids)} donors lack a source label: {missing_ids[:5]}")
    src = np.array([component_assign[d] for d in ids])
    bad = sorted(set(src) - set(SOURCE_LEVELS))
    if bad:
        raise ValueError(f"unknown source labels {bad}")
    for level in SOURCE_LEVELS[1:]:
        col = f"cov_source_{level}"
        df[col] = (src == level).astype(np.float64)
        defs[col] = {"source": "loco_donor_component_map.json assign",
                     "transform": f"indicator, 1 = {level}; reference {SOURCE_LEVELS[0]}",
                     "n_one": int((src == level).sum())}
    defs["source_counts"] = {lvl: int((src == lvl).sum()) for lvl in SOURCE_LEVELS}

    covariate_cols = [
        "cov_age_death_z", "cov_msex", "cov_educ_z", "cov_pmi_z",
        *([] if singleton else ["cov_pmi_missing"]),
        "cov_source_multiregion_only", "cov_source_both",
    ]

    ct_cols: dict[str, list[str]] = {}
    nuc_defs: dict[str, dict] = {}
    for j, ct in enumerate(cell_type_names):
        col = f"cov_log1p_nuclei_z__ct{j:02d}"
        z, mu, sd = _zscore(np.log1p(counts[:, j]))
        df[col] = z
        ct_cols[str(ct)] = [col]
        nuc_defs[str(ct)] = {
            "column": col, "mean_log1p": mu, "sd_log1p": sd,
            "n_zero_count": int((counts[:, j] == 0).sum()),
            "median_count": float(np.median(counts[:, j])),
        }
    defs["cov_log1p_nuclei_z"] = {
        "source": "cell_counts in each donor .pt (assigned nuclei, summed over regions)",
        "transform": "log1p, then z-score (ddof 0) within each population",
        "per_cell_type": nuc_defs,
    }
    defs["excluded"] = {
        "sequencing_batch": (
            f"undefined for the {int((src == 'multiregion_only').sum())} "
            "multiregion-only donors: the multiregion object records no batch "
            "field, only Sample and LibType"
        ),
    }
    return df, covariate_cols, ct_cols, defs
