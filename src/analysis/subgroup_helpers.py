"""Shared subgroup-labeling helpers for ResDec-MHE interpretability scripts.

Consolidates the label/quartile helpers previously duplicated across
``scripts/resdec_mhe/interpretability/variance_decomposition.py`` and
``scripts/resdec_mhe/interpretability/subgroup_r2.py``. Keeping one authoritative
implementation prevents drift: APOE-ε4 count, sex string, and generic
rank-then-qcut quantile labels must be computed identically across the two
scripts so the same subjects land in the same buckets.

All helpers preserve ``None`` for NaN / missing entries so the downstream
subgroup logic drops those rows rather than silently bucketing them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_labels(
    series: pd.Series,
    n_quantiles: int = 4,
    prefix: str = "Q",
) -> pd.Series:
    """Assign ``{prefix}1..{prefix}n_quantiles`` labels via rank-then-qcut.

    ``rank(method="first")`` breaks ties so ``qcut`` always produces
    equal-sized buckets (modulo one bucket absorbing the remainder when the
    valid count is not divisible by ``n_quantiles``).

    Parameters
    ----------
    series : pd.Series
        Numeric series to quantile. NaN entries receive ``None`` labels.
    n_quantiles : int, default 4
        Number of equal-sized buckets to form over the non-null subset.
    prefix : str, default "Q"
        Label prefix; output labels are ``f"{prefix}{i}"`` for
        ``i ∈ 1..n_quantiles``.

    Returns
    -------
    pd.Series (dtype=object)
        Same index as ``series``; None for NaN entries, otherwise
        ``f"{prefix}{k}"`` for the assigned bucket.
    """
    labels = pd.Series([None] * len(series), index=series.index, dtype=object)
    valid = series.notna()
    if valid.sum() >= n_quantiles:
        q = pd.qcut(
            series.loc[valid].rank(method="first"),
            q=n_quantiles,
            labels=[f"{prefix}{i + 1}" for i in range(n_quantiles)],
        )
        labels.loc[valid] = q.astype(str).to_numpy()
    return labels


def _apoe_e4_count(genotype: object) -> object:
    """Return the number of ε4 alleles in an APOE genotype string (0/1/2) or None.

    APOE genotypes are encoded as two-digit concatenations of allele numbers
    (22, 23, 24, 33, 34, 44) — the number of "4"s is the ε4 count.
    """
    if genotype is None:
        return None
    try:
        g_float = float(genotype)
        if np.isnan(g_float):
            return None
        g_str = str(int(g_float))
    except (TypeError, ValueError):
        g_str = str(genotype)
    return g_str.count("4")


def apoe_e4_count_label(genotype: object) -> str | None:
    """Stringify the ε4 count, preserving None for missing genotypes."""
    c = _apoe_e4_count(genotype)
    return str(c) if c is not None else None


def msex_label(x: object) -> str | None:
    """Stringify msex (0/1), preserving None for NaN entries."""
    if pd.isna(x):
        return None
    return str(int(x))


def bocancea_stratified_split(
    df: pd.DataFrame,
    *,
    id_col: str,
    gpath_col: str,
    cogn_col: str,
    gpath_top_frac: float = 0.5,
    cogn_quartile_frac: float = 0.25,
) -> tuple[list[str], list[str]]:
    """Bocancea-stratified resilient/vulnerable splitter.

    Operationalization per Bocancea et al. 2021 *Neurology*
    (DOI:10.1212/WNL.0000000000012499): resilience is meaningful only within
    the subset of subjects who carry substantial AD pathology. The function
    (1) restricts to the top ``gpath_top_frac`` by ``gpath_col`` (the
    high-pathology stratum), then (2) within that stratum returns the top
    ``cogn_quartile_frac`` by ``cogn_col`` as resilient and the bottom
    ``cogn_quartile_frac`` as vulnerable.

    This avoids the residual-method critique of Elman et al. 2022 (PMID:
    35879736) which showed that ``cogn − OLS(cogn ~ pathology)`` residuals
    remain ~0.83 correlated with raw cognition (in our cohort r=0.881 for
    gpath_only). Bocancea-style stratification does NOT pre-regress; it
    restricts the contrast population so a subject's "vulnerability" is
    interpretable as "low cognition relative to other subjects with the
    same pathology load."

    Parameters
    ----------
    df : pd.DataFrame
        Metadata frame with at least ``id_col``, ``gpath_col``, ``cogn_col``.
    id_col : str
        Column with the subject identifier (output values come from this).
    gpath_col, cogn_col : str
        Pathology and cognition column names.
    gpath_top_frac : float, default 0.5
        Top fraction by ``gpath_col`` defining the high-pathology stratum.
    cogn_quartile_frac : float, default 0.25
        Top/bottom fraction of ``cogn_col`` within the stratum.

    Returns
    -------
    (resilient_ids, vulnerable_ids) : tuple[list[str], list[str]]
        Subject IDs in each group, ordered by their appearance in ``df``
        (lists, not sets, for reproducible downstream usage).

    Notes
    -----
    Subjects with NaN in ``gpath_col`` or ``cogn_col`` are excluded from
    BOTH groups (no implicit imputation).
    """
    finite = df.dropna(subset=[gpath_col, cogn_col])
    gpath_thresh = finite[gpath_col].quantile(1.0 - gpath_top_frac)
    high_path = finite[finite[gpath_col] >= gpath_thresh]
    cogn_hi = high_path[cogn_col].quantile(1.0 - cogn_quartile_frac)
    cogn_lo = high_path[cogn_col].quantile(cogn_quartile_frac)
    resilient = high_path.loc[high_path[cogn_col] >= cogn_hi, id_col].tolist()
    vulnerable = high_path.loc[high_path[cogn_col] <= cogn_lo, id_col].tolist()
    return resilient, vulnerable


__all__ = [
    "quantile_labels",
    "apoe_e4_count_label",
    "msex_label",
    "bocancea_stratified_split",
]
