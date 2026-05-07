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

    Avoids the residual-method critique of Elman et al. 2022
    (*Alzheimers Res Ther* PMID:35879736), which showed that
    ``cogn − OLS(cogn ~ pathology)`` residuals remain highly correlated
    (r ≈ 0.83) with raw cognition. Stratification does not pre-regress;
    it restricts the contrast population so a subject's "vulnerability"
    is interpretable as "low cognition relative to subjects with the
    same pathology burden."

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


def cem_match_pairs(
    df: pd.DataFrame,
    *,
    id_col: str,
    treatment_col: str,
    covariate_specs: dict[str, object],
) -> list[tuple[str, str]]:
    """Coarsened exact matching: pair treatment=1 subjects with treatment=0
    controls within identical coarsened-covariate strata.

    Coarsens each covariate (via quantile binning for continuous, exact for
    categorical; per Iacus, King, Porro 2012 *Polit Anal*
    DOI:10.1093/pan/mpr013), groups subjects into strata defined by joint
    coarsened bins, and within each stratum returns one-to-one pairs
    ``(treated, control)`` up to
    ``min(n_treated_in_stratum, n_controls_in_stratum)``. Treated subjects
    in strata with no controls are dropped (no cross-stratum pairing).

    Parameters
    ----------
    df : pd.DataFrame
        Cohort frame with ``id_col``, ``treatment_col`` (binary 0/1), and
        the covariate columns named in ``covariate_specs``.
    id_col : str
        Subject identifier column.
    treatment_col : str
        Column with binary treatment indicator. Subjects with
        ``treatment_col == 1`` are "treated"; with ``== 0`` are "controls".
        Other values (NaN, 2+) are excluded.
    covariate_specs : dict[str, int | "exact"]
        Mapping covariate column → coarsening rule. ``int n`` means quantile
        bin into ``n`` bins via ``pd.qcut`` (drop duplicates); ``"exact"``
        means use the raw value as the bin.

    Returns
    -------
    list of (treated_id, control_id) tuples.

    Notes
    -----
    NaN in any covariate or treatment column drops the subject.
    """
    df = df.dropna(subset=[id_col, treatment_col, *covariate_specs.keys()]).copy()
    df = df[df[treatment_col].isin([0, 1])].copy()
    # Cast treatment to int — np.where in the caller sites returns float, which
    # propagates through groupby and could leave NaN in the strata if any rows
    # slipped past dropna. After isin + dropna, every value is 0 or 1.
    df[treatment_col] = df[treatment_col].astype(int)

    # Coarsen each covariate
    bin_cols: list[str] = []
    for col, spec in covariate_specs.items():
        bin_col = f"__bin_{col}__"
        if isinstance(spec, int):
            n_bins = spec
            # Prefer equal-frequency (quantile) bins; fall back to equal-width
            # (linspace) when qcut would collapse bins because of ties.
            # Both deliver n_bins distinct strata for non-degenerate data;
            # the linspace fallback handles bimodal / tie-heavy distributions.
            try:
                df[bin_col] = pd.qcut(
                    df[col], q=n_bins, labels=False, duplicates="raise",
                )
            except ValueError:
                edges = np.linspace(df[col].min(), df[col].max(), n_bins + 1)
                df[bin_col] = pd.cut(
                    df[col], bins=edges, labels=False, include_lowest=True,
                )
        elif spec == "exact":
            df[bin_col] = df[col]
        else:
            raise ValueError(
                f"covariate_specs[{col!r}] must be int or 'exact'; got {spec!r}"
            )
        bin_cols.append(bin_col)

    pairs: list[tuple[str, str]] = []
    for _, stratum in df.groupby(bin_cols, dropna=True, sort=False):
        treated = stratum.loc[stratum[treatment_col] == 1, id_col].tolist()
        controls = stratum.loc[stratum[treatment_col] == 0, id_col].tolist()
        n_pairs = min(len(treated), len(controls))
        for i in range(n_pairs):
            pairs.append((treated[i], controls[i]))
    return pairs


__all__ = [
    "quantile_labels",
    "apoe_e4_count_label",
    "msex_label",
    "bocancea_stratified_split",
    "cem_match_pairs",
]
