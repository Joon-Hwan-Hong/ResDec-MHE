"""SEA-AD neuropathology composite that mirrors the RADC ``gpath`` global AD burden.

Why this exists
---------------
The SEA-AD external validation runs a moderation replication that must compare
like with like against ROSMAP. ROSMAP subjects carry the RADC ``gpath`` score, a
single global AD pathology burden. To place SEA-AD donors on a construct-matched
pathology axis, this module reconstructs the SAME composite from SEA-AD's
quantitative immunohistochemistry (IHC) measures. The moderation estimand then
runs this neuropath composite AND the SEA-AD continuous pathology score (CPS) in
parallel as two pathology axes.

The RADC ``gpath`` recipe (verified 2026-07-10 against RADC variable docs)
--------------------------------------------------------------------------
``gpath`` is a global AD pathology burden built from three pathologies:
neuritic plaques, diffuse plaques, and neurofibrillary tangles. Construction:
for each pathology type, the count in EACH region is scaled by dividing by that
region's standard deviation (across subjects). The scaled regional values are
AVERAGED across regions to get a per-type summary. The three per-type summaries
are averaged, and a SQUARE ROOT is applied. The ``/SD`` scaling (not z-scoring)
is essential: it keeps values non-negative so the final sqrt is defined
(z-scoring would produce negatives and break the sqrt).

The SEA-AD mirror
-----------------
Three IHC measures stand in for the three RADC pathology types:

    m1 = "percent 6e10 dense core plaque area"   amyloid, ~neuritic plaques
    m2 = "percent 6e10 diffuse plaque area"      amyloid, ~diffuse plaques
    m3 = "percent AT8 positive area"             tau,     ~neurofibrillary tangles

Each donor's composite is built by, per measure, dividing every regional value
by that (measure, region) across-donor SD, averaging the scaled values over the
donor's available regions, averaging the three per-measure summaries, and taking
the square root. This is a faithful re-implementation of the ``gpath`` procedure
on the SEA-AD substrate.

KEY CAVEAT (construct difference to report, not hide)
-----------------------------------------------------
RADC ``gpath`` is built from SILVER-STAIN COUNTS of plaques and tangles, whereas
this SEA-AD mirror is built from IHC PERCENT-AREA measures (6e10 for amyloid, AT8
for tau). The procedure is identical, but the underlying quantity differs
(counts vs stained-area fraction). This is a construct difference between the two
cohorts' pathology axes and must be reported, not concealed.

The ``/SD``-not-z reason (restated)
-----------------------------------
Only ``scale="sd"`` is implemented. Dividing each regional value by its
across-donor SD rescales without recentering, so every scaled value stays
non-negative and the final ``sqrt`` of the averaged burden is always defined.
z-scoring recenters to mean zero, producing negative values whose averaged
burden could be negative and make ``sqrt`` undefined. There is therefore no
z-score mode.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# The three SEA-AD IHC measures that stand in for the RADC gpath pathology types.
NEURITIC_PLAQUE_MEASURE = "percent 6e10 dense core plaque area"  # amyloid, ~neuritic
DIFFUSE_PLAQUE_MEASURE = "percent 6e10 diffuse plaque area"  # amyloid, ~diffuse
TANGLE_MEASURE = "percent AT8 positive area"  # tau, ~neurofibrillary tangles

DEFAULT_MEASURES = (
    NEURITIC_PLAQUE_MEASURE,
    DIFFUSE_PLAQUE_MEASURE,
    TANGLE_MEASURE,
)

DEFAULT_DONOR_COL = "Donor ID"
DEFAULT_REGION_COL = "brain region"

# Source workbook: the multi-region sheet carries 84 donors x 11 regions with all
# three measures present (grey-matter analysis region only, one row per donor-region).
DEFAULT_SHEET = "Travaglini 2026 (multi-region)"
DEFAULT_NEUROPATH_XLSX = Path(
    "/host/milan/tank/Joon/__datasets/SEA-AD/metadata/portal/"
    "sea-ad-quantitative-neuropathology-063026.xlsx"
)

COMPOSITE_NAME = "neuropath_gpath_mirror"


def build_neuropath_composite(
    long_df: pd.DataFrame,
    *,
    donor_col: str = DEFAULT_DONOR_COL,
    region_col: str = DEFAULT_REGION_COL,
    measures: tuple[str, ...] = DEFAULT_MEASURES,
    regions: list[str] | None = None,
    scale: str = "sd",
    require_all_measures: bool = True,
) -> pd.Series:
    """Build the per-donor gpath-mirror neuropath composite (the load-bearing core).

    Faithful re-implementation of the RADC ``gpath`` construction on SEA-AD IHC
    measures. See the module docstring for the recipe and the counts-vs-area
    construct caveat.

    Parameters
    ----------
    long_df
        Long-form table with one row per (donor, region) and one column per
        measure. Must contain ``donor_col``, ``region_col`` and every entry of
        ``measures``.
    donor_col, region_col
        Column names for the donor id and brain region.
    measures
        The three measure columns (neuritic, diffuse, tangle analogs).
    regions
        If ``None`` (default) use every region present in ``long_df`` (GLOBAL).
        Otherwise subset to this list of regions before scaling (the
        region-matched sensitivity variant, e.g. ``["DFC"]``). The per-region SD
        is always computed within the retained rows.
    scale
        Must be ``"sd"``. Any other value raises ``ValueError``: dividing by the
        across-donor SD (not z-scoring) keeps scaled values non-negative so the
        final ``sqrt`` is defined.
    require_all_measures
        If ``True`` (default, faithful to ``gpath`` needing all three pathology
        types) a donor missing ANY per-measure summary gets a NaN composite. If
        ``False`` the composite averages whatever per-measure summaries exist.

    Returns
    -------
    pd.Series
        Per-donor composite indexed by donor id, named ``"neuropath_gpath_mirror"``.
        Donors with no usable pathology signal (or, under
        ``require_all_measures``, a missing measure) are recorded as NaN.
    """
    if scale != "sd":
        raise ValueError(
            f"scale={scale!r} is not supported. Only scale='sd' is faithful to the "
            "RADC gpath construction: dividing each regional value by its across-donor "
            "standard deviation (not z-scoring) keeps every scaled value non-negative, "
            "so the final sqrt of the averaged burden is always defined. A z-score mode "
            "recenters to mean zero, produces negatives, and would make the sqrt undefined."
        )

    required = [donor_col, region_col, *measures]
    missing = [c for c in required if c not in long_df.columns]
    if missing:
        raise KeyError(f"long_df is missing required columns: {missing}")

    work = long_df.loc[:, required].copy()
    if regions is not None:
        work = work[work[region_col].isin(list(regions))]
    # Defensive: a non-unique caller index would make the index-aligned division
    # below blow up (many-to-many). A fresh RangeIndex removes that footgun.
    work = work.reset_index(drop=True)

    donor_key = work[donor_col]

    # Per-measure per-donor summary: for each (measure, region) divide by the
    # across-donor SD, then average the scaled values over the donor's regions.
    summaries: dict[str, pd.Series] = {}
    for measure in measures:
        values = pd.to_numeric(work[measure], errors="coerce")

        # Percent-area burdens must be non-negative. A negative value (data error
        # or bad coercion) would make the averaged burden negative and the final
        # sqrt undefined, so fail loudly rather than emit a silent NaN.
        neg = values < 0
        if neg.any():
            raise ValueError(
                f"measure {measure!r} has {int(neg.sum())} negative value(s); "
                "the composite requires non-negative (percent-area) inputs"
            )

        # SD across donors within each region (pandas .std() -> ddof=1, skipna).
        sd_by_region = values.groupby(work[region_col]).std()
        sd = work[region_col].map(sd_by_region).astype(float)

        # Exclude any (measure, region) whose SD is 0 or NaN: set its SD to NaN so
        # the division yields NaN (excluded from the mean) rather than div-by-zero.
        sd_usable = sd.where((sd != 0) & sd.notna())

        # Per-region /SD scaling; NaN value or excluded cell -> NaN (contributes nothing).
        scaled = values / sd_usable

        # Mean of the scaled values across the donor's available regions; a donor
        # with no usable region for this measure yields NaN (all-NaN group).
        summaries[measure] = scaled.groupby(donor_key).mean()

    summary_df = pd.DataFrame(summaries)

    # Average the three per-measure summaries. require_all_measures -> NaN if any
    # per-measure summary is NaN; otherwise average whatever summaries exist.
    combined = summary_df.mean(axis=1, skipna=not require_all_measures)

    # combined is non-negative by construction (values and SDs are non-negative),
    # so sqrt is always defined; NaN combined -> NaN composite.
    composite = np.sqrt(combined)
    composite.name = COMPOSITE_NAME
    composite.index.name = donor_col
    return composite


def load_neuropath_long(
    xlsx_path: str | Path = DEFAULT_NEUROPATH_XLSX,
    sheet: str = DEFAULT_SHEET,
    *,
    donor_col: str = DEFAULT_DONOR_COL,
    region_col: str = DEFAULT_REGION_COL,
    measures: tuple[str, ...] = DEFAULT_MEASURES,
) -> pd.DataFrame:
    """Read the SEA-AD quantitative-neuropathology workbook into a long-form frame.

    Returns a frame with exactly ``[donor_col, region_col, *measures]`` (native
    column names preserved) so that ``build_neuropath_composite`` composes with
    it using all defaults. The default sheet is the multi-region sheet (84 donors,
    11 regions, all three measures present).
    """
    xlsx_path = Path(xlsx_path)
    frame = pd.read_excel(xlsx_path, sheet_name=sheet)

    keep = [donor_col, region_col, *measures]
    missing = [c for c in keep if c not in frame.columns]
    if missing:
        raise KeyError(
            f"sheet {sheet!r} in {xlsx_path} is missing required columns: {missing}"
        )
    return frame.loc[:, keep].copy()


if __name__ == "__main__":  # pragma: no cover
    long_df = load_neuropath_long()
    composite = build_neuropath_composite(long_df)
    print(f"neuropath gpath-mirror composite over {composite.notna().sum()} donors")
    print(composite.describe())
