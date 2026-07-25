"""Cross-run donor-attention comparison (Task B1b, design section 5.5 SUPPORTING).

Task B1 hooks the frozen TabPFN base and asks, per cohort, which ROSMAP CONTEXT donors a
query donor retrieves. Two of the readouts design section 5.5 names alongside that
PRIMARY estimand are inherently CROSS-RUN, comparing a ROSMAP run against a SEA-AD run,
so no single-cohort driver can produce them:

  (a) per-donor influence CONCORDANCE -- the attention each ROSMAP context donor receives
      from ROSMAP queries against the attention the SAME donor receives from SEA-AD
      queries, Spearman in the shared donor space;
  (b) retrieval PEAKEDNESS distribution -- per-query attention entropy and effective
      #donors, the ROSMAP-query distribution against the SEA-AD-query distribution, which
      is the domain-shift signature.

It also carries the outcome-permutation null on Task B1's OWN primary readout,
``Spearman(C_q, y_q)``, which design section 6 requires for every concordance and which
B1 did not compute. That null is per-cohort rather than cross-run, but it is computable
post hoc from the arrays B1 already wrote, so it lands here rather than forcing a re-run
of the GPU driver.

THE SHARED DONOR SPACE IS EXACT, NOT APPROXIMATE. Both cohorts' queries attend over the
SAME ROSMAP fold-train contexts (P4), so both runs report an influence value for every
ROSMAP donor. Alignment therefore uses ``transport_concordance.align_scores(fill=None)``,
which REQUIRES identical key sets: a donor present on one side only is a wiring error
(a mis-globbed arm directory, a partial run), never an absence to be unioned and filled.

STATISTICS
    (a) reuses the P12 machinery verbatim rather than re-deriving it: Spearman with
    pairwise-complete deletion, the label-permutation null that permutes the REGION side
    and holds ROSMAP fixed with an add-one upper-tail p over >= 1000 draws, and
    ``input_driven = observed - floor`` where the floor term is the SAME statistic on
    the two cohorts' STRUCTURAL-FLOOR vectors (``donor_influence_floor`` on BOTH sides,
    which Task B1 emits for every arm and view). The SEA-AD region-to-region matrix
    carries the same three: a null per region pair and a floor-vs-floor matrix, so
    ``input_driven`` exists region-to-region as well as ROSMAP-to-region. How to read
    that floor term for THIS readout is in the driver's ``readouts`` block, which is
    where a reader meets the number.

    (b) is a two-sample comparison, which section 5.5 names without pinning a statistic,
    so BOTH conventional readings are computed and the primary is named (the project's
    standing resolution for an unpinned axis):
      * PRIMARY ``scipy.stats.mannwhitneyu(..., alternative="two-sided")``, the house
        convention across this codebase, testing a location shift;
      * COMPANION ``scipy.stats.ks_2samp``, sensitive to shape rather than location alone;
      * EFFECT SIZE rank-biserial ``r = 2U/(n1 n2) - 1`` computed from the U
        ``mannwhitneyu`` already returns, chosen over a standardised mean difference
        because entropy and effective #donors are bounded and skewed and because r is a
        pure function of U that assumes nothing further.
    Both quantities are compared on the OBSERVED arrays and, SEPARATELY, on the
    structural-floor arrays. The floor comparison is reported BESIDE the observed one and
    is never subtracted from it: unlike a Spearman concordance, a two-sample test
    statistic has no defined "observed minus floor".

NaN POLICY. Non-finite entries are dropped before every statistic and the surviving
support is reported as ``n_used`` beside the full ``n``, so a comparison computed on a
reduced support is visible rather than implicit. A statistic that cannot be defined at
all (an empty sample) is reported as None with the reason in ``status``, never coerced
to a neutral value.

INTERVALS come in TWO schemes, which must not be confused. A single reported Spearman
takes ``transport_metrics.bootstrap_ci``, the helper behind the published EXP-074
interval, which resamples the aligned (unit, unit) pairs. A CONTRAST of two Spearmans
computed on two DIFFERENT vector pairs over the same units (``input_driven`` = observed
minus floor, and the observed-minus-control and bracket differences) takes
:func:`paired_difference_ci` instead: one index vector per resample applied to all four
vectors, which is the only resample that estimates the difference rather than two
unlinked marginals, and which the single-pair helper's signature cannot express. What
carries no interval is the two-sample peakedness statistics, which compare two
independent samples of unequal length and so have no shared index to pair over.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import scipy.stats

from src.analysis.replication.transport_metrics import bootstrap_ci

# The view names are single-sourced from the PRODUCER rather than restated here: they are
# also the npz key prefixes this module indexes with, so a divergence would read as a
# missing array rather than as a mismatch.
from src.analysis.whole_model.donor_attention import ATTENTION_VIEWS, LAST_LAYER
from src.analysis.whole_model.structural_floor import label_permutation_null
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance,
    concordance_detail,
    concordance_with_null,
    input_driven,
    region_matrix,
)

# The two peakedness quantities design section 5.5 names ("per-query attention entropy /
# effective #donors"). Both are per-QUERY arrays in the Task-B1 npz.
PEAKEDNESS_QUANTITIES = ("entropy", "effective_n_donors")

# The OBSERVED / query-shuffle-FLOOR axis, as the npz key suffix that selects each layer.
# Task B1 emits both layers for EVERY per-query quantity, peakedness and C_q alike, so
# this is the one place the axis is spelled out and every consumer derives from it.
PEAKEDNESS_LAYERS = {"observed": "", "floor": "_floor"}

# Task-B1 json keys: the observed per-donor influence and its structural floor.
INFLUENCE_KEY = "donor_influence"
INFLUENCE_FLOOR_KEY = "donor_influence_floor"

# Task B1 gained its random-model-control flag AFTER the deployed observed outputs were
# written, so an artifact carrying no flag predates it and is observed. That is the
# producer's own rule (``run_donor_attention._IDENTITY_DEFAULTS``): a run with no flag
# cannot have been a control run, and refusing an unflagged artifact would reject every
# deployed observed arm and every retained checkpoint beside it.
CONTROL_ABSENT_DEFAULT = False
FOLD_FINGERPRINT_DEFAULTS = {"negative_control": CONTROL_ABSENT_DEFAULT}

# The per-query peakedness arrays this comparator consumes, named WITHOUT the view
# prefix. The alpha-redundancy check compares exactly these (plus the retrieval arrays
# and the two influence maps) rather than every array Task B1 writes: asserting
# invariance of a quantity this module never reads would turn an unrelated upstream
# change into a failure here.
CONSUMED_ARRAY_NAMES = tuple(
    f"{quantity}{suffix}"
    for quantity in PEAKEDNESS_QUANTITIES
    for suffix in PEAKEDNESS_LAYERS.values()
)

__all__ = [
    "CONSUMED_ARRAY_NAMES",
    "CONTROL_ABSENT_DEFAULT",
    "FOLD_FINGERPRINT_DEFAULTS",
    "INFLUENCE_FLOOR_KEY",
    "INFLUENCE_KEY",
    "PEAKEDNESS_LAYERS",
    "PEAKEDNESS_QUANTITIES",
    "align_influence",
    "arrays_identical",
    "assert_alpha_redundancy",
    "assert_fold_fingerprints",
    "cell_group_key",
    "collapsed_alpha_groups",
    "consumed_array_keys",
    "covariates_from_payload",
    "difference",
    "distribution_summary",
    "expected_fold_fingerprint",
    "first_difference",
    "influence_concordance",
    "influence_folds_present",
    "influence_map",
    "influence_maps_identical",
    "influence_region_matrix",
    "influence_region_matrix_null",
    "last_layer_fingerprint",
    "paired_difference_ci",
    "peakedness_comparison",
    "pooled_summary",
    "producer_retrieval_readout",
    "rank_biserial",
    "region_matrix_input_driven",
    "region_matrix_input_driven_ci",
    "region_matrix_pair_support",
    "region_pair_key",
    "retrieval_array_names",
    "retrieval_null",
]


def consumed_array_keys(views: Sequence[str] = ATTENTION_VIEWS) -> list[str]:
    """Every per-query peakedness array this comparator reads, as ``<view>__<name>``."""
    return [f"{view}__{name}" for view in views for name in CONSUMED_ARRAY_NAMES]


def retrieval_array_names(covariates: Sequence[str]) -> tuple[str, ...]:
    """The per-query ``C_q`` arrays for ``covariates``, named WITHOUT the view prefix.

    Kept separate from :data:`CONSUMED_ARRAY_NAMES` because the covariate axis is not a
    module constant: Task B1 records which covariates it ran under in its own payload
    (see :func:`covariates_from_payload`), so the set is read from the producer rather
    than restated here.
    """
    return tuple(
        f"c_q_{covariate}{suffix}"
        for covariate in covariates
        for suffix in PEAKEDNESS_LAYERS.values()
    )


def covariates_from_payload(payload: Mapping) -> list[str]:
    """The context covariates Task B1 ran under, from its own payload."""
    return [str(col) for col in _require(payload, "context_covariates")]


def cell_group_key(
    column_reduction: str, donor_mass: str, rollout_alpha: float, view: str
) -> str:
    """The identity of the CELL an ``(arm, view)`` pair reports.

    The last-layer view is a single layer's attention and carries no rollout residual
    term, so its three ``rollout_alpha`` arms are ONE cell (asserted bit-exactly by
    :func:`assert_alpha_redundancy`) and share a key; the rollout view's do not. Every
    p-value family is Benjamini-Hochberg adjusted over these keys rather than over the
    reported rows, because three bit-identical tests are one test, and the adjusted p is
    then repeated on the duplicate rows so each row still carries its own.
    """
    stem = f"column_{column_reduction}__donor_mass_{donor_mass}"
    if view == LAST_LAYER:
        return f"{stem}__{view}"
    return f"{stem}__alpha_{rollout_alpha}__{view}"


# --------------------------------------------------------------------------- #
# (a) per-donor influence concordance
# --------------------------------------------------------------------------- #
def influence_map(payload: Mapping, view: str, *, floor: bool = False) -> dict[str, float]:
    """``donor id -> influence`` for one view of a Task-B1 ``donor_attention.json``.

    Task B1 stores each donor as ``{"influence", "n_folds_present"}``; only the influence
    enters the concordance, and ``n_folds_present`` is carried separately by
    :func:`influence_folds_present` so the pooling denominator stays reportable.
    """
    block = _require(_require(_require(payload, "views"), view), _key(floor))
    return {str(donor): float(entry["influence"]) for donor, entry in block.items()}


def influence_folds_present(
    payload: Mapping, view: str, *, floor: bool = False
) -> dict[str, int]:
    """``donor id -> n_folds_present`` for one view (the influence pooling denominator).

    A ROSMAP donor is in the TabPFN context in only some folds, so Task B1 records the
    denominator explicitly rather than leaving it implicit. It is reported here so a
    concordance computed over donors pooled from different fold counts is visible.
    """
    block = _require(_require(_require(payload, "views"), view), _key(floor))
    return {str(donor): int(entry["n_folds_present"]) for donor, entry in block.items()}


def _key(floor: bool) -> str:
    return INFLUENCE_FLOOR_KEY if floor else INFLUENCE_KEY


def align_influence(
    rosmap_scores: Mapping[str, float], region_scores: Mapping[str, float]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Align two donor -> influence maps by DONOR ID, requiring identical donor sets.

    ``fill=None`` is the contract, not a default: both cohorts' queries attend over the
    same ROSMAP fold-train contexts, so both runs report every ROSMAP donor and a
    difference is a wiring error rather than an absence.
    """
    return align_scores(rosmap_scores, region_scores, fill=None)


def influence_concordance(
    *,
    rosmap_observed: Mapping[str, float],
    region_observed: Mapping[str, float],
    rosmap_floor: Mapping[str, float],
    region_floor: Mapping[str, float],
    n_perm: int = 1000,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict:
    """Observed influence concordance, its permutation null, and its structural floor.

    The floor term is the SAME statistic computed on the two cohorts' structural-floor
    influence vectors (P12), so it requires a floor on BOTH sides; Task B1 emits one for
    every arm and view, and passing the observed vector in its place would make
    ``input_driven`` identically zero.

    Returns the P12 record (``spearman``, ``n_units``, ``n_used``, ``p``, ``n_perm``,
    ``null_mean``, ``null_std``, ``null``) plus a percentile bootstrap interval on the
    observed and on the floor concordance, ``floor_spearman``, its own support, and
    ``input_driven``. The floor's support is reported separately from the observed one
    because the two must agree for the difference to be like-for-like.
    """
    observed_names, ros_vec, reg_vec = align_influence(rosmap_observed, region_observed)
    observed = concordance_with_null(ros_vec, reg_vec, n_perm=n_perm, seed=seed)

    floor_names, ros_floor_vec, reg_floor_vec = align_influence(rosmap_floor, region_floor)
    floor = concordance_detail(ros_floor_vec, reg_floor_vec)

    return {
        **observed,
        "spearman_ci": list(
            bootstrap_ci(concordance, ros_vec, reg_vec, n_boot=n_boot, seed=seed)
        ),
        "floor_spearman": floor["spearman"],
        "floor_spearman_ci": list(
            bootstrap_ci(
                concordance, ros_floor_vec, reg_floor_vec, n_boot=n_boot, seed=seed
            )
        ),
        "floor_n_units": floor["n_units"],
        "floor_n_used": floor["n_used"],
        "input_driven": input_driven(observed["spearman"], floor["spearman"]),
        # Donor-PAIRED, not two independent bootstraps: the observed and the floor pair
        # sit on the same aligned donor index, and only resampling them together gives
        # the interval of their difference.
        "input_driven_ci": list(
            paired_difference_ci(
                (ros_vec, reg_vec),
                (ros_floor_vec, reg_floor_vec),
                names=(observed_names, floor_names),
                n_boot=n_boot,
                seed=seed,
            )
        ),
        "support_matches_floor": (
            observed["n_units"] == floor["n_units"]
            and observed["n_used"] == floor["n_used"]
        ),
    }


def influence_region_matrix(maps_by_region: Mapping[str, Mapping[str, float]]) -> dict:
    """SEA-AD region-to-region influence-concordance matrix (region-invariance).

    ``fill=None`` is passed through for the same reason :func:`align_influence` uses it:
    every region's queries attend over the same ROSMAP donor pool, so a donor-set
    difference between two regions is a wiring error and must raise.
    """
    return region_matrix(maps_by_region, fill=None)


def region_pair_key(region_a: str, region_b: str) -> str:
    """The flat key of one unordered region pair, in the mapping's own region order."""
    return f"{region_a}__{region_b}"


def influence_region_matrix_null(
    maps_by_region: Mapping[str, Mapping[str, float]],
    *,
    n_perm: int = 1000,
    seed: int = 42,
    n_boot: int = 2000,
) -> tuple[dict, dict[str, np.ndarray]]:
    """The permutation null behind every off-diagonal cell of the region matrix.

    Design section 5 reads every concordance against the permutation null and the
    structural floor, which applies to the region-to-region matrix exactly as it does to
    the ROSMAP-vs-region cells. Reported as one RECORD per unordered pair rather than as
    a p-matrix so each p sits beside the statistic it belongs to and flows through the
    same family machinery as every other p in the file. The diagonal is the
    self-concordance, 1.0 by definition, and carries no test, so it has no record.

    Returns ``({"regions", "pairs", "n_perm"}, draws-by-pair-key)``.
    """
    regions = list(maps_by_region)
    pairs: dict[str, dict] = {}
    draws: dict[str, np.ndarray] = {}
    for i, region_a in enumerate(regions):
        for region_b in regions[i + 1 :]:
            _, vec_a, vec_b = align_scores(
                maps_by_region[region_a], maps_by_region[region_b], fill=None
            )
            record = concordance_with_null(vec_a, vec_b, n_perm=n_perm, seed=seed)
            record["spearman_ci"] = list(
                bootstrap_ci(concordance, vec_a, vec_b, n_boot=n_boot, seed=seed)
            )
            key = region_pair_key(region_a, region_b)
            draws[key] = record.pop("null")
            pairs[key] = record
    return {"regions": regions, "pairs": pairs, "n_perm": int(n_perm)}, draws


def region_matrix_pair_support(
    maps_by_region: Mapping[str, Mapping[str, float]]
) -> dict[str, dict]:
    """``{n_units, n_used}`` per unordered region pair of one region matrix.

    The matrix form reports a bare rho per cell, so the support each cell was computed on
    is otherwise invisible. It is needed for the same reason the ROSMAP-vs-region record
    reports it: ``observed - floor`` is only a like-for-like difference when both terms
    used the same donors.
    """
    regions = list(maps_by_region)
    support: dict[str, dict] = {}
    for i, region_a in enumerate(regions):
        for region_b in regions[i + 1 :]:
            _, vec_a, vec_b = align_scores(
                maps_by_region[region_a], maps_by_region[region_b], fill=None
            )
            detail = concordance_detail(vec_a, vec_b)
            support[region_pair_key(region_a, region_b)] = {
                "n_units": detail["n_units"],
                "n_used": detail["n_used"],
            }
    return support


def region_matrix_input_driven_ci(
    observed_maps: Mapping[str, Mapping[str, float]],
    floor_maps: Mapping[str, Mapping[str, float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Per-pair donor-paired interval on the region matrix's ``observed - floor``.

    The matrix cells are contrasts like every other ``input_driven`` in this file, so they
    carry the same interval (:func:`paired_difference_ci`) computed over the same donor
    index that :func:`influence_region_matrix` aligned them on.
    """
    regions = list(observed_maps)
    intervals: dict[str, list[float]] = {}
    for i, region_a in enumerate(regions):
        for region_b in regions[i + 1 :]:
            observed_names, obs_a, obs_b = align_scores(
                observed_maps[region_a], observed_maps[region_b], fill=None
            )
            floor_names, floor_a, floor_b = align_scores(
                floor_maps[region_a], floor_maps[region_b], fill=None
            )
            intervals[region_pair_key(region_a, region_b)] = list(
                paired_difference_ci(
                    (obs_a, obs_b), (floor_a, floor_b),
                    names=(observed_names, floor_names), n_boot=n_boot, seed=seed,
                )
            )
    return intervals


def region_matrix_input_driven(
    observed: Mapping,
    floor: Mapping,
    *,
    observed_support: Mapping[str, Mapping],
    floor_support: Mapping[str, Mapping],
    intervals: Mapping[str, Sequence[float]],
) -> dict:
    """``observed - floor`` elementwise over two region matrices (P12 input-driven).

    The two matrix arguments are :func:`influence_region_matrix` outputs, one on the
    observed influence maps and one on the structural-floor maps. A region-to-region
    agreement the frozen model's structural bias already produces is not
    region-invariance, so the difference is what the readout is. The diagonal is 1.0 on
    both sides and therefore 0 here, which is the correct reading (no cell has
    input-driven self-concordance).

    The two supports (:func:`region_matrix_pair_support`) are compared per pair and
    summarised in ``support_matches_floor``, mirroring the ROSMAP-vs-region record: a
    floor computed on fewer usable donors than its observed term would otherwise make the
    difference silently not like-for-like. ``intervals`` carries the per-pair
    donor-paired interval (:func:`region_matrix_input_driven_ci`).
    """
    if set(observed_support) != set(intervals):
        raise ValueError(
            "region_matrix_input_driven needs one interval per reported pair; "
            f"support={sorted(observed_support)} intervals={sorted(intervals)}"
        )
    if list(observed["regions"]) != list(floor["regions"]):
        raise ValueError(
            "region_matrix_input_driven needs the SAME region order on both matrices; "
            f"observed={list(observed['regions'])} floor={list(floor['regions'])}"
        )
    if set(observed_support) != set(floor_support):
        raise ValueError(
            "region_matrix_input_driven needs the SAME region pairs on both supports; "
            f"observed={sorted(observed_support)} floor={sorted(floor_support)}"
        )
    difference = np.asarray(observed["matrix"], dtype=float) - np.asarray(
        floor["matrix"], dtype=float
    )
    pairs = {
        pair: {
            "input_driven_ci": list(intervals[pair]),
            "n_units": observed_support[pair]["n_units"],
            "n_used": observed_support[pair]["n_used"],
            "floor_n_units": floor_support[pair]["n_units"],
            "floor_n_used": floor_support[pair]["n_used"],
            "support_matches_floor": (
                observed_support[pair]["n_units"] == floor_support[pair]["n_units"]
                and observed_support[pair]["n_used"] == floor_support[pair]["n_used"]
            ),
        }
        for pair in observed_support
    }
    return {
        "regions": list(observed["regions"]),
        "matrix": difference.tolist(),
        "pairs": pairs,
        "support_matches_floor": all(
            entry["support_matches_floor"] for entry in pairs.values()
        ),
    }


# --------------------------------------------------------------------------- #
# the outcome-permutation null on Task B1's PRIMARY readout
# --------------------------------------------------------------------------- #
def retrieval_null(
    c_q, y_q, *, n_perm: int = 1000, seed: int = 42, n_boot: int = 2000
) -> dict:
    """``Spearman(C_q, y_q)`` with its outcome-permutation null and bootstrap interval.

    ``C_q = sum_d a_q(d) cov(d)`` is Task B1's PRIMARY covariate-matched-retrieval
    estimand and ``y_q`` the query's own outcome. Design section 6 pins a
    label-permutation null for every concordance: the OUTCOME is permuted across donors
    while the attributed quantity is held fixed, with an add-one upper-tail p over
    ``n_perm >= 1000`` draws. Delegated to ``structural_floor.label_permutation_null``,
    which is that pinned form, so this file carries no second permutation-null
    implementation.

    Both cohorts enter as ONE aggregated per-query vector, which is also why no per-fold
    permutation scheme is needed here: Task B1 already collapsed its folds (ROSMAP by
    concatenating its out-of-fold partition, SEA-AD by averaging the folds over one
    shared roster), so a single permutation of the aggregated outcome is applied to
    whatever went into each donor's value.

    DIRECTION, which a reader must not have to reconstruct: the p is ONE-SIDED
    upper-tail, the pinned P12 form, and asks whether the concordance is LARGER than
    chance. A covariate whose retrieval signal is negative by construction (the
    attention-weighted pathology of the retrieved donors against a cognition outcome)
    therefore reads p near 1 even at a strong effect, and must be read off the observed
    value and the null summary rather than off the p alone.
    """
    scores = np.asarray(c_q, dtype=np.float64).ravel()
    labels = np.asarray(y_q, dtype=np.float64).ravel()
    detail = concordance_detail(scores, labels)
    null = label_permutation_null(
        scores, labels, n_perm=n_perm, seed=seed, stat_fn=concordance
    )
    draws = np.asarray(null["null"], dtype=np.float64)
    null_mean, null_std = _finite_mean_std(draws)
    return {
        "spearman_c_q_vs_y": detail["spearman"],
        "spearman_ci": list(
            bootstrap_ci(concordance, scores, labels, n_boot=n_boot, seed=seed)
        ),
        "n_units": detail["n_units"],
        "n_used": detail["n_used"],
        "p": null["p"],
        "n_perm": int(null["n_perm"]),
        "null_mean": null_mean,
        "null_std": null_std,
        "null": draws,
    }


def _finite_mean_std(draws: np.ndarray) -> tuple[float, float]:
    """Mean and s.d. of the FINITE draws, NaN when none are (no warning, no zero).

    Summaries only: the add-one p already counts a non-finite draw as an exceedance, so
    skipping them here cannot make the p look more significant.
    """
    finite = draws[np.isfinite(draws)]
    if not finite.size:
        return float("nan"), float("nan")
    return float(np.mean(finite)), float(np.std(finite))


def producer_retrieval_readout(payload: Mapping, view: str, covariate: str) -> dict:
    """Task B1's own ``Spearman(C_q, y_q)`` record for one (view, covariate).

    The p this module computes attaches to the number Task B1 PUBLISHED, so that number
    is read from the producer's json and checked against the value recomputed from its
    npz. The two files are written by one invocation from one set of arrays; a
    disagreement means the pair no longer belongs together.
    """
    block = _require(_require(_require(payload, "views"), view), "primary_retrieval")
    if covariate not in block:
        raise KeyError(
            f"primary_retrieval has no covariate {covariate!r} (have {sorted(block)})"
        )
    return block[covariate]


# --------------------------------------------------------------------------- #
# (b) peakedness distribution comparison
# --------------------------------------------------------------------------- #
def rank_biserial(u_first: float, n_first: int, n_second: int) -> float:
    """Rank-biserial correlation ``r = 2U/(n1 n2) - 1`` from the Mann-Whitney U.

    SIGN CONVENTION, which a reader must not have to reconstruct: ``u_first`` is the U
    ``scipy.stats.mannwhitneyu`` returns, and scipy returns U for the FIRST sample it was
    passed. So ``r = +1`` when every value of the FIRST sample exceeds every value of the
    second, ``r = -1`` in the opposite case, and ``r = 0`` at complete stochastic
    overlap. In this module the first sample is always ROSMAP, so a POSITIVE r means the
    ROSMAP queries carry the LARGER entropy / effective #donors.

    Chosen over a standardised mean difference because entropy and effective #donors are
    bounded and skewed, and because r is a pure function of U and so assumes nothing the
    U test does not already assume.
    """
    denominator = int(n_first) * int(n_second)
    if denominator <= 0:
        raise ValueError(
            f"rank_biserial needs both samples non-empty; got n_first={n_first}, "
            f"n_second={n_second}"
        )
    return 2.0 * float(u_first) / denominator - 1.0


def distribution_summary(values) -> dict:
    """Per-cohort distributional summary of one peakedness array.

    Reports ``n`` (the full array) beside ``n_used`` (the finite entries every statistic
    is actually computed on), then mean, median, sd, min, quartiles and max over the
    finite entries. ``sd`` is the SAMPLE standard deviation (``ddof=1``), the descriptive
    convention for a sample rather than the population form, and is None below 2 finite
    entries where it is undefined. Quartiles use numpy's default linear interpolation.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    return _summary_of_finite(int(arr.size), arr[np.isfinite(arr)])


def _summary_of_finite(n: int, finite: np.ndarray) -> dict:
    """:func:`distribution_summary` over an already-masked array.

    Split out so :func:`peakedness_comparison`, which needs the finite arrays anyway for
    its two-sample statistics, can hand them straight over instead of having the same
    mask recomputed here.
    """
    if finite.size == 0:
        return {
            "n": n, "n_used": 0, "mean": None, "median": None, "sd": None,
            "min": None, "q1": None, "q3": None, "max": None,
        }
    q1, median, q3 = (float(v) for v in np.percentile(finite, [25.0, 50.0, 75.0]))
    return {
        "n": n,
        "n_used": int(finite.size),
        "mean": float(finite.mean()),
        "median": median,
        "sd": float(np.std(finite, ddof=1)) if finite.size >= 2 else None,
        "min": float(finite.min()),
        "q1": q1,
        "q3": q3,
        "max": float(finite.max()),
    }


def peakedness_comparison(rosmap_values, region_values) -> dict:
    """ROSMAP-query vs region-query peakedness distributions (the domain-shift signature).

    ``rosmap_values`` MUST be the first argument: the reported U and the rank-biserial
    sign are both relative to the first sample (see :func:`rank_biserial`).

    Returns the two per-cohort summaries, the PRIMARY two-sided Mann-Whitney U with its
    p, the COMPANION two-sample KS statistic with its p, and the rank-biserial effect
    size. When either sample has no finite entry the three statistics are None and
    ``status`` names the reason, rather than a neutral value standing in for an
    undefined one.
    """
    ros = np.asarray(rosmap_values, dtype=np.float64).ravel()
    reg = np.asarray(region_values, dtype=np.float64).ravel()
    ros_finite = ros[np.isfinite(ros)]
    reg_finite = reg[np.isfinite(reg)]

    summaries = {
        "rosmap": _summary_of_finite(int(ros.size), ros_finite),
        "region": _summary_of_finite(int(reg.size), reg_finite),
    }
    if ros_finite.size == 0 or reg_finite.size == 0:
        empty = [
            name
            for name, arr in (("rosmap", ros_finite), ("region", reg_finite))
            if arr.size == 0
        ]
        return {
            **summaries,
            "mannwhitneyu": {"u_rosmap": None, "p": None, "alternative": "two-sided"},
            "rank_biserial": None,
            "ks_2samp": {"statistic": None, "p": None},
            "status": f"undefined: no finite value in {', '.join(empty)}",
        }

    mwu = scipy.stats.mannwhitneyu(ros_finite, reg_finite, alternative="two-sided")
    ks = scipy.stats.ks_2samp(ros_finite, reg_finite)
    return {
        **summaries,
        "mannwhitneyu": {
            "u_rosmap": float(mwu.statistic),
            "p": float(mwu.pvalue),
            "alternative": "two-sided",
        },
        "rank_biserial": rank_biserial(
            float(mwu.statistic), int(ros_finite.size), int(reg_finite.size)
        ),
        "ks_2samp": {"statistic": float(ks.statistic), "p": float(ks.pvalue)},
        "status": "ok",
    }


# --------------------------------------------------------------------------- #
# pooling and contrasts
# --------------------------------------------------------------------------- #
def pooled_summary(values_by_unit: Mapping[str, float | None], *, unit: str) -> dict:
    """Descriptive across-unit summary beside the FULL per-unit distribution.

    Design section 5 asks for every region pooled AND per-region, so both come out of one
    call and a reader never has to reconstruct one from the other. The summary is
    :func:`distribution_summary` over the units, which carries ``n`` beside ``n_used``, so
    a unit whose value is undefined reduces the support visibly rather than silently: an
    undefined value enters as NaN instead of being dropped, keeping ``n`` equal to the
    number of units reported in ``per_unit``.

    ``unit`` names what is being summarised over, because two of the readouts here are
    indexed by region and one by unordered region PAIR.
    """
    values = [np.nan if v is None else float(v) for v in values_by_unit.values()]
    return {
        "unit": unit,
        **distribution_summary(values),
        "per_unit": {
            str(name): (None if value is None else float(value))
            for name, value in values_by_unit.items()
        },
    }


def paired_difference_ci(
    first_pair: tuple,
    second_pair: tuple,
    *,
    names: tuple[Sequence[str], Sequence[str]] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    ci: float = 95.0,
) -> tuple[float, float]:
    """Percentile CI for ``concordance(first_pair) - concordance(second_pair)``.

    The two contrasts this file reports (``input_driven`` = observed minus the structural
    floor, and ``observed_minus_control``) subtract two Spearmans computed on DIFFERENT
    vector pairs over the SAME units, which ``transport_metrics.bootstrap_ci`` cannot
    express: it resamples one ``(pred, y)`` pair. The pairing is what makes the difference
    resampleable at all, so ONE index vector is drawn per resample and applied to all four
    vectors, resampling UNITS rather than four independent things.
    ``align_scores(fill=None)`` guarantees each PAIR is on one index, not that the two
    pairs share one; pass the two aligned name lists as ``names`` and they are checked
    against each other, which is the only thing that makes position i the same unit in
    all four vectors.

    The percentile convention, ``ci``, the ``n_boot`` default and the skipping of a
    non-finite draw all match ``bootstrap_ci``. It differs in ONE respect, deliberately:
    ``bootstrap_ci`` drops non-finite pairs BEFORE resampling, which here would drop a
    unit from one pair but not the other and break the pairing, so the full index is
    resampled and each Spearman applies its own pairwise-complete deletion within the
    draw.

    COVERAGE was MEASURED, not assumed, because a percentile bootstrap of a difference of
    two rank correlations is not well behaved by construction. Simulated on 4-variate
    Gaussian units built from a shared-factor model (so the implied correlation matrix is
    positive definite by construction), where the true Spearman of each pair is known in
    closed form as ``rho_S = (6/pi) arcsin(r/2)``: r = 0.6 and 0.4, true difference
    0.19736, 500 replicates x 2000 resamples per cell, over n in {84, 516} (the smallest
    SEA-AD roster and the ROSMAP context-donor pool) x cross-pair coupling in {0.0, 0.3}
    (independent pairs, and pairs sharing a unit effect as the observed and floor vectors
    do). Nominal 95% coverage came out at 0.952, 0.956, 0.960 and 0.938 across the four
    cells, all within 1.3 Monte-Carlo standard errors (0.0097) of nominal. The harness is
    ``tests/unit/analysis/whole_model/test_paired_difference_ci_coverage.py``, which runs
    the same design at reduced replicates under ``RUN_COVERAGE_SIM=1`` so the claim stays
    re-checkable.
    """
    a, b = (np.asarray(v, dtype=np.float64).ravel() for v in first_pair)
    c, d = (np.asarray(v, dtype=np.float64).ravel() for v in second_pair)
    lengths = {a.shape[0], b.shape[0], c.shape[0], d.shape[0]}
    if len(lengths) != 1:
        raise ValueError(
            "paired_difference_ci needs all FOUR vectors on one aligned unit index; got "
            f"lengths {sorted(lengths)}. Align both pairs with align_scores(fill=None) "
            "first: without a shared index the resample is not paired and the interval "
            "is not the interval of the difference."
        )
    if names is not None and list(names[0]) != list(names[1]):
        raise ValueError(
            "paired_difference_ci needs the two pairs aligned on the SAME unit order; "
            "their name lists differ, so position i is not the same unit in all four "
            "vectors and the resample would not be paired"
        )
    n = a.shape[0]
    if n < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        value = concordance(a[idx], b[idx]) - concordance(c[idx], d[idx])
        if np.isfinite(value):
            draws.append(float(value))
    if not draws:
        return (float("nan"), float("nan"))
    tail = (100.0 - ci) / 2.0
    return (
        float(np.percentile(draws, tail)),
        float(np.percentile(draws, 100.0 - tail)),
    )


def difference(observed, control) -> float | None:
    """``observed - control`` with an undefined term propagating as None, never as 0.

    The negative-control contrast. Deliberately NOT :func:`input_driven`, which subtracts
    the query-shuffle structural floor: the floor asks whether the QUERY INPUT matters and
    the control asks whether the CONTEXT's feature-to-outcome correspondence matters, so
    the two are different subtractions and must never be summed or read as one another.
    """
    if observed is None or control is None:
        return None
    return float(observed) - float(control)


# --------------------------------------------------------------------------- #
# alpha redundancy
# --------------------------------------------------------------------------- #
def last_layer_fingerprint(
    payload: Mapping,
    arrays: Mapping[str, np.ndarray],
    *,
    view: str = LAST_LAYER,
    names: Sequence[str] = CONSUMED_ARRAY_NAMES,
) -> dict:
    """The LAST-LAYER material this comparator consumes, for :func:`assert_alpha_redundancy`.

    Restricted to what is actually read (``names`` plus the two influence maps) so an
    upstream change to a quantity this module ignores cannot fail the check. The
    defaults are the invariance the caller actually asserts; ``view`` and ``names`` are
    parameters because the retrieval arrays are covariate-keyed and so cannot be a
    module constant, and because :func:`assert_alpha_redundancy` is already generic.
    """
    return {
        "arrays": {
            f"{view}__{name}": np.asarray(arrays[f"{view}__{name}"]) for name in names
        },
        "influence": {
            INFLUENCE_KEY: influence_map(payload, view),
            INFLUENCE_FLOOR_KEY: influence_map(payload, view, floor=True),
        },
    }


def arrays_identical(first, second) -> bool:
    """Bit-identical array comparison in which NaN matches NaN.

    ``np.array_equal``'s default reads NaN != NaN, so two runs that agree EXACTLY,
    including on which units are unlabelled, come out as differing. Every per-query array
    in this program can carry NaN for a real reason: a SEA-AD donor with no cognitive
    label (3 of every region's roster on the deployed data), or a context donor with no
    value for a covariate, which makes that covariate's C_q NaN for a whole fold. In both
    cases identical NaN POSITIONS are what agreement looks like, not a difference, and a
    NaN-naive comparison cannot tell a genuine mismatch from a benign one.

    ``equal_nan`` is only defined for floating dtypes, so a non-float array (the string
    subject-id roster) falls back to the plain comparison, which is already exact for it.
    """
    a = np.asarray(first)
    b = np.asarray(second)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def influence_maps_identical(
    first: Mapping[str, float], second: Mapping[str, float]
) -> bool:
    """Bit-identical ``donor -> influence`` comparison in which NaN matches NaN.

    Dict ``==`` compares values with ``==``, under which NaN != NaN, so two identical maps
    should read as differing. It happens NOT to bite on json-parsed maps, because CPython's
    json decoder returns one shared NaN object and dict comparison short-circuits on
    identity first, but that is an implementation detail of the parser rather than a
    property of the comparison, so the values are compared explicitly instead of resting
    on it.
    """
    if set(first) != set(second):
        return False
    order = sorted(first)
    return arrays_identical(
        np.array([first[key] for key in order], dtype=float),
        np.array([second[key] for key in order], dtype=float),
    )


def first_difference(first, second) -> str:
    """Where two arrays first differ and what both sides hold there, or ``"no difference"``.

    A guard that reports only THAT two arrays differ sends a reader looking for a
    difference that may not exist; naming the position and both values makes the message
    self-diagnosing.
    """
    a = np.asarray(first)
    b = np.asarray(second)
    if a.shape != b.shape:
        return f"shapes differ, {a.shape} vs {b.shape}"
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        differing = np.flatnonzero(~((a == b) | (np.isnan(a) & np.isnan(b))))
    else:
        differing = np.flatnonzero(a != b)
    if not differing.size:
        return "no difference"
    i = int(differing[0])
    return (
        f"{differing.size} of {a.size} entries differ, first at index {i}: "
        f"{a[i]!r} vs {b[i]!r}"
    )


def assert_alpha_redundancy(
    fingerprints_by_alpha: Mapping[float, Mapping], *, label: str
) -> list[str]:
    """Assert the LAST-LAYER cells of one (column reduction, donor mass) agree exactly.

    ``rollout_alpha`` is the residual ratio of the ROLLOUT composition, so it cannot
    reach the last-layer view, which is a single layer's attention rather than a product.
    The three alpha cells of a last-layer arm are therefore ONE cell, not three, and this
    is checked on the data actually loaded rather than trusted: a mis-globbed or
    mis-copied arm directory is exactly the failure a nominal invariance would hide.

    Equality is BIT-exact (:func:`arrays_identical` / dict equality) because the
    invariance is structural rather than numerical, so any tolerance would only mask a
    real mix-up. NaN matches NaN, since a C_q that is NaN for a whole fold (a context
    donor missing that covariate) is alpha-invariant like any other value.
    Returns the names of the items compared, so a caller can record what was verified
    (an empty return would mean the check verified nothing).

    Raises ``ValueError`` naming the first differing item.
    """
    alphas = sorted(fingerprints_by_alpha)
    if len(alphas) < 2:
        return []
    reference_alpha, *others = alphas
    reference = fingerprints_by_alpha[reference_alpha]
    compared = list(reference["arrays"]) + list(reference["influence"])
    for alpha in others:
        candidate = fingerprints_by_alpha[alpha]
        for name, expected in reference["arrays"].items():
            if not arrays_identical(expected, candidate["arrays"][name]):
                raise ValueError(
                    f"{label}: {name} is NOT alpha-invariant between rollout_alpha="
                    f"{reference_alpha} and {alpha}, but the last-layer view is a single "
                    "layer's attention and carries no rollout residual term. The two arm "
                    "directories do not hold the same run. "
                    f"{first_difference(expected, candidate['arrays'][name])}."
                )
        for name, expected in reference["influence"].items():
            if not influence_maps_identical(expected, candidate["influence"][name]):
                raise ValueError(
                    f"{label}: last_layer {name} is NOT alpha-invariant between "
                    f"rollout_alpha={reference_alpha} and {alpha}; the two arm "
                    "directories do not hold the same run."
                )
    return compared


def collapsed_alpha_groups(
    arms: Sequence[tuple[str, str, float]],
    view: str,
    *,
    cell_path: Callable[[str, str, float], str],
) -> list[dict]:
    """The alpha cells of ``view`` that are one cell rather than several.

    ``cell_path(column_reduction, donor_mass, rollout_alpha)`` renders a cell's identity
    for the report. Only the last-layer view collapses; the caller decides which view it
    is asking about, and a view with no collapsed axis returns an empty list.
    """
    groups: dict[tuple[str, str], list[float]] = {}
    for column_reduction, donor_mass, alpha in arms:
        groups.setdefault((column_reduction, donor_mass), []).append(alpha)
    return [
        {
            "view": view,
            "column_reduction": column_reduction,
            "donor_mass": donor_mass,
            "rollout_alphas": sorted(alphas),
            "cells": [
                cell_path(column_reduction, donor_mass, alpha) for alpha in sorted(alphas)
            ],
            "n_cells_reported": len(alphas),
            "n_distinct": 1,
        }
        for (column_reduction, donor_mass), alphas in groups.items()
        if len(alphas) > 1
    ]


# --------------------------------------------------------------------------- #
# per-fold checkpoint provenance
# --------------------------------------------------------------------------- #
def expected_fold_fingerprint(payload: Mapping) -> dict:
    """The part of Task B1's RUN fingerprint its published arm payload can reconstruct.

    Task B1 keeps its per-fold checkpoints at the RUN root while its results hang off
    per-arm subdirectories, so a checkpoint set is only usable beside a payload if the
    two came from the same invocation. These are the settings both files record, in the
    producer's own fingerprint field names.
    """
    provenance = _require(payload, "provenance")
    return {
        "cohort": payload["cohort"],
        "region": payload["region"],
        "base_bracket": _require(payload, "base_bracket"),
        "context_covariates": covariates_from_payload(payload),
        "negative_control": bool(
            payload.get("negative_control", CONTROL_ABSENT_DEFAULT)
        ),
        "n_folds": int(_require(payload, "n_folds")),
        "top_k": provenance["top_k"],
        "seed": provenance["seed"],
        "column_chunk": provenance["column_chunk"],
        "splits_path": provenance["splits_path"],
        "metadata_path": provenance["metadata_path"],
        "precomputed_dir": provenance["precomputed_dir"],
        "top_k_dir": provenance["top_k_dir"],
        "seaad_outcome": provenance["seaad_outcome"],
        "git_commit": provenance["git_commit"],
    }


def assert_fold_fingerprints(
    fingerprints_by_fold: Mapping[int, Mapping],
    expected: Mapping,
    *,
    label: str,
    defaults: Mapping = FOLD_FINGERPRINT_DEFAULTS,
) -> list[str]:
    """Refuse a per-fold checkpoint set that does not belong to ``expected``'s run.

    Mirrors the producer's own reuse rule (``run_donor_attention.load_fold_checkpoint``):
    a differing settings field is a REFUSAL naming the field, not a silent fallback,
    because a checkpoint from another run would feed the fold-matched comparison with
    per-query distributions that no published payload corresponds to.

    Two checks, because the two catch different mix-ups: EVERY field must agree across
    the folds (a stale fold left behind by an earlier run differs somewhere), and the
    fields ``expected`` names must agree with it (the checkpoint set belongs to the
    payload it will be read beside). Fields the published payload cannot reconstruct,
    such as the swept arm list, are therefore checked fold-to-fold only.

    ``defaults`` supplies the value of a field a checkpoint written before that field
    existed cannot carry (:data:`FOLD_FINGERPRINT_DEFAULTS`), so a retained checkpoint
    is still checked on it rather than exempted from the comparison entirely.

    Returns the field names checked against ``expected``, so a caller can record what
    was verified.
    """
    folds = sorted(fingerprints_by_fold)
    if not folds:
        return []
    reference_fold, *others = folds
    reference = fingerprints_by_fold[reference_fold]
    for fold in others:
        candidate = fingerprints_by_fold[fold]
        changed = sorted(
            key
            for key in set(reference) | set(candidate)
            if reference.get(key) != candidate.get(key)
        )
        if changed:
            raise ValueError(
                f"{label}: fold {reference_fold} and fold {fold} checkpoints were "
                f"computed under different settings; these field(s) differ: {changed}. "
                "The two folds do not belong to the same run."
            )
    changed = sorted(
        key
        for key, value in expected.items()
        if reference.get(key, defaults.get(key)) != value
    )
    if changed:
        raise ValueError(
            f"{label}: the fold checkpoints disagree with the arm payload they are read "
            f"beside on these field(s): {changed}. The checkpoints and the published "
            "results do not come from the same run."
        )
    return sorted(expected)


def _require(payload: Mapping, key: str):
    if key not in payload:
        raise KeyError(f"missing required key {key!r} (have {sorted(payload)[:12]})")
    return payload[key]
