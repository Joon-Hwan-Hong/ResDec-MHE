"""Cross-run donor-attention comparator (Task B1b, design section 5.5 SUPPORTING).

Task B1 (``run_donor_attention.py``) computed the PRIMARY covariate-matched-retrieval
estimand per cohort. It deliberately did not compute the two SUPPORTING readouts design
section 5.5 names alongside it, because both compare a ROSMAP run against a SEA-AD run
and no single-cohort driver can produce a cross-run comparison. Its own output flags them
under ``deferred_readouts``. This driver is that comparator, and it is CPU-only: it reads
already-written ``donor_attention.{json,npz}`` files and computes

  (a) per-donor influence CONCORDANCE -- Spearman of the attention each ROSMAP context
      donor receives, ROSMAP-queries vs SEA-AD-queries, in the shared donor space, with
      the P12 permutation null and ``input_driven = observed - floor`` where the floor is
      the SAME statistic on the two cohorts' ``donor_influence_floor`` vectors; plus the
      SEA-AD region-to-region matrix (region-invariance), which carries its own per-pair
      null and its own floor matrix so input_driven exists region-to-region too;
  (b) retrieval PEAKEDNESS distribution comparison -- per-query entropy and effective
      #donors, ROSMAP-query vs SEA-AD-query, on the OBSERVED arrays and separately on the
      FLOOR arrays, reported side by side and never subtracted (a two-sample test
      statistic, unlike a Spearman, has no defined "observed minus floor"). Reported both
      POOLED over Task B1's own aggregation and FOLD-MATCHED, ROSMAP fold f against
      SEA-AD fold f, read from the retained per-fold checkpoints.

It also computes the outcome-permutation null design section 6 requires on Task B1's own
PRIMARY readout, ``Spearman(C_q, y_q)``, per cohort, per covariate, on the observed and
the floor arrays. B1 published that readout without a p; the null needs no re-inference,
only the per-query arrays B1 already wrote.

Three further blocks ride on those per-region readouts. ``bracket_contrast`` recomputes
readout (a) under a SECOND Task-B1 base bracket when ``--secondary-rosmap-root`` /
``--secondary-seaad-root`` are given (rationale in that block's own note).
``negative_control_contrast``
subtracts Task B1-NC's shuffled-context control run, which design section 6 makes a
first-class floor and which lands in a SIBLING root, so only a cross-run consumer can
form the contrast. ``pooled_across_regions`` reports every per-region readout summarised
across regions beside its per-region values, descriptively and without an interval, for
the reason its own note gives. All three read the readouts already assembled here rather
than re-deriving them.

INPUT LAYOUT. Task B1 makes arm identity a PATH component, ``column_<reduction>/
donor_mass_<mode>/alpha_<alpha>``, hanging off a cohort/region/bracket root. The default
roots are the deployed ``raw`` base-bracket ones; point ``--rosmap-root`` /
``--seaad-root`` at another bracket's root to compare that arm. Every loaded payload must
SELF-IDENTIFY as the cohort, region and arm its path implies, and a mismatch RAISES: a
copied or mis-globbed arm directory would otherwise silently compare two different runs.

ARM SCOPE AND A REDUNDANCY THE OUTPUT MUST NOT HIDE. All 12 arms x 10 regions x 2 views
are computed. Task B1's ``rollout_alpha`` is the residual ratio of the ROLLOUT
composition and cannot reach the LAST-LAYER view, which is a single layer's attention
rather than a product, so the three alpha cells of a last-layer arm are ONE cell and not
three. That is ASSERTED bit-exactly on the data actually loaded (a mis-globbed directory
would fail it) and reported in ``redundant_arms``, so a reader cannot mistake three
identical rows for three independent results. The ``donor_mass`` axis is NOT collapsible
for either readout: Task B1 applies the donor-mass mode in ``slice_donor_block`` BEFORE
averaging over the 8 estimators, and mean-then-normalise is not normalise-then-mean, so
entropy, effective #donors and the per-donor influence all differ between the two modes.

MULTIPLICITY. Each readout's p-values form their OWN family, Benjamini-Hochberg adjusted
within itself and named and sized in the ``multiplicity`` block, with the raw p always
kept alongside. They are kept separate rather than pooled because pooling would dilute
the small pinned families against the far larger peakedness ones. Each family is adjusted
over its DISTINCT cells and the adjusted p is then repeated on the duplicate rows: where
the last-layer view collapses the rollout_alpha axis, three bit-identical rows are one
test (see ``redundant_arms``).

Outputs, mirroring Task 2.7's ``transport_concordance`` layout:
  * ``<out-dir>/donor_attention_transport.json``
  * ``<out-dir>/donor_attention_transport_nulls.npz`` -- every permutation draw set, so
    every add-one p can be re-derived, keyed ``<arm>__<view>__<region>`` (readout (a)),
    ``<arm>__<view>__region_matrix__<region>__<region>``,
    ``<arm>__<view>__retrieval__<cohort>__<covariate>__<layer>`` and
    ``<arm>__<view>__bracket_secondary__<region>``.

Usage:
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_donor_attention_transport.py
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_metrics import bootstrap_ci
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.donor_attention import (
    ATTENTION_VIEWS,
    COLUMN_REDUCTIONS,
    DONOR_MASS_MODES,
    LAST_LAYER,
    PRIMARY_COLUMN_REDUCTION,
    PRIMARY_DONOR_MASS_MODE,
    PRIMARY_ROLLOUT_ALPHA,
    ROLLOUT_ALPHAS,
)
from src.analysis.whole_model.donor_attention_transport import (
    CONSUMED_ARRAY_NAMES,
    CONTROL_ABSENT_DEFAULT,
    PEAKEDNESS_LAYERS,
    PEAKEDNESS_QUANTITIES,
    align_influence,
    arrays_identical,
    assert_alpha_redundancy,
    assert_fold_fingerprints,
    cell_group_key,
    collapsed_alpha_groups,
    consumed_array_keys,
    covariates_from_payload,
    difference,
    expected_fold_fingerprint,
    first_difference,
    influence_concordance,
    influence_folds_present,
    influence_map,
    influence_region_matrix,
    influence_region_matrix_null,
    last_layer_fingerprint,
    paired_difference_ci,
    peakedness_comparison,
    pooled_summary,
    producer_retrieval_readout,
    region_matrix_input_driven,
    region_matrix_input_driven_ci,
    region_matrix_pair_support,
    retrieval_array_names,
    retrieval_null,
)
from src.analysis.whole_model.inputs import SEAAD_REGIONS
from src.analysis.whole_model.transport_concordance import (
    concordance,
    concordance_detail,
)
from src.utils.provenance import git_sha

logger = logging.getLogger("run_donor_attention_transport")

# The SET of regions is single-sourced; the ORDER is deliberately LOCAL. This driver's
# committed donor_attention_transport.json lays its per-region blocks out
# alphabetically, so the order is part of an existing artifact and reordering it would
# silently permute that file's blocks. Deriving it by sorting keeps the membership tied
# to the shared roster while pinning the order here on purpose.
REGIONS = tuple(sorted(SEAAD_REGIONS))

# The deployed roots are the 'raw' BASE bracket, which is Task B1's primary arm; the
# bracket is a path component there, so another bracket is reached by pointing the root
# flags at it rather than by a flag here.
ROSMAP_ROOT_DEFAULT = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/donor_attention/raw"
)
SEAAD_ROOT_DEFAULT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/donor_attention/raw"
)
OUT_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/donor_attention_transport"
)

_JSON_NAME = "donor_attention.json"
_NPZ_NAME = "donor_attention.npz"
_CHECKPOINT_DIR = "_fold_checkpoints"

# Task B1's random-model control writes to a SIBLING root, one path segment deep, so a
# control run and an observed run of the same cohort/bracket coexist and neither lands
# where the other's consumer looks. Mirrored here rather than imported from the producer
# script; the test suite pins the two conventions together.
_NEGATIVE_CONTROL_DIR = "negative_control"

_P_FAMILIES = {
    "primary_retrieval_null": (
        "Task B1's PRIMARY readout. Every Spearman(C_q, y_q) in this file: one per "
        "(arm, view, cohort, covariate, observed/floor layer). The p is the add-one "
        "UPPER-tail p of the outcome-permutation null (design section 6, >= 1000 draws), "
        "so a covariate whose retrieval signal is negative by construction reads p near "
        "1 by design and must be read off the observed value and the null summary."
    ),
    "influence_concordance": (
        "Readout (a). Every ROSMAP-vs-region per-donor influence concordance in this "
        "file: one per (arm, view, region). The p is the add-one upper-tail p of the "
        "label-permutation null that permutes the REGION donor labels and holds ROSMAP "
        "fixed (P12, >= 1000 draws). ONE seed is reused across comparisons, the EXP-073 "
        "shared-permutation pattern, which preserves the cross-comparison correlation and "
        "keeps the family honestly wide at the cost of p-values dependent across regions."
    ),
    "influence_region_matrix": (
        "Readout (a), region-invariance. Every region-to-region influence concordance in "
        "this file: one per (arm, view, unordered region pair). Same null as the "
        "ROSMAP-vs-region family, with the second region's donor labels permuted."
    ),
    "peakedness_mannwhitneyu": (
        "Readout (b) PRIMARY. Every two-sided Mann-Whitney U comparison of a POOLED "
        "peakedness quantity in this file: one per (arm, view, quantity, observed/floor "
        "layer, region). The observed and floor layers are members of the SAME family "
        "because both are reported as results."
    ),
    "peakedness_ks_2samp": (
        "Readout (b) COMPANION. Every two-sample Kolmogorov-Smirnov comparison of a "
        "POOLED peakedness quantity, over the same members as the Mann-Whitney family."
    ),
    "peakedness_fold_matched_mannwhitneyu": (
        "Readout (b) PRIMARY, fold-matched arm. One per (arm, view, quantity, "
        "observed/floor layer, region, fold). Kept apart from the pooled family because "
        "it is five times larger and would otherwise dominate it."
    ),
    "peakedness_fold_matched_ks_2samp": (
        "Readout (b) COMPANION, fold-matched arm, over the same members as its "
        "Mann-Whitney counterpart."
    ),
    "bracket_contrast_secondary": (
        "Readout (a) recomputed under the SECOND base bracket: one per (arm, view, "
        "region), same null as the primary-bracket family. Kept apart from it so the "
        "primary bracket's family keeps its own size and a bracket-sensitivity result "
        "cannot dilute the primary transport result."
    ),
}

_FOLD_MATCHED_NOTE = (
    "Task B1 aggregates ROSMAP by CONCATENATING each fold's held-out queries, one draw "
    "per subject, but SEA-AD by AVERAGING the five folds, every one of which scores the "
    "full roster, so the pooled SEA-AD per-query distribution is variance-shrunk by "
    "construction and a two-sample shape test reads that as a distributional difference. "
    "This arm removes the asymmetry by comparing ROSMAP fold f's held-out queries "
    "against SEA-AD fold f's queries, with neither side averaged."
)

_BRACKET_CONTRAST_NOTE = (
    "Readout (a) recomputed under a SECOND Task-B1 base bracket, with the contrast "
    "computed here rather than left to a reader diffing two output files. The bracket "
    "moves the PRIMARY estimand very little but moves the per-donor influence VECTOR "
    "substantially, and readout (a) IS that vector, so its bracket sensitivity is a "
    "finding rather than a robustness footnote; influence_vector_agreement is the direct "
    "Spearman between the two brackets' own influence vectors per cohort, which is what "
    "the contrast is downstream of. Scope: the ROSMAP-vs-region cells only. The "
    "region-to-region matrix is NOT recomputed under the second bracket, because it "
    "estimates region invariance rather than transport and carrying it would roughly "
    "double this file's runtime for a question the bracket finding does not raise. The "
    "secondary bracket's p-values form their own family so the primary bracket's keeps "
    "its own size."
)

_POOLED_NOTE = (
    "DESCRIPTIVE, and deliberately without an interval. All 10 SEA-AD region rosters are "
    "drawn from ONE cohort: 532 region-donor rows over 84 distinct donors, with MEC and "
    "MTG sharing 81 donors and even the smallest region pair sharing 33. The regions are "
    "therefore repeated measurements of one cohort rather than independent studies, which "
    "is the case src/analysis/replication/pooling.py:9-18 records as one its "
    "DerSimonian-Laird helper must not be used for, so that helper does not apply here "
    "and no pooled interval is emitted. A region-cluster bootstrap would not rescue it "
    "either, because the clusters themselves share donors. This matches how the program "
    "already summarises across regions, so what is pooled is the per-region ESTIMATE; "
    "the per-region p and p_bh stay per-region."
)

_CONTROL_CONTRAST_NOTE = (
    "observed minus the random-model control, where the control permutes the fold's "
    "CONTEXT OUTCOME LABELS across the context donors before the TabPFN fit (design "
    "section 6, 'a first-class floor'). It is a DIFFERENT subtraction from observed minus "
    "the query-shuffle structural floor and neither substitutes for the other: the floor "
    "asks whether the QUERY INPUT matters, the control asks whether the CONTEXT's "
    "feature-to-outcome correspondence matters. Never sum them. A NON-ZERO control is "
    "EXPECTED and is not a defect, because the permutation leaves the context feature "
    "matrix, the label multiset and the C_q covariates untouched and only breaks the "
    "row-wise correspondence, so retrieval can still track cognition through feature "
    "similarity alone. Formed on the OBSERVED layer of both runs. The peakedness contrast "
    "is taken on the rank-biserial effect size, the one peakedness statistic on a fixed "
    "[-1, 1] scale whose difference is comparable (U is sample-size scaled and the KS "
    "statistic is a maximum deviation)."
)

_INTERVALS_NOTE = (
    "TWO schemes, which must not be confused. A single reported Spearman gets the pinned "
    "percentile bootstrap over its own aligned pair (transport_metrics.bootstrap_ci, the "
    "EXP-074 helper). A CONTRAST of two Spearmans computed on two different vector pairs "
    "(input_driven = observed minus floor, and observed_minus_control) gets the "
    "donor-PAIRED percentile bootstrap instead: one index vector per resample applied to "
    "all four vectors, which is the only resample that estimates the difference rather "
    "than two unlinked marginals, and which the single-pair helper cannot express. Its "
    "coverage was simulated rather than assumed (see paired_difference_ci). Both use the "
    "same n_boot, ci and percentile convention. What carries NO interval: the readout-(b) "
    "two-sample statistics (mannwhitneyu, ks_2samp, rank_biserial), which compare two "
    "independent samples of unequal length and so have no shared index to pair over, and "
    "the pooled-across-regions readout, for the different reason given in its own block."
)

_SCORING = (
    "Cross-run donor-attention comparison (design section 5.5 SUPPORTING). (a) Per-donor "
    "influence concordance = Spearman of the attention each ROSMAP CONTEXT donor "
    "receives, ROSMAP-queries vs SEA-AD-region-queries, aligned by DONOR ID over the "
    "EXACT shared donor space (both cohorts' queries attend over the same ROSMAP "
    "fold-train contexts, so a donor-set difference is a wiring error and raises rather "
    "than being unioned and filled). Null permutes the REGION donor labels with ROSMAP "
    "held fixed, add-one upper-tail p over >= 1000 draws (P12). input_driven = observed "
    "- floor, where the floor is the SAME statistic on the two cohorts' "
    "donor_influence_floor (query-shuffle structural floor) vectors, so it needs a floor "
    "on BOTH sides; Task B1 emits one for every arm and view. The region-to-region "
    "matrix is the same statistic between every pair of SEA-AD regions. (b) Retrieval "
    "peakedness distribution comparison, ROSMAP-query vs SEA-AD-query, on per-query "
    "Shannon entropy and effective #donors = exp(entropy): PRIMARY two-sided "
    "scipy.stats.mannwhitneyu (location shift, the house convention), COMPANION "
    "scipy.stats.ks_2samp (shape, not location alone), EFFECT SIZE rank-biserial "
    "r = 2U/(n1 n2) - 1 computed from the U mannwhitneyu returns for the FIRST sample, "
    "so r > 0 means the ROSMAP queries carry the LARGER value. Computed on the OBSERVED "
    "arrays and SEPARATELY on the structural-floor arrays, reported side by side and "
    "NEVER subtracted: a two-sample test statistic, unlike a Spearman concordance, has "
    "no defined observed-minus-floor. Non-finite entries are dropped before every "
    "statistic and the surviving support is reported as n_used beside the full n; a "
    "statistic that cannot be defined at all is None with the reason in 'status'. "
    "Distributional summaries report the SAMPLE sd (ddof=1) and linear-interpolated "
    "quartiles. PRIMARY-readout null: Spearman(C_q, y_q), Task B1's own covariate-matched "
    "retrieval readout, recomputed per cohort from B1's per-query arrays, checked against "
    "the value B1 published, and read against an outcome-permutation null (the outcome "
    "permuted across donors, attributed quantity held fixed, add-one UPPER-tail p over "
    ">= 1000 draws). Intervals come in TWO schemes, set out in the 'intervals' block: a "
    "single reported Spearman takes the percentile bootstrap over its own aligned pair "
    "(the EXP-074 helper), while a CONTRAST of two Spearmans over the same units takes "
    "the donor-paired percentile bootstrap (paired_difference_ci), one index vector per "
    "resample applied to all four vectors. That block also names what carries no "
    "interval and why."
)

_REDUNDANCY_NOTE = (
    "rollout_alpha is the residual ratio of the ROLLOUT composition (A_hat = A + alpha*I "
    "per layer), and the LAST-LAYER view is a single layer's attention rather than a "
    "product, so no residual term enters it. The three alpha cells of a last-layer arm "
    "are therefore ONE cell, not three: they are listed here so a reader cannot read "
    "three identical rows as three independent results, and every p-value family is "
    "BH-adjusted over the distinct cells rather than over the reported rows. The three "
    "are nonetheless COMPUTED separately so that every swept arm key carries the same "
    "output shape; the assertion behind this block compares the loaded INPUTS "
    "(verified_items records what was compared), so it would be exactly as strong if the "
    "last-layer outputs were computed once and copied. Asserting on the inputs is what "
    "catches a mis-globbed or mis-copied arm directory, the failure a nominal invariance "
    "would hide. The ROLLOUT view does NOT collapse."
)

_NOT_COLLAPSIBLE_NOTE = (
    "The donor_mass axis is NOT collapsible for either readout, despite "
    "attention_peakedness being mode-invariant when applied to a single matrix. Task B1 "
    "applies the mode in slice_donor_block BEFORE averaging over the 8 estimators, and "
    "mean-then-normalise is not normalise-then-mean, so entropy, effective_n_donors and "
    "the per-donor influence all differ between the renormalize and raw arms. The "
    "column_reduction axis is not collapsible either (the two reductions read different "
    "columns of the attention)."
)


# --------------------------------------------------------------------------- #
# input loading
# --------------------------------------------------------------------------- #
def arm_key(column_reduction: str, donor_mass: str, rollout_alpha: float) -> str:
    """The flat arm identifier used as a json key and an npz key prefix.

    Built from the same three components Task B1 puts in the PATH, in the same order, so
    a reader can map a result row back to its input directory by eye.
    """
    return f"column_{column_reduction}__donor_mass_{donor_mass}__alpha_{rollout_alpha}"


def cell_dir(
    root: Path,
    column_reduction: str,
    donor_mass: str,
    rollout_alpha: float,
    region: str | None = None,
    *,
    negative_control: bool = False,
) -> Path:
    """One arm's input directory under a cohort root (Task B1's own path convention).

    The control segment sits between the region and the arm, exactly where Task B1's
    ``resolve_out_dir`` appends it.
    """
    base = Path(root) if region is None else Path(root) / region
    if negative_control:
        base = base / _NEGATIVE_CONTROL_DIR
    return base.joinpath(
        f"column_{column_reduction}",
        f"donor_mass_{donor_mass}",
        f"alpha_{rollout_alpha}",
    )


def _check_identity(
    payload: dict,
    path: Path,
    *,
    cohort: str,
    region: str | None,
    column_reduction: str,
    donor_mass: str,
    rollout_alpha: float,
    negative_control: bool,
) -> None:
    """The payload must self-identify as the cohort, region and arm its PATH implies.

    Task B1 stamps all five fields into every payload precisely so a consumer never has to
    infer them from the path. Checking them here turns a copied, symlinked or mis-globbed
    arm directory into a hard error instead of a silent comparison of two different runs,
    which is the one failure mode that would corrupt every number in this file. The
    control flag is checked the same way, so a control arm cannot be read as an observed
    one and then subtracted from itself.
    """
    if bool(payload.get("negative_control", CONTROL_ABSENT_DEFAULT)) != negative_control:
        raise ValueError(
            f"{path} self-identifies as negative_control="
            f"{payload.get('negative_control')!r} but its path implies "
            f"{negative_control}; refusing to read a control run as an observed one"
        )
    if "cohort" not in payload or "region" not in payload:
        raise ValueError(
            f"{path} does not self-identify (missing 'cohort'/'region'); Task B1 stamps "
            "both, so an unstamped payload cannot be verified against its path"
        )
    if payload["cohort"] != cohort or payload["region"] != region:
        raise ValueError(
            f"{path} self-identifies as cohort={payload['cohort']!r} "
            f"region={payload['region']!r} but its path implies cohort={cohort!r} "
            f"region={region!r}; refusing to compare a mis-pathed / copied input"
        )
    expected = {
        "column_reduction": column_reduction,
        "donor_mass": donor_mass,
        "rollout_alpha": rollout_alpha,
    }
    # Full equality rather than a per-key lookup: Task B1 writes exactly these three keys,
    # so an absent block, an extra key or a wrong value are all the same failure (this
    # file was not written by that driver for this path) and all must refuse.
    if payload.get("arm") != expected:
        raise ValueError(
            f"{path} self-identifies as arm {payload.get('arm')!r} but its path implies "
            f"{expected}; refusing to compare a mis-globbed arm directory"
        )


def _check_npz_identity(
    arrays, path: Path, *, cohort: str, region: str | None, negative_control: bool
) -> None:
    """The detached npz self-identifies too, and must agree with its own json.

    The npz carries the same identity keys as the json for exactly this reason; checking
    them catches the case where only one of the pair was replaced.
    """
    stored = arrays["negative_control"].item() if "negative_control" in arrays else (
        CONTROL_ABSENT_DEFAULT
    )
    if bool(stored) != negative_control:
        raise ValueError(
            f"{path} self-identifies as negative_control={stored!r} but its path implies "
            f"{negative_control!r}; refusing to compare a mis-pathed / copied input"
        )
    for field, expected in (("cohort", cohort), ("region", region if region else "")):
        if field not in arrays:
            raise ValueError(
                f"{path} does not self-identify (missing {field!r}); Task B1 stamps it "
                "into the npz so a detached array file can be verified against its path"
            )
        actual = arrays[field].item()
        if actual != expected:
            raise ValueError(
                f"{path} self-identifies as {field}={actual!r} but its path implies "
                f"{expected!r}; refusing to compare a mis-pathed / copied input"
            )


def _check_array_support(arrays, path: Path, covariates: list[str]) -> None:
    """Every consumed per-query array must be present and as long as the query roster.

    ``subject_ids`` is the roster Task B1 aggregated to, so a per-query array of a
    different length means the npz was truncated or assembled from two runs, which would
    silently change the sample size of every comparison. ``covariates`` comes from the
    payload's own ``context_covariates``, so an arm run under a different covariate set
    is checked against the arrays it actually claims to carry.
    """
    names = consumed_array_keys() + [
        f"{view}__{name}"
        for view in ATTENTION_VIEWS
        for name in retrieval_array_names(covariates)
    ] + ["y_q"]
    for required in ("subject_ids", *names):
        if required not in arrays:
            raise ValueError(
                f"{path} has no {required!r} array; Task B1 writes it for every arm, so "
                "its absence means the file was not written by that driver"
            )
    n_subjects = int(np.asarray(arrays["subject_ids"]).shape[0])
    for name in names:
        length = int(np.asarray(arrays[name]).ravel().shape[0])
        if length != n_subjects:
            raise ValueError(
                f"{path}: {name} holds {length} values but subject_ids holds "
                f"{n_subjects}; the per-query arrays and the query roster disagree, so "
                "the comparison sample size is undefined"
            )


def load_cell(
    root: Path,
    column_reduction: str,
    donor_mass: str,
    rollout_alpha: float,
    *,
    cohort: str,
    region: str | None,
    missing: list[str],
    corrupt: list[str],
    negative_control: bool = False,
) -> dict | None:
    """One arm's ``(json payload, npz arrays)``, or None when it cannot be read.

    A file that does not exist is an absent INPUT recorded in ``missing`` (a region whose
    Task-B1 run has not landed yet); a file that exists but does not parse is a partial
    write recorded in ``corrupt``. Both return None and neither is silently defaulted. A
    file that parses but disagrees with its own path RAISES instead, because that is a
    wiring error rather than an absence (see :func:`_check_identity`).

    ``allow_pickle`` is required because Task B1's npz carries object arrays
    (``subject_ids``, ``region``); the inputs are this project's own outputs under
    ``outputs/``, which is the same trust boundary the rest of the pipeline assumes.
    """
    directory = cell_dir(
        root, column_reduction, donor_mass, rollout_alpha, region,
        negative_control=negative_control,
    )
    json_path = directory / _JSON_NAME
    npz_path = directory / _NPZ_NAME
    for path in (json_path, npz_path):
        if not path.is_file():
            missing.append(str(path))
            return None
    try:
        payload = json.loads(json_path.read_text())
    except json.JSONDecodeError as exc:
        corrupt.append(f"{json_path}: {exc}")
        return None
    try:
        with np.load(npz_path, allow_pickle=True) as handle:
            arrays = {name: handle[name] for name in handle.files}
    # BadZipFile derives from Exception directly, NOT from OSError or ValueError, so it
    # must be named: a half-written npz is the likeliest partial write under this layout
    # and would otherwise escape as a traceback rather than a recorded corrupt input.
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        corrupt.append(f"{npz_path}: {exc}")
        return None

    _check_identity(
        payload, json_path,
        cohort=cohort, region=region, column_reduction=column_reduction,
        donor_mass=donor_mass, rollout_alpha=rollout_alpha,
        negative_control=negative_control,
    )
    _check_npz_identity(
        arrays, npz_path, cohort=cohort, region=region,
        negative_control=negative_control,
    )
    _check_array_support(arrays, npz_path, covariates_from_payload(payload))
    return {"payload": payload, "arrays": arrays, "dir": directory}


def sweep_arms(args: argparse.Namespace) -> list[tuple[str, str, float]]:
    """Every (column_reduction, donor_mass, rollout_alpha) arm this invocation compares."""
    return [
        (cr, dm, a)
        for cr in args.column_reduction
        for dm in args.donor_mass
        for a in args.rollout_alpha
    ]


def load_all_cells(
    args: argparse.Namespace,
    missing: list[str],
    corrupt: list[str],
    *,
    rosmap_root: Path | None = None,
    seaad_root: Path | None = None,
) -> dict[tuple[str, str, str, float], dict]:
    """Load every (cohort-or-region, arm) cell, keyed ``(holder, arm components)``.

    ``holder`` is ``"rosmap"`` or a SEA-AD region name. Loading every cell up front is
    what lets :func:`verify_alpha_redundancy` run over the cells ACTUALLY LOADED, which
    is what makes that check a wiring check on this run rather than a restatement of Task
    B1's own note. The roots default to the primary bracket's; the secondary-bracket arm
    passes its own, since a bracket is a ROOT in Task B1's layout.
    """
    rosmap_root = args.rosmap_root if rosmap_root is None else rosmap_root
    seaad_root = args.seaad_root if seaad_root is None else seaad_root
    cells: dict[tuple[str, str, str, float], dict] = {}
    for column_reduction, donor_mass, alpha in sweep_arms(args):
        cell = load_cell(
            rosmap_root, column_reduction, donor_mass, alpha,
            cohort="rosmap", region=None, missing=missing, corrupt=corrupt,
        )
        if cell is not None:
            cells[("rosmap", column_reduction, donor_mass, alpha)] = cell
        for region in args.regions:
            cell = load_cell(
                seaad_root, column_reduction, donor_mass, alpha,
                cohort="seaad", region=region, missing=missing, corrupt=corrupt,
            )
            if cell is not None:
                cells[(region, column_reduction, donor_mass, alpha)] = cell
    return cells


def _require_payload_field(cell: dict, field: str):
    """One payload field, naming the arm DIRECTORY when it is absent.

    A bare KeyError on a field Task B1 always stamps would say which key was missing but
    not which of 132 payloads lacked it.
    """
    payload = cell["payload"]
    if field not in payload:
        raise KeyError(f"{cell['dir']}/{_JSON_NAME} has no {field!r} field")
    return payload[field]


def declared_bracket(
    cells: dict[tuple[str, str, str, float], dict], *, tree: str
) -> str | None:
    """The single ``base_bracket`` every cell of one tree declares, or None when empty.

    A bracket is a ROOT in Task B1's layout and is not otherwise checked, so two trees in
    one run make this worth asserting: reading one bracket's root twice would produce a
    bracket contrast against itself and report it as a finding.
    """
    declared = {
        str(_require_payload_field(cell, "base_bracket")) for cell in cells.values()
    }
    if len(declared) > 1:
        raise ValueError(
            f"the {tree} tree mixes base_bracket {sorted(declared)}; a bracket is a root "
            "in Task B1's layout, so one root must hold exactly one bracket"
        )
    return next(iter(declared)) if declared else None


def holder_root(args: argparse.Namespace, holder: str) -> Path:
    """The run ROOT of one holder, ``"rosmap"`` or a SEA-AD region name."""
    if holder == "rosmap":
        return Path(args.rosmap_root)
    return Path(args.seaad_root) / holder


def load_all_control_cells(
    args: argparse.Namespace, missing: list[str], corrupt: list[str]
) -> dict[tuple[str, str, str, float], dict]:
    """Every negative-control cell, keyed exactly like the observed ones.

    Task B1-NC's run needs a GPU and lands after this comparator's inputs, so the whole
    control tree is legitimately absent. A holder with no control root records THAT root
    in ``missing`` and contributes nothing, rather than 12 near-identical per-arm paths
    saying the same thing; a holder whose root exists is loaded per arm as usual, so a
    partially landed control run still reports at the arm granularity.
    """
    cells: dict[tuple[str, str, str, float], dict] = {}
    for holder in ("rosmap", *args.regions):
        root = holder_root(args, holder) / _NEGATIVE_CONTROL_DIR
        if not root.is_dir():
            missing.append(str(root))
            continue
        for column_reduction, donor_mass, alpha in sweep_arms(args):
            cell = load_cell(
                args.rosmap_root if holder == "rosmap" else args.seaad_root,
                column_reduction, donor_mass, alpha,
                cohort="rosmap" if holder == "rosmap" else "seaad",
                region=None if holder == "rosmap" else holder,
                missing=missing, corrupt=corrupt, negative_control=True,
            )
            if cell is not None:
                cells[(holder, column_reduction, donor_mass, alpha)] = cell
    return cells


def shared_covariates(labelled_cells: Sequence[tuple[str, dict]]) -> list[str]:
    """The context covariates every OBSERVED cell agrees on.

    Both cohorts' C_q readouts are reported side by side under one covariate axis, so an
    observed run scored on a different covariate set is a wiring error rather than a
    partial result: it would leave the retrieval block ragged with no record of why. The
    control tree is held to the same axis but not to the same consequence
    (:func:`control_cells_on_the_shared_covariates`).

    Takes LABELLED cells rather than a keyed map, because the observed and the control
    tree use the same ``(holder, arm)`` keys and merging them would let one tree's cells
    silently replace the other's.
    """
    declared: dict[tuple[str, ...], str] = {}
    for label, cell in labelled_cells:
        declared.setdefault(tuple(covariates_from_payload(cell["payload"])), label)
    if len(declared) > 1:
        offending = [f"{declared[cov]}: {list(cov)}" for cov in sorted(declared)]
        raise ValueError(
            "the loaded inputs disagree on context_covariates, so their C_q readouts "
            f"are not comparable: {offending}"
        )
    return list(next(iter(declared))) if declared else []


def labelled_cells(
    cells: dict[tuple[str, str, str, float], dict], *, tree: str
) -> list[tuple[str, dict]]:
    """Each cell paired with a source label naming its tree and its (holder, arm) key."""
    return [(f"{tree}/{key}", cell) for key, cell in cells.items()]


def usable_control_cells(
    control_cells: dict[tuple[str, str, str, float], dict],
    cells: dict[tuple[str, str, str, float], dict],
    covariates: list[str],
    missing: list[str],
) -> dict[tuple[str, str, str, float], dict]:
    """The control cells that can actually be contrasted against their observed twin.

    The observed tree is checked STRICTLY and a disagreement there raises, because every
    primary readout in this file rests on it. The control is a later-landing rider whose
    absence is already a reported state, so a control cell that cannot be CONTRASTED is
    DROPPED and recorded rather than made fatal: nothing outside the contrast depends on
    it, and failing all 12 arms over it would be the wrong blast radius. A control cell
    that survives these checks but is internally inconsistent, its own json and npz
    disagreeing, still raises downstream (``_check_matches_producer``), which is a
    different failure: not "this control cannot be compared" but "this artifact is not
    what it says it is".

    Three requirements, all of which the donor-PAIRED interval on ``observed_minus_control``
    depends on, since a paired resample is only defined over a shared index: the same
    covariate axis, the same query roster with the same ``y_q`` (the control permutes the
    CONTEXT labels, so a query outcome that moved means it is not the same run), and the
    same context-donor set in every view.

    The ``y_q`` comparison is NaN-aware (:func:`arrays_identical`). Every SEA-AD roster
    carries donors with no cognitive label, and a control run necessarily reproduces those
    same unlabelled donors, so identical NaN positions are exactly what a correct control
    looks like; reading NaN != NaN would drop every SEA-AD control cell.
    """
    kept: dict[tuple[str, str, str, float], dict] = {}
    for key, cell in control_cells.items():
        observed = cells.get(key)
        if observed is None:
            missing.append(f"{cell['dir']} (no observed arm to contrast against)")
            continue
        reason = _control_mismatch(cell, observed, covariates)
        if reason is None:
            kept[key] = cell
        else:
            missing.append(f"{cell['dir']} ({reason}, so no contrast can be formed)")
    return kept


def _control_mismatch(control: dict, observed: dict, covariates: list[str]) -> str | None:
    """Why a control cell cannot be contrasted against ``observed``, or None."""
    declared = covariates_from_payload(control["payload"])
    if declared != covariates:
        return (
            f"context_covariates {declared} do not match the observed tree's {covariates}"
        )
    for field in ("subject_ids", "y_q"):
        if not arrays_identical(control["arrays"][field], observed["arrays"][field]):
            return (
                f"{field} differs from the observed run "
                f"({first_difference(control['arrays'][field], observed['arrays'][field])})"
            )
    for view in ATTENTION_VIEWS:
        if set(influence_map(control["payload"], view)) != set(
            influence_map(observed["payload"], view)
        ):
            return f"the {view} context-donor set differs from the observed run"
    return None


def fold_checkpoint_path(run_dir: Path, fold: int) -> Path:
    """Task B1's per-fold checkpoint, at the RUN root rather than in an arm directory.

    Spelled out here rather than imported from the producer script so this CPU-only
    comparator does not pull in the GPU driver's module; the test suite pins the two
    conventions together.
    """
    return Path(run_dir) / _CHECKPOINT_DIR / f"fold{fold}.pkl"


def load_fold_records(
    run_dir: Path,
    payload: dict,
    *,
    label: str,
    missing: list[str],
    corrupt: list[str],
) -> list[dict] | None:
    """One run's per-fold records, or None when the checkpoint set cannot be read.

    The records hold the PER-FOLD per-query arrays, which is what the fold-matched
    peakedness arm needs: Task B1's published npz has already collapsed the fold axis,
    asymmetrically between the two cohorts. Absence is recorded in ``missing`` and an
    unreadable file in ``corrupt``, both leaving the arm unavailable rather than failing
    the run, but a checkpoint set that does not belong to ``payload``'s run RAISES
    (:func:`assert_fold_fingerprints`).

    ``pickle`` is the producer's own checkpoint format and the inputs are this project's
    outputs under ``outputs/``, the same trust boundary the npz loader assumes.
    """
    expected = expected_fold_fingerprint(payload)
    fingerprints: dict[int, dict] = {}
    records: list[dict] = []
    for fold in range(int(expected["n_folds"])):
        path = fold_checkpoint_path(run_dir, fold)
        if not path.is_file():
            missing.append(str(path))
            return None
        try:
            checkpoint = pickle.loads(path.read_bytes())
        except (pickle.UnpicklingError, EOFError, AttributeError, ValueError) as exc:
            corrupt.append(f"{path}: {exc}")
            return None
        if not isinstance(checkpoint, dict) or "record" not in checkpoint:
            raise ValueError(
                f"{path} carries no 'record'; it predates Task B1's fingerprinted "
                "checkpoint format and cannot be verified against the published payload"
            )
        fingerprints[fold] = checkpoint.get("fingerprint", {})
        records.append(checkpoint["record"])
    assert_fold_fingerprints(fingerprints, expected, label=label)
    return records


def load_all_fold_records(
    args: argparse.Namespace,
    cells: dict[tuple[str, str, str, float], dict],
    missing: list[str],
    corrupt: list[str],
) -> dict[str, list[dict]]:
    """Per-fold records for every holder that has a loaded cell, keyed by holder.

    Loaded ONCE per run and reused across all 12 arms and both views: the checkpoint
    holds every arm, so re-reading it per arm would unpickle the same file 24 times.
    """
    per_holder: dict[str, list[dict]] = {}
    for holder in ("rosmap", *args.regions):
        cell = next((c for key, c in cells.items() if key[0] == holder), None)
        if cell is None:
            continue
        run_dir = holder_root(args, holder)
        records = load_fold_records(
            run_dir, cell["payload"], label=holder, missing=missing, corrupt=corrupt
        )
        if records is not None:
            per_holder[holder] = records
    return per_holder


def verify_alpha_redundancy(
    cells: dict[tuple[str, str, str, float], dict],
    args: argparse.Namespace,
    covariates: list[str],
    label_prefix: str = "",
) -> list[str]:
    """Assert the last-layer cells agree bit-exactly across alpha; return what was compared.

    The retrieval arrays join the peakedness ones in the fingerprint because they are
    consumed here too, so an arm directory that disagrees on C_q fails the same check.
    """
    names = tuple(CONSUMED_ARRAY_NAMES) + retrieval_array_names(covariates)
    verified: list[str] = []
    holders = ["rosmap", *args.regions]
    for holder in holders:
        for column_reduction in args.column_reduction:
            for donor_mass in args.donor_mass:
                fingerprints = {
                    alpha: last_layer_fingerprint(
                        cells[(holder, column_reduction, donor_mass, alpha)]["payload"],
                        cells[(holder, column_reduction, donor_mass, alpha)]["arrays"],
                        names=names,
                    )
                    for alpha in args.rollout_alpha
                    if (holder, column_reduction, donor_mass, alpha) in cells
                }
                compared = assert_alpha_redundancy(
                    fingerprints,
                    label=(
                        f"{label_prefix}{holder}/column_{column_reduction}"
                        f"/donor_mass_{donor_mass}"
                    ),
                )
                verified.extend(compared)
    return sorted(set(verified))


# --------------------------------------------------------------------------- #
# readouts
# --------------------------------------------------------------------------- #
def _folds_present_summary(payload: dict, view: str) -> dict:
    """The distinct influence-pooling denominators behind one cell's donor vector."""
    counts = sorted(set(influence_folds_present(payload, view).values()))
    return {"n_folds_present_distinct": counts}


def influence_block(
    rosmap_cell: dict,
    region_cells: dict[str, dict],
    view: str,
    *,
    n_perm: int,
    seed: int,
    n_boot: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Readout (a) for one (arm, view): per-region concordance + the region matrices.

    The per-region donor maps are built ONCE and reused by both the ROSMAP-vs-region
    comparisons and the region-to-region matrices, rather than re-read per consumer.
    """
    rosmap_observed = influence_map(rosmap_cell["payload"], view)
    rosmap_floor = influence_map(rosmap_cell["payload"], view, floor=True)
    rosmap_pooling = _folds_present_summary(rosmap_cell["payload"], view)
    region_observed = {r: influence_map(c["payload"], view) for r, c in region_cells.items()}
    region_floor = {
        r: influence_map(c["payload"], view, floor=True) for r, c in region_cells.items()
    }

    records: dict[str, dict] = {}
    nulls: dict[str, np.ndarray] = {}
    for region, cell in region_cells.items():
        result = influence_concordance(
            rosmap_observed=rosmap_observed,
            region_observed=region_observed[region],
            rosmap_floor=rosmap_floor,
            region_floor=region_floor[region],
            n_perm=n_perm,
            seed=seed,
            n_boot=n_boot,
        )
        nulls[region] = result.pop("null")
        # Copied per region: the ROSMAP pooling denominators do not vary by region, but
        # one shared dict would make an edit to any region's record rewrite them all.
        result["rosmap_pooling"] = dict(rosmap_pooling)
        result["region_pooling"] = _folds_present_summary(cell["payload"], view)
        records[region] = result

    # The floor matrix rides beside the observed one for the same reason every other
    # observed value in this program does: a region-to-region agreement that the frozen
    # model's structural bias already produces is not region-invariance.
    observed_matrix = influence_region_matrix(region_observed)
    floor_matrix = influence_region_matrix(region_floor)
    matrix_null, matrix_draws = influence_region_matrix_null(
        region_observed, n_perm=n_perm, seed=seed, n_boot=n_boot
    )
    block = {
        "rosmap_vs_region": records,
        "region_matrix": observed_matrix,
        "region_matrix_floor": floor_matrix,
        "region_matrix_input_driven": region_matrix_input_driven(
            observed_matrix,
            floor_matrix,
            # The observed support is already in the null's per-pair records; only the
            # floor's needs its own pass.
            observed_support={
                pair: {"n_units": record["n_units"], "n_used": record["n_used"]}
                for pair, record in matrix_null["pairs"].items()
            },
            floor_support=region_matrix_pair_support(region_floor),
            intervals=region_matrix_input_driven_ci(
                region_observed, region_floor, n_boot=n_boot, seed=seed
            ),
        ),
        "region_matrix_null": matrix_null,
    }
    for pair, draws in matrix_draws.items():
        nulls[f"region_matrix__{pair}"] = draws
    return block, nulls


# The Task-B1 ``primary_retrieval`` field each observed/floor layer was published under.
_PUBLISHED_RETRIEVAL_FIELD = {
    "observed": "spearman_c_q_vs_y",
    "floor": "floor_spearman_c_q_vs_y",
}


def retrieval_block(
    rosmap_cell: dict,
    region_cells: dict[str, dict],
    view: str,
    covariates: list[str],
    *,
    n_perm: int,
    seed: int,
    n_boot: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Task B1's PRIMARY Spearman(C_q, y_q) readout with its outcome-permutation null.

    Per cohort rather than cross-run: each cohort's C_q is read against its OWN outcome,
    so ROSMAP contributes one cell per (covariate, layer) and each region contributes its
    own. The recomputed statistic is checked against the one Task B1 published, so the p
    cannot end up attached to a different number than the one under discussion.
    """
    records: dict[str, dict] = {}
    nulls: dict[str, np.ndarray] = {}
    holders = {"rosmap": rosmap_cell, **region_cells}
    for holder, cell in holders.items():
        y_q = cell["arrays"]["y_q"]
        holder_block: dict[str, dict] = {}
        for covariate in covariates:
            published = producer_retrieval_readout(cell["payload"], view, covariate)
            covariate_block: dict[str, dict] = {}
            for layer, suffix in PEAKEDNESS_LAYERS.items():
                result = retrieval_null(
                    cell["arrays"][f"{view}__c_q_{covariate}{suffix}"],
                    y_q,
                    n_perm=n_perm,
                    seed=seed,
                    n_boot=n_boot,
                )
                nulls[f"retrieval__{holder}__{covariate}__{layer}"] = result.pop("null")
                _check_matches_producer(
                    result["spearman_c_q_vs_y"],
                    published[_PUBLISHED_RETRIEVAL_FIELD[layer]],
                    label=f"{holder}/{view}/primary_retrieval/{covariate}/{layer}",
                )
                covariate_block[layer] = result
            holder_block[covariate] = covariate_block
        records[holder] = holder_block
    return records, nulls


def _check_matches_producer(recomputed: float, published, *, label: str) -> None:
    """The recomputed readout must be the one Task B1 published for the same cell.

    Task B1 writes its json and its npz from ONE set of in-memory arrays, so the two
    agree bit-for-bit on the deployed outputs. The comparison is nonetheless made to a
    tolerance rather than exactly: a genuine mix-up (a payload paired with another run's
    npz) differs in the leading digits, while an exact test would also fail on a last-ULP
    shift from a scipy upgrade between the producer's run and this one.
    """
    if published is None:
        raise ValueError(f"{label}: Task B1 published no value to check against")
    if np.isnan(float(recomputed)) and np.isnan(float(published)):
        return
    if not np.isclose(float(recomputed), float(published), rtol=1e-9, atol=1e-12):
        raise ValueError(
            f"{label}: primary_retrieval published {published!r} but the same statistic "
            f"recomputed from the npz is {recomputed!r}; the json and the npz of this arm "
            "do not come from the same run, so a null computed here would be attached to "
            "a number that was never reported"
        )


def peakedness_block(
    rosmap_cell: dict, region_cells: dict[str, dict], view: str
) -> dict:
    """Readout (b) for one (arm, view): both quantities x observed/floor x every region."""
    return {
        quantity: {
            layer: {
                region: peakedness_comparison(
                    rosmap_cell["arrays"][f"{view}__{quantity}{suffix}"],
                    cell["arrays"][f"{view}__{quantity}{suffix}"],
                )
                for region, cell in region_cells.items()
            }
            for layer, suffix in PEAKEDNESS_LAYERS.items()
        }
        for quantity in PEAKEDNESS_QUANTITIES
    }


def fold_matched_peakedness_block(
    rosmap_records: list[dict] | None,
    region_records: dict[str, list[dict]],
    arm: tuple[str, str, float],
    view: str,
    regions_expected: Sequence[str],
) -> dict:
    """Readout (b), fold-matched: ROSMAP fold f's queries against SEA-AD fold f's.

    Unavailable rather than empty when either side's checkpoints could not be read, with
    the reason in ``status``: the pooled arm still stands, and silently omitting the
    comparison would read as though it had been computed and found nothing. A region the
    arm could not cover is named in ``regions_unavailable`` for the same reason, so a
    partial arm does not read as a complete one and a reader need not cross-reference
    missing_inputs to find out which region dropped.
    """
    if rosmap_records is None or not region_records:
        absent = "ROSMAP" if rosmap_records is None else "every SEA-AD region"
        return {
            "status": f"unavailable: no per-fold checkpoints for {absent}",
            "folds": [],
            # Without the ROSMAP side no region can be compared, so every one of them is
            # uncovered, not just the ones whose own checkpoints are missing.
            "regions_unavailable": list(regions_expected),
            "comparisons": {},
        }
    unavailable = [region for region in regions_expected if region not in region_records]
    rosmap_by_fold = _records_by_fold(rosmap_records)
    folds = sorted(rosmap_by_fold)
    region_by_fold = {
        region: _records_by_fold(recs) for region, recs in region_records.items()
    }
    for region, by_fold in region_by_fold.items():
        if sorted(by_fold) != folds:
            raise ValueError(
                f"{region} was scored on folds {sorted(by_fold)} but ROSMAP on {folds}; "
                "the fold index is the same ROSMAP CV fold in both cohorts, so a "
                "difference means the two runs cannot be fold-matched"
            )
    comparisons = {
        quantity: {
            layer: {
                region: [
                    {
                        "fold": fold,
                        **peakedness_comparison(
                            _fold_metric(rosmap_by_fold[fold], arm, view, quantity, suffix),
                            _fold_metric(by_fold[fold], arm, view, quantity, suffix),
                        ),
                    }
                    for fold in folds
                ]
                for region, by_fold in region_by_fold.items()
            }
            for layer, suffix in PEAKEDNESS_LAYERS.items()
        }
        for quantity in PEAKEDNESS_QUANTITIES
    }
    return {
        "status": "ok",
        "folds": folds,
        "regions_unavailable": unavailable,
        "comparisons": comparisons,
    }


def _records_by_fold(records: list[dict]) -> dict[int, dict]:
    return {int(record["fold"]): record for record in records}


def _fold_metric(record: dict, arm: tuple[str, str, float], view: str, quantity, suffix):
    """One per-query array out of a Task-B1 fold record, keyed by the arm TUPLE."""
    return record["arms"][arm][view]["metrics"][f"{quantity}{suffix}"]


def control_contrast_block(
    view_block: dict,
    control_rosmap_cell: dict | None,
    control_region_cells: dict[str, dict],
    view: str,
    covariates: list[str],
    *,
    rosmap_cell: dict,
    region_cells: dict[str, dict],
    n_boot: int,
    seed: int,
) -> dict:
    """``observed - control`` for every readout that has a control counterpart.

    The OBSERVED side is read out of ``view_block``, the values this file already
    reports, so the contrast can never be formed against a differently derived number.
    Only the control side is computed here, and only the point estimates the contrast
    needs: no null, because a difference of two statistics carries none of the
    permutation null's meaning. The two Spearman contrasts DO carry a donor-paired
    interval, which is well defined because ``usable_control_cells`` has already
    established that both runs sit on the same donor and query index; the peakedness
    contrast does not, because a two-sample rank-biserial has no such shared index.

    Unavailable rather than empty when the control tree has not landed, with the reason
    in ``status``. Task B1-NC needs a GPU and runs after this comparator's other inputs.
    """
    available = {
        region: cell for region, cell in control_region_cells.items()
        if region in view_block["influence_concordance"]["rosmap_vs_region"]
    }
    if control_rosmap_cell is None or not available:
        absent = "ROSMAP" if control_rosmap_cell is None else "every SEA-AD region"
        return {
            "status": f"unavailable: no negative-control run for {absent}",
            "primary_retrieval": {},
            "influence_concordance": {},
            "peakedness": {},
        }

    reported = view_block["primary_retrieval_null"]
    observed_holders = {"rosmap": rosmap_cell, **region_cells}
    retrieval: dict[str, dict] = {}
    for holder, cell in {"rosmap": control_rosmap_cell, **available}.items():
        observed_cell = observed_holders[holder]
        holder_block: dict[str, dict] = {}
        for covariate in covariates:
            record = _contrast(
                reported[holder][covariate]["observed"]["spearman_c_q_vs_y"],
                _control_retrieval(cell, view, covariate, holder),
            )
            record["observed_minus_control_ci"] = list(
                paired_difference_ci(
                    (
                        observed_cell["arrays"][f"{view}__c_q_{covariate}"],
                        observed_cell["arrays"]["y_q"],
                    ),
                    (cell["arrays"][f"{view}__c_q_{covariate}"], cell["arrays"]["y_q"]),
                    n_boot=n_boot,
                    seed=seed,
                )
            )
            holder_block[covariate] = record
        retrieval[holder] = holder_block

    observed_influence = {
        region: influence_map(cell["payload"], view)
        for region, cell in region_cells.items()
    }
    observed_rosmap_influence = influence_map(rosmap_cell["payload"], view)
    control_influence = {
        region: influence_map(cell["payload"], view) for region, cell in available.items()
    }
    control_rosmap_influence = influence_map(control_rosmap_cell["payload"], view)
    influence: dict[str, dict] = {}
    for region in available:
        control_names, ros_vec, reg_vec = align_influence(
            control_rosmap_influence, control_influence[region]
        )
        observed_names, obs_ros_vec, obs_reg_vec = align_influence(
            observed_rosmap_influence, observed_influence[region]
        )
        record = _contrast(
            view_block["influence_concordance"]["rosmap_vs_region"][region]["spearman"],
            concordance_detail(ros_vec, reg_vec)["spearman"],
        )
        record["observed_minus_control_ci"] = list(
            paired_difference_ci(
                (obs_ros_vec, obs_reg_vec), (ros_vec, reg_vec),
                names=(observed_names, control_names), n_boot=n_boot, seed=seed,
            )
        )
        influence[region] = record

    peakedness = {
        quantity: {
            region: _contrast(
                view_block["peakedness"][quantity]["observed"][region]["rank_biserial"],
                peakedness_comparison(
                    control_rosmap_cell["arrays"][f"{view}__{quantity}"],
                    cell["arrays"][f"{view}__{quantity}"],
                )["rank_biserial"],
            )
            for region, cell in available.items()
        }
        for quantity in PEAKEDNESS_QUANTITIES
    }
    return {
        "status": "ok",
        "primary_retrieval": retrieval,
        "influence_concordance": influence,
        "peakedness": peakedness,
    }


def bracket_contrast_block(
    view_block: dict,
    secondary_rosmap_cell: dict | None,
    secondary_region_cells: dict[str, dict],
    view: str,
    *,
    rosmap_cell: dict,
    region_cells: dict[str, dict],
    primary_bracket: str | None,
    secondary_bracket: str | None,
    n_perm: int,
    seed: int,
    n_boot: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Readout (a) recomputed under the SECONDARY base bracket, and the contrast.

    Task B1's ``light`` bracket leaves the PRIMARY estimand essentially where ``raw`` puts
    it but moves the per-donor influence VECTOR substantially, and readout (a) IS that
    vector, so its bracket sensitivity is a finding rather than a robustness footnote. The
    contrast is computed here rather than left to a reader diffing two output files.

    SCOPE: the ROSMAP-vs-region cells of readout (a), which are what the influence vector
    feeds, plus ``influence_vector_agreement``, the direct Spearman between the two
    brackets' own influence vectors per cohort. The region-to-region matrix is NOT
    recomputed under the secondary bracket: it estimates region invariance rather than
    transport, and carrying it would roughly double this file's runtime for a question the
    bracket finding does not raise.

    Returns the block AND the secondary permutation draws, which are persisted like every
    other null in this file so each add-one p can be re-derived from them.
    """
    available = {
        region: cell for region, cell in secondary_region_cells.items()
        if region in view_block["influence_concordance"]["rosmap_vs_region"]
    }
    if secondary_rosmap_cell is None or not available:
        absent = "ROSMAP" if secondary_rosmap_cell is None else "every SEA-AD region"
        return {
            "status": f"unavailable: no secondary-bracket run for {absent}",
            "primary_bracket": primary_bracket,
            "secondary_bracket": secondary_bracket,
            "secondary": {},
            "primary_minus_secondary": {},
            "influence_vector_agreement": {},
        }, {}

    secondary_observed = {
        region: influence_map(cell["payload"], view) for region, cell in available.items()
    }
    secondary_floor = {
        region: influence_map(cell["payload"], view, floor=True)
        for region, cell in available.items()
    }
    secondary_rosmap_observed = influence_map(secondary_rosmap_cell["payload"], view)
    secondary_rosmap_floor = influence_map(
        secondary_rosmap_cell["payload"], view, floor=True
    )

    primary_observed = {
        region: influence_map(cell["payload"], view)
        for region, cell in region_cells.items()
    }
    primary_rosmap_observed = influence_map(rosmap_cell["payload"], view)

    secondary: dict[str, dict] = {}
    contrast: dict[str, dict] = {}
    nulls: dict[str, np.ndarray] = {}
    reported = view_block["influence_concordance"]["rosmap_vs_region"]
    for region in available:
        record = influence_concordance(
            rosmap_observed=secondary_rosmap_observed,
            region_observed=secondary_observed[region],
            rosmap_floor=secondary_rosmap_floor,
            region_floor=secondary_floor[region],
            n_perm=n_perm,
            seed=seed,
            n_boot=n_boot,
        )
        nulls[f"bracket_secondary__{region}"] = record.pop("null")
        secondary[region] = record
        # The bracket difference of the two OBSERVED concordances is a contrast over one
        # shared donor index, exactly like input_driven, so it takes the same interval.
        # The input_driven difference is a contrast of two contrasts, which that resample
        # does not express, so it is reported as a point estimate.
        primary_names, primary_ros, primary_reg = align_influence(
            primary_rosmap_observed, primary_observed[region]
        )
        secondary_names, secondary_ros, secondary_reg = align_influence(
            secondary_rosmap_observed, secondary_observed[region]
        )
        contrast[region] = {
            field: difference(reported[region][field], record[field])
            for field in ("spearman", "input_driven")
        }
        contrast[region]["spearman_ci"] = list(
            paired_difference_ci(
                (primary_ros, primary_reg), (secondary_ros, secondary_reg),
                names=(primary_names, secondary_names), n_boot=n_boot, seed=seed,
            )
        )

    holders = {"rosmap": (rosmap_cell, secondary_rosmap_cell)}
    holders.update(
        {region: (region_cells[region], available[region]) for region in available}
    )
    agreement = {}
    for holder, (primary_cell, secondary_cell) in holders.items():
        _, primary_vec, secondary_vec = align_influence(
            influence_map(primary_cell["payload"], view),
            influence_map(secondary_cell["payload"], view),
        )
        agreement[holder] = {
            **concordance_detail(primary_vec, secondary_vec),
            "spearman_ci": list(
                bootstrap_ci(
                    concordance, primary_vec, secondary_vec, n_boot=n_boot, seed=seed
                )
            ),
        }
    return {
        "status": "ok",
        "primary_bracket": primary_bracket,
        "secondary_bracket": secondary_bracket,
        "secondary": secondary,
        "primary_minus_secondary": contrast,
        "influence_vector_agreement": agreement,
    }, nulls


def _record_for_fold(records: Sequence[dict], fold: int) -> dict:
    """One fold's record out of a region's list, matched on the fold NUMBER.

    Matched rather than indexed positionally, so the pooled summary cannot silently pair
    one region's fold 2 with another's fold 3 if a list order ever changes.
    """
    for record in records:
        if record["fold"] == fold:
            return record
    raise KeyError(f"no record for fold {fold} (have {[r['fold'] for r in records]})")


def _contrast(observed, control) -> dict:
    """One contrast cell: both sides beside their difference, so neither is implicit."""
    return {
        "observed": observed,
        "control": control,
        "observed_minus_control": difference(observed, control),
    }


def _control_retrieval(cell: dict, view: str, covariate: str, holder: str) -> float:
    """The control run's own Spearman(C_q, y_q), checked against what it published."""
    value = concordance_detail(
        cell["arrays"][f"{view}__c_q_{covariate}"], cell["arrays"]["y_q"]
    )["spearman"]
    _check_matches_producer(
        value,
        producer_retrieval_readout(cell["payload"], view, covariate)[
            _PUBLISHED_RETRIEVAL_FIELD["observed"]
        ],
        label=f"{holder}/{view}/negative_control/primary_retrieval/{covariate}",
    )
    return value


def pooled_block(
    view_block: dict, regions: Sequence[str], covariates: Sequence[str]
) -> dict:
    """Every per-region readout summarised ACROSS regions, beside its per-region values.

    Design section 5 asks for every region pooled and per-region. Descriptive only, for
    the reason ``readouts.pooled_across_regions`` gives once; the per-region p and p_bh
    are not pooled, matching the program's existing across-region summaries, which report
    estimates.
    """
    retrieval = view_block["primary_retrieval_null"]
    influence = view_block["influence_concordance"]
    fold_matched = view_block["peakedness_fold_matched"]["comparisons"]
    contrast = view_block["negative_control_contrast"]

    def over_regions(values_by_region) -> dict:
        return pooled_summary(values_by_region, unit="SEA-AD region")

    block = {
        "primary_retrieval_null": {
            covariate: {
                layer: {
                    "spearman_c_q_vs_y": over_regions(
                        {
                            region: retrieval[region][covariate][layer][
                                "spearman_c_q_vs_y"
                            ]
                            for region in regions
                            if region in retrieval
                        }
                    )
                }
                for layer in PEAKEDNESS_LAYERS
            }
            for covariate in covariates
        },
        "influence_concordance": {
            field: over_regions(
                {
                    region: record[field]
                    for region, record in influence["rosmap_vs_region"].items()
                }
            )
            for field in ("spearman", "floor_spearman", "input_driven")
        },
        "region_matrix": {
            "spearman": pooled_summary(
                {
                    pair: record["spearman"]
                    for pair, record in influence["region_matrix_null"]["pairs"].items()
                },
                unit="unordered region pair",
            )
        },
        "peakedness": {
            quantity: {
                layer: {
                    "rank_biserial": over_regions(
                        {
                            region: record["rank_biserial"]
                            for region, record in layer_block.items()
                        }
                    )
                }
                for layer, layer_block in quantity_block.items()
            }
            for quantity, quantity_block in view_block["peakedness"].items()
        },
        "peakedness_fold_matched": {
            quantity: {
                layer: {
                    f"fold{fold}": {
                        "rank_biserial": over_regions(
                            {
                                region: _record_for_fold(records, fold)["rank_biserial"]
                                for region, records in layer_block.items()
                            }
                        )
                    }
                    for fold in view_block["peakedness_fold_matched"]["folds"]
                }
                for layer, layer_block in quantity_block.items()
            }
            for quantity, quantity_block in fold_matched.items()
        },
    }
    bracket = view_block["bracket_contrast"]
    if bracket["status"] == "ok":
        block["bracket_contrast"] = {
            field: over_regions(
                {
                    region: record[field]
                    for region, record in bracket["primary_minus_secondary"].items()
                }
            )
            for field in ("spearman", "input_driven")
        }
    if contrast["status"] == "ok":
        block["negative_control_contrast"] = {
            "primary_retrieval": {
                covariate: over_regions(
                    {
                        region: contrast["primary_retrieval"][region][covariate][
                            "observed_minus_control"
                        ]
                        for region in regions
                        if region in contrast["primary_retrieval"]
                    }
                )
                for covariate in covariates
            },
            "influence_concordance": over_regions(
                {
                    region: record["observed_minus_control"]
                    for region, record in contrast["influence_concordance"].items()
                }
            ),
            "peakedness": {
                quantity: over_regions(
                    {
                        region: record["observed_minus_control"]
                        for region, record in quantity_block.items()
                    }
                )
                for quantity, quantity_block in contrast["peakedness"].items()
            },
        }
    return block


def build_results(
    args: argparse.Namespace,
    cells: dict[tuple[str, str, str, float], dict],
    control_cells: dict[tuple[str, str, str, float], dict],
    secondary_cells: dict[tuple[str, str, str, float], dict],
    fold_records: dict[str, list[dict]],
    covariates: list[str],
    brackets: tuple[str | None, str | None],
) -> tuple[dict, dict[str, tuple[str, str, float]], dict[str, np.ndarray]]:
    """Every readout for every (arm, view), the arm components, and the null draws.

    The arm components ride out beside the results because the multiplicity and
    redundancy blocks both need to know which reported rows belong to the SAME cell,
    which is a property of the arm's (column_reduction, donor_mass, rollout_alpha) and
    the view rather than of the flat arm key.
    """
    results: dict[str, dict] = {}
    components: dict[str, tuple[str, str, float]] = {}
    null_arrays: dict[str, np.ndarray] = {}
    for column_reduction, donor_mass, alpha in sweep_arms(args):
        rosmap_cell = cells.get(("rosmap", column_reduction, donor_mass, alpha))
        region_cells = {
            region: cells[(region, column_reduction, donor_mass, alpha)]
            for region in args.regions
            if (region, column_reduction, donor_mass, alpha) in cells
        }
        key = arm_key(column_reduction, donor_mass, alpha)
        if rosmap_cell is None or not region_cells:
            logger.warning(
                "arm %s has no %s input; the arm is omitted from results and its inputs "
                "are recorded in missing_inputs",
                key, "ROSMAP" if rosmap_cell is None else "SEA-AD region",
            )
            continue
        control_rosmap_cell = control_cells.get(
            ("rosmap", column_reduction, donor_mass, alpha)
        )
        control_region_cells = {
            region: control_cells[(region, column_reduction, donor_mass, alpha)]
            for region in args.regions
            if (region, column_reduction, donor_mass, alpha) in control_cells
        }
        secondary_rosmap_cell = secondary_cells.get(
            ("rosmap", column_reduction, donor_mass, alpha)
        )
        secondary_region_cells = {
            region: secondary_cells[(region, column_reduction, donor_mass, alpha)]
            for region in args.regions
            if (region, column_reduction, donor_mass, alpha) in secondary_cells
        }
        arm_block: dict[str, dict] = {}
        for view in ATTENTION_VIEWS:
            view_block, nulls = build_view(
                rosmap_cell,
                region_cells,
                view,
                covariates=covariates,
                fold_records=fold_records,
                control_rosmap_cell=control_rosmap_cell,
                control_region_cells=control_region_cells,
                secondary_rosmap_cell=secondary_rosmap_cell,
                secondary_region_cells=secondary_region_cells,
                brackets=brackets,
                arm=(column_reduction, donor_mass, alpha),
                regions=args.regions,
                n_perm=args.n_perm,
                seed=args.seed,
                n_boot=args.n_boot,
            )
            arm_block[view] = view_block
            for name, draws in nulls.items():
                null_arrays[f"{key}__{view}__{name}"] = draws
        results[key] = arm_block
        components[key] = (column_reduction, donor_mass, alpha)
    return results, components, null_arrays


def build_view(
    rosmap_cell: dict,
    region_cells: dict[str, dict],
    view: str,
    *,
    covariates: list[str],
    fold_records: dict[str, list[dict]],
    control_rosmap_cell: dict | None,
    control_region_cells: dict[str, dict],
    secondary_rosmap_cell: dict | None,
    secondary_region_cells: dict[str, dict],
    brackets: tuple[str | None, str | None],
    arm: tuple[str, str, float],
    regions: Sequence[str],
    n_perm: int,
    seed: int,
    n_boot: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """One (arm, view) cell: every readout, plus the permutation draws to persist.

    The contrast and the pooled block are built LAST and read the per-region readouts
    already assembled here, so neither re-derives a number this file reports.
    """
    influence, nulls = influence_block(
        rosmap_cell, region_cells, view, n_perm=n_perm, seed=seed, n_boot=n_boot
    )
    retrieval, retrieval_nulls = retrieval_block(
        rosmap_cell, region_cells, view, covariates,
        n_perm=n_perm, seed=seed, n_boot=n_boot,
    )
    nulls.update(retrieval_nulls)
    view_block = {
        "primary_retrieval_null": retrieval,
        "influence_concordance": influence,
        "peakedness": peakedness_block(rosmap_cell, region_cells, view),
        "peakedness_fold_matched": fold_matched_peakedness_block(
            fold_records.get("rosmap"),
            {r: fold_records[r] for r in region_cells if r in fold_records},
            arm,
            view,
            list(region_cells),
        ),
        "n_regions": len(region_cells),
    }
    view_block["negative_control_contrast"] = control_contrast_block(
        view_block, control_rosmap_cell, control_region_cells, view, covariates,
        rosmap_cell=rosmap_cell, region_cells=region_cells,
        n_boot=n_boot, seed=seed,
    )
    view_block["bracket_contrast"], bracket_nulls = bracket_contrast_block(
        view_block, secondary_rosmap_cell, secondary_region_cells, view,
        rosmap_cell=rosmap_cell, region_cells=region_cells,
        primary_bracket=brackets[0], secondary_bracket=brackets[1],
        n_perm=n_perm, seed=seed, n_boot=n_boot,
    )
    nulls.update(bracket_nulls)
    view_block["pooled_across_regions"] = pooled_block(
        view_block, [r for r in regions if r in region_cells], covariates
    )
    return view_block, nulls


# --------------------------------------------------------------------------- #
# multiplicity
# --------------------------------------------------------------------------- #
def _family_records(
    results: dict, components: dict[str, tuple[str, str, float]]
) -> dict[str, list[tuple[str, str, dict]]]:
    """Every p-carrying record, grouped by family, as ``(path, cell key, record)``.

    The record is the dict that OWNS the ``p`` (the concordance record itself, or the
    ``mannwhitneyu`` / ``ks_2samp`` sub-block), so the adjusted p lands beside its own raw
    p rather than one level up where it could be read as belonging to the other test.
    The cell key is what the adjustment counts (:func:`cell_group_key`): reported rows
    that share it are the same test reported more than once.
    """
    families: dict[str, list[tuple[str, str, dict]]] = {name: [] for name in _P_FAMILIES}
    for arm, arm_block in results.items():
        for view, view_block in arm_block.items():
            cell = cell_group_key(*components[arm], view)
            for holder, holder_block in view_block["primary_retrieval_null"].items():
                for covariate, covariate_block in holder_block.items():
                    for layer, record in covariate_block.items():
                        leaf = f"primary_retrieval_null.{holder}.{covariate}.{layer}"
                        families["primary_retrieval_null"].append(
                            (f"{arm}.{view}.{leaf}", f"{cell}.{leaf}", record)
                        )
            influence = view_block["influence_concordance"]
            for region, record in influence["rosmap_vs_region"].items():
                leaf = f"influence_concordance.{region}"
                families["influence_concordance"].append(
                    (f"{arm}.{view}.{leaf}", f"{cell}.{leaf}", record)
                )
            for pair, record in influence["region_matrix_null"]["pairs"].items():
                leaf = f"influence_region_matrix.{pair}"
                families["influence_region_matrix"].append(
                    (f"{arm}.{view}.{leaf}", f"{cell}.{leaf}", record)
                )
            for region, record in view_block["bracket_contrast"]["secondary"].items():
                leaf = f"bracket_contrast.secondary.{region}"
                families["bracket_contrast_secondary"].append(
                    (f"{arm}.{view}.{leaf}", f"{cell}.{leaf}", record)
                )
            for quantity, quantity_block in view_block["peakedness"].items():
                for layer, layer_block in quantity_block.items():
                    for region, record in layer_block.items():
                        leaf = f"peakedness.{quantity}.{layer}.{region}"
                        for family, key in (
                            ("peakedness_mannwhitneyu", "mannwhitneyu"),
                            ("peakedness_ks_2samp", "ks_2samp"),
                        ):
                            families[family].append(
                                (f"{arm}.{view}.{leaf}", f"{cell}.{leaf}", record[key])
                            )
            fold_matched = view_block["peakedness_fold_matched"]["comparisons"]
            for quantity, quantity_block in fold_matched.items():
                for layer, layer_block in quantity_block.items():
                    for region, records in layer_block.items():
                        for record in records:
                            leaf = (
                                f"peakedness_fold_matched.{quantity}.{layer}.{region}"
                                f".fold{record['fold']}"
                            )
                            for family, key in (
                                ("peakedness_fold_matched_mannwhitneyu", "mannwhitneyu"),
                                ("peakedness_fold_matched_ks_2samp", "ks_2samp"),
                            ):
                                families[family].append(
                                    (
                                        f"{arm}.{view}.{leaf}",
                                        f"{cell}.{leaf}",
                                        record[key],
                                    )
                                )
    return families


def attach_bh(results: dict, components: dict[str, tuple[str, str, float]]) -> dict:
    """Add ``p_bh`` within each family and return the ``multiplicity`` block.

    Each family is adjusted WITHIN itself and named and sized in the returned block, with
    the raw p kept alongside. Pooling the families would dilute the small pinned ones
    against the far larger peakedness ones, so they stay separate; a reader comparing
    across families must do so knowingly.

    The adjustment runs over the DISTINCT cells of each family and the adjusted p is then
    repeated on the duplicate rows. Where the last-layer view collapses the rollout_alpha
    axis the three reported rows are bit-identical, and counting one test three times
    would inflate the family size and weaken every p_bh in it.
    """
    families: dict[str, dict] = {}
    for name, entries in _family_records(results, components).items():
        if not entries:
            families[name] = {
                "definition": _family_definition(name, 0, 0, 0),
                "method": "benjamini_hochberg",
                "n_comparisons": 0,
                "n_members_reported": 0,
                "n_undefined_p": 0,
                "n_adjusted": 0,
                "members": [],
            }
            continue
        n_distinct, n_undefined = _bh_over_distinct_cells(entries)
        families[name] = {
            "definition": _family_definition(
                name, len(entries), n_distinct, n_distinct - n_undefined
            ),
            "method": "benjamini_hochberg",
            "n_comparisons": n_distinct,
            "n_members_reported": len(entries),
            "n_undefined_p": n_undefined,
            "n_adjusted": n_distinct - n_undefined,
            "members": [path for path, _cell, _record in entries],
        }
    return {
        "families": families,
        "note": (
            "Each family is BH-adjusted WITHIN itself over its DISTINCT cells, and the "
            "adjusted p is then repeated on every reported row of that cell; the raw p "
            "is kept beside every p_bh. n_members_reported is the number of rows "
            "carrying the result, n_comparisons the number of distinct tests behind "
            "them, and n_adjusted the denominator the adjustment ACTUALLY applied: "
            "bh_fdr scales by the count of FINITE p-values, so an undefined p stays None "
            "and is EXCLUDED rather than imputed, which makes n_adjusted = "
            "n_comparisons - n_undefined_p. That is the right convention, since a test "
            "that was never performed should not count, but note the direction: excluding "
            "SHRINKS the denominator, so every adjusted p is smaller than it would be if "
            "the undefined tests were counted. The adjustment is not conservative on that "
            "account, it is simply not inflated by tests that never ran. The "
            f"{len(_P_FAMILIES) - 3} families beyond the three this task pinned "
            "(influence_concordance, peakedness_mannwhitneyu, peakedness_ks_2samp) exist "
            "so those three keep exactly their pinned sizes on the full sweep, 240 rows "
            "over 160 distinct tests and 960 over 640 each; folding the added readouts "
            "into them would have changed the denominator of the pinned families."
        ),
    }


def _bh_over_distinct_cells(entries: list[tuple[str, str, dict]]) -> tuple[int, int]:
    """BH over the distinct cells, fanned back out; returns (n distinct, n undefined p).

    Rows sharing a cell key are the SAME test reported more than once, so they must carry
    the same raw p. A second, DIFFERING p under one key means that premise is false, and
    silently keeping one of them would attach an adjusted p to two rows it does not belong
    to, so it RAISES: which row wins would otherwise be list-order dependent.
    """
    position: dict[str, int] = {}
    raw = np.full(len(entries), np.nan, dtype=float)
    for path, cell, record in entries:
        value = np.nan if record["p"] is None else float(record["p"])
        if cell not in position:
            position[cell] = len(position)
            raw[position[cell]] = value
            continue
        seen = raw[position[cell]]
        if not (seen == value or (np.isnan(seen) and np.isnan(value))):
            raise ValueError(
                f"{path} shares cell key {cell!r} with an earlier row but carries a "
                f"different raw p ({value!r} vs {seen!r}). Rows share a cell key only "
                "when they are the same test reported more than once, so this collapse "
                "premise is false and no single adjusted p is correct for both."
            )
    raw = raw[: len(position)]
    adjusted = bh_fdr(raw)
    for _path, cell, record in entries:
        p_bh = adjusted[position[cell]]
        record["p_bh"] = None if not np.isfinite(p_bh) else float(p_bh)
    return len(position), int(np.count_nonzero(~np.isfinite(raw)))


def _family_definition(
    name: str, n_reported: int, n_distinct: int, n_adjusted: int
) -> str:
    """The family's prose plus its three counts, so none of them can be misread."""
    duplicates = (
        " No reported row duplicates another."
        if n_reported == n_distinct
        else (
            " The duplicates are the last-layer cells, which are bit-identical across "
            "rollout_alpha (see redundant_arms)."
        )
    )
    return (
        f"{_P_FAMILIES[name]} This family reports {n_reported} row(s) over {n_distinct} "
        f"distinct test(s), of which n_adjusted = {n_adjusted} carried a defined p and "
        f"entered the BH denominator; each adjusted p is then repeated on its duplicate "
        f"rows.{duplicates}"
    )


# --------------------------------------------------------------------------- #
# audit
# --------------------------------------------------------------------------- #
def nonfinite_result_paths(results: dict) -> list[dict]:
    """Every reported value that is non-finite, with the reason recorded beside it.

    Acceptance for this task is "finite or explicitly NaN with a stated reason", so a
    non-finite cell is named here rather than left for a reader to find. A readout-(b)
    statistic that is None already carries its reason in the record's ``status``; a
    Spearman is NaN only under the documented policy (fewer than 2 finite pairs, or a
    constant vector), which is derived from the record's own support.
    """
    bad: list[dict] = []

    def check(value, path: str, reason: str) -> None:
        """Record ``path`` when ``value`` is non-finite. ``reason`` is used only then."""
        if value is None or not np.isfinite(float(value)):
            bad.append({"path": path, "reason": reason})

    def check_peakedness(record: dict, stem: str) -> None:
        status = record["status"]
        check(record["mannwhitneyu"]["p"], f"{stem}.mannwhitneyu.p", status)
        check(record["ks_2samp"]["p"], f"{stem}.ks_2samp.p", status)
        check(record["rank_biserial"], f"{stem}.rank_biserial", status)

    for arm, arm_block in results.items():
        for view, view_block in arm_block.items():
            for holder, holder_block in view_block["primary_retrieval_null"].items():
                for covariate, covariate_block in holder_block.items():
                    for layer, record in covariate_block.items():
                        stem = (
                            f"{arm}.{view}.primary_retrieval_null.{holder}.{covariate}"
                            f".{layer}"
                        )
                        reason = _concordance_nan_reason(record)
                        for field in ("spearman_c_q_vs_y", "p", "p_bh"):
                            check(record.get(field), f"{stem}.{field}", reason)
            influence = view_block["influence_concordance"]
            for region, record in influence["rosmap_vs_region"].items():
                stem = f"{arm}.{view}.influence_concordance.{region}"
                reason = _concordance_nan_reason(record)
                for field in ("spearman", "floor_spearman", "input_driven", "p", "p_bh"):
                    check(record.get(field), f"{stem}.{field}", reason)
            for pair, record in influence["region_matrix_null"]["pairs"].items():
                stem = f"{arm}.{view}.influence_region_matrix.{pair}"
                reason = _concordance_nan_reason(record)
                for field in ("spearman", "p", "p_bh"):
                    check(record.get(field), f"{stem}.{field}", reason)
            for quantity, quantity_block in view_block["peakedness"].items():
                for layer, layer_block in quantity_block.items():
                    for region, record in layer_block.items():
                        check_peakedness(
                            record,
                            f"{arm}.{view}.peakedness.{quantity}.{layer}.{region}",
                        )
            fold_matched = view_block["peakedness_fold_matched"]["comparisons"]
            for quantity, quantity_block in fold_matched.items():
                for layer, layer_block in quantity_block.items():
                    for region, records in layer_block.items():
                        for record in records:
                            check_peakedness(
                                record,
                                f"{arm}.{view}.peakedness_fold_matched.{quantity}"
                                f".{layer}.{region}.fold{record['fold']}",
                            )
            for path, record in _contrast_records(view_block["negative_control_contrast"]):
                check(
                    record["observed_minus_control"],
                    f"{arm}.{view}.negative_control_contrast.{path}",
                    _contrast_nan_reason(record),
                )
            bracket = view_block["bracket_contrast"]
            for region, record in bracket["secondary"].items():
                stem = f"{arm}.{view}.bracket_contrast.secondary.{region}"
                reason = _concordance_nan_reason(record)
                for field in ("spearman", "floor_spearman", "input_driven", "p", "p_bh"):
                    check(record.get(field), f"{stem}.{field}", reason)
            for region, record in bracket["primary_minus_secondary"].items():
                for field in ("spearman", "input_driven"):
                    check(
                        record[field],
                        f"{arm}.{view}.bracket_contrast.primary_minus_secondary"
                        f".{region}.{field}",
                        "undefined on one of the two brackets",
                    )
            for holder, record in bracket["influence_vector_agreement"].items():
                check(
                    record["spearman"],
                    f"{arm}.{view}.bracket_contrast.influence_vector_agreement"
                    f".{holder}.spearman",
                    _concordance_nan_reason(record),
                )
    return bad


def _contrast_records(contrast: dict):
    """Every ``observed - control`` record in one contrast block, with its dotted path."""
    for holder, holder_block in contrast["primary_retrieval"].items():
        for covariate, record in holder_block.items():
            yield f"primary_retrieval.{holder}.{covariate}", record
    for region, record in contrast["influence_concordance"].items():
        yield f"influence_concordance.{region}", record
    for quantity, quantity_block in contrast["peakedness"].items():
        for region, record in quantity_block.items():
            yield f"peakedness.{quantity}.{region}", record


def _contrast_nan_reason(record: dict) -> str:
    """Which side of a contrast was undefined, so the difference could not be formed."""
    undefined = [
        side for side in ("observed", "control")
        if record[side] is None or not np.isfinite(float(record[side]))
    ]
    if undefined:
        return f"undefined on the {' and '.join(undefined)} side"
    return "both sides defined; the difference is non-finite only by overflow"


def _concordance_nan_reason(record: dict) -> str:
    """Why a reported Spearman would be non-finite, derived from the record's own support.

    Only ever surfaced for a value that IS non-finite; it names the applicable clause of
    the documented Spearman NaN policy rather than asserting anything about a finite one.
    The floor support enters only for the records that carry one (the influence
    concordance, whose input_driven needs both terms defined).
    """
    supports = {"n_used": record.get("n_used")}
    if "floor_n_used" in record:
        supports["floor_n_used"] = record["floor_n_used"]
    if any(value is None or value < 2 for value in supports.values()):
        stated = ", ".join(f"{name}={value}" for name, value in supports.items())
        return f"fewer than 2 units finite in both vectors ({stated})"
    return (
        "Spearman is undefined on a constant vector, so one side of the aligned pair has "
        "no rank variation"
    )


def redundancy_block(
    results: dict,
    components: dict[str, tuple[str, str, float]],
    verified_items: list[str],
) -> dict:
    """The ``redundant_arms`` block: which reported cells are ONE cell, not several.

    Derived from the arms actually REPORTED rather than from the requested sweep: an arm
    whose inputs were absent is not in the results, so counting it here would claim a
    collapsed group the file does not contain and an assertion that never ran.
    """
    arms = [components[key] for key in results]
    collapsed = collapsed_alpha_groups(
        arms,
        LAST_LAYER,
        cell_path=lambda cr, dm, a: (
            f"column_{cr}/donor_mass_{dm}/alpha_{a}/{LAST_LAYER}"
        ),
    )
    n_reported = sum(len(arm_block) for arm_block in results.values())
    n_collapsed_away = sum(group["n_cells_reported"] - 1 for group in collapsed)
    return {
        "collapsed": collapsed,
        "collapsed_axis": "rollout_alpha",
        "collapsed_view": LAST_LAYER,
        "n_cells_reported": n_reported,
        "n_distinct_cells": n_reported - n_collapsed_away,
        "verified_items": verified_items,
        "not_collapsible": _NOT_COLLAPSIBLE_NOTE,
        "note": _REDUNDANCY_NOTE,
    }


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def build_summary(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """The output payload + every permutation draw set for the npz."""
    missing: list[str] = []
    corrupt: list[str] = []
    cells = load_all_cells(args, missing, corrupt)
    control_cells = load_all_control_cells(args, missing, corrupt)
    secondary_cells = (
        {}
        if args.secondary_rosmap_root is None
        else load_all_cells(
            args, missing, corrupt,
            rosmap_root=args.secondary_rosmap_root,
            seaad_root=args.secondary_seaad_root,
        )
    )
    brackets = (
        declared_bracket(cells, tree="primary"),
        declared_bracket(secondary_cells, tree="secondary"),
    )
    if brackets[1] is not None and brackets[0] == brackets[1]:
        raise ValueError(
            f"the secondary roots hold the same base_bracket as the primary "
            f"({brackets[0]!r}), so the bracket contrast would compare a bracket against "
            "itself; point --secondary-rosmap-root / --secondary-seaad-root at a "
            "different bracket's roots"
        )
    covariates = shared_covariates(
        labelled_cells(cells, tree="observed")
        + labelled_cells(secondary_cells, tree="secondary_bracket")
    )
    control_cells = usable_control_cells(control_cells, cells, covariates, missing)
    fold_records = load_all_fold_records(args, cells, missing, corrupt)
    # EVERY tree whose cells reach the output, because the alpha collapse is applied to
    # all of them: a tree that is reported but not asserted would have three rows folded
    # to one distinct cell on a premise nothing checked.
    verified_items = sorted(
        set(verify_alpha_redundancy(cells, args, covariates))
        | set(
            verify_alpha_redundancy(
                control_cells, args, covariates,
                label_prefix=f"{_NEGATIVE_CONTROL_DIR}/",
            )
        )
        | set(
            verify_alpha_redundancy(
                secondary_cells, args, covariates, label_prefix="secondary_bracket/"
            )
        )
    )
    results, components, null_arrays = build_results(
        args, cells, control_cells, secondary_cells, fold_records, covariates, brackets
    )
    multiplicity = attach_bh(results, components)

    summary = {
        "readouts": {
            "primary_retrieval_null": (
                "the outcome-permutation null on Task B1's PRIMARY Spearman(C_q, y_q) "
                "readout, per cohort (design section 6)"
            ),
            "a_influence_concordance": (
                "per-donor influence concordance, ROSMAP-queries vs SEA-AD-queries, in "
                "the shared ROSMAP donor space (design section 5.5 SUPPORTING). READ THE "
                "FLOOR TERM WITH CARE HERE. The query-shuffle floor leaves the CONTEXT "
                "untouched, and both cohorts attend over the identical ROSMAP context "
                "donors, so each cohort's floor influence vector is a property of that "
                "shared context rather than of the cohort and the two agree near "
                "perfectly by construction. This readout's floor is therefore a near-"
                "CEILING, not the lower bound that input_driven = observed - floor "
                "assumes elsewhere in this program (design section 5 readout 3, where an "
                "inflated per-CT concordance dissolved against a genuinely low floor). A "
                "NEGATIVE input_driven here does NOT indicate anti-transport or "
                "worse-than-chance agreement; it says the observed concordance sits below "
                "that shared-context attractor, which is the wrong comparison for this "
                "readout rather than a result. The interpretable quantities are the "
                "observed concordance against its permutation null, and the bracket "
                "contrast."
            ),
            "b_peakedness_distribution": (
                "retrieval peakedness distribution, ROSMAP-query vs SEA-AD-query = the "
                "domain-shift signature (design section 5.5 SUPPORTING)"
            ),
            "b_peakedness_fold_matched": _FOLD_MATCHED_NOTE,
            "negative_control_contrast": _CONTROL_CONTRAST_NOTE,
            "bracket_contrast": _BRACKET_CONTRAST_NOTE,
            "pooled_across_regions": _POOLED_NOTE,
        },
        "intervals": {
            "n_boot": int(args.n_boot),
            "ci": 95.0,
            "seed": int(args.seed),
            "single_pair": {
                "method": "percentile_bootstrap",
                "helper": "src.analysis.replication.transport_metrics.bootstrap_ci",
                "on": [
                    "primary_retrieval_null.<cohort>.<covariate>.<layer>.spearman_ci",
                    "influence_concordance.<region>.spearman_ci",
                    "influence_concordance.<region>.floor_spearman_ci",
                    "region_matrix_null.pairs.<region>__<region>.spearman_ci",
                    "bracket_contrast.secondary.<region>.spearman_ci",
                    "bracket_contrast.secondary.<region>.floor_spearman_ci",
                    "bracket_contrast.influence_vector_agreement.<cohort>.spearman_ci",
                ],
            },
            "donor_paired": {
                "method": "donor_paired_percentile_bootstrap",
                "helper": (
                    "src.analysis.whole_model.donor_attention_transport."
                    "paired_difference_ci"
                ),
                "on": [
                    "influence_concordance.<region>.input_driven_ci",
                    (
                        "region_matrix_input_driven.pairs.<region>__<region>"
                        ".input_driven_ci"
                    ),
                    (
                        "negative_control_contrast.primary_retrieval.<cohort>"
                        ".<covariate>.observed_minus_control_ci"
                    ),
                    (
                        "negative_control_contrast.influence_concordance.<region>"
                        ".observed_minus_control_ci"
                    ),
                    "bracket_contrast.secondary.<region>.input_driven_ci",
                    (
                        "bracket_contrast.primary_minus_secondary.<region>"
                        ".spearman_ci"
                    ),
                ],
            },
            "without_interval": [
                "mannwhitneyu",
                "ks_2samp",
                "rank_biserial",
                "pooled_across_regions",
            ],
            "note": _INTERVALS_NOTE,
        },
        "context_covariates": covariates,
        "brackets": {"primary": brackets[0], "secondary": brackets[1]},
        "regions": list(args.regions),
        "arms": [arm_key(cr, dm, a) for cr, dm, a in sweep_arms(args)],
        "primary_arm": arm_key(
            PRIMARY_COLUMN_REDUCTION, PRIMARY_DONOR_MASS_MODE, PRIMARY_ROLLOUT_ALPHA
        ),
        "attention_views": list(ATTENTION_VIEWS),
        "peakedness_quantities": list(PEAKEDNESS_QUANTITIES),
        "n_arms_reported": len(results),
        "results": results,
        "multiplicity": multiplicity,
        "redundant_arms": redundancy_block(results, components, verified_items),
        "nonfinite": nonfinite_result_paths(results),
        "missing_inputs": sorted(set(missing)),
        "corrupt_inputs": sorted(set(corrupt)),
        "scoring": _SCORING,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "n_perm": int(args.n_perm),
            "n_boot": int(args.n_boot),
            # ONE seed drives the permutation draws and the bootstrap resamples, the
            # EXP-074 report_bracket convention; the two estimate different things from
            # separate generators, so sharing the seed only makes the run reproducible.
            "seed": int(args.seed),
            # The commit(s) the INPUTS were produced at, which is what a reader needs to
            # tell whether this comparison and its inputs came from the same code.
            "input_git_commits": sorted(
                {
                    str(cell["payload"].get("provenance", {}).get("git_commit"))
                    for cell in [
                        *cells.values(),
                        *control_cells.values(),
                        *secondary_cells.values(),
                    ]
                }
            ),
            "input_arm_dirs": {
                "rosmap": sorted(
                    str(cells[k]["dir"]) for k in cells if k[0] == "rosmap"
                ),
                "seaad": {
                    region: sorted(str(cells[k]["dir"]) for k in cells if k[0] == region)
                    for region in args.regions
                    if any(k[0] == region for k in cells)
                },
                "secondary_bracket": sorted(
                    str(cell["dir"]) for cell in secondary_cells.values()
                ),
            },
            "negative_control_holders": sorted({k[0] for k in control_cells}),
            "secondary_bracket_holders": sorted({k[0] for k in secondary_cells}),
            "rosmap_root": str(args.rosmap_root),
            "seaad_root": str(args.seaad_root),
            "secondary_rosmap_root": (
                None if args.secondary_rosmap_root is None
                else str(args.secondary_rosmap_root)
            ),
            "secondary_seaad_root": (
                None if args.secondary_seaad_root is None
                else str(args.secondary_seaad_root)
            ),
            "fold_checkpoint_runs": sorted(fold_records),
            # Overwritten by main() with the measured wall time; a direct
            # build_summary() call (tests, notebooks) reports 0.
            "elapsed_min": 0.0,
            "null_draws": (
                "donor_attention_transport_nulls.npz, keyed <arm>__<view>__<region>, "
                "<arm>__<view>__region_matrix__<region>__<region>, "
                "<arm>__<view>__retrieval__<cohort>__<covariate>__<layer> and "
                "<arm>__<view>__bracket_secondary__<region>, so every add-one p in this "
                "file can be re-derived from its draws"
            ),
        },
    }
    return summary, null_arrays


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--rosmap-root", type=Path, default=ROSMAP_ROOT_DEFAULT,
        help="Task-B1 ROSMAP output root for one base bracket; the arm directories hang "
             "off it. Default: the deployed 'raw' bracket.",
    )
    p.add_argument(
        "--seaad-root", type=Path, default=SEAAD_ROOT_DEFAULT,
        help="Task-B1 SEA-AD output root for one base bracket; region directories hang "
             "off it. Default: the deployed 'raw' bracket.",
    )
    p.add_argument(
        "--secondary-rosmap-root", type=Path, default=None,
        help="Task-B1 ROSMAP output root for a SECOND base bracket. When given (with "
             "--secondary-seaad-root), readout (a) is recomputed under it and the "
             "bracket contrast is reported in-file rather than left to a reader diffing "
             "two output files. Must be a different bracket from the primary roots.",
    )
    p.add_argument(
        "--secondary-seaad-root", type=Path, default=None,
        help="Task-B1 SEA-AD output root for the second base bracket.",
    )
    p.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument(
        "--regions", nargs="+", default=list(REGIONS),
        help="SEA-AD regions to compare against ROSMAP. A region with no Task-B1 output "
             "is recorded in missing_inputs, never silently dropped.",
    )
    p.add_argument(
        "--column-reduction", nargs="+", default=list(COLUMN_REDUCTIONS),
        choices=list(COLUMN_REDUCTIONS),
        help="Task-B1 column-reduction arms to compare. Not collapsible: the two "
             "reductions read different columns of the attention.",
    )
    p.add_argument(
        "--donor-mass", nargs="+", default=list(DONOR_MASS_MODES),
        choices=list(DONOR_MASS_MODES),
        help="Task-B1 donor-mass arms to compare. Not collapsible: the mode is applied "
             "before the estimator average, and mean-then-normalise is not "
             "normalise-then-mean.",
    )
    p.add_argument(
        "--rollout-alpha", type=float, nargs="+", default=list(ROLLOUT_ALPHAS),
        choices=list(ROLLOUT_ALPHAS),
        help="Task-B1 rollout-alpha arms to compare. The LAST-LAYER view is "
             "alpha-invariant, which is asserted on the loaded data and reported in "
             "redundant_arms; the ROLLOUT view is not.",
    )
    p.add_argument(
        "--n-perm", type=int, default=1000,
        help="Permutation draws for every null in this file (P12 requires >= 1000).",
    )
    p.add_argument(
        "--n-boot", type=int, default=2000,
        help="Percentile-bootstrap resamples behind every reported interval (the "
             "EXP-074 default).",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(args: argparse.Namespace) -> int:
    if args.n_perm < _MIN_PERM:
        raise ValueError(
            f"--n-perm must be >= {_MIN_PERM} for a stable add-one empirical p (P12); "
            f"got {args.n_perm}."
        )
    if (args.secondary_rosmap_root is None) != (args.secondary_seaad_root is None):
        raise ValueError(
            "--secondary-rosmap-root and --secondary-seaad-root must be given together; "
            "the bracket contrast needs both cohorts of the second bracket."
        )
    for flag, values in (
        ("--regions", args.regions),
        ("--column-reduction", args.column_reduction),
        ("--donor-mass", args.donor_mass),
        ("--rollout-alpha", args.rollout_alpha),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"{flag} lists a duplicate: {values}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    t_start = time.time()
    summary, null_arrays = build_summary(args)
    summary["provenance"]["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "donor_attention_transport_nulls.npz", **null_arrays)
    (out_dir / "donor_attention_transport.json").write_text(json.dumps(summary, indent=2))

    logger.info(
        "wrote %s (%d arm(s), %d view(s), %d region(s); %d null draw sets)",
        out_dir / "donor_attention_transport.json",
        summary["n_arms_reported"], len(ATTENTION_VIEWS), len(args.regions),
        len(null_arrays),
    )
    for family, block in summary["multiplicity"]["families"].items():
        logger.info("family %s: %d comparison(s)", family, block["n_comparisons"])
    for label, entries in (
        ("missing", summary["missing_inputs"]), ("corrupt", summary["corrupt_inputs"])
    ):
        if entries:
            logger.warning("%d %s input(s); first: %s", len(entries), label, entries[0])
    if summary["nonfinite"]:
        logger.warning(
            "%d non-finite reported value(s); first: %s",
            len(summary["nonfinite"]), summary["nonfinite"][0],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
