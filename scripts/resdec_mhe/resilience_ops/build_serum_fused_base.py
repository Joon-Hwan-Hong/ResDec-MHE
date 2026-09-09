"""Fit the tabular base on the fold's tissue features PLUS the ante-mortem signature, in the schema
the full-stack driver reads.

WHY THIS EXISTS. The ante-mortem work sits beside the model as its own regressions. The deployed
composite is `base + encoder_residual`, where the base is TabPFN fitted on the fold's top-2000 tissue
features, and TabPFN carries missing values natively. So the ante-mortem columns can enter the base
itself for the donors who have them, and the model becomes one estimator over both compartments
instead of two estimators reported next to each other.

TWO SIGNATURE FILES ARE READ, and which one is passed decides how much of the cohort is covered. The
single-platform file is the serum metabolome over 253 of 516 donors. The multi-assay file is five
platforms (metabolon, baker, leiden, somascan, monocyte) at 8 components each plus one missingness
bit per platform, covering 346 of 516 on the union. Its metabolome slice reproduces the serum file
exactly on the donors carrying it, so the wider file is the same instrument widened and not a
different measurement.

THE BLOCK IS ALREADY PER-FOLD AND TRAINING-ONLY, so appending fold f's block to fold f's context
leaks nothing. The producers under `scripts/connection/modalities/` take the QC, the PCA and the
component standardisation from the fold's TRAINING donors on each platform, and project the held-out
donors through them.

AN UNCOVERED COMPONENT IS NaN, NEVER A ZERO. The single-platform file stores an uncovered donor as
zeros, and zero is the training MEAN of a standardised component, so passing its stored row through
unchanged would impute every one of those donors at the cohort centre rather than mark them missing.
The multi-assay file writes NaN itself, and this producer checks that it did rather than assuming.

NOTHING ELSE IS RE-IMPLEMENTED. The feature loader, the top-K cache reader with its provenance guard,
the subject filter, the regressor construction and the sigma extraction are the deployed objects,
imported from `compute_outer` / `compute_oof` / `_helpers`. The only difference between this base and
the deployed one is the appended columns, which is what makes the two directly pairable.

THE 2000-FEATURE CHECK IS OFF BY CONSTRUCTION, and that does not confound the comparison. 2000 tissue
columns plus the signature exceed TabPFN-2.6's `MAX_NUMBER_OF_FEATURES` of 2000, so the fit cannot
run with the check on. Under tabpfn 8.0.8 the flag is consumed at exactly one place,
`tabpfn.validation._validate_num_samples_and_features`, where it gates a raise, plus the CPU
sample-count guard which 412 context donors never trip. It reaches no part of the forward pass, so
the deployed 2000-column base remains a valid paired comparator.

THE CONTROL THE HEADLINE NUMBER NEEDS IS `--shuffle-serum`. Donors whose ante-mortem columns are
entirely NaN gain as much as the donors carrying real values, which is what widening an in-context
design does to every query donor at once. The shuffled arm permutes each platform's rows among the
donors THAT platform covers, holding the column count, every donor's own coverage pattern and every
platform's per-column marginals, and destroying only the donor-to-row pairing. `fused minus shuffled`
is then the part of the movement that is ante-mortem CONTENT, and
`scripts/resdec_mhe/resilience_ops/score_serum_fused_arms.py` reads the three arms together.

THE SECOND SEAM IS THE CONTEXT SET, AND `--retrieval-key` IS WHERE IT OPENS. Every use of the block
above puts ante-mortem values into a design vector, which is where an in-context learner dilutes them
hardest: 45 columns among 2,045, and the resulting +0.0203 survives destroying both the values and
the donors who carry them. But TabPFN fits over a CONTEXT SET of donors, and today that set is
"everyone in the training split" because nobody has ever chosen otherwise. `--retrieval-key
antemortem` instead fits each query donor against the `--context-k` training donors nearest it in the
45-dimensional five-platform ante-mortem space, where the signature carries full weight over the
choice of comparison group and is diluted by nothing.

DONORS WITH NO ASSAY KEEP THE FULL CONTEXT, so the design is strictly nested and no donor is dropped.
The prediction TabPFN makes for a query row does not depend on which other query rows share the
forward pass, measured at max absolute difference 0.0 on the deployed fold-0 design, so those donors
are answered in ONE call against the full context and their predictions are the full-context arm's
predictions exactly. That is what makes "over all 516" and "over the covered 346" two readings of one
nested design rather than two experiments.

THREE CONTROLS, AND EACH REMOVES ONE THING. `--retrieval-key random` draws k training donors per
query donor at random, which is the SAME context-size change with no retrieval in it; without it a
gain reads as "a smaller context fits better". `--retrieval-key tissue` retrieves in the fold's
top-2000 tissue columns, standardised on training donors, and asks whether ante-mortem similarity
beats the similarity the model can already compute for itself. `--retrieval-key antemortem-scrambled`
permutes whole key rows across every donor, so the coverage pattern lands on different people, which
is the control that separates the blood from who was assayed: SomaScan coverage alone splits the
cohort by 0.53 sd of cognition. All four retrieve for the same NUMBER of donors and pay the same
number of forward passes, so they differ in the key and in nothing else.

`--signature-as-key-only` KEEPS THE DEPLOYED 2000-COLUMN DESIGN and lets the signature enter as the
retrieval key alone. It is the setting the retrieval arms run under, because leaving the 45 columns
in the design would re-import the design-width movement into every retrieval arm and leave the
contrast against the deployed base unreadable.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py --device cpu \
         --serum-npz outputs/canonical/multiassay_signature_per_fold.npz \
         --out-dir outputs/canonical/multiassay_fused_base/raw \
         --report outputs/canonical/multiassay_fused_base.json
     ... and again with --shuffle-serum and the _shuffled destinations.
     Retrieval arms add --signature-as-key-only --context-k K --retrieval-key {antemortem, random,
     tissue, antemortem-scrambled}, each writing its own tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import r2_score

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    build_regressor,
    filter_usable_subjects,
    outer_output_filename,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.analysis.tabpfn_preprocessing import apply_zscore_train_only  # noqa: E402
from src.data.enriched_features import FEATURE_SETS  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_SERUM_NPZ = _ROOT / "outputs/canonical/serum_signature_per_fold.npz"
# The full-stack driver reads `<base-dir>/raw/tabpfn_outer_fold{f}.npz`, so the npz go in a `raw`
# leaf and the directory above it is what a caller passes to `--base-dir`.
DEFAULT_OUT_DIR = _ROOT / "outputs/canonical/serum_fused_base/raw"
DEFAULT_REPORT = _ROOT / "outputs/canonical/serum_fused_base.json"
# The shuffled control writes to its own tree. Sharing the real arm's default would let a control
# run silently overwrite the arm it exists to be compared against.
DEFAULT_SHUFFLED_OUT_DIR = _ROOT / "outputs/canonical/serum_fused_base_shuffled/raw"
DEFAULT_SHUFFLED_REPORT = _ROOT / "outputs/canonical/serum_fused_base_shuffled.json"
DEFAULT_SCRAMBLED_OUT_DIR = _ROOT / "outputs/canonical/serum_fused_base_scrambled/raw"
DEFAULT_SCRAMBLED_REPORT = _ROOT / "outputs/canonical/serum_fused_base_scrambled.json"
SHUFFLE_SEED_RULE = (
    "numpy default_rng(seed XOR int.from_bytes(sha256('shuffle-serum|fold{f}|{block}')[:4]))"
)

# The retrieval arms. `none` is the deployed behaviour, one context of every training donor.
RETRIEVAL_KEYS = (
    "none", "antemortem", "random", "tissue", "antemortem-scrambled", "supervised-matched",
)
# Inner folds used to give a TRAINING donor an honest value from a key that is fitted on training
# targets. Without them a training donor's coordinate would be a ridge's in-sample fit of its own
# outcome while a held-out donor's is an out-of-sample prediction, so the two halves of the key
# would live on different scales and the distance between them would be measuring that.
MATCHED_INNER_FOLDS = 5
# The bisection that sets how far the matched control is degraded. It searches a noise scale, and
# the bracket is wide because the two ends have to straddle the target: no noise leaves the key
# sorting far above the stacked key, and enough noise drives the sorting to zero.
MATCHED_NOISE_BRACKET = (0.0, 64.0)
MATCHED_BISECTION_STEPS = 24
RETRIEVAL_DIR_TEMPLATE = "outputs/canonical/am_context_{key}_k{k}"
# The full-context reference built by THIS producer under THIS setting. `data/canonical` is the
# deployed base and is the right thing to report against, but it was fitted in another process on
# another device, so a retrieval contrast read against it would carry that difference as well. The
# recompute is 40 s per fold and removes the question.
DEFAULT_FULL_CONTEXT_OUT_DIR = _ROOT / "outputs/canonical/am_context_full/raw"
DEFAULT_FULL_CONTEXT_REPORT = _ROOT / "outputs/canonical/am_context_full.json"
# The signature is standardised inside each fold's covered TRAINING donors by the producers under
# `scripts/connection/modalities/`. The retrieval key trusts that: an absent component is filled with
# the training mean, which is zero only because of it, and a Euclidean distance over components on
# different scales would weight platforms by whatever their raw units happened to be. So it is
# asserted at runtime rather than believed. Measured deviations are order 1e-7 on 109 to 213 donors.
STANDARDISATION_ATOL = 5e-3


def load_serum_signature(path: Path) -> dict:
    """Read a per-fold signature file, whichever of the two schemas it uses, and index it by donor.

    Two files are in circulation and both are read here rather than forcing a caller to know which
    one it holds. The single-platform serum file carries ``has_serum`` [F, D] and stores an absent
    donor's components as ZEROS. The multi-assay file carries ``has_platform`` [F, D, P] plus
    ``has_any`` [F, D], writes absent components as NaN, and appends one missingness bit per
    platform to the block. The multi-assay file's metabolome slice reproduces the serum file exactly
    on the donors who carry it, so this is one instrument at two widths.

    Returns a normalised view: ``signature`` [F, D, C], ``has_any`` [F, D], ``has_platform``
    [F, D, P], ``platforms``, ``component_slices`` (one (start, stop) per platform, the missingness
    bits excluded), ``absent_is_nan`` and ``pos``.
    """
    d = np.load(path, allow_pickle=True)
    donors = [str(s) for s in d["subject_ids"]]
    pos = {donor: i for i, donor in enumerate(donors)}
    keys = set(d.keys())
    if "has_platform" in keys:
        slices = [(int(a), int(b)) for a, b in d["component_slices"]]
        return {
            "signature": d["signature"], "has_any": d["has_any"],
            "has_platform": d["has_platform"],
            "platforms": [str(p) for p in d["platforms"]],
            "component_slices": slices,
            # The bits are written as 0.0/1.0 and are never permuted: they encode the missingness
            # pattern, which is exactly what the shuffled control has to hold fixed.
            "bit_index": [int(b) for b in d["bit_index"]],
            "absent_is_nan": bool(d["absent_is_nan"]), "pos": pos, "path": str(path),
        }
    has = d["has_serum"]
    k = int(d["k"])
    return {
        "signature": d["signature"], "has_any": has,
        "has_platform": has[:, :, None],
        "platforms": ["metabolon"], "component_slices": [(0, k)], "bit_index": [],
        # The serum file stores an absent donor as zeros, and zero is the training mean of a
        # standardised component, so the block builder has to put the NaN back.
        "absent_is_nan": False, "pos": pos, "path": str(path),
    }


def serum_block(
    subject_ids: list[str],
    serum: dict,
    fold_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``[n, C]`` ante-mortem block and the mask of who carries at least one assay.

    An uncovered component is NaN, which TabPFN reads as missing. On the single-platform file that
    takes work: it stores an uncovered donor as ZEROS, and zero is the training mean of a
    standardised component, so writing the stored row through would impute that donor at the cohort
    centre. The multi-assay file already writes NaN, and this checks that it did rather than
    assuming it.

    A donor absent from the signature roster raises rather than being silently marked missing, since
    a roster that does not cover the model cohort is a stale file and not an absent blood draw.
    """
    missing_from_roster = [s for s in subject_ids if s not in serum["pos"]]
    if missing_from_roster:
        raise KeyError(
            f"{len(missing_from_roster)} donor(s) are not in the serum signature roster, e.g. "
            f"{missing_from_roster[:5]}. The roster must cover the model cohort; rebuild it against "
            "the current splits with the producer under scripts/connection/modalities/."
        )
    rows = np.array([serum["pos"][s] for s in subject_ids])
    has = np.asarray(serum["has_any"][fold_idx][rows], dtype=bool)
    block = np.asarray(serum["signature"][fold_idx][rows], dtype=np.float32).copy()
    if not serum["absent_is_nan"]:
        # Single-platform file: an uncovered donor is stored as zeros and has to be marked missing.
        block[~has] = np.nan
    elif serum["bit_index"]:
        # Multi-platform file: the components are already NaN where a platform is absent, and the
        # missingness bits are finite by construction. Checking both is how a silently rewritten
        # payload announces itself instead of entering the fit as imputed data.
        covered = platform_mask(subject_ids, serum, fold_idx)
        for p, (a, b) in enumerate(serum["component_slices"]):
            wrong = np.isnan(block[:, a:b]).any(1) & covered[:, p]
            if wrong.any():
                raise ValueError(
                    f"{serum['path']}: {int(wrong.sum())} donor(s) are marked as carrying "
                    f"{serum['platforms'][p]!r} but hold NaN components. A covered donor with "
                    "missing values would enter the fit as a silent partial."
                )
        if not np.isfinite(block[:, serum["bit_index"]]).all():
            raise ValueError(
                f"{serum['path']}: the missingness bits are not finite; they are written as 0.0 "
                "or 1.0 and a NaN there would make the fit unable to tell absence from a value."
            )
    return block, has


def platform_mask(subject_ids: list[str], serum: dict, fold_idx: int) -> np.ndarray:
    """The ``[n, P]`` per-platform coverage for ``subject_ids``, in the block's platform order."""
    rows = np.array([serum["pos"][s] for s in subject_ids])
    return np.asarray(serum["has_platform"][fold_idx][rows], dtype=bool)


def seeded(label: str, seed: int) -> np.random.Generator:
    """A generator determined by ``label`` and ``seed`` alone, so no draw depends on run order.

    One shared generator would make every draw depend on how many draws preceded it, so adding a
    fold or a block to the run would move the numbers of blocks whose data did not change. Python's
    ``hash()`` cannot seed this: it is randomised per process unless PYTHONHASHSEED is set, which
    would make the control unreproducible across runs.
    """
    digest = hashlib.sha256(label.encode()).digest()[:4]
    return np.random.default_rng(seed ^ int.from_bytes(digest, "big"))


def shuffle_signature_block(
    block: np.ndarray,
    covered: np.ndarray,
    serum: dict,
    label: str,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Permute EACH PLATFORM's components independently, among the donors that platform covers.

    THE CHOICE, and why this one. Two controls were available once the signature spans five
    platforms. Permuting whole donors across the union of 346 would move a donor's entire coverage
    pattern onto someone else, so a donor carrying two assays could receive a row built from a donor
    carrying four; the missingness pattern would then differ between the arm and its control, which
    is a second difference and breaks the match. Permuting each platform within its own covered
    donors holds every donor's own coverage exactly, holds each platform's per-column marginals
    exactly, leaves the missingness bits untouched because every donor inside a platform's covered
    set shares the same bit, and destroys only which donor each platform's row belongs to.

    What it also destroys, stated because it is part of the null: a donor's five platform rows no
    longer come from one person, so within-donor cross-platform coherence goes as well. That is the
    right null for "does ante-mortem CONTENT predict the target", and a per-donor permutation over
    the union would be the narrower null that keeps coherence and is a different question.
    """
    out = block.copy()
    moved: dict[str, float] = {}
    for p, (name, (start, stop)) in enumerate(
        zip(serum["platforms"], serum["component_slices"])
    ):
        out, moved[name] = shuffle_block(
            out, covered[:, p], f"{label}|{name}", seed, columns=slice(start, stop),
        )
    return out, moved


def shuffle_block(
    block: np.ndarray,
    has: np.ndarray,
    label: str,
    seed: int,
    columns: slice | None = None,
) -> tuple[np.ndarray, float]:
    """Permute the serum rows AMONG the donors who have one, and report the fraction that moved.

    This is the matched control for the fused arm. It holds the column count, the exact missingness
    pattern and every column's marginal distribution, and destroys only which donor a row belongs
    to, which is the one thing that carries serum content. Permuting the NaN rows as well would
    change who is missing and stop the control being matched in the variable that matters.

    The moved fraction is returned because a control is only a control if the treatment took: an
    identity permutation would reproduce the real arm exactly while reporting itself as shuffled.
    """
    out = block.copy()
    cols = slice(None) if columns is None else columns
    idx = np.flatnonzero(has)
    if idx.size < 2:
        return out, 0.0
    perm = seeded(label, seed).permutation(idx.size)
    out[np.ix_(idx, np.arange(*cols.indices(block.shape[1])))] = block[idx][:, cols][perm]
    return out, float(np.mean(perm != np.arange(idx.size)))


def scramble_coverage_block(
    block: np.ndarray,
    has: np.ndarray,
    label: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Permute WHOLE DONOR ROWS across every donor, so coverage lands on different people.

    This is the complement of ``shuffle_signature_block``. That one holds which donors are covered
    and destroys the content; this one holds the content, each donor's within-row cross-platform
    coherence and the number of donors covered, and destroys only WHICH donors carry an assay. The
    missingness bits and the NaN pattern travel with the row rather than staying behind, which is
    the whole point: a donor who had no blood draw can now receive one.

    The two together separate the two things a fused design changes at once. Coverage is not
    incidental here: donors carrying SomaScan sit 0.53 sd lower in cognition than those without, so
    a bit encoding coverage is itself a predictor, and a control that holds it cannot say whether
    the model is reading blood or reading who got sampled.

    Returns the permuted block, the permuted coverage mask, the permutation itself so a caller can
    move a per-platform mask the same way, and the fraction of rows that moved.
    """
    n = block.shape[0]
    if n < 2:
        return block.copy(), has.copy(), np.arange(n), 0.0
    perm = seeded(label, seed).permutation(n)
    return block[perm].copy(), has[perm].copy(), perm, float(np.mean(perm != np.arange(n)))


def per_platform_gaps(
    covered: np.ndarray, y: np.ndarray, platforms: list[str],
) -> dict[str, float | None]:
    """``coverage_target_gap`` for each platform separately, keyed by platform name."""
    return {
        name: coverage_target_gap(covered[:, p], y) for p, name in enumerate(platforms)
    }


def coverage_target_gap(has: np.ndarray, y: np.ndarray) -> float | None:
    """Mean target among covered donors minus among uncovered, in sd units of the whole set.

    A coverage control is only a control if the treatment took, and the quantity it is meant to
    destroy is exactly this gap.
    """
    if has.all() or not has.any():
        return None
    sd = float(np.std(y))
    if sd == 0.0:
        return None
    return round(float(np.mean(y[has]) - np.mean(y[~has])) / sd, 4)


def assert_signature_is_train_standardised(
    train_block: np.ndarray,
    train_cov: np.ndarray,
    serum: dict,
    atol: float = STANDARDISATION_ATOL,
) -> dict:
    """Check each platform's components have mean 0 and sd 1 over the donors THAT platform covers.

    THE RETRIEVAL KEY RESTS ON THIS AND WOULD FAIL SILENTLY WITHOUT IT. An absent component is
    filled with zero because zero is the training mean of a standardised component, and a Euclidean
    distance treats every component as commensurable because each has unit training variance. A
    signature file rebuilt without the per-fold training standardisation would still load, still
    have the right shape, and would quietly turn the neighbourhood into a ranking of whichever
    platform happened to carry the largest raw units.

    The check is over TRAINING donors only, which is also the leakage statement: the standardisation
    that makes zero the right fill is fitted inside this fold's training split, so held-out donors
    are projected through it and do not enter it. Returns the worst deviation per platform for the
    report, so a file that drifts shows a number rather than only a pass.
    """
    worst: dict[str, dict[str, float]] = {}
    for p, (a, b) in enumerate(serum["component_slices"]):
        name = serum["platforms"][p]
        rows = train_block[train_cov[:, p], a:b]
        if rows.shape[0] < 2:
            worst[name] = {"n_train_covered": int(rows.shape[0]), "max_abs_mean": None,
                           "max_abs_sd_minus_one": None}
            continue
        d_mean = float(np.max(np.abs(rows.mean(0))))
        d_sd = float(np.max(np.abs(rows.std(0) - 1.0)))
        worst[name] = {
            "n_train_covered": int(rows.shape[0]),
            "max_abs_mean": round(d_mean, 6),
            "max_abs_sd_minus_one": round(d_sd, 6),
        }
        if d_mean > atol or d_sd > atol:
            raise ValueError(
                f"{serum['path']}: platform {name!r} is not standardised within this fold's covered "
                f"training donors (max |mean| {d_mean:.6f}, max |sd - 1| {d_sd:.6f}, tolerance "
                f"{atol}). The retrieval key fills an absent component with zero because zero is "
                "the training mean, and weights components equally because each has unit training "
                "variance; neither holds for this file."
            )
    return worst


def antemortem_key(block: np.ndarray) -> np.ndarray:
    """The signature as a retrieval key: an absent component takes its training mean, which is zero.

    A distance needs a value for every coordinate, and the alternatives are worse than the training
    mean. Comparing only the components two donors share would divide by a different denominator for
    every pair, so the numbers would not be one distance; dropping partially covered donors would
    discard 200 of the 346 who carry an assay. Filling with the training mean says "no information
    about this platform" in the coordinate system the platform is already expressed in.

    The missingness bits are part of the key and are left exactly as the file writes them. Coverage
    is a real property of a donor and the retrieval is allowed to use it; the arm that separates
    coverage from content is `--retrieval-key antemortem-scrambled`, not a censored key.
    """
    return np.nan_to_num(np.asarray(block, dtype=np.float64), nan=0.0)


def tissue_key(X_train: np.ndarray, X_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tissue-similarity key: the fold's top-K columns, standardised on TRAINING donors only.

    This control asks whether ante-mortem similarity beats a similarity the model can already
    compute for itself, so the key has to be the columns the model is actually fitted on. They are
    standardised because they are not: raw pseudobulk columns differ in scale by orders of
    magnitude, and an unstandardised Euclidean distance would be a ranking of the few highest
    variance genes rather than of tissue similarity. The scaler is fitted on training donors alone,
    so a held-out donor's coordinates come from statistics it did not contribute to.
    """
    train_z, val_z = apply_zscore_train_only(X_train, X_val)
    return train_z.astype(np.float64), val_z.astype(np.float64)


def nearest_indices(
    query_row: np.ndarray,
    context_key: np.ndarray,
    k: int,
    label: str | None = None,
    seed: int = 0,
) -> np.ndarray:
    """The k context rows nearest ``query_row``, exact distance ties broken reproducibly at random.

    TIES ARE NOT BROKEN BY DONOR POSITION, AND THAT IS A CORRECTION. Position is reproducible but it
    is not a property of the key, so a key with a large exactly-tied group hands the choice to the
    roster's ordering. Measured on a degenerate all-zero key over an outcome that happened to run
    with donor index, position tie-breaking scored a training-side sorting rho of -0.6491 from a key
    carrying no information at all. A per-query seeded permutation makes the choice independent of
    the roster while still reproducing exactly.

    This is not hypothetical for these keys: every training donor with no assay has an identical
    key, all components filled at the training mean and every missingness bit set, which is a tied
    group of 132 to 144 donors in each fold.

    THE RETURN IS SORTED BY TRAINING-DONOR POSITION, NOT BY DISTANCE, AND THAT IS LOAD-BEARING.
    Every arm here presents its context in the same canonical order, so row order cannot become a
    second difference between an arm and its control: a nearest-neighbour arm ordered by distance
    against a random arm ordered by index would differ in which donors are in the context AND in
    the order they arrive, and nothing downstream could separate the two.
    """
    d = np.linalg.norm(context_key - query_row[None, :], axis=1)
    if label is None:
        order = np.argsort(d, kind="stable")
    else:
        order = np.lexsort((seeded(f"{label}|tiebreak", seed).permutation(len(d)), d))
    return np.sort(order[:k])


def random_indices(n_context: int, k: int, label: str, seed: int) -> np.ndarray:
    """k context rows drawn without replacement, seeded by the donor's own label.

    Seeded per donor rather than from one stream, for the reason `seeded` records: a shared
    generator would make every donor's draw depend on how many donors preceded it, so adding a fold
    or reordering the query list would move contexts whose data did not change.
    """
    return np.sort(seeded(label, seed).choice(n_context, size=k, replace=False))


def column_spread_by_side(
    ctx_block: np.ndarray,
    qry_block: np.ndarray,
    ctx_cov: np.ndarray,
    qry_cov: np.ndarray,
    serum: dict,
) -> dict:
    """Each key column's held-out spread over its training spread, per platform.

    WHAT THIS CATCHES, AND IT CHANGES WHAT A HUB MEANS. A key column is standardised using constants
    taken from the covered TRAINING donors, so its training side is unit variance by construction
    and its held-out side is whatever the projection produced. When a column's first stage carries
    little, heavy shrinkage sends held-out values toward the training mean and that side's spread
    collapses.

    A column whose held-out sd is a hundredth of its training sd has stopped ordering training
    donors by anything about the query donor: every query sits at nearly the same value there, so
    the column ranks training donors by how close their own value is to the global mean, and every
    query is pulled toward the same central donors. That is a hub, and it is indistinguishable in
    the retrieval diagnostics from a hub caused by mean-filling a sparse key. Reporting the ratio
    beside the sorting rho is what lets a reader tell the two apart.

    A ratio near 1 says the two sides are on one scale. Far below 1 is a collapsed query side; far
    above 1 is a query side wider than the donors the standardisation was fitted on, which is a
    different problem and equally worth seeing.
    """
    out: dict[str, dict] = {}
    ratios: list[float] = []
    for p, (a, b) in enumerate(serum["component_slices"]):
        name = serum["platforms"][p]
        per_column = []
        for c in range(a, b):
            tr = ctx_block[ctx_cov[:, p], c]
            qr = qry_block[qry_cov[:, p], c]
            tr, qr = tr[np.isfinite(tr)], qr[np.isfinite(qr)]
            if tr.size < 2 or qr.size < 2:
                per_column.append(None)
                continue
            sd_tr = float(np.std(tr))
            ratio = None if sd_tr == 0 else round(float(np.std(qr)) / sd_tr, 4)
            per_column.append(ratio)
            if ratio is not None:
                ratios.append(ratio)
        out[name] = {
            "n_train_covered": int(ctx_cov[:, p].sum()),
            "n_query_covered": int(qry_cov[:, p].sum()),
            "heldout_over_training_sd_per_column": per_column,
        }
    finite = [r for r in ratios if r is not None]
    out["_summary"] = {
        "n_columns": len(finite),
        "min_ratio": round(min(finite), 4) if finite else None,
        "max_ratio": round(max(finite), 4) if finite else None,
        "median_ratio": round(float(np.median(finite)), 4) if finite else None,
        "n_columns_below_0p5": int(sum(r < 0.5 for r in finite)),
        "n_columns_above_2": int(sum(r > 2.0 for r in finite)),
    }
    return out


def train_side_sorting_rho(
    context_key: np.ndarray, y_context: np.ndarray, k: int, pseudo_query: np.ndarray,
) -> float | None:
    """The rho at which a key sorts donors by outcome, computed ENTIRELY INSIDE the training split.

    THE CALIBRATION TARGET FOR THE MATCHED CONTROL, and it has to be this rather than the query-side
    rho the report quotes. Tuning a control until its query-side sorting matches would choose a
    hyperparameter using held-out outcomes, which is a selection on the very thing the arm is scored
    against. This is the same quantity computed with training donors standing in for query donors:
    each covered training donor retrieves its k nearest OTHER training donors, and the retrieved
    group's mean outcome is correlated with the donor's own. No held-out donor is touched.
    """
    idx = np.flatnonzero(pseudo_query)
    if idx.size < _MIN_SCORABLE or k >= len(y_context):
        return None
    means = np.empty(idx.size)
    for slot, j in enumerate(idx):
        d = np.linalg.norm(context_key - context_key[j][None, :], axis=1)
        d[j] = np.inf
        order = np.lexsort((seeded(f"train-side|{j}", 0).permutation(len(d)), d))
        means[slot] = float(np.mean(y_context[order[:k]]))
    own = y_context[idx]
    if np.unique(means).size < 2 or np.unique(own).size < 2:
        return None
    return float(stats.spearmanr(means, own).statistic)


def supervised_tissue_columns(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    n_columns: int,
    seed: int,
    inner_folds: int = MATCHED_INNER_FOLDS,
) -> tuple[np.ndarray, np.ndarray]:
    """One ridge prediction of the target per DISJOINT block of the fold's tissue columns.

    THE MATCHED CONTROL'S RAW MATERIAL, and it carries no blood. The arm's key is a supervised
    projection of the ante-mortem panels onto the target, so a control that is merely random cannot
    separate "blood is a good retrieval key" from "a key that sorts donors by outcome is a good
    retrieval key". This gives the second one a body: the same number of coordinates, each a
    supervised projection onto the same target, built from the tissue the model is already fitted on.

    THE BLOCKS ARE STRIDED, NOT CONTIGUOUS. The fold's top-K columns arrive ranked by importance, so
    a contiguous split would hand the first block every strong feature and leave the last with
    noise; the coordinates would then differ in quality by construction rather than by content.

    TRAINING DONORS GET AN INNER OUT-OF-FOLD VALUE. A ridge's in-sample fit of a training donor's own
    outcome is not the same object as its out-of-sample prediction for a held-out donor, and a key
    whose two halves are different objects makes the distance between them meaningless.

    THIS IS A STRONG CONTROL AND THE COMPARISON IS CONSERVATIVE IN A STATED DIRECTION. A
    tissue-derived key is not an arbitrary key: it is built from the information the fit already
    has, so the arm has to beat a control drawn from the model's own material. That is the right
    direction to err, and the unsupervised `tissue` key sits beside it so the pair is readable.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    n_tr = X_train.shape[0]
    alphas = np.logspace(0, 5, 11)
    out_tr = np.empty((n_tr, n_columns), dtype=np.float64)
    out_va = np.empty((X_val.shape[0], n_columns), dtype=np.float64)
    for c in range(n_columns):
        block_tr = X_train[:, c::n_columns].astype(np.float64)
        block_va = X_val[:, c::n_columns].astype(np.float64)
        inner = KFold(n_splits=inner_folds, shuffle=True, random_state=seed + c)
        for fit_idx, held_idx in inner.split(block_tr):
            model = RidgeCV(alphas=alphas).fit(block_tr[fit_idx], y_train[fit_idx])
            out_tr[held_idx, c] = model.predict(block_tr[held_idx])
        out_va[:, c] = RidgeCV(alphas=alphas).fit(block_tr, y_train).predict(block_va)
    return out_tr, out_va


def degrade_to_target_rho(
    raw_train: np.ndarray,
    raw_val: np.ndarray,
    y_train: np.ndarray,
    covered_train: np.ndarray,
    target_rho: float,
    k: int,
    label: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Add noise until the key sorts TRAINING donors at ``target_rho``, and report what was achieved.

    A control matched on the wrong quantity is not the control it claims to be. Retrieval is a
    geometry, so two keys with the same correlation to the outcome but different dimensionality
    retrieve completely differently; the quantity that governs what retrieval can do is how well the
    key sorts donors by outcome, which is what this bisects on.

    The search runs on the training side only and the noise is drawn from a generator seeded by
    ``label``, so the control reproduces and no held-out outcome enters the calibration.
    """
    rng = seeded(label, seed)
    scale = float(np.std(raw_train)) or 1.0
    noise_tr = rng.normal(size=raw_train.shape)
    noise_va = rng.normal(size=raw_val.shape)

    def sorted_at(sd: float) -> tuple[np.ndarray, float | None]:
        key = raw_train + sd * scale * noise_tr
        return key, train_side_sorting_rho(key, y_train, k, covered_train)

    lo, hi = MATCHED_NOISE_BRACKET
    rho_lo, rho_hi = sorted_at(lo)[1], sorted_at(hi)[1]
    best = hi
    for _ in range(MATCHED_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        rho_mid = sorted_at(mid)[1]
        if rho_mid is None:
            break
        best = mid
        # Sorting falls as noise rises, so the target sits above mid when mid is too noisy.
        if rho_mid > target_rho:
            lo = mid
        else:
            hi = mid
    achieved = sorted_at(best)[1]
    diag = {
        "target_train_side_sorting_rho": round(float(target_rho), 4),
        "achieved_train_side_sorting_rho": None if achieved is None else round(achieved, 4),
        "noise_scale_over_key_sd": round(float(best), 4),
        "undegraded_train_side_sorting_rho": None if rho_lo is None else round(rho_lo, 4),
        "fully_degraded_train_side_sorting_rho": None if rho_hi is None else round(rho_hi, 4),
        "bracket_straddles_the_target": bool(
            rho_lo is not None and rho_hi is not None
            and min(rho_lo, rho_hi) <= target_rho <= max(rho_lo, rho_hi)
        ),
    }
    return raw_train + best * scale * noise_tr, raw_val + best * scale * noise_va, diag


def shape_like_signature(
    values: np.ndarray, covered: np.ndarray, serum: dict, bits_from: np.ndarray,
) -> np.ndarray:
    """Lay per-column values into the signature's own block shape, masking and bits included.

    The matched control has to differ from the arm in carrying blood and in nothing else, so it
    takes the arm's dimensionality, its per-platform slice widths, its per-donor coverage pattern
    and its missingness bits verbatim. Anything left to differ would be a second difference.
    """
    out = np.full((values.shape[0], serum["signature"].shape[2]), np.nan, dtype=np.float64)
    col = 0
    for p, (a, b) in enumerate(serum["component_slices"]):
        width = b - a
        out[covered[:, p], a:b] = values[covered[:, p], col:col + width]
        col += width
    if serum["bit_index"]:
        out[:, serum["bit_index"]] = bits_from[:, serum["bit_index"]]
    return out


def standardise_on_covered_training(
    train_block: np.ndarray, val_block: np.ndarray, train_cov: np.ndarray, serum: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Give each platform's components mean 0 and sd 1 over the donors THAT platform covers in training.

    The same standardisation the signature files carry, applied to the matched control so the two
    keys are commensurable: an absent component is filled with the training mean, which is zero only
    because of this, and a Euclidean distance weights coordinates equally only because each has unit
    training variance.
    """
    tr, va = train_block.copy(), val_block.copy()
    for p, (a, b) in enumerate(serum["component_slices"]):
        rows = train_cov[:, p]
        if rows.sum() < 2:
            continue
        mu = np.nanmean(tr[rows, a:b], axis=0)
        sd = np.nanstd(tr[rows, a:b], axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        tr[:, a:b] = (tr[:, a:b] - mu) / sd
        va[:, a:b] = (va[:, a:b] - mu) / sd
    return tr, va


def build_contexts(
    retrieval_key: str,
    query_ids: list[str],
    retrieve_for: np.ndarray,
    context_key: np.ndarray | None,
    query_key: np.ndarray | None,
    n_context: int,
    k: int,
    fold_idx: int,
    seed: int,
) -> list[np.ndarray | None]:
    """One context per query donor: an array of context-row indices, or None for the full context.

    None means "every training donor", which is the deployed behaviour and the fallback for a donor
    the key does not populate. Returning None rather than ``arange(n_context)`` is what lets the
    caller answer all of those donors in one forward pass, and it keeps the design visibly nested.

    ``retrieve_for`` is passed in rather than derived here because every arm must retrieve for the
    same NUMBER of donors: a control that retrieved for a different count would differ from the arm
    in two variables at once, the key and who got a neighbourhood.
    """
    if retrieval_key == "none":
        return [None] * len(query_ids)
    if k >= n_context:
        raise ValueError(
            f"--context-k {k} is not smaller than the {n_context} training donors of fold "
            f"{fold_idx}, so every retrieved context would be the full context and the arm would "
            "reproduce the full-context reference exactly. Choose k below the fold's training size."
        )
    out: list[np.ndarray | None] = []
    for j, donor in enumerate(query_ids):
        if not retrieve_for[j]:
            out.append(None)
        elif retrieval_key == "random":
            out.append(random_indices(
                n_context, k, f"random-context|fold{fold_idx}|{donor}", seed,
            ))
        else:
            out.append(nearest_indices(
                query_key[j], context_key, k, f"retrieval|fold{fold_idx}|{donor}", seed,
            ))
    return out


def contexts_are_training_only(
    contexts: list[np.ndarray | None],
    train_ids: list[str],
    val_ids: list[str],
) -> dict:
    """Raise unless every context donor is a TRAINING donor of this fold, and report what was checked.

    Asserted at the donor-id level rather than trusted from the indexing, because the failure this
    guards against is an index array built against the wrong roster, which no shape check would
    catch: a context of held-out donors has the right length, the right dtype and the right range.
    Also checks the two rosters are disjoint to begin with, since a query donor sitting in its own
    training split would leak whatever the context selection did or did not do.
    """
    val_set = set(val_ids)
    overlap = val_set & set(train_ids)
    if overlap:
        raise ValueError(
            f"{len(overlap)} donor(s) are in this fold's training AND validation rosters, e.g. "
            f"{sorted(overlap)[:5]}. Every context donor would then be a held-out donor for someone."
        )
    n_train = len(train_ids)
    used: set[str] = set()
    for j, c in enumerate(contexts):
        if c is None:
            continue
        idx = np.asarray(c)
        if idx.min() < 0 or idx.max() >= n_train:
            raise ValueError(
                f"query donor {val_ids[j]} has a context index outside [0, {n_train}), so it does "
                "not name a training donor of this fold."
            )
        if np.unique(idx).size != idx.size:
            raise ValueError(
                f"query donor {val_ids[j]} has a repeated context donor; a duplicated row would "
                "weight one training donor twice inside the in-context fit."
            )
        used.update(train_ids[i] for i in idx)
    leaked = used & val_set
    if leaked:
        raise ValueError(
            f"{len(leaked)} held-out donor(s) appear in a retrieved context, e.g. "
            f"{sorted(leaked)[:5]}. The context must be training donors of this fold."
        )
    return {
        "n_context_donors_used": len(used),
        "n_train": n_train,
        "n_query_retrieved": int(sum(c is not None for c in contexts)),
        "n_query_full_context": int(sum(c is None for c in contexts)),
        "held_out_donors_in_any_context": 0,
    }


def context_overlap(
    contexts: list[np.ndarray | None], reference: list[np.ndarray | None],
) -> float | None:
    """Mean Jaccard overlap between an arm's contexts and the ante-mortem arm's, over donors both retrieve for.

    THIS IS THE TREATMENT-TOOK CHECK FOR A RETRIEVAL CONTROL. A shuffled control reports the
    fraction of rows that moved; a retrieval control has no rows to move, and the thing that could
    silently fail is the control returning the same neighbours as the arm it controls. An overlap of
    1.0 is an identity control dressed as one, which is worse than no control.
    """
    vals = []
    for a, b in zip(contexts, reference):
        if a is None or b is None:
            continue
        sa, sb = set(a.tolist()), set(b.tolist())
        vals.append(len(sa & sb) / len(sa | sb))
    return round(float(np.mean(vals)), 4) if vals else None


def expected_random_overlap(n_context: int, k: int) -> float:
    """Jaccard two independent uniform k-subsets of ``n_context`` are expected to reach.

    The reference the observed overlap is read against. Two random k-subsets share k^2/n elements in
    expectation, so their Jaccard is about (k^2/n) / (2k - k^2/n). A control landing far ABOVE this
    is retrieving something the arm also retrieves; landing at it is what a random key should do.
    """
    shared = k * k / n_context
    return round(float(shared / (2 * k - shared)), 4)


def context_target_diagnostic(
    contexts: list[np.ndarray | None], y_context: np.ndarray, y_query: np.ndarray,
) -> dict:
    """What the key retrieved, measured on the outcome and costing no forward pass.

    TWO QUESTIONS, AND THE SECOND IS THE ONE THAT KEEPS A NULL ARM READABLE. The first is whether
    the retrieved context's mean target tracks the query donor's own: if the key selects training
    donors whose outcomes resemble the query donor's, a nearest-neighbour average over them already
    predicts, and a key that selects at random sits at zero by construction.

    The second is whether the key retrieved ANYTHING AT ALL. A retrieval that returns neighbours
    whose outcome distribution is indistinguishable from the whole training set has not narrowed
    the comparison group, and an arm that then shows no gain is a statement about the key rather
    than about the seam. Two statistics say it. `context_target_variance_ratio` is the mean outcome
    variance inside a retrieved context over the outcome variance of the whole training split, which
    a random key leaves at about one. `sd_of_context_means_ratio` reads the same thing from the
    other side: the spread of the context means against the spread a simple random sample of the
    same size would give, which is sd(y) x sqrt((n - k) / (k (n - 1))). Above one means the key
    sorted the training donors by outcome; at one it did not.

    Reported over the donors the arm actually retrieves for, since a donor on the full context has
    the same context as everyone else and contributes no variation.
    """
    sel = [(np.mean(y_context[c]), np.var(y_context[c]), len(c), y_query[j])
           for j, c in enumerate(contexts) if c is not None]
    empty = {
        "n": len(sel), "spearman_context_mean_y_vs_query_y": None,
        "context_target_variance_ratio": None, "sd_of_context_means": None,
        "sd_of_context_means_if_random": None, "sd_of_context_means_ratio": None,
    }
    if len(sel) < _MIN_SCORABLE:
        return empty
    ctx_mean = np.array([a for a, _, _, _ in sel])
    ctx_var = np.array([v for _, v, _, _ in sel])
    q = np.array([b for _, _, _, b in sel])
    n, k = len(y_context), int(sel[0][2])
    full_var = float(np.var(y_context))
    sd_random = (
        float(np.sqrt(full_var * (n - k) / (k * (n - 1)))) if 0 < k < n and n > 1 else None
    )
    sd_observed = float(np.std(ctx_mean))
    out = {
        "n": len(sel),
        "context_k": k,
        "spearman_context_mean_y_vs_query_y": None,
        "mean_context_target_variance": round(float(np.mean(ctx_var)), 4),
        "full_train_target_variance": round(full_var, 4),
        "context_target_variance_ratio": (
            round(float(np.mean(ctx_var)) / full_var, 4) if full_var > 0 else None
        ),
        "sd_of_context_means": round(sd_observed, 4),
        "sd_of_context_means_if_random": (
            None if sd_random is None else round(sd_random, 4)
        ),
        "sd_of_context_means_ratio": (
            None if not sd_random else round(sd_observed / sd_random, 4)
        ),
    }
    if np.unique(ctx_mean).size >= 2 and np.unique(q).size >= 2:
        out["spearman_context_mean_y_vs_query_y"] = round(
            float(stats.spearmanr(ctx_mean, q).statistic), 4,
        )
    return out


def context_groups(contexts: list[np.ndarray | None]) -> dict:
    """Group query positions by the context they share, so one forward pass answers all of them.

    TabPFN's prediction for a query row does not depend on which other query rows share the pass,
    measured at max absolute difference 0.0 over the deployed fold-0 design (412 context donors,
    2000 columns, one query against all 104). So this is a grouping and not an approximation. Every
    donor with no retrieval key shares the full context, which is where nearly all of the saving is:
    170 of 516 donors carry no assay at all.
    """
    groups: dict = {}
    for j, c in enumerate(contexts):
        key = None if c is None else tuple(int(i) for i in c)
        groups.setdefault(key, []).append(j)
    return groups


def predict_per_context(
    X_context: np.ndarray,
    y_context: np.ndarray,
    X_query: np.ndarray,
    contexts: list[np.ndarray | None],
    fit_predict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit and predict once per DISTINCT context, assembling the per-donor prediction.

    ``fit_predict(X_ctx, y_ctx, X_qry) -> (mean, sigma)`` is injected so the grouping can be tested
    without a TabPFN forward pass, and so the arm's cost is visible: the returned diagnostics carry
    the number of calls, which is what the run is priced in.
    """
    n = X_query.shape[0]
    mean = np.full(n, np.nan, dtype=np.float64)
    sigma = np.full(n, np.nan, dtype=np.float64)
    out_dtype = None
    groups = context_groups(contexts)
    for ctx, positions in groups.items():
        rows = np.array(positions)
        if ctx is None:
            m, s = fit_predict(X_context, y_context, X_query[rows])
        else:
            take = np.array(ctx)
            m, s = fit_predict(X_context[take], y_context[take], X_query[rows])
        out_dtype = np.asarray(m).dtype if out_dtype is None else out_dtype
        mean[rows], sigma[rows] = np.asarray(m, dtype=np.float64), np.asarray(s, dtype=np.float64)
    if not np.isfinite(mean).all():
        raise RuntimeError(
            f"{int((~np.isfinite(mean)).sum())} of {n} query donors were never predicted; the "
            "context grouping did not cover every donor."
        )
    # Restored to whatever the predictor returned. The float64 buffer exists only to carry the
    # not-yet-predicted sentinel, and letting it change the stored dtype would move `mean_sigma`
    # in its fourth decimal through a summation in a different precision, which is a reassociation
    # dressed as a refactor.
    mean = mean.astype(out_dtype, copy=False)
    sigma = sigma.astype(out_dtype, copy=False)
    sizes = [len(v) for v in groups.values()]
    return mean, sigma, {
        "n_tabpfn_calls": len(groups),
        "n_distinct_contexts": len(groups),
        "largest_group": int(max(sizes)),
        "n_singleton_groups": int(sum(1 for s in sizes if s == 1)),
    }


def build_retrieval(
    args,
    fold_idx: int,
    train_ids: list[str],
    val_ids: list[str],
    train_block: np.ndarray,
    val_block: np.ndarray,
    train_has: np.ndarray,
    val_has: np.ndarray,
    train_cov: np.ndarray,
    val_cov: np.ndarray,
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    serum: dict,
) -> dict:
    """One context per query donor for the requested key, with everything needed to read it.

    THE ANTE-MORTEM CONTEXTS ARE ALWAYS BUILT, whichever arm is running, because they are the
    reference every control's overlap is measured against. Building them costs a 346-by-412 distance
    matrix and no forward pass, and without them a control could return the arm's own neighbours and
    report itself as a control.

    EVERY ARM RETRIEVES FOR THE SAME NUMBER OF DONORS. `retrieve_for` is the union coverage mask for
    three of the four keys; the scrambled key uses the permuted mask, which is a different set of
    donors of the same size, because moving WHICH donors carry an assay is the whole manipulation.
    """
    n_val, n_ctx = len(val_ids), len(train_ids)
    key = args.retrieval_key
    if key == "none":
        return {
            "contexts": [None] * n_val,
            "diagnostics": {"retrieval_key": "none", "context_k": None},
        }

    k = int(args.context_k)
    ctx_key_am = antemortem_key(train_block)
    qry_key_am = antemortem_key(val_block)
    reference = build_contexts(
        "antemortem", val_ids, val_has, ctx_key_am, qry_key_am, n_ctx, k, fold_idx, args.seed,
    )

    diag: dict = {"retrieval_key": key, "context_k": k}
    # The blocks the running arm's key was built from, so its per-column spread can be read. A key
    # with no block behind it, which is what `random` is, reports none rather than a fabricated one.
    spread: tuple | None = None
    if key == "antemortem":
        contexts = reference
        retrieve_for = val_has
        spread = (train_block, val_block, train_cov, val_cov)
    elif key == "random":
        contexts = build_contexts(
            "random", val_ids, val_has, None, None, n_ctx, k, fold_idx, args.seed,
        )
        retrieve_for = val_has
    elif key == "tissue":
        ctx_key_t, qry_key_t = tissue_key(X_train, X_val)
        contexts = build_contexts(
            "tissue", val_ids, val_has, ctx_key_t, qry_key_t, n_ctx, k, fold_idx, args.seed,
        )
        retrieve_for = val_has
        # The tissue key has no platform grouping, so its columns are summarised as one block.
        ratios = np.std(qry_key_t, axis=0) / np.where(
            np.std(ctx_key_t, axis=0) > 0, np.std(ctx_key_t, axis=0), np.nan)
        ratios = ratios[np.isfinite(ratios)]
        diag["key_column_spread"] = {"_summary": {
            "n_columns": int(ratios.size),
            "min_ratio": round(float(ratios.min()), 4) if ratios.size else None,
            "max_ratio": round(float(ratios.max()), 4) if ratios.size else None,
            "median_ratio": round(float(np.median(ratios)), 4) if ratios.size else None,
            "n_columns_below_0p5": int((ratios < 0.5).sum()),
            "n_columns_above_2": int((ratios > 2.0).sum()),
        }}
    elif key == "supervised-matched":
        # THE ARM'S KEY IS A SUPERVISED PROJECTION ONTO THE TARGET, so a random control cannot
        # separate "blood is a good retrieval key" from "a key that sorts donors by outcome is a
        # good retrieval key". This is the second one with no blood in it, matched on the quantity
        # that governs retrieval: how well the key sorts donors by outcome. It is calibrated on the
        # TRAINING side, because tuning it until its query-side sorting matched would choose a
        # hyperparameter using the outcomes the arm is scored against.
        target_rho = train_side_sorting_rho(ctx_key_am, y_train, k, train_has)
        if target_rho is None:
            raise ValueError(
                f"fold {fold_idx}: the arm's key has no estimable training-side sorting rho, so "
                "there is nothing for the matched control to be matched to."
            )
        n_components = sum(b - a for a, b in serum["component_slices"])
        raw_tr, raw_va = supervised_tissue_columns(
            X_train, X_val, y_train, n_components, args.seed,
        )
        raw_tr, raw_va, diag["matched_calibration"] = degrade_to_target_rho(
            raw_tr, raw_va, y_train, train_has, target_rho, k,
            f"supervised-matched|fold{fold_idx}", args.seed,
        )
        ctx_block = shape_like_signature(raw_tr, train_cov, serum, train_block)
        qry_block = shape_like_signature(raw_va, val_cov, serum, val_block)
        ctx_block, qry_block = standardise_on_covered_training(
            ctx_block, qry_block, train_cov, serum,
        )
        contexts = build_contexts(
            "antemortem", val_ids, val_has, antemortem_key(ctx_block), antemortem_key(qry_block),
            n_ctx, k, fold_idx, args.seed,
        )
        retrieve_for = val_has
        spread = (ctx_block, qry_block, train_cov, val_cov)
        diag["matched_control_note"] = (
            "a tissue-derived key is not an arbitrary key: it is built from the information the fit "
            "already has, so the arm must beat a control drawn from the model's own material and "
            "the comparison is conservative in that direction; the unsupervised tissue key sits "
            "beside it so the pair is readable"
        )
    elif key == "antemortem-scrambled":
        # Context and query are permuted separately, as the design-block scramble is, so that no
        # held-out donor's key can be moved into the pool the context is retrieved from.
        s_ctx_block, s_train_has, ctx_perm, moved_ctx = scramble_coverage_block(
            train_block, train_has, f"scramble-key|fold{fold_idx}|context", args.seed,
        )
        s_qry_block, s_val_has, qry_perm, moved_qry = scramble_coverage_block(
            val_block, val_has, f"scramble-key|fold{fold_idx}|query", args.seed,
        )
        contexts = build_contexts(
            "antemortem", val_ids, s_val_has, antemortem_key(s_ctx_block),
            antemortem_key(s_qry_block), n_ctx, k, fold_idx, args.seed,
        )
        retrieve_for = s_val_has
        spread = (s_ctx_block, s_qry_block, train_cov[ctx_perm], val_cov[qry_perm])
        diag["key_frac_rows_moved"] = {
            "context": round(moved_ctx, 4), "query": round(moved_qry, 4),
        }
        diag["key_coverage_target_gap_sd"] = {
            "context": per_platform_gaps(train_cov, y_train, serum["platforms"]),
            "query": per_platform_gaps(val_cov, y_val, serum["platforms"]),
        }
        diag["key_coverage_target_gap_sd_after"] = {
            "context": per_platform_gaps(train_cov[ctx_perm], y_train, serum["platforms"]),
            "query": per_platform_gaps(val_cov[qry_perm], y_val, serum["platforms"]),
        }
    else:
        raise ValueError(f"unknown --retrieval-key {key!r}; choose from {RETRIEVAL_KEYS}")

    if spread is not None:
        diag["key_column_spread"] = column_spread_by_side(*spread, serum)
    diag.setdefault("key_column_spread", None)
    diag.update(contexts_are_training_only(contexts, train_ids, val_ids))
    diag["n_query_with_assay"] = int(val_has.sum())
    diag["mean_jaccard_vs_antemortem_context"] = context_overlap(contexts, reference)
    diag["expected_jaccard_if_independent"] = expected_random_overlap(n_ctx, k)
    diag["context_target"] = context_target_diagnostic(contexts, y_train, y_val)
    diag["context_target_antemortem_reference"] = context_target_diagnostic(
        reference, y_train, y_val,
    )
    if int(retrieve_for.sum()) != int(val_has.sum()):
        raise ValueError(
            f"fold {fold_idx}: the {key!r} arm retrieves for {int(retrieve_for.sum())} query donors "
            f"where the ante-mortem arm retrieves for {int(val_has.sum())}. Two arms that give a "
            "neighbourhood to different numbers of donors differ in more than the key."
        )
    return {"contexts": contexts, "diagnostics": diag}


def fuse(X_tissue: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Concatenate the tissue and serum blocks into the fitted design."""
    if X_tissue.shape[0] != block.shape[0]:
        raise ValueError(
            f"tissue block has {X_tissue.shape[0]} rows and serum block has {block.shape[0]}; "
            "the two are gathered from the same donor list and must agree."
        )
    return np.hstack([X_tissue.astype(np.float32), block.astype(np.float32)])


# A subset below this many donors, or carrying fewer than this many distinct target values, has no
# estimable rank correlation. Such a subset is reported with null scores rather than with a NaN,
# which json writes as the bare token `NaN` that a strict reader rejects.
_MIN_SCORABLE = 3


def _scorable(y_true: np.ndarray) -> bool:
    return len(y_true) >= _MIN_SCORABLE and np.unique(y_true).size >= _MIN_SCORABLE


def _scores(y_true: np.ndarray, pred: np.ndarray) -> dict:
    if not _scorable(y_true):
        return {"n": int(len(y_true)), "spearman": None, "r2": None}
    return {
        "n": int(len(y_true)),
        "spearman": round(float(stats.spearmanr(pred, y_true).statistic), 4),
        "r2": round(float(r2_score(y_true, pred)), 4),
    }


def donor_subsets(val_has: np.ndarray) -> dict[str, np.ndarray]:
    """The three donor sets every score is reported over.

    `covered_donors` are the held-out donors the signature actually populates, which is 253 under
    the metabolome-only file and 346 under the five-platform one. They are named for coverage rather
    than for serum because the mask changed meaning when the signature widened, and a key that keeps
    its name while changing what it counts is how a number gets read against the wrong denominator.

    `covered_donors` alone would judge the fusion only where the columns are populated, and
    `all_donors` alone would hide which part of the cohort the movement came from. `uncovered_donors`
    is the one that is easy to leave out and is not a control for the other two: a donor carrying no
    assay still sits in a design whose context columns changed, so their predictions move as well.
    """
    return {
        "all_donors": np.ones_like(val_has, dtype=bool),
        "covered_donors": val_has,
        "uncovered_donors": ~val_has,
    }


def paired_difference(
    y_true: np.ndarray,
    pred_fused: np.ndarray,
    pred_base: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    """Bootstrap the DIFFERENCE between two predictions of the same donors on the same target.

    Both arms are scored on one resample of donors per draw, so the target's own sampling variance
    is common to the two and cancels in the difference. Comparing two independently drawn intervals
    instead would answer a question nobody asked: the arms are paired by construction, since the
    fused design is the deployed design plus eight columns over the same donors.
    """
    n = len(y_true)
    if not _scorable(y_true):
        return {
            "n": int(n), "d_spearman": None, "d_spearman_ci95": None,
            "d_r2": None, "d_r2_ci95": None,
            "n_boot_requested": int(n_boot), "n_boot_used": 0,
        }
    rng = np.random.default_rng(seed)
    d_rho, d_r2 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if np.unique(yb).size < 3:
            continue
        rho_f = stats.spearmanr(pred_fused[idx], yb).statistic
        rho_b = stats.spearmanr(pred_base[idx], yb).statistic
        if not (np.isfinite(rho_f) and np.isfinite(rho_b)):
            continue
        d_rho.append(float(rho_f - rho_b))
        d_r2.append(float(r2_score(yb, pred_fused[idx]) - r2_score(yb, pred_base[idx])))
    d_rho_arr, d_r2_arr = np.array(d_rho), np.array(d_r2)
    point_rho = (
        float(stats.spearmanr(pred_fused, y_true).statistic)
        - float(stats.spearmanr(pred_base, y_true).statistic)
    )
    point_r2 = float(r2_score(y_true, pred_fused)) - float(r2_score(y_true, pred_base))
    return {
        "n": int(n),
        "d_spearman": round(point_rho, 4),
        "d_spearman_ci95": _ci95(d_rho_arr),
        "d_r2": round(point_r2, 4),
        "d_r2_ci95": _ci95(d_r2_arr),
        "n_boot_requested": int(n_boot),
        "n_boot_used": int(len(d_rho_arr)),
    }


def _ci95(draws: np.ndarray) -> list[float] | None:
    """The percentile interval, or None when no draw survived the degeneracy guard.

    A subgroup small enough that every resample carries fewer than three distinct target values has
    no estimable interval. Returning None says so; taking a percentile of an empty array raises
    after the fit has already been paid for, and returning a zero-width interval would report a
    certainty the resamples never supported.
    """
    if draws.size == 0:
        return None
    return [
        round(float(np.percentile(draws, 2.5)), 4),
        round(float(np.percentile(draws, 97.5)), 4),
    ]


def process_fold(
    fold_idx: int,
    fold_split: dict,
    features: dict,
    targets: dict[str, float],
    serum: dict,
    args,
    device: str,
    out_dir: Path,
) -> dict:
    """Fit the fused base for one fold and write the `compute_outer` npz.

    Mirrors `scripts/resdec_mhe/tabpfn/compute_outer.py::process_outer_fold`, including its
    raise-on-dropped-val-subject guard, and appends the serum block to both the context and the
    query design.
    """
    n_val_raw = len(fold_split["val"])
    train_ids, dropped_train_no_feat, dropped_train_no_tgt = filter_usable_subjects(
        fold_split["train"], features, targets,
    )
    val_ids, dropped_val_no_feat, dropped_val_no_tgt = filter_usable_subjects(
        fold_split["val"], features, targets,
    )
    logger.info(
        "fold %d: train usable=%d/%d (no_features=%d, no_target=%d) | val usable=%d/%d "
        "(no_features=%d, no_target=%d)",
        fold_idx, len(train_ids), len(fold_split["train"]),
        dropped_train_no_feat, dropped_train_no_tgt,
        len(val_ids), n_val_raw, dropped_val_no_feat, dropped_val_no_tgt,
    )
    # Same guard as the deployed producer: the per-fold R2 denominator is len(val_ids), and a
    # silently reduced val set changes what the reported number is over.
    if len(val_ids) != n_val_raw:
        raise ValueError(
            f"fold {fold_idx}: {n_val_raw - len(val_ids)} of {n_val_raw} val subjects dropped "
            f"(no_features={dropped_val_no_feat}, no_target={dropped_val_no_tgt}); the per-fold R2 "
            "would be over a reduced val set. Restore the missing subjects before reporting."
        )

    X_train_full = np.stack([features[s] for s in train_ids]).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_filename(Path(args.top_k_dir), args.top_k, fold_idx, args.feature_set),
        X_train_full.shape[1], args.feature_set,
    )
    X_train = X_train_full[:, top_k]
    X_val = np.stack([features[s] for s in val_ids])[:, top_k].astype(np.float32)
    y_train = np.array([targets[s] for s in train_ids], dtype=np.float32)
    y_val = np.array([targets[s] for s in val_ids], dtype=np.float32)

    if args.zscore:
        # Tissue only. The serum block already carries a per-fold training-only standardisation from
        # its producer, and re-fitting a scaler over a column that is NaN for half the donors would
        # need a different estimator than the deployed one.
        X_train, X_val = apply_zscore_train_only(X_train, X_val)

    train_block, train_has = serum_block(train_ids, serum, fold_idx)
    val_block, val_has = serum_block(val_ids, serum, fold_idx)
    train_cov = platform_mask(train_ids, serum, fold_idx)
    val_cov = platform_mask(val_ids, serum, fold_idx)
    # Read before any control touches the block: the shuffle preserves each platform's marginals so
    # it would still pass, but the coverage scramble moves rows across the covered boundary and the
    # statistic would then be over a different set of donors than the one it certifies.
    standardisation = assert_signature_is_train_standardised(train_block, train_cov, serum)
    moved: dict[str, dict[str, float]] = {"context": {}, "query": {}}
    if args.shuffle_serum:
        # Context and query are permuted SEPARATELY. A permutation across the two would move a
        # held-out donor's row into the fitting context, which changes what the context contains
        # rather than only which donor each row belongs to.
        train_block, moved["context"] = shuffle_signature_block(
            train_block, train_cov, serum,
            f"shuffle-serum|fold{fold_idx}|context", args.seed,
        )
        val_block, moved["query"] = shuffle_signature_block(
            val_block, val_cov, serum,
            f"shuffle-serum|fold{fold_idx}|query", args.seed,
        )
        logger.info(
            "fold %d: SHUFFLED control, rows moved per platform context %s, query %s",
            fold_idx,
            {k: round(v, 3) for k, v in moved["context"].items()},
            {k: round(v, 3) for k, v in moved["query"].items()},
        )
    gap_before = {
        "context": per_platform_gaps(train_cov, y_train, serum["platforms"]),
        "query": per_platform_gaps(val_cov, y_val, serum["platforms"]),
    }
    gap_after = {k: dict(v) for k, v in gap_before.items()}
    if args.scramble_coverage:
        # Context and query are permuted separately for the same reason the content shuffle is:
        # a permutation across the two would move a held-out donor's row into the fitting context.
        train_block, train_has, ctx_perm, moved["context"]["all_donors"] = (
            scramble_coverage_block(
                train_block, train_has, f"scramble-coverage|fold{fold_idx}|context", args.seed,
            )
        )
        val_block, val_has, qry_perm, moved["query"]["all_donors"] = scramble_coverage_block(
            val_block, val_has, f"scramble-coverage|fold{fold_idx}|query", args.seed,
        )
        # The permutation moves whole rows, so every platform's coverage mask moves with it.
        train_cov, val_cov = train_cov[ctx_perm], val_cov[qry_perm]
        gap_after = {
            "context": per_platform_gaps(train_cov, y_train, serum["platforms"]),
            "query": per_platform_gaps(val_cov, y_val, serum["platforms"]),
        }
        logger.info(
            "fold %d: COVERAGE-SCRAMBLED control, rows moved context %.3f query %.3f; "
            "query coverage-to-target gap in sd before %s after %s",
            fold_idx, moved["context"]["all_donors"], moved["query"]["all_donors"],
            gap_before["query"], gap_after["query"],
        )
    if args.signature_as_key_only:
        # The signature reaches the fit only through the choice of context. Keeping the 45 columns
        # in the design as well would carry the design-width movement into every retrieval arm and
        # leave the contrast against the deployed base unattributable, which is the confound the
        # scrambled and shuffled arms were built to expose in the first place.
        X_train_f, X_val_f = X_train.astype(np.float32), X_val.astype(np.float32)
    else:
        X_train_f = fuse(X_train, train_block)
        X_val_f = fuse(X_val, val_block)
    logger.info(
        "fold %d: design %s (tissue %d + serum %d), context donors with serum %d/%d, "
        "query donors with serum %d/%d",
        fold_idx, X_train_f.shape, X_train.shape[1],
        0 if args.signature_as_key_only else train_block.shape[1],
        int(train_has.sum()), len(train_ids), int(val_has.sum()), len(val_ids),
    )

    retrieval = build_retrieval(
        args=args, fold_idx=fold_idx, train_ids=train_ids, val_ids=val_ids,
        train_block=train_block, val_block=val_block,
        train_has=train_has, val_has=val_has,
        train_cov=train_cov, val_cov=val_cov,
        X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val, serum=serum,
    )

    def fit_predict(X_ctx, y_ctx, X_qry):
        reg = build_regressor(
            device=device, seed=args.seed,
            ignore_pretraining_limits=args.ignore_pretraining_limits,
            model_version=args.model_version,
        )
        reg.fit(X_ctx, y_ctx)
        return predict_with_sigma(reg, X_qry)

    mean, sigma, call_stats = predict_per_context(
        X_train_f, y_train, X_val_f, retrieval["contexts"], fit_predict,
    )

    out_path = outer_output_filename(out_dir, fold_idx, args.feature_set)
    np.savez(
        out_path,
        val_subject_ids=np.array(val_ids, dtype=object),
        y_true=y_val,
        y_tabpfn=mean.astype(np.float32),
        sigma_tabpfn=sigma.astype(np.float32),
        train_n=len(train_ids),
    )

    row = {
        "fold": fold_idx,
        "n_train": len(train_ids), "n_train_with_serum": int(train_has.sum()),
        "n_val": len(val_ids), "n_val_with_serum": int(val_has.sum()),
        "n_features": int(X_train_f.shape[1]),
        "n_tissue_features": int(X_train.shape[1]),
        "n_serum_features": (
            0 if args.signature_as_key_only else int(train_block.shape[1])
        ),
        "mean_sigma": round(float(sigma.mean()), 4),
        "shuffle_serum": bool(args.shuffle_serum),
        "scramble_coverage": bool(args.scramble_coverage),
        "signature_as_key_only": bool(args.signature_as_key_only),
        "retrieval": {**retrieval["diagnostics"], **call_stats},
        "signature_train_standardisation": standardisation,
        "coverage_target_gap_sd": gap_before,
        "coverage_target_gap_sd_after": gap_after,
        "context_frac_rows_moved": {k: round(v, 4) for k, v in moved["context"].items()},
        "query_frac_rows_moved": {k: round(v, 4) for k, v in moved["query"].items()},
        "n_train_by_platform": dict(zip(
            serum["platforms"], train_cov.sum(0).astype(int).tolist(),
        )),
        "n_val_by_platform": dict(zip(
            serum["platforms"], val_cov.sum(0).astype(int).tolist(),
        )),
        "path": str(out_path),
    }
    for name, sel in donor_subsets(val_has).items():
        row[f"fused_{name}"] = _scores(y_val[sel], mean[sel])
    logger.info(
        "fold %d: fused Spearman %+.4f, R2 %+.4f on n=%d (wrote %s)",
        fold_idx, row["fused_all_donors"]["spearman"], row["fused_all_donors"]["r2"],
        len(val_ids), out_path,
    )
    if args.retrieval_key != "none":
        d = row["retrieval"]
        logger.info(
            "fold %d: key %s k=%d, %d of %d query donors retrieved, %d TabPFN calls; mean Jaccard "
            "against the ante-mortem context %s where independent draws give %s; context mean y "
            "against query y rho %s (ante-mortem reference %s)",
            fold_idx, d["retrieval_key"], d["context_k"], d["n_query_retrieved"], len(val_ids),
            d["n_tabpfn_calls"], d["mean_jaccard_vs_antemortem_context"],
            d["expected_jaccard_if_independent"],
            d["context_target"]["spearman_context_mean_y_vs_query_y"],
            d["context_target_antemortem_reference"]["spearman_context_mean_y_vs_query_y"],
        )

    compare_dir = Path(args.compare_base_dir) if args.compare_base_dir else None
    if compare_dir is not None:
        row["comparison"] = compare_to_deployed(
            fold_idx=fold_idx, compare_dir=compare_dir, val_ids=val_ids, y_val=y_val,
            pred_fused=mean, val_has=val_has, args=args,
        )
    return row


def compare_to_deployed(
    fold_idx: int,
    compare_dir: Path,
    val_ids: list[str],
    y_val: np.ndarray,
    pred_fused: np.ndarray,
    val_has: np.ndarray,
    args,
) -> dict:
    """Score the fused base against the deployed tissue-only base on the SAME donors and target.

    The deployed prediction is gathered by donor id rather than by position, and its stored `y_true`
    is checked against this run's target before anything is differenced. Two arms scored against two
    different target vectors would produce a difference that is partly a relabelling.
    """
    path = outer_output_filename(compare_dir, fold_idx, args.feature_set)
    if not path.is_file():
        raise FileNotFoundError(
            f"deployed base for fold {fold_idx} not found at {path}. Pass --compare-base-dir "
            "pointing at the directory holding the deployed tabpfn_outer_fold*.npz, or pass "
            "--no-compare to skip the paired comparison."
        )
    d = np.load(path, allow_pickle=True)
    pos = {str(s): i for i, s in enumerate(d["val_subject_ids"])}
    missing = [s for s in val_ids if s not in pos]
    if missing:
        raise KeyError(
            f"fold {fold_idx}: {len(missing)} donor(s) scored here are absent from the deployed "
            f"base at {path}, e.g. {missing[:5]}. The comparison must be over the same donors."
        )
    take = np.array([pos[s] for s in val_ids])
    pred_base = np.asarray(d["y_tabpfn"])[take].astype(np.float64)
    y_base = np.asarray(d["y_true"])[take].astype(np.float64)
    if not np.allclose(y_base, y_val.astype(np.float64), rtol=0, atol=1e-5):
        worst = int(np.argmax(np.abs(y_base - y_val)))
        raise ValueError(
            f"fold {fold_idx}: the deployed base at {path} stores a different target than this run "
            f"for donor {val_ids[worst]} ({y_base[worst]:.6f} against {y_val[worst]:.6f}). The "
            "paired difference would be partly a relabelling; reconcile the targets first."
        )
    y = y_val.astype(np.float64)
    pred_f = pred_fused.astype(np.float64)
    out = {"deployed_base_path": str(path)}
    for name, sel in donor_subsets(val_has).items():
        out[f"deployed_{name}"] = _scores(y[sel], pred_base[sel])
        out[f"paired_{name}"] = paired_difference(
            y[sel], pred_f[sel], pred_base[sel], args.n_boot, args.seed,
        )
    return out


def _refuse_foreign_overwrite(report: Path, serum_npz: str, force: bool) -> None:
    """Refuse to overwrite an arm that was built from a DIFFERENT signature file.

    The arms are only comparable because they share everything but one block, and the destination
    trees are what keeps them apart. A rerun pointed at a wider signature but left on the previous
    arm's default paths would overwrite the very predictions the new numbers are read against, and
    nothing downstream could tell, since both trees carry the same schema.
    """
    if force or not report.is_file():
        return
    try:
        previous = json.loads(report.read_text()).get("serum_npz")
    except (json.JSONDecodeError, OSError):
        return
    if previous and str(previous) != str(serum_npz):
        raise SystemExit(
            f"{report} was built from {previous} but this run uses {serum_npz}. Writing here would "
            "overwrite an arm that other results are compared against. Pass --out-dir and --report "
            "for the new signature, or --force-overwrite if replacing it is the intent."
        )


def describe_device(device: str) -> dict:
    """Identify the card this process can actually see, from inside the process.

    A launch line that sets CUDA_VISIBLE_DEVICES is a statement of intent; the UUID read back
    through torch is the fact. Under that variable the visible card is always index 0 inside the
    process, so the index proves nothing and the UUID is what a caller can check against
    `nvidia-smi --query-gpu=index,uuid`. Recorded in the report because which card a run used is
    part of what the numbers are true of: this host's two cards are shared, and a run that
    silently fell back onto the busy one would be both a wrong number and someone else's evicted job.
    """
    if not str(device).startswith("cuda"):
        return {"device": str(device)}
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            f"--device {device} was requested but torch sees no CUDA device. Check "
            "CUDA_VISIBLE_DEVICES rather than letting the run fall back to another card."
        )
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return {
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "n_visible_cuda_devices": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(idx),
        "device_uuid": str(getattr(props, "uuid", "")),
        "device_total_memory_mib": round(props.total_memory / 1024 / 1024),
    }


def retrieval_destinations(key: str, k: int) -> tuple[Path, Path]:
    """Where one retrieval arm's per-fold npz and report go, at this key AND THIS k.

    THE k IS IN THE PATH, and that is the whole point of this function. Each arm's five folds are
    written by five processes into one shared directory, and the filename carries only the fold. A
    fold left behind from a run at a different context size would sit in that directory looking
    exactly like the others, be gathered by the scorer, and be read as part of an arm it does not
    belong to. Nothing in the npz records k, so nothing downstream could catch it. Putting k in the
    directory means a different k cannot land in the same place.
    """
    stem = RETRIEVAL_DIR_TEMPLATE.format(key=key.replace("-", "_"), k=int(k))
    return _ROOT / f"{stem}/raw", _ROOT / f"{stem}.json"


def resolve_destinations(args) -> tuple[Path, Path]:
    """Refuse the argument combinations that would write a control on top of its own arm.

    Every arm here writes its own tree because they all carry the same schema, so a control run
    pointed at the arm's destination would overwrite the predictions the control exists to be
    compared against and nothing downstream could tell. Kept out of `main` so the refusals are
    testable without a TabPFN import or a fit.
    """
    if args.shuffle_serum and args.scramble_coverage:
        raise SystemExit(
            "--shuffle-serum and --scramble-coverage are two different controls and running both "
            "at once holds neither: the first destroys the content and holds the coverage, the "
            "second holds the content and moves the coverage. Run them as separate arms."
        )
    if args.signature_as_key_only and (args.shuffle_serum or args.scramble_coverage):
        raise SystemExit(
            "--signature-as-key-only removes the ante-mortem columns from the design, so there is "
            "no block left for --shuffle-serum or --scramble-coverage to permute and the run would "
            "write a control that is identical to its arm. The key-side control is "
            "--retrieval-key antemortem-scrambled."
        )
    if args.retrieval_key != "none" and args.context_k is None:
        raise SystemExit(
            f"--retrieval-key {args.retrieval_key} needs --context-k, the number of training donors "
            "each query donor is fitted against. There is no defensible default that does not come "
            "from the fold sizes; outputs/canonical/am_context_size_curve.json measures what a "
            "context of each size costs on this base."
        )
    default_out, default_report = DEFAULT_OUT_DIR, DEFAULT_REPORT
    if args.retrieval_key != "none":
        default_out, default_report = retrieval_destinations(args.retrieval_key, args.context_k)
    elif args.signature_as_key_only:
        default_out, default_report = DEFAULT_FULL_CONTEXT_OUT_DIR, DEFAULT_FULL_CONTEXT_REPORT
    elif args.shuffle_serum:
        default_out, default_report = DEFAULT_SHUFFLED_OUT_DIR, DEFAULT_SHUFFLED_REPORT
    elif args.scramble_coverage:
        default_out, default_report = DEFAULT_SCRAMBLED_OUT_DIR, DEFAULT_SCRAMBLED_REPORT
    return Path(args.out_dir or default_out), Path(args.report or default_report)


def main(args) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    t0 = time.time()
    resolve_tabpfn_cache_dir(default="/host/milan/tank/Joon/__external_programs/tabpfn")
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits(args.splits_path)
    out_dir, report = resolve_destinations(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ids = all_subject_ids(splits)
    features = load_features_by_set(
        Path(args.precomputed_dir), Path(args.metadata_csv), all_ids, args.feature_set,
    )
    targets = load_targets(Path(args.metadata_csv), all_ids)
    serum = load_serum_signature(Path(args.serum_npz))
    _refuse_foreign_overwrite(report, args.serum_npz, args.force_overwrite)
    device_info = describe_device(device)
    logger.info(
        "device %s, %d subjects, signature width %d over platforms %s, folds %s",
        device_info, len(all_ids), serum["signature"].shape[2], serum["platforms"], args.folds,
    )

    rows = [
        process_fold(
            fold_idx=f, fold_split=splits["folds"][f], features=features, targets=targets,
            serum=serum, args=args, device=device, out_dir=out_dir,
        )
        for f in args.folds
    ]

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({
        "what": "the tabular base fitted on the fold's top-K tissue features plus the per-fold "
                "serum signature, in the compute_outer schema the full-stack driver reads from a "
                "--base-dir",
        "why": "the deployed composite is base + encoder residual and TabPFN carries missing values "
               "natively, so the ante-mortem panel can enter the model rather than sit beside it",
        "missing_serum": "NaN, which TabPFN reads as missing; the signature file stores those donors "
                         "as zeros, and zero is the training mean of a standardised component",
        "leak": "the serum block is fitted on the fold's TRAINING donors with serum and the "
                "held-out donors are projected through it, so fold f's block meets fold f's context",
        "pretraining_limits": "off, because the design is wider than TabPFN-2.6's 2000-feature "
                              "check by construction; under tabpfn 8.0.8 the flag gates a "
                              "validation raise only and does not reach the forward pass",
        "arm": (
            f"retrieval_{args.retrieval_key.replace('-', '_')}" if args.retrieval_key != "none"
            else "full_context_tissue_only" if args.signature_as_key_only
            else "shuffled_control" if args.shuffle_serum
            else "coverage_scrambled_control" if args.scramble_coverage
            else "fused"
        ),
        "retrieval_key": args.retrieval_key,
        "context_k": args.context_k,
        "signature_as_key_only": bool(args.signature_as_key_only),
        "retrieval_design": (
            "each query donor is fitted against the --context-k training donors nearest it under "
            "the key, and a donor the key does not populate keeps the full training context, so "
            "the design is strictly nested and no donor is dropped"
        ),
        "retrieval_fallback": (
            "TabPFN's prediction for a query row does not depend on which other query rows share "
            "the forward pass, measured at max absolute difference 0.0 on the deployed fold-0 "
            "design, so every donor on the full context is answered in one call and their "
            "predictions are the full-context arm's predictions exactly"
        ),
        "retrieval_controls": (
            "random draws k training donors per query donor, which is the same context-size change "
            "with no retrieval in it; tissue retrieves in the fold's top-K columns standardised on "
            "training donors, which is the similarity the model can already compute for itself; "
            "antemortem-scrambled permutes whole key rows across every donor, separately for "
            "context and query, so the coverage pattern lands on different people"
        ),
        "coverage_scramble_control": "whole donor rows are permuted across EVERY donor, separately "
                                     "within the context and the query, so the content, each "
                                     "donor's cross-platform coherence and the number covered are "
                                     "held and only WHICH donors carry an assay is destroyed; it "
                                     "is the arm that separates a gain from the ante-mortem panel "
                                     "from a gain from who was sampled",
        "shuffle_control": "the serum rows are permuted among the donors who HAVE one, separately "
                           "within the context and the query, so the column count, the missingness "
                           "pattern and every column's marginal are held and only the donor-to-row "
                           "pairing is destroyed",
        "shuffle_granularity": "each platform's components are permuted independently among the "
                               "donors THAT platform covers, so every donor keeps its own coverage "
                               "pattern and every platform keeps its per-column marginals",
        "shuffle_seed_rule": SHUFFLE_SEED_RULE,
        "serum_npz": str(args.serum_npz),
        # THE KEY FILE'S CONTENT, NOT ONLY ITS PATH. A signature file can be rewritten at the same
        # path while a run is in flight, and then the artifact records a name that no longer names
        # what was read. Measured 2026-09-09: the rung-2 key was rewritten 2 minutes after the last
        # job started, and answering "did every arm read one key" needed job start times and a
        # spread fingerprint because no hash had been stored. This is that hash.
        "serum_npz_sha256": hashlib.sha256(Path(args.serum_npz).read_bytes()).hexdigest(),
        "serum_npz_mtime": time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime(Path(args.serum_npz).stat().st_mtime)),
        "platforms": serum["platforms"],
        "signature_width": int(serum["signature"].shape[2]),
        "n_donors_with_any_assay": int(serum["has_any"][0].sum()),
        "top_k": args.top_k, "feature_set": args.feature_set, "seed": args.seed,
        "model_version": args.model_version, "zscore": bool(args.zscore), "device": device,
        "device_identity": device_info,
        "folds": rows,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    logger.info("wrote %d fold(s) under %s", len(rows), out_dir)
    logger.info("wrote %s", report)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--splits-path", default=str(_ROOT / "outputs/splits.json"))
    p.add_argument("--precomputed-dir", default=str(_ROOT / "data/precomputed"))
    p.add_argument(
        "--metadata-csv", default=str(_ROOT / "data/metadata_ROSMAP/metadata.csv"),
    )
    p.add_argument("--top-k-dir", default=str(_ROOT / "data/canonical"))
    p.add_argument("--serum-npz", default=str(DEFAULT_SERUM_NPZ))
    p.add_argument(
        "--scramble-coverage", action="store_true",
        help=(
            "Control arm: permute whole donor rows across every donor, so the ante-mortem coverage "
            "pattern lands on different people. Holds the content and the number covered, and "
            "destroys only who carries an assay. Writes to its own tree."
        ),
    )
    p.add_argument(
        "--out-dir", default=None,
        help=(
            "Directory for the per-fold npz. The full-stack driver expects them under a 'raw' "
            "leaf and is pointed at the directory above it. Defaults to the tree for whichever "
            "arm is running, so a control run cannot overwrite the arm it is compared against."
        ),
    )
    p.add_argument(
        "--report", default=None,
        help="Report path. Defaults to the running arm's own file.",
    )
    p.add_argument(
        "--force-overwrite", action="store_true", default=False,
        help="Allow writing over an arm that was built from a different signature file.",
    )
    p.add_argument(
        "--shuffle-serum", action="store_true", default=False,
        help=(
            "Matched control: permute the serum rows among the donors who have one, within the "
            "fold and separately for context and query. Holds the column count, the missingness "
            "pattern and every column's marginal; destroys only the donor-to-serum pairing."
        ),
    )
    p.add_argument(
        "--compare-base-dir", default=str(_ROOT / "data/canonical"),
        help=(
            "Directory holding the tissue-only base to score against, on the same donors and the "
            "same target."
        ),
    )
    p.add_argument(
        "--no-compare", dest="compare_base_dir", action="store_const", const=None,
        help="Skip the paired comparison against the tissue-only base.",
    )
    p.add_argument(
        "--retrieval-key", default="none", choices=list(RETRIEVAL_KEYS),
        help=(
            "Which training donors each query donor is fitted against. 'none' keeps the deployed "
            "behaviour, one context of every training donor. 'antemortem' takes the --context-k "
            "nearest in the five-platform signature space. 'random' takes k at random, which is the "
            "same context-size change with no retrieval in it. 'tissue' takes the k nearest in the "
            "fold's top-K tissue columns, standardised on training donors. 'antemortem-scrambled' "
            "permutes whole key rows across every donor, so coverage lands on different people. A "
            "donor the key does not populate keeps the full context under every setting."
        ),
    )
    p.add_argument(
        "--context-k", type=int, default=None,
        help=(
            "Training donors in each retrieved context. Required whenever --retrieval-key is not "
            "'none'. Read outputs/canonical/am_context_size_curve.json for what a context of each "
            "size costs on this base before choosing it."
        ),
    )
    p.add_argument(
        "--signature-as-key-only", action="store_true", default=False,
        help=(
            "Keep the deployed tissue-only design and let the ante-mortem signature enter through "
            "the retrieval key alone. Without it the 45 columns are also appended, which carries "
            "the design-width movement into every retrieval arm."
        ),
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--feature-set", default="A", choices=list(FEATURE_SETS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--model-version", default="V2_6", choices=["V2_6", "V3"])
    p.add_argument(
        "--device", default=None,
        help="Torch device for TabPFN. Defaults to cuda when one is visible, otherwise cpu.",
    )
    p.add_argument(
        "--zscore", action="store_true", default=False,
        help=(
            "Per-feature z-score the TISSUE block on training donors only. The deployed base runs "
            "without it; the serum block carries its own per-fold training-only standardisation."
        ),
    )
    p.add_argument(
        "--strict-pretraining-limits", dest="ignore_pretraining_limits",
        action="store_false", default=True,
        help=(
            "Keep TabPFN's feature-count check on. The fused design is 2000 tissue plus 8 serum "
            "columns, which exceeds the 2000-feature check, so this makes the fit refuse."
        ),
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
