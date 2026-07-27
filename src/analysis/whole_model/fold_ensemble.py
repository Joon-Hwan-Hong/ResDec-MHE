"""Collapse per-fold attribution scores to one score vector per donor.

The ROSMAP cross-validation folds partition ROSMAP donors, so on an external
cohort they carry no holdout meaning: every ROSMAP-trained fold attributes the
FULL SEA-AD donor roster, and each generalized attribution script therefore
emits roughly one row per (fold, donor).

Three reductions in this package collapse those rows, and they are not
interchangeable. ``average_over_folds`` is the DICT-KEYED form: donors are
aligned by id, the full-roster invariant is enforced inside the reduction, and
the result is pinned to float64. ``occlusion.ensemble_mean_over_folds`` is the
ARRAY-POSITIONAL sibling, used by the occlusion and per-gene-faithfulness
drivers: it takes one dense ``[n_roster, ...]`` array per fold (the second axis
is cell types for the occlusion driver and genes for the per-gene-faithfulness
one), aligns donors by ROW ORDER, pins no dtype, and leaves roster integrity to
its caller. ``average_rows_over_folds`` is the ROW-KEYED adapter used by the
gradient-trio attribution scripts: dense per-fold arrays in, dense array out,
but aligned by each fold's own ``subject_ids`` and delegating the mean and every
invariant to ``average_over_folds``.

Reach for the positional sibling when the producer already holds a dense
per-fold matrix whose row order is guaranteed identical across folds, for the
row-keyed adapter when it holds dense arrays plus the ids that label their rows,
and for the dict-keyed form when scores already arrive keyed by donor id, so
that alignment and the roster check are the reduction's job rather than
something each caller repeats.

The unweighted per-donor mean itself matches the prediction ensembling of the
EXP-074 efficacy-transport driver
(``scripts/resdec_mhe/resilience_ops/run_base_transport.py``, which ensembles
with ``fold_preds.mean(axis=0)``).
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

__all__ = [
    "ABSFIRST_ESTIMAND",
    "N_FOLDS",
    "PARTIAL_FOLDS_DIRNAME",
    "PER_FOLD_ATTRIBUTIONS_FILENAME",
    "PER_FOLD_ESTIMAND",
    "PRIMARY_ESTIMAND",
    "FoldRows",
    "FoldRun",
    "average_over_folds",
    "average_rows_over_folds",
    "collapse_or_concat",
    "fold_spill_stamp",
    "load_spilled_fold",
    "run_folds_with_resume",
    "save_per_fold_stack",
    "spill_fold",
    "stamp_fold_ensemble",
    "stamp_resumed_folds",
]

logger = logging.getLogger(__name__)

_ID_LIST_LIMIT = 10

# The canonical cross-validation fold count, shared by the gradient-trio
# attribution drivers so their fold loop and the count they ask this module to
# enforce cannot drift apart in one script without the other.
# PUBLIC AND LOAD-BEARING: the attribution producers import it, and so does the
# CPU-only consumer scripts/resdec_mhe/whole_model/run_gradient_trio_transport.py
# (its EXPECTED_FOLDS and --expected-folds default). Do not privatise or move it.
N_FOLDS = 5

# Keys this module writes itself. A caller cannot ask for them as score keys:
# the collapsed values would be computed and then silently overwritten by the
# module's own stamps on the way out.
_RESERVED_KEYS = frozenset({"subject_ids", "fold", "n_folds_ensembled",
                            "folds_ensembled"})

# The two estimands the collapse creates. A downstream per-cell-type score takes
# the absolute value AFTER the mean, so it reads |mean_f attr|, whereas an
# uncollapsed single-fold row reads |attr|. Taking |.| per fold FIRST is the
# sensitivity alternative; the two agree only where the folds agree in sign, and
# they diverge cell-type-dependently, which a rank correlation does not absorb.
# Named here so a producer cannot stamp one file with the other's label.
PRIMARY_ESTIMAND = "signed_mean_then_abs"
ABSFIRST_ESTIMAND = "abs_first"

# The label for the SIGNED rows that go INTO the collapse rather than for either
# estimand that comes out of it. An artifact stamped with one of the two above
# promises a per-donor score; this one promises per-(fold, donor) rows, and a
# consumer that confused them would average a stack a second time or read a
# fold's row as an ensemble.
PER_FOLD_ESTIMAND = "per_fold_signed"

# The sidecar every fold-ensembling attribution producer writes beside its
# collapsed primary npz. One name across producers, because the collapse discards
# the same thing in each of them and a consumer should not need to know which
# producer wrote a directory in order to find its per-fold rows.
PER_FOLD_ATTRIBUTIONS_FILENAME = "per_fold_attributions.npz"

# Where a fold's rows are spilled the moment it finishes, so a crash costs the
# fold in flight rather than every fold the invocation had completed.
#
# A SUBDIRECTORY of the producer's out-dir, and deliberately not one of the names
# in that producer's output roster. The roster is what ``refuse_existing_outputs``
# guards, and the two states it must keep apart are a partial spill from an
# interrupted run, which a retry may consume, and a complete prior result, which
# a retry must never clobber. Holding them in different places is what separates
# them: the refusal keeps its full strength over the roster, and a resume is
# reachable only in a directory where the refusal did not fire.
#
# The leading underscore keeps it out of the way of the glob patterns consumers
# use over an arm directory, and its contents are never an input to any of them.
PARTIAL_FOLDS_DIRNAME = "_partial_folds"

# The npz member a spill's run-identity stamp is written to, alongside the fold's
# own arrays. ``spill_fold`` refuses a fold dict that already carries this name,
# so a collision cannot leave either the stamp or an array unreadable.
_SPILL_STAMP_KEY = "spill_stamp_json"


def _format_ids(ids: list[str]) -> str:
    """Render an id list capped at ``_ID_LIST_LIMIT`` entries.

    An error on an 84-donor roster should stay readable rather than dumping the
    whole roster into the message.
    """
    if len(ids) <= _ID_LIST_LIMIT:
        return str(ids)
    return f"{ids[:_ID_LIST_LIMIT]} and {len(ids) - _ID_LIST_LIMIT} more"


def average_over_folds(
    per_fold: Mapping[int, Mapping[str, npt.ArrayLike]],
    *,
    expected_n_folds: int | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Mean over folds of each donor's score vector.

    Uses ``np.mean``, NOT ``np.nanmean``. A NaN produced by any single fold is a
    degenerate result that the project's autonomy contract requires to SURFACE:
    ``nanmean`` would hide it behind the remaining folds and hand back a score
    that silently rests on a smaller denominator than the reported ensemble.
    Propagating the NaN keeps the degeneracy visible to the caller.

    A donor absent from any fold is likewise an error rather than a
    smaller-denominator average, because the full-roster forward is the
    invariant on an external cohort and a partial roster means the attribution
    run was mis-wired. A pooling over donors that are legitimately present in
    only SOME folds (context membership, for instance) needs an explicit
    denominator and does not belong here.

    ``expected_n_folds`` covers the orthogonal failure the roster guard cannot
    see: a wholly ABSENT fold. Four folds where five were intended still
    produces a clean, plausible four-fold mean, so a partially crashed or
    resumed attribution run is otherwise indistinguishable from a canonical one
    in the outputs. It is optional so that callers with no fixed fold count are
    unaffected.

    Scores are coerced to float64 before the mean, so the returned vectors are
    float64 whatever a producer emits and the accumulation matches the float64
    fold ensembling of the transport driver cited above. The current callers
    construct float64 directly. The coercion also means an array-like score (a
    list) is averaged rather than failing on attribute access.

    Parameters
    ----------
    per_fold
        ``{fold_id: {donor_id: score_vector}}``. Every fold must carry the same
        donor roster, and every score must be at least 1-D and share one shape
        across folds and across donors.
    expected_n_folds
        Fold count the caller intends to ensemble. When given, a different
        number of folds is an error. When omitted, any fold count is accepted.

    Returns
    -------
    dict[str, numpy.typing.NDArray[numpy.float64]]
        ``{donor_id: mean score vector}`` in float64, donors in sorted order,
        each vector averaged over the folds taken in sorted fold order. The
        vectors are freshly allocated, so the caller's inputs are untouched.

    Raises
    ------
    ValueError
        If ``per_fold`` holds no folds or no donors, if the fold count differs
        from ``expected_n_folds``, if any donor is missing from any fold, if a
        score is 0-d (a scalar or ``None`` would otherwise stand in for a whole
        score vector), or if score shapes disagree across folds or donors.
    TypeError
        Propagated, not raised here, when the structure itself is malformed:
        fold ids or donor ids that are not mutually orderable fail in
        ``sorted``, and a fold value that is not a mapping fails on iteration.
    """
    if not per_fold:
        raise ValueError("per_fold is empty: expected at least one fold of scores")

    fold_ids = sorted(per_fold)
    if expected_n_folds is not None and len(fold_ids) != expected_n_folds:
        raise ValueError(
            f"expected {expected_n_folds} fold(s) to ensemble, got "
            f"{len(fold_ids)}: fold ids present are {fold_ids}. A missing fold "
            "yields a plausible but short ensemble."
        )

    roster = sorted({donor for scores in per_fold.values() for donor in scores})
    if not roster:
        raise ValueError(
            f"per_fold carries no donors across folds {fold_ids}: expected the "
            "full donor roster in every fold"
        )

    roster_set = set(roster)
    for fold_id in fold_ids:
        missing = sorted(roster_set - set(per_fold[fold_id]))
        if missing:
            raise ValueError(
                f"fold {fold_id} is missing {len(missing)} donor(s) present in "
                f"other folds: {_format_ids(missing)}. Every fold must attribute "
                "the full donor roster."
            )

    averaged: dict[str, npt.NDArray[np.float64]] = {}
    for donor in roster:
        vectors = [
            np.asarray(per_fold[fold_id][donor], dtype=np.float64)
            for fold_id in fold_ids
        ]
        zero_d = [
            fold_id
            for fold_id, vector in zip(fold_ids, vectors, strict=True)
            if vector.ndim < 1
        ]
        if zero_d:
            raise ValueError(
                f"donor {donor} has a 0-d score in fold(s) {zero_d}: a scalar or "
                "None coerces to a 0-d array and would stand in for the donor's "
                "whole score vector. Expected an at least 1-D vector."
            )
        shapes_by_fold = dict(
            zip(fold_ids, [vector.shape for vector in vectors], strict=True)
        )
        if len(set(shapes_by_fold.values())) > 1:
            raise ValueError(
                f"donor {donor} has inconsistent score shape across folds "
                f"{fold_ids}: shape by fold {shapes_by_fold}"
            )
        averaged[donor] = np.mean(np.stack(vectors), axis=0)

    shape_counts = Counter(vector.shape for vector in averaged.values())
    if len(shape_counts) > 1:
        most_common_shape, _ = shape_counts.most_common(1)[0]
        outliers = [
            f"{donor}: {vector.shape}"
            for donor, vector in averaged.items()
            if vector.shape != most_common_shape
        ]
        raise ValueError(
            f"score shapes disagree ACROSS donors: {len(outliers)} donor(s) "
            f"differ from the most common shape {most_common_shape}, ties going "
            f"to the shape of the first donor in sorted order: "
            f"{_format_ids(outliers)}. The reference is the most common shape, "
            "not a verdict on which donors are correct, so read the listed "
            "shapes rather than assuming the named donors are the faulty ones."
        )
    return averaged


def _in_context(message: str, context: str) -> str:
    """Append the caller's run identity to an error message.

    The gradient-trio drivers run the same reduction across 11 region roots and
    3 attribution arms, so a message naming only a fold and a donor does not say
    which artifact to go and look at.
    """
    return f"{message} [{context}]" if context else message


def average_rows_over_folds(
    per_fold: Mapping[int, Mapping[str, npt.NDArray]],
    array_keys: Sequence[str],
    *,
    expected_n_folds: int,
    context: str = "",
    per_fold_transform: Callable[[npt.NDArray], npt.NDArray] | None = None,
) -> dict[str, npt.NDArray]:
    """Mean over folds of dense per-fold row blocks, aligned by ``subject_ids``.

    The ROW-KEYED adapter over :func:`average_over_folds`: it converts each
    fold's dense ``[n_rows, ...]`` array into the dict-keyed form using that
    fold's own ``subject_ids``, delegates the mean and every invariant, then
    writes the result back into one dense array per key. Rows come out SORTED BY
    DONOR ID (``average_over_folds``'s contract), which is NOT the fold-then-
    arrival order a plain concatenation produces.

    Dtype is an explicit contract rather than a promotion. Every fold must carry
    the same dtype for a given key and it must be floating: a mixed float32 /
    float64 input would otherwise widen silently and defeat the purpose of the
    cast, and an integer input would floor the float64 mean with a truncation of
    up to 0.5 and no warning. The mean itself always accumulates in float64
    inside ``average_over_folds``; only the write-back is in the input dtype.

    ``per_fold_transform`` is applied to each fold's rows BEFORE the mean, so it
    changes the estimand rather than rescaling the result. Passing ``np.abs``
    turns ``|mean_f x_f|`` into ``mean_f |x_f|``, which is the abs-first
    sensitivity arm: the two agree only where the folds agree in sign.

    Parameters
    ----------
    per_fold
        ``{fold_id: {"subject_ids": [n_rows], key: [n_rows, ...], ...}}``.
    array_keys
        Score keys to collapse. Must be unique and must not name one of this
        module's own output keys.
    expected_n_folds
        Fold count the caller intends to ensemble; a different count is an
        error.
    context
        Free-text run identity (cohort, region, output directory) appended to
        every error message raised here.
    per_fold_transform
        Optional elementwise transform applied to each fold's rows before the
        mean. Must be elementwise, so that applying it to a block and to that
        block's rows agree.

    Returns
    -------
    dict[str, numpy.typing.NDArray]
        ``subject_ids`` (sorted donor ids), one collapsed array per requested
        key in the input dtype, a ``fold`` sentinel of ``-1`` (no single fold
        owns a collapsed row), the 0-d ``n_folds_ensembled`` and the 1-D
        ``folds_ensembled`` ids. The count alone cannot say WHICH folds
        contributed, so a one-fold smoke artifact and a resumed run that lost a
        fold would otherwise be indistinguishable.

    Raises
    ------
    ValueError
        If ``array_keys`` is empty, holds a duplicate, or names a reserved key;
        if a fold lists a donor twice; if a key is 0-d, differs in rank across
        folds, or has a row count disagreeing with that fold's subject ids; or
        if a key's dtype differs across folds or is not floating. The roster,
        fold-count and score-shape failures come from ``average_over_folds``.
    """
    if not array_keys:
        raise ValueError(_in_context(
            "array_keys is empty: there is nothing to collapse, and the roster "
            "and fold-count invariants would go unchecked.", context,
        ))
    duplicate_keys = sorted({k for k, n in Counter(array_keys).items() if n > 1})
    if duplicate_keys:
        raise ValueError(_in_context(
            f"array_keys repeats {duplicate_keys}: each key is collapsed once "
            "and written once, so a repeat is a caller mistake.", context,
        ))
    reserved = sorted(set(array_keys) & _RESERVED_KEYS)
    if reserved:
        raise ValueError(_in_context(
            f"array_keys names reserved output key(s) {reserved}: this "
            "reduction writes those itself, so the collapsed values would be "
            f"computed and then silently discarded. Reserved: "
            f"{sorted(_RESERVED_KEYS)}.", context,
        ))

    fold_ids = sorted(per_fold)
    rosters: dict[int, list[str]] = {}
    for fold_id in fold_ids:
        roster = [str(sid) for sid in per_fold[fold_id]["subject_ids"]]
        duplicates = sorted({d for d, n in Counter(roster).items() if n > 1})
        if duplicates:
            raise ValueError(_in_context(
                f"fold {fold_id} lists donor(s) {duplicates} more than once. "
                "Donors are keyed by id for the per-fold alignment, so a "
                "duplicate would silently drop all but one of that donor's rows.",
                context,
            ))
        rosters[fold_id] = roster
    donor_order = sorted({donor for roster in rosters.values() for donor in roster})

    collapsed: dict[str, npt.NDArray] = {}
    for key in array_keys:
        blocks = {fid: np.asarray(per_fold[fid][key]) for fid in fold_ids}
        ranks_by_fold = {fid: arr.ndim for fid, arr in blocks.items()}
        dtypes_by_fold = {fid: arr.dtype for fid, arr in blocks.items()}

        # Rank BEFORE row count: a 0-d value has no rows, so the row-count check
        # would fail on a bare IndexError instead of naming the real problem.
        zero_d = sorted(fid for fid, rank in ranks_by_fold.items() if rank < 1)
        if zero_d:
            raise ValueError(_in_context(
                f"key {key!r} is 0-d in fold(s) {zero_d}: a scalar carries no "
                "donor rows to align. Expected an at least 1-D block.", context,
            ))
        if len(set(ranks_by_fold.values())) > 1:
            raise ValueError(_in_context(
                f"key {key!r} has a different rank in different folds: rank by "
                f"fold {ranks_by_fold}.", context,
            ))
        for fold_id, arr in blocks.items():
            if arr.shape[0] != len(rosters[fold_id]):
                raise ValueError(_in_context(
                    f"fold {fold_id} key {key!r} has {arr.shape[0]} row(s) but "
                    f"{len(rosters[fold_id])} subject id(s); rows and ids must "
                    "correspond.", context,
                ))
        if len(set(dtypes_by_fold.values())) > 1:
            raise ValueError(_in_context(
                f"key {key!r} has a different dtype in different folds: dtype "
                f"by fold {dtypes_by_fold}. Promoting them would silently widen "
                "the written array and defeat the input-dtype write-back.",
                context,
            ))
        out_dtype = dtypes_by_fold[fold_ids[0]]
        if out_dtype.kind != "f":
            raise ValueError(_in_context(
                f"key {key!r} has non-floating dtype {out_dtype}: the mean "
                "accumulates in float64 and writing it back to an integer "
                "dtype would truncate every row by up to 0.5 with no warning.",
                context,
            ))

        rank = ranks_by_fold[fold_ids[0]]
        scores: dict[int, Mapping[str, npt.ArrayLike]] = {}
        for fold_id in fold_ids:
            rows = blocks.pop(fold_id)
            if rank == 1:
                # One scalar per donor. Keep it a shape-(1,) vector so it clears
                # average_over_folds' 0-d rejection; squeezed back below.
                rows = rows.reshape(len(rosters[fold_id]), 1)
            if per_fold_transform is not None:
                rows = per_fold_transform(rows)
            scores[fold_id] = dict(zip(rosters[fold_id], rows, strict=True))
        del blocks

        try:
            averaged = average_over_folds(scores, expected_n_folds=expected_n_folds)
        except ValueError as exc:
            # The delegated roster / fold-count / shape failures are the ones an
            # operator hits most, and they name neither the key nor the run.
            raise ValueError(_in_context(f"key {key!r}: {exc}", context)) from exc
        del scores
        row_shape = averaged[donor_order[0]].shape
        # Preallocate in the OUTPUT dtype and fill row by row, popping each
        # donor as it is consumed. Stacking first would hold a second full-size
        # float64 copy alongside the float64 means before casting down.
        out = np.empty((len(donor_order), *row_shape), dtype=out_dtype)
        for i, donor in enumerate(donor_order):
            out[i] = averaged.pop(donor)
        del averaged
        collapsed[key] = out[:, 0] if rank == 1 else out

    return {
        "subject_ids": np.array(donor_order, dtype=object),
        **collapsed,
        "fold": np.full(len(donor_order), -1, dtype=np.int32),
        "n_folds_ensembled": np.array(len(fold_ids), dtype=np.int32),
        "folds_ensembled": np.array(fold_ids, dtype=np.int32),
    }


class FoldRows(NamedTuple):
    """Per-donor rows plus the stamps that say how they were produced.

    ``n_folds_ensembled`` and ``folds_ensembled`` are ``None`` on the
    concatenated path, which is the signal that no collapse happened and that
    the ``fold`` column still carries real per-row fold ids.
    """

    arrays: dict[str, npt.NDArray]
    n_folds_ensembled: npt.NDArray | None
    folds_ensembled: npt.NDArray | None

    def require_stamps(self) -> tuple[npt.NDArray, npt.NDArray]:
        """The ``(count, fold ids)`` stamps, or an error if these rows were concatenated.

        The two stamps are set and cleared together, but they are separate
        attributes, so a caller that tested only one of them would still be
        handling an optional. This is the single narrowing point.
        """
        if self.n_folds_ensembled is None or self.folds_ensembled is None:
            raise ValueError(
                "these rows were concatenated, not fold-ensembled: there is no "
                "ensemble to describe, and claiming one would misdescribe a "
                "per-fold artifact as a per-donor one."
            )
        return self.n_folds_ensembled, self.folds_ensembled


def collapse_or_concat(
    per_fold: Mapping[int, Mapping[str, npt.NDArray]],
    folds: Sequence[int],
    array_keys: Sequence[str],
    *,
    ensemble: bool,
    context: str = "",
) -> FoldRows:
    """Collapse per-fold rows to one per donor, or concatenate them in fold order.

    The two cohort paths of the gradient-trio attribution drivers, in one place
    so they cannot diverge per script. ROSMAP's folds PARTITION the cohort, so
    concatenating in ``folds`` order already yields one out-of-fold row per
    subject and that order is the published, G1-anchored property. On an
    external cohort every fold model attributes the FULL roster, so the same
    concatenation would yield one row per (fold, donor) and every downstream
    per-donor statistic would count a donor once per fold.

    ``expected_n_folds`` is taken from ``folds``, the same sequence the caller's
    fold loop used. Within a single driver run that equality holds by
    construction, so this is a contract restatement at the call site rather than
    a resume-or-crash guard: the driver builds ``per_fold`` from ``folds``
    itself. The check earns its keep for callers that assemble ``per_fold`` from
    elsewhere, and the artifact-level version of it is the ``n_folds_ensembled``
    stamp a consumer reads back off the npz.

    Parameters
    ----------
    per_fold
        ``{fold_id: fold_dict}``, each fold dict carrying ``subject_ids``,
        ``fold`` and one dense array per key.
    folds
        The fold ids the run intended, in the order the concatenated path must
        preserve.
    array_keys
        Score keys to reduce or concatenate.
    ensemble
        Collapse to one row per donor when true, concatenate when false.
    context
        Free-text run identity forwarded to the reduction's error messages.

    Returns
    -------
    FoldRows
        ``arrays`` holds ``subject_ids``, each requested key and ``fold``. The
        two stamps are ``None`` on the concatenated path.
    """
    if ensemble:
        out = average_rows_over_folds(
            per_fold, array_keys, expected_n_folds=len(folds), context=context,
        )
        stamps = (out.pop("n_folds_ensembled"), out.pop("folds_ensembled"))
        return FoldRows(out, *stamps)

    arrays: dict[str, npt.NDArray] = {
        "subject_ids": np.concatenate([per_fold[f]["subject_ids"] for f in folds]),
    }
    for key in array_keys:
        arrays[key] = np.concatenate([per_fold[f][key] for f in folds], axis=0)
    arrays["fold"] = np.concatenate([per_fold[f]["fold"] for f in folds])
    return FoldRows(arrays, None, None)


def save_per_fold_stack(
    path: Path,
    per_fold: Mapping[int, Mapping[str, npt.NDArray]],
    *,
    provenance: Mapping[str, object],
) -> None:
    """Persist the UNCOLLAPSED per-(fold, donor) rows to ``path`` as an npz.

    A fold ensemble is lossy and a producer holds its full per-fold stack in
    memory exactly once, at a cost measured in GPU-hours. The collapse estimands a
    producer emits are computed in-process from that resident stack, so without
    this file any FURTHER readout (a per-fold variance, a cross-fold
    sign-agreement rate, a fold-dropout sensitivity) costs a re-run of the whole
    grid rather than a read. Written as a SEPARATE file, never as extra keys on
    the collapsed npz, whose key set is uniform across sibling artifacts and is
    read as a schema.

    Every array of every fold dict is written, under ``<name>_fold<id>``. Nothing
    is stacked, concatenated or cast: each array goes to disk as the producer
    holds it, so the file round-trips the stack exactly and the write allocates
    only numpy's own serialization buffer rather than a second copy of a
    multi-hundred-MB stack. It also means a producer whose fold dicts carry
    different arrays needs no change here, and two producers that carry different
    arrays cannot drift on how the stack is named.

    The three top-level keys are ``folds_ensembled``, ``n_folds_ensembled`` (both
    matching the collapsed npz's own names, so the sidecar joins back to it
    without re-derivation) and ``provenance_json``, the caller's stamp block as a
    JSON string. Every per-fold key ends in its fold suffix and none of these
    three does, so the two namespaces cannot collide.

    ``subject_ids`` arrives as an object array from both producers, so the file
    is written with pickling and must be read with ``allow_pickle=True``, exactly
    as the collapsed npz beside it is.

    Parameters
    ----------
    path
        Destination npz. Its parent must exist.
    per_fold
        ``{fold_id: {array_name: array}}``, the same mapping the collapse
        consumes.
    provenance
        Run-identity stamps, JSON-serialized verbatim. Build it with the same
        helpers that stamp the run's primary summary, so a stamp cannot reach one
        artifact and not the other.

    Raises
    ------
    ValueError
        If ``per_fold`` holds no folds, which would write a file promising a
        stack and carrying none.
    """
    if not per_fold:
        raise ValueError(
            f"per_fold is empty: there are no rows to persist to {path}, and an "
            "empty sidecar would read as a run whose folds were all dropped."
        )
    fold_ids = sorted(per_fold)
    arrays: dict[str, npt.NDArray] = {
        f"{name}_fold{fold_id}": value
        for fold_id in fold_ids
        for name, value in per_fold[fold_id].items()
    }
    arrays["folds_ensembled"] = np.array(fold_ids, dtype=np.int32)
    arrays["n_folds_ensembled"] = np.array(len(fold_ids), dtype=np.int32)
    arrays["provenance_json"] = np.array(json.dumps(dict(provenance), sort_keys=True))
    # ``**`` unpacking is how savez names its members, and every key here is an
    # array name. A checker reading the signature cannot rule out one of them
    # landing on savez's own ``allow_pickle`` keyword, which is what the
    # suppression covers. Pickling is wanted either way, because ``subject_ids``
    # is an object array.
    np.savez(path, **arrays)  # ty: ignore[invalid-argument-type]


# CLI arguments a spill's stamp deliberately ignores.
#
# An EXCLUSION list rather than an inclusion one, so an argument added to either
# producer later is covered by default and the failure mode of forgetting to
# maintain this set is a needless recompute rather than a silently reused fold
# from a different arm.
#
#   top_k -- how many rows the summaries surface, applied after every fold;
#   ig_npz_path -- the cross-method comparison axis the GradientSHAP producer
#     reads at the end, never an input to attribution;
#   smoke_max_min -- a wall-clock budget for aborting, not a parameter of the
#     computation.
#
# The overwrite flags are deliberately NOT here even though neither can move a
# value. Passing one is an operator saying they mean to regenerate a directory
# that already holds a result, and a spill served into that run would hand back
# the very numbers they asked to replace, with the artifact rewritten and nothing
# recomputed. Keeping them in the stamp costs a run its resume when a retry
# carries a flag the interrupted attempt did not, which is a visible, logged
# recompute rather than a silently stale result.
_SPILL_STAMP_IGNORED_ARGS = frozenset({
    "top_k",
    "ig_npz_path",
    "smoke_max_min",
})


def fold_spill_stamp(
    producer: str,
    args: Mapping[str, object],
    *,
    device_type: str,
    git_sha: str,
) -> dict[str, object]:
    """The run-identity stamp a per-fold spill is written with and matched on.

    Carries the producer name, the build, the device kind and every CLI argument
    outside :data:`_SPILL_STAMP_IGNORED_ARGS`. Between them these pin the code
    and the arm: a spill from another region, another floor arm, another sampling
    setting, another checkpoint root or another build will not match, and the
    fold is recomputed.

    ``device_type`` is in because the two device kinds do not produce the same
    floats, so a CPU spill served into a CUDA run would leave one fold of an
    otherwise GPU artifact computed on another arithmetic.

    Takes a plain mapping, so the caller passes ``vars(args)`` and this module
    stays independent of any particular argument parser.
    """
    return {
        "producer": producer,
        "git_sha": git_sha,
        "device_type": device_type,
        "args": {
            key: value
            for key, value in sorted(args.items())
            if key not in _SPILL_STAMP_IGNORED_ARGS
        },
    }


def stamp_resumed_folds(summary: dict, resumed: Sequence[int]) -> None:
    """Record IN PLACE which folds an artifact took off a spill rather than ran.

    An artifact assembled across several invocations should say so: its timing
    block covers only the folds the LAST invocation computed, and a reader
    comparing wall times across a grid would otherwise read a resumed run as a
    fast one. Empty on a run that computed every fold itself.

    One key name across both producers and all their artifacts, so a consumer
    does not need to know which producer wrote a directory to find it.
    """
    summary["resumed_folds"] = [int(fold) for fold in resumed]


def _spill_path(out_dir: Path | str, fold: int) -> Path:
    """The npz a given fold's rows are spilled to under ``out_dir``."""
    return Path(out_dir) / PARTIAL_FOLDS_DIRNAME / f"fold{int(fold)}.npz"


def _stamp_json(stamp: Mapping[str, object]) -> str:
    """The stamp as a canonical JSON string.

    ``sort_keys`` so two equal stamps cannot differ by dict ordering, and
    ``default=str`` so a stamp carrying a ``Path`` or a ``numpy`` scalar
    serialises instead of raising. Coercion is the right call here because the
    string is compared against another string built the same way, so a lossy
    rendering costs a recompute rather than a wrong reuse.
    """
    return json.dumps(dict(stamp), sort_keys=True, default=str)


def spill_fold(
    out_dir: Path | str,
    fold: int,
    arrays: Mapping[str, npt.NDArray],
    *,
    stamp: Mapping[str, object],
) -> Path:
    """Persist ONE completed fold's rows, so a later crash cannot discard it.

    Written as the fold finishes rather than at the end of the loop, which is the
    whole point: a producer that accumulates five folds in memory and writes
    nothing until the fifth turns a fold-4 failure into a full re-run of every
    fold. Arrays go to disk exactly as the producer holds them, dtype included,
    so a resumed fold is byte-identical to the rows the spilling invocation
    computed.

    ``stamp`` records which code and which arm produced the rows and is checked
    on the way back in by :func:`load_spilled_fold`. It is what keeps a resumed
    artifact from being a silent hybrid of two different runs.

    Returns the path written, so a caller can log it.
    """
    path = _spill_path(out_dir, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    if _SPILL_STAMP_KEY in payload:
        raise ValueError(
            f"fold {fold} carries an array named {_SPILL_STAMP_KEY!r}, which is "
            "the spill's own stamp key: writing both would leave the stamp or "
            "the array unreadable. Rename the array."
        )
    payload[_SPILL_STAMP_KEY] = np.array(_stamp_json(stamp))
    # ``subject_ids`` is an object array in both producers, so the file is
    # written with pickling and must be read with ``allow_pickle=True``.
    np.savez(path, **payload)  # ty: ignore[invalid-argument-type]
    return path


def load_spilled_fold(
    out_dir: Path | str,
    fold: int,
    *,
    stamp: Mapping[str, object],
) -> dict[str, npt.NDArray] | None:
    """A previously spilled fold's rows, or ``None`` when it must be recomputed.

    ``None`` on every reason not to reuse, because each of them has the same
    correct response, a recompute, and each is logged with the reason so an
    operator never sees an unexplained one. The reasons are: no spill on disk, a
    spill whose stamp differs from ``stamp``, and a spill that will not read back
    (a truncated file from a kill mid-write is the ordinary case).

    A DIFFERING STAMP IS THE ONE THAT MATTERS. Rows from another arm, another
    region or another build would collapse into a complete, plausible artifact
    that is a hybrid of two runs with nothing in it to say so, so the match is
    exact and the differing keys are named in the log.

    What the match does and does not promise: the rows are byte-identical to what
    the spilling invocation computed, since an npz round-trips dtype and value.
    They are not a claim that a fresh recompute would reproduce them bit for bit.
    No GPU run reproduces even itself, so that claim is unavailable to any
    producer here; the stamp is what bounds the difference to arithmetic
    non-determinism within one arm rather than to a different arm.
    """
    path = _spill_path(out_dir, fold)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=True) as data:
            found = str(data[_SPILL_STAMP_KEY])
            arrays = {
                name: data[name] for name in data.files if name != _SPILL_STAMP_KEY
            }
    except Exception as exc:  # noqa: BLE001 - every read failure means recompute
        logger.warning(
            "fold %d: spill at %s did not read back (%s); recomputing the fold",
            fold, path, exc,
        )
        return None

    wanted = _stamp_json(stamp)
    if found != wanted:
        logger.warning(
            "fold %d: spill at %s was produced by a different run; recomputing "
            "the fold. Differing key(s): %s",
            fold, path, _stamp_diff(found, wanted),
        )
        return None
    return arrays


def _stamp_diff(found: str, wanted: str) -> str:
    """The stamp keys that differ, rendered for a log line.

    Reported key by key rather than as two JSON blobs, because the blobs carry
    every CLI argument and an operator reading a refusal wants the one that
    moved. A stamp that will not parse falls back to the raw strings, which is
    the honest rendering of a spill whose stamp is itself damaged.
    """
    try:
        found_obj = json.loads(found)
        wanted_obj = json.loads(wanted)
    except json.JSONDecodeError:
        return f"unparseable stamp: on disk {found!r}, wanted {wanted!r}"
    if not isinstance(found_obj, dict) or not isinstance(wanted_obj, dict):
        return f"on disk {found!r}, wanted {wanted!r}"
    # A JSON object's keys are strings, so this re-keying is a no-op that makes
    # the set union orderable.
    found_map: dict[str, object] = {str(k): v for k, v in found_obj.items()}
    wanted_map: dict[str, object] = {str(k): v for k, v in wanted_obj.items()}
    differing = [
        f"{key}: on disk {found_map.get(key)!r}, wanted {wanted_map.get(key)!r}"
        for key in sorted(set(found_map) | set(wanted_map))
        if found_map.get(key) != wanted_map.get(key)
    ]
    return "; ".join(differing) if differing else "(none, stamps differ in encoding)"


class FoldRun(NamedTuple):
    """What a resumable fold loop produced.

    ``completed`` is False only when an ``after_fold`` callback asked to stop, so
    a caller can distinguish a deliberate early exit (the GradientSHAP producer's
    smoke wall-time abort) from a full pass. A crash is not represented here: it
    propagates, having left every finished fold on disk.
    """

    per_fold: dict[int, dict]
    resumed: list[int]
    completed: bool


def run_folds_with_resume(
    out_dir: Path | str,
    folds: Sequence[int],
    *,
    stamp: Mapping[str, object],
    compute: Callable[[int], dict],
    after_fold: Callable[[int, dict, bool], bool] | None = None,
) -> FoldRun:
    """Run ``compute`` over ``folds``, reading and writing per-fold spills.

    Each fold is served from its spill when one matching ``stamp`` is on disk,
    and computed otherwise; a computed fold is spilled immediately, before the
    next one starts. A crash therefore costs the fold in flight and nothing else,
    and re-invoking with the same arguments picks up where it stopped.

    ``after_fold(fold, fold_dict, resumed)`` runs once per fold, after the spill,
    and returning False stops the loop. It is where a caller puts its per-fold
    logging and any wall-time budget.

    Parameters
    ----------
    out_dir
        The producer's resolved arm directory. Spills go in its
        ``PARTIAL_FOLDS_DIRNAME`` subdirectory, never among its output files.
    folds
        Fold ids to run, in order.
    stamp
        Run identity, matched exactly against each spill's own.
    compute
        Called with a fold id, returns that fold's dict of dense arrays.
    after_fold
        Optional per-fold hook returning whether to continue.

    Returns
    -------
    FoldRun
        The fold dicts keyed by fold id, the ids that came off disk, and whether
        every requested fold ran.
    """
    per_fold: dict[int, dict] = {}
    resumed: list[int] = []
    for fold in folds:
        spilled = load_spilled_fold(out_dir, fold, stamp=stamp)
        was_resumed = spilled is not None
        if spilled is None:
            fold_dict = compute(fold)
            path = spill_fold(out_dir, fold, fold_dict, stamp=stamp)
            logger.info("fold %d: spilled to %s", fold, path)
        else:
            fold_dict = spilled
            resumed.append(fold)
            logger.info("fold %d: resumed from %s", fold, _spill_path(out_dir, fold))
        per_fold[fold] = fold_dict
        if after_fold is not None and not after_fold(fold, fold_dict, was_resumed):
            return FoldRun(per_fold, resumed, False)
    return FoldRun(per_fold, resumed, True)


def stamp_fold_ensemble(summary: dict, rows: FoldRows) -> None:
    """Record IN PLACE how a collapsed summary was produced.

    SEA-AD ONLY, by design. The PRESENCE of ``fold_ensembled`` is the
    content-derived cohort discriminator downstream, so these keys must never
    appear on a ROSMAP summary: writing them there would make every consumer
    that distinguishes the cohorts by content silently agree with whatever it
    was handed. Cohort-symmetric run provenance belongs in
    ``inputs.stamp_provenance`` instead: artifact provenance and fold ensembling
    are different concerns and live in different modules.

    Writes the count AND the fold ids, because the count alone cannot say which
    folds contributed: a one-fold ``--smoke`` artifact and a resumed run that
    lost a fold both report a count with no way to tell them apart. The npz
    keeps the int32 arrays; only these JSON stamps become Python ints.

    Raises
    ------
    ValueError
        Via :meth:`FoldRows.require_stamps`, if ``rows`` came from the
        concatenated path, which has no ensemble to describe and whose ``fold``
        column still carries real per-row fold ids.
    """
    n_folds, fold_ids = rows.require_stamps()
    summary["fold_ensembled"] = True
    summary["n_folds_ensembled"] = int(n_folds)
    summary["folds_ensembled"] = [int(f) for f in fold_ids]
