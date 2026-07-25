"""Collapse per-fold attribution scores to one score vector per donor.

The ROSMAP cross-validation folds partition ROSMAP donors, so on an external
cohort they carry no holdout meaning: every ROSMAP-trained fold attributes the
FULL SEA-AD donor roster, and each generalized attribution script therefore
emits roughly one row per (fold, donor).

Two reductions in this package collapse those rows, and they are not
interchangeable. This one is the DICT-KEYED form: donors are aligned by id, the
full-roster invariant is enforced inside the reduction, and the result is pinned
to float64. ``occlusion.ensemble_mean_over_folds`` is the ARRAY-POSITIONAL
sibling, used by the occlusion and per-gene-faithfulness drivers: it takes one
dense ``[n_roster, ...]`` array per fold (the second axis is cell types for the
occlusion driver and genes for the per-gene-faithfulness one), aligns donors by
ROW ORDER, pins no dtype, and leaves roster integrity to its caller. Reach for the sibling when the
producer already holds a dense per-fold matrix whose row order is guaranteed
identical across folds, and for this one when scores arrive keyed by donor id,
so that alignment and the roster check are the reduction's job rather than
something each caller repeats.

A third form, ``captum_composite_attribution.ensemble_folds_by_donor``, lives
outside this package with the gradient-trio attribution scripts that share it.
It is an ADAPTER over this one rather than a fourth reduction: it converts each
fold's dense ``[n_rows, ...]`` array into the dict-keyed form using that fold's
``subject_ids``, delegates the mean and every invariant here, then stacks the
result back into an array and casts it to the per-fold input dtype. So the
float64 pin below is the pin on the ACCUMULATION, not a guarantee about what
that adapter's caller ultimately writes to disk.

The unweighted per-donor mean itself matches the prediction ensembling of the
EXP-074 efficacy-transport driver
(``scripts/resdec_mhe/resilience_ops/run_base_transport.py``, which ensembles
with ``fold_preds.mean(axis=0)``).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

__all__ = ["average_over_folds"]

_ID_LIST_LIMIT = 10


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
