"""Set-overlap statistics over a collection of named sets.

ONE definition per estimand, for the whole project. Consolidated 2026-08-11 from four
separate implementations that had drifted across three scripts:

* ``scripts/resdec_mhe/interpretability/make_readme_fig4_upset.py`` (a figure file, which is
  why the compute was moved out at all)
* ``scripts/resdec_mhe/interpretability/run_11method_gene_jaccard.py`` (``jaccard``,
  ``pairwise_jaccard_matrix``, ``multiway_support_counts``)
* ``scripts/resdec_mhe/interpretability/run_ccc_outlier_threshold_sweep.py`` (``_jaccard``)

**Two genuine semantic differences were found while merging, and both are preserved rather
than averaged away.** Merging on the assumption that "a Jaccard is a Jaccard" would have
silently changed reported numbers:

1. **Empty-union convention.** Two call sites returned ``0.0`` when both sets are empty; the
   CCC threshold sweep returned ``nan``, because there a threshold that admits nothing is
   undefined rather than maximally dissimilar. This is now the explicit ``empty_union``
   argument, defaulting to the majority ``0.0``.

2. **Multiway counting is TWO different quantities.** The upset figure counted items in
   EXACTLY k sets; the gene-Jaccard driver counted items in AT LEAST k sets, which is what
   statements of the form "N genes shared by 6 of 6 methods" mean. They coincide only at
   k = M. Both are provided, under names that say which is which, because a caller reaching
   for the wrong one gets a plausible number rather than an error.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from itertools import combinations

import numpy as np


def jaccard(a: Iterable, b: Iterable, *, empty_union: float = 0.0) -> float:
    """``|A and B| / |A or B|``.

    Parameters
    ----------
    empty_union
        Value returned when both sets are empty. Defaults to ``0.0``. Pass
        ``float("nan")`` for the convention used by the CCC threshold sweep, where an empty
        result means the threshold admitted nothing and the similarity is undefined rather
        than zero.
    """
    sa = a if isinstance(a, set) else set(a)
    sb = b if isinstance(b, set) else set(b)
    union = len(sa | sb)
    if union == 0:
        return float(empty_union)
    return len(sa & sb) / union


def pairwise_jaccard_matrix(
    sets: dict[str, set],
    *,
    empty_union: float = 0.0,
) -> tuple[np.ndarray, list[str]]:
    """Symmetric ``[M, M]`` Jaccard matrix with a unit diagonal, plus the label order.

    The diagonal is 1.0 BY CONVENTION rather than by computation: a set against itself has
    Jaccard 1 unless it is empty, where the empty-union rule would return ``empty_union``.
    Labels are sorted so the matrix order is reproducible across runs.
    """
    labels = sorted(sets.keys())
    n = len(labels)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        mat[i, i] = 1.0
    for i, j in combinations(range(n), 2):
        v = jaccard(sets[labels[i]], sets[labels[j]], empty_union=empty_union)
        mat[i, j] = v
        mat[j, i] = v
    return mat, labels


def pairwise_jaccard_median(sets: dict[str, set], *, empty_union: float = 0.0) -> float:
    """Median Jaccard over all ``C(M, 2)`` unordered pairs. ``nan`` if there are no pairs."""
    labels = sorted(sets.keys())
    vals = [
        jaccard(sets[a], sets[b], empty_union=empty_union)
        for a, b in combinations(labels, 2)
    ]
    if not vals:
        return float("nan")
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def support_counts(sets: dict[str, set]) -> Counter:
    """``item -> number of sets containing it``."""
    per_item: Counter = Counter()
    for s in sets.values():
        for item in s:
            per_item[item] += 1
    return per_item


def multiway_counts_exact(sets: dict[str, set]) -> dict[int, int]:
    """``{k: number of items appearing in EXACTLY k sets}``, for k = 1..M.

    NOT the same as :func:`multiway_counts_at_least`. Use this for a partition of the item
    universe by membership degree, where the values sum to the number of items appearing at
    least once.
    """
    per_item = support_counts(sets)
    return {
        k: sum(1 for v in per_item.values() if v == k)
        for k in range(1, len(sets) + 1)
    }


def multiway_counts_at_least(sets: dict[str, set]) -> dict[int, int]:
    """``{k: number of items appearing in AT LEAST k sets}``, for k = 1..M.

    This is the quantity behind statements of the form "N items are shared by k of M
    methods". It is monotone non-increasing in k, and equals
    :func:`multiway_counts_exact` only at k = M.
    """
    per_item = support_counts(sets)
    return {
        k: sum(1 for v in per_item.values() if v >= k)
        for k in range(1, len(sets) + 1)
    }
