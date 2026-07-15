"""Shared importance-vector aggregators for the whole-model interpretability program.

The program attributes several targets (base, composite, residual) with several
methods. This module is the single shared aggregator that turns a per-subject
attribution array ``attr[N, C, G]`` (N subjects x C cell types x G genes) into the
per-cell-type and per-gene importance fields the P6 consensus consumes, so old and
new methods emit identical-schema fields.

It reproduces EXACTLY the aggregation already used in
``scripts/resdec_mhe/interpretability/captum_composite_attribution.summarize``
(the ``global_importance`` and ``per_ct_importance`` variables)::

    global_importance = abs(attr).mean(axis=(0, 1))   # [G]   -> per_gene_importance
    per_ct_importance = abs(attr).mean(axis=0)        # [C, G] -> per_ct_importance

The absolute value is taken BEFORE the mean (a signed attribution that cancels
across subjects still contributes its magnitude). This module does NOT do the
per-method top-K gene selection or the consensus ranking; those stay in the P6
extractors (``make_consensus_heatmap_figure.py``), which is why
``per_ct_importance`` returns the full ``[C, G]`` matrix (the per-(CT,gene)
``mean_abs_attribution`` field) rather than a per-CT scalar.
"""
from __future__ import annotations

import numpy as np


def _as_3d(attr: np.ndarray) -> np.ndarray:
    a = np.asarray(attr)
    if a.ndim != 3:
        raise ValueError(
            f"attribution array must be 3-D [N, C, G]; got shape {a.shape}"
        )
    return a


def per_ct_importance(attr: np.ndarray) -> np.ndarray:
    """Per-(cell-type, gene) importance = mean over subjects of ``|attr|``.

    Parameters
    ----------
    attr
        Per-subject attribution array ``[N, C, G]``.

    Returns
    -------
    numpy.ndarray
        ``[C, G]`` array = ``abs(attr).mean(axis=0)``. Reproduces the
        ``per_ct_importance`` matrix of ``captum_composite_attribution.summarize``
        (the per-(CT,gene) ``mean_abs_attribution`` field).
    """
    return np.abs(_as_3d(attr)).mean(axis=0)


def per_gene_importance(attr: np.ndarray) -> np.ndarray:
    """Global per-gene importance = mean over subjects AND cell types of ``|attr|``.

    Parameters
    ----------
    attr
        Per-subject attribution array ``[N, C, G]``.

    Returns
    -------
    numpy.ndarray
        ``[G]`` array = ``abs(attr).mean(axis=(0, 1))``. Reproduces the
        ``global_importance`` vector of ``captum_composite_attribution.summarize``
        (the ``top_global_genes`` ``mean_abs_attribution`` field).
    """
    return np.abs(_as_3d(attr)).mean(axis=(0, 1))
