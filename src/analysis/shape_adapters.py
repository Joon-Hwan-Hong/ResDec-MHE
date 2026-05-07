"""Shape adapters for unconventional per-subject NPZs.

Three NPZs in the resilience operationalization pipeline don't conform to the
canonical (n_subj, n_ct[, n_gene]) shape used by recontrast_one_npz:

  - pathology_attention: (n_subj, n_heads=4, n_ct=31) — collapse heads.
  - CCC attention:       (n_subj, n_src=31, n_tgt=31, n_edge=5) — collapse target/edge.
  - SAE activations:     (n_fold_subj_rows, n_ct=31, n_features=64) — filter to
    val rows aligned to canonical subject order.

Each adapter exposes a ``mode='full'`` that returns a dict of all biologically
meaningful sub-views (per-head and mean for pathology; per-edge and aggregate
for CCC; per-feature and sum-over-features for SAE). Downstream the runner
treats every dict entry as its own (model_target, method, sub_output_name)
recontrast row.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray


def pathology_attention_adapter(
    arr: NDArray,
    *,
    mode: str = "full",
) -> NDArray | dict[str, NDArray]:
    """Collapse pathology-attention head axis.

    Parameters
    ----------
    arr : (n_subj, n_heads, n_ct) array.
    mode : ``"mean"`` returns ``(n_subj, n_ct)``; ``"per_head"`` returns
        ``{f"head_{i}": (n_subj, n_ct)}`` for each of n_heads heads;
        ``"full"`` returns mean + per-head as a single dict.
    """
    if arr.ndim != 3:
        raise ValueError(f"expected 3D (n_subj, n_heads, n_ct); got shape {arr.shape}")
    n_heads = arr.shape[1]
    if mode == "mean":
        return arr.mean(axis=1)
    if mode == "per_head":
        return {f"head_{i}": arr[:, i, :] for i in range(n_heads)}
    if mode == "full":
        out = {f"head_{i}": arr[:, i, :] for i in range(n_heads)}
        out["mean"] = arr.mean(axis=1)
        return out
    raise ValueError(f"unknown mode {mode!r}; expected 'mean' / 'per_head' / 'full'")


def ccc_attention_adapter(
    arr: NDArray,
    *,
    mode: str = "full",
    edge_names: Sequence[str] | None = None,
) -> NDArray | dict[str, NDArray]:
    """Collapse CCC-attention target / edge axes.

    Parameters
    ----------
    arr : (n_subj, n_src_ct, n_tgt_ct, n_edge) array.
    mode :
      - ``"sum_all"``: sum over (tgt, edge) -> (n_subj, n_src_ct).
      - ``"sum_over_edges_keep_tgt"``: sum over edge -> (n_subj, n_src_ct, n_tgt_ct).
      - ``"per_edge"``: per-edge views, requires ``edge_names`` of length n_edge.
        Returns ``{name: (n_subj, n_src_ct, n_tgt_ct)}``.
      - ``"full"``: ``"sum_all"`` plus all per-edge entries.
    edge_names : edge-type labels in NPZ axis order; required for per_edge / full.
    """
    if arr.ndim != 4:
        raise ValueError(f"expected 4D (n_subj, n_src, n_tgt, n_edge); got shape {arr.shape}")
    n_edge = arr.shape[3]
    if mode == "sum_all":
        return arr.sum(axis=(2, 3))
    if mode == "sum_over_edges_keep_tgt":
        return arr.sum(axis=3)
    if mode in ("per_edge", "full"):
        if edge_names is None or len(edge_names) != n_edge:
            raise ValueError(
                f"edge_names of length {n_edge} required for mode={mode!r}; got {edge_names}"
            )
        per = {str(name): arr[..., i] for i, name in enumerate(edge_names)}
        if mode == "per_edge":
            return per
        per["sum_all"] = arr.sum(axis=(2, 3))
        return per
    raise ValueError(
        f"unknown mode {mode!r}; expected "
        "'sum_all' / 'sum_over_edges_keep_tgt' / 'per_edge' / 'full'"
    )


def sae_adapter(
    arr: NDArray,
    subject_ids: NDArray,
    is_val: NDArray,
    canonical_order: Sequence[str],
    *,
    mode: str = "full",
) -> NDArray | dict[str, NDArray]:
    """Filter SAE activations to per-subject val rows + reorder to canonical_order.

    Each subject appears in multiple rows of ``arr`` (one per fold). For each
    canonical subject, we pick the row where ``is_val`` is True (each subject
    is val in exactly one fold), then reorder to match ``canonical_order``.

    Parameters
    ----------
    arr : (n_fold_subj_rows, n_ct, n_features).
    subject_ids : (n_fold_subj_rows,) per-row subject id.
    is_val : (n_fold_subj_rows,) boolean — True iff this row is the subject's val instance.
    canonical_order : list of subject ids in the desired output order.
    mode :
      - ``"per_feature"``: (n_subj, n_ct, n_features) — features as gene axis.
      - ``"sum"``: (n_subj, n_ct) — features collapsed via sum.
      - ``"full"``: ``{"per_feature": ..., "sum": ...}``.

    Raises
    ------
    KeyError
        If any subject in canonical_order has no val row in ``arr``.
    """
    val_mask = np.asarray(is_val, dtype=bool)
    val_rows = np.where(val_mask)[0]
    val_subjects = np.asarray(subject_ids)[val_rows]
    val_arr = arr[val_rows]

    subj_to_idx = {str(s): i for i, s in enumerate(val_subjects)}
    out_idx: list[int] = []
    for s in canonical_order:
        if s not in subj_to_idx:
            raise KeyError(f"subject {s!r} absent from val rows of SAE NPZ")
        out_idx.append(subj_to_idx[s])
    filtered = val_arr[out_idx]

    if mode == "per_feature":
        return filtered
    if mode == "sum":
        return filtered.sum(axis=2)
    if mode == "full":
        return {"per_feature": filtered, "sum": filtered.sum(axis=2)}
    raise ValueError(f"unknown mode {mode!r}; expected 'per_feature' / 'sum' / 'full'")
