"""Task 5.1: SEA-AD moderation replication -- OBSERVED sign concordance.

Phase 5 (Analysis 1) of the SEA-AD moderation replication. Given the frozen
ROSMAP moderation substrate (the pre-registered ``(cell_type, gene)`` pairs and
the SIGN of each ROSMAP interaction, from
``scripts/.../freeze_moderation_substrate.py``), this module re-fits the SAME
interaction estimand on SEA-AD for EXACTLY those frozen pairs and measures how
often the SEA-AD interaction sign agrees with the frozen ROSMAP sign. Sign
concordance is the primary replication metric.

The estimand is NOT re-derived here. ``fit_frozen_pairs`` slices each frozen
pair's per-subject expression vector out of the SEA-AD pseudobulk and calls the
DEPLOYED per-pair helper
:func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair`
(``cogn = b0 + b1*path + b2*gene + b3*(path*gene)`` OLS-HC3 with the
ill-conditioning guard), so the SEA-AD fit is byte-identical in procedure to the
ROSMAP fit that produced the frozen signs. Inputs are RAW (the estimand does no
standardization; the frozen ROSMAP substrate is raw-input based, and sign
concordance is invariant to centering/scaling, so raw inputs mirror the frozen
substrate exactly).

The composition-matched cognition-label null (which calibrates the observed
concordance against a permutation distribution) is a SEPARATE later task
(Task 5.2); this module computes only the OBSERVED counts and fractions, no
p-values.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray

from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.interaction_term_de import _fit_one_pair

logger = logging.getLogger(__name__)

__all__ = ["fit_frozen_pairs", "sign_concordance"]

# Column order of the per-frozen-pair SEA-AD fit table.
_FIT_COLUMNS = [
    "cell_type",
    "gene",
    "effect_sign",
    "beta_interaction",
    "beta_interaction_ci_lo_95",
    "beta_interaction_ci_hi_95",
    "n_used",
]


def _absent_row(ct_name: str, gene_name: str) -> dict:
    """NaN-sign row for a frozen pair whose CT or gene is absent from SEA-AD.

    No fit is attempted (there is no expression column to slice), so ``n_used``
    is 0. Should be 0 rows on real data since ROSMAP and SEA-AD share the same
    4785-gene panel and 31-supercluster axis.
    """
    return {
        "cell_type": ct_name,
        "gene": gene_name,
        "effect_sign": float("nan"),
        "beta_interaction": float("nan"),
        "beta_interaction_ci_lo_95": float("nan"),
        "beta_interaction_ci_hi_95": float("nan"),
        "n_used": 0,
    }


def fit_frozen_pairs(
    pseudobulk: NDArray,
    cell_types: list[str],
    genes: list[str],
    cogn: NDArray,
    path: NDArray,
    frozen_pairs: pd.DataFrame,
    *,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Fit the DEPLOYED interaction estimand for each frozen ``(CT, gene)`` pair.

    Pure core: no I/O. For each frozen pair, looks up ``ct_idx`` /``g_idx`` on the
    labeled pseudobulk axes, slices ``gene_vec = pseudobulk[:, ct_idx, g_idx]``,
    and calls
    :func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair`
    (the exact per-pair OLS-HC3 estimand that produced the frozen ROSMAP signs).
    The estimand is REUSED, never reimplemented.

    Parameters
    ----------
    pseudobulk
        SEA-AD per-(subject, CT, gene) pseudobulk. Shape ``(n_subj, n_ct, n_gene)``.
    cell_types
        Length-``n_ct`` labels for pseudobulk axis 1.
    genes
        Length-``n_gene`` labels for pseudobulk axis 2.
    cogn
        Length-``n_subj`` cognition outcome, ALREADY aligned to the pseudobulk
        row order (axis 0).
    path
        Length-``n_subj`` pathology, ALREADY aligned to the pseudobulk row order.
    frozen_pairs
        DataFrame with (at least) ``cell_type`` and ``gene`` columns; the frozen
        substrate's pre-registered pairs.
    n_jobs
        ``joblib.Parallel`` worker count across pairs (process-based ``loky``,
        matching :func:`fit_interaction_term_de`; the HC3 robust-covariance
        compute holds the GIL). Default ``-1`` (all cores). Routed through
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`
        so the inner pool drops to ``n_jobs=1`` when nested inside an outer
        loky pool (e.g. the composition-matched null's permutation pool),
        avoiding loky-inside-loky oversubscription.

    Returns
    -------
    pd.DataFrame
        One row per frozen pair, in ``frozen_pairs`` order, with columns
        ``cell_type, gene, effect_sign, beta_interaction,
        beta_interaction_ci_lo_95, beta_interaction_ci_hi_95, n_used``. A frozen
        pair whose ``cell_type``/``gene`` is absent from ``cell_types``/``genes``
        yields a NaN-sign row (``n_used=0``) and a warning.
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    cogn_arr = np.asarray(cogn, dtype=np.float64)
    path_arr = np.asarray(path, dtype=np.float64)
    if cogn_arr.shape != (n_subj,):
        raise ValueError(f"cogn shape {cogn_arr.shape} != (n_subj,)=({n_subj},)")
    if path_arr.shape != (n_subj,):
        raise ValueError(f"path shape {path_arr.shape} != (n_subj,)=({n_subj},)")
    if len(cell_types) != n_ct:
        raise ValueError(f"len(cell_types)={len(cell_types)} != n_ct={n_ct}")
    if len(genes) != n_gene:
        raise ValueError(f"len(genes)={len(genes)} != n_gene={n_gene}")

    ct_to_idx = {name: i for i, name in enumerate(cell_types)}
    gene_to_idx = {name: i for i, name in enumerate(genes)}

    pairs = list(
        zip(
            frozen_pairs["cell_type"].astype(str).tolist(),
            frozen_pairs["gene"].astype(str).tolist(),
        )
    )
    # Rows are filled by position so the output preserves frozen_pairs order even
    # though the present pairs are dispatched (and returned) as a compact batch.
    rows: list[dict | None] = [None] * len(pairs)
    present_positions: list[int] = []
    present_args: list[dict] = []
    for pos, (ct_name, gene_name) in enumerate(pairs):
        ct_idx = ct_to_idx.get(ct_name)
        g_idx = gene_to_idx.get(gene_name)
        if ct_idx is None or g_idx is None:
            logger.warning(
                "frozen pair (%s, %s) absent from SEA-AD axes "
                "(ct_present=%s, gene_present=%s) -> NaN-sign row",
                ct_name,
                gene_name,
                ct_idx is not None,
                g_idx is not None,
            )
            rows[pos] = _absent_row(ct_name, gene_name)
            continue
        present_positions.append(pos)
        present_args.append(
            {
                "ct_name": ct_name,
                "gene_name": gene_name,
                "cogn": cogn_arr,
                "path": path_arr,
                "gene_vec": pseudobulk_arr[:, ct_idx, g_idx],
            }
        )

    if present_args:
        # Drop the inner pool to n_jobs=1 when nested inside an outer loky pool
        # (e.g. the composition-matched null's permutation pool), mirroring
        # fit_interaction_term_de: loky-inside-loky oversubscribes the box.
        inner_n_jobs = resolve_inner_n_jobs(n_jobs)
        if inner_n_jobs == 1 or len(present_args) == 1:
            fitted = [_fit_one_pair(**args) for args in present_args]
        else:
            # Process-based loky mirrors fit_interaction_term_de: the HC3
            # robust-covariance compute holds the GIL, so threading serializes.
            fitted = Parallel(n_jobs=inner_n_jobs, backend="loky")(
                delayed(_fit_one_pair)(**args) for args in present_args
            )
        for pos, fit_row in zip(present_positions, fitted):
            rows[pos] = {col: fit_row[col] for col in _FIT_COLUMNS}

    return pd.DataFrame(rows, columns=_FIT_COLUMNS)


def sign_concordance(seaad_df: pd.DataFrame, frozen_df: pd.DataFrame) -> dict:
    """OBSERVED sign concordance of SEA-AD vs frozen ROSMAP interaction signs.

    Merges the SEA-AD per-pair signs onto the frozen ROSMAP signs by
    ``(cell_type, gene)`` and counts agreement. A pair is EVALUABLE when BOTH
    signs are finite and non-zero; it is CONCORDANT when
    ``sign(seaad) == sign(frozen)``. The concordance is reported over all
    evaluable pairs and, as the PRIMARY metric, restricted to the frozen
    ``sign_interpretable == True`` subset (pairs whose ROSMAP sign is itself
    statistically resolved, i.e. the interaction 95% CI excludes 0).

    No p-value is computed here; the composition-matched null that calibrates
    the observed concordance is a separate later task (Task 5.2).

    Parameters
    ----------
    seaad_df
        SEA-AD per-pair fits (``fit_frozen_pairs`` output); needs
        ``cell_type, gene, effect_sign``.
    frozen_df
        The frozen ROSMAP substrate; needs
        ``cell_type, gene, effect_sign, sign_interpretable``.

    Returns
    -------
    dict
        ``n_pairs_total`` (frozen pairs), ``n_evaluable_all``,
        ``n_concordant_all``, ``concordance_all``, and the same three restricted
        to the frozen ``sign_interpretable`` subset (``n_evaluable_interp``,
        ``n_concordant_interp``, ``concordance_interp`` -- PRIMARY), plus
        ``n_seaad_nan`` (frozen pairs with a NaN SEA-AD fit). A fraction over an
        empty denominator is ``nan``.
    """
    required_frozen = {"cell_type", "gene", "effect_sign", "sign_interpretable"}
    missing_frozen = required_frozen - set(frozen_df.columns)
    if missing_frozen:
        raise ValueError(
            f"frozen_df missing required columns: {sorted(missing_frozen)}"
        )
    required_seaad = {"cell_type", "gene", "effect_sign"}
    missing_seaad = required_seaad - set(seaad_df.columns)
    if missing_seaad:
        raise ValueError(
            f"seaad_df missing required columns: {sorted(missing_seaad)}"
        )

    merged = frozen_df[
        ["cell_type", "gene", "effect_sign", "sign_interpretable"]
    ].merge(
        seaad_df[["cell_type", "gene", "effect_sign"]],
        on=["cell_type", "gene"],
        how="left",
        suffixes=("_frozen", "_seaad"),
        validate="one_to_one",
    )

    frozen_sign = merged["effect_sign_frozen"].to_numpy(dtype=float)
    seaad_sign = merged["effect_sign_seaad"].to_numpy(dtype=float)
    interp = merged["sign_interpretable"].fillna(False).astype(bool).to_numpy()

    # Evaluable = both signs finite AND non-zero (NaN != 0 is True in numpy, so
    # the finite mask is what excludes NaN; the non-zero mask excludes exact 0).
    finite = np.isfinite(frozen_sign) & np.isfinite(seaad_sign)
    nonzero = (frozen_sign != 0) & (seaad_sign != 0)
    evaluable = finite & nonzero
    concordant = evaluable & (np.sign(frozen_sign) == np.sign(seaad_sign))

    n_eval_all = int(evaluable.sum())
    n_conc_all = int(concordant.sum())
    n_eval_interp = int((evaluable & interp).sum())
    n_conc_interp = int((concordant & interp).sum())

    def _frac(num: int, den: int) -> float:
        return float(num) / float(den) if den > 0 else float("nan")

    return {
        "n_pairs_total": int(len(frozen_df)),
        "n_evaluable_all": n_eval_all,
        "n_concordant_all": n_conc_all,
        "concordance_all": _frac(n_conc_all, n_eval_all),
        "n_evaluable_interp": n_eval_interp,
        "n_concordant_interp": n_conc_interp,
        "concordance_interp": _frac(n_conc_interp, n_eval_interp),
        "n_seaad_nan": int(np.isnan(seaad_sign).sum()),
    }
