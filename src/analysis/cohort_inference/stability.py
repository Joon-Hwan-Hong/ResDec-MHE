"""Subject-bootstrap stability selection wrapper for Tier-A cohort_inference methods.

Wraps any ``fit_<method>(pseudobulk, cohort_df, **kwargs)`` callable to also
produce a per-(CT, gene) ``selection_freq`` table: the fraction of
subject-bootstrap iterations where the (CT, gene) cell had ``q_storey``
strictly below ``q_threshold``.

Per-iteration recipe:

1. Sample ``n_subj`` indices WITH replacement from ``[0, n_subj)`` using the
   per-bootstrap RNG ``np.random.default_rng(seed + i)``.
2. Slice ``pseudobulk[indices, :, :]`` and ``cohort_df.iloc[indices]``
   (resetting the row index so the wrapped method sees a contiguous frame).
3. Call ``method_fn`` on the bootstrap subset with the same ``**kwargs`` the
   caller passed to the wrapped function.
4. For each (cell_type, gene), record the indicator
   ``q_storey < q_threshold`` (NaN q-values count as 0; not selected).
5. After all iterations, ``selection_freq[cell_type, gene]`` = mean of
   indicators across the ``n_bootstrap`` iterations.

Parallelism uses ``joblib.Parallel`` with ``backend="loky"`` and explicit
per-bootstrap seeds, which makes results reproducible regardless of
``n_jobs`` (subject to the wrapped method itself being deterministic for a
given subject subset; deterministic methods include the OLS / quantile
regression / GCM fits in the Tier-A suite).

Reference
---------
Meinshausen, N., & Bühlmann, P. (2010). Stability Selection. *Journal of the
Royal Statistical Society: Series B (Statistical Methodology)*, 72(4),
417-473. DOI: 10.1111/j.1467-9868.2010.00740.x.

The Meinshausen-Bühlmann formulation samples without replacement at half the
sample size; this implementation adapts the procedure to subject-bootstrap
WITH replacement at the full ``n_subj``. The substitution is intentional:
the Tier-A consensus context aggregates across methods that already shrink
toward zero under partial-pooling priors and the bootstrap variant matches
the design-document specification for this rework.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray

__all__ = ["with_stability"]


def _bootstrap_indices(n_subj: int, *, seed: int) -> NDArray:
    """Sample ``n_subj`` indices WITH replacement from ``[0, n_subj)``.

    Uses ``np.random.default_rng(seed)``; per-iteration seeds are managed
    by the caller as ``seed + i``.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(low=0, high=n_subj, size=n_subj, endpoint=False)


def _selection_indicator(
    df: pd.DataFrame, *, q_threshold: float
) -> pd.DataFrame:
    """Reduce a method DataFrame to per-(CT, gene) selection indicators.

    Returns a DataFrame with columns ``cell_type, gene, selected`` where
    ``selected`` is 1 when ``q_storey < q_threshold`` and 0 otherwise (NaN
    counts as 0 — not selected).
    """
    if "q_storey" not in df.columns:
        raise ValueError(
            "method_fn must return a DataFrame with a 'q_storey' column "
            "(see src/analysis/cohort_inference/README.md for the contract)."
        )
    if "cell_type" not in df.columns or "gene" not in df.columns:
        raise ValueError(
            "method_fn must return a DataFrame with 'cell_type' and 'gene' "
            "columns (see src/analysis/cohort_inference/README.md)."
        )
    q = df["q_storey"].to_numpy(dtype=np.float64)
    selected = np.where(np.isfinite(q) & (q < q_threshold), 1, 0).astype(np.int64)
    return pd.DataFrame(
        {
            "cell_type": df["cell_type"].to_numpy(),
            "gene": df["gene"].to_numpy(),
            "selected": selected,
        }
    )


def with_stability(
    method_fn: Callable[..., pd.DataFrame],
    *,
    n_bootstrap: int = 100,
    q_threshold: float = 0.10,
    n_jobs: int = -1,
    seed: int = 42,
) -> Callable[..., dict[str, pd.DataFrame]]:
    """Wrap a Tier-A method to also produce a per-(CT, gene) stability table.

    Parameters
    ----------
    method_fn
        A ``fit_<method>(pseudobulk, cohort_df, **kwargs)`` callable returning
        a DataFrame with at least ``cell_type, gene, q_storey`` columns.
    n_bootstrap
        Number of subject-bootstrap iterations. Default 100 per the
        Meinshausen-Bühlmann recommendation.
    q_threshold
        Storey q-value threshold for "selected". A (CT, gene) cell is
        counted as selected in iteration ``i`` iff its bootstrap-fit
        ``q_storey < q_threshold``. Default 0.10.
    n_jobs
        ``joblib.Parallel`` worker count. ``-1`` uses all available cores.
    seed
        Master RNG seed; per-bootstrap seed is ``seed + i`` for ``i`` in
        ``range(n_bootstrap)``.

    Returns
    -------
    Callable
        Wrapped function with the same call signature as ``method_fn`` that
        returns a dict ``{"main": method_fn(*args, **kwargs), "stability":
        DataFrame[cell_type, gene, selection_freq]}``. The stability frame
        carries ``df.attrs['n_bootstrap'] = n_bootstrap`` and
        ``df.attrs['q_threshold'] = q_threshold`` for downstream provenance.

        The wrapped function also accepts an optional ``precomputed_main``
        keyword: when given, it is used as the ``main`` result instead of
        recomputing ``method_fn`` on the unbootstrapped data (the bootstrap loop
        still refits per resample), letting a caller that already holds the main
        result avoid a redundant fit.
    """

    def wrapped(
        pseudobulk: NDArray | pd.DataFrame,
        cohort_df: pd.DataFrame,
        *args: Any,
        precomputed_main: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> dict[str, pd.DataFrame]:
        pseudobulk_arr = np.asarray(pseudobulk)
        if pseudobulk_arr.ndim != 3:
            raise ValueError(
                f"pseudobulk must be 3-D (n_subj, n_ct, n_gene); got shape "
                f"{pseudobulk_arr.shape}"
            )
        n_subj = pseudobulk_arr.shape[0]
        if len(cohort_df) != n_subj:
            raise ValueError(
                f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
            )

        # Main result on the unbootstrapped data. A caller that already holds it
        # (per-CT methods compute the native fit once for per_ct.csv, then
        # broadcast it) can pass ``precomputed_main`` to skip a redundant refit;
        # the bootstrap loop below still refits each resample.
        if precomputed_main is not None:
            main_df = precomputed_main
        else:
            main_df = method_fn(pseudobulk_arr, cohort_df, *args, **kwargs)

        # Build the (CT, gene) skeleton from the main frame so unseen pairs
        # in any bootstrap default to selection_freq = 0.
        skeleton = main_df[["cell_type", "gene"]].drop_duplicates().reset_index(
            drop=True
        )

        if n_bootstrap <= 0:
            stability_df = skeleton.assign(selection_freq=0.0)
            stability_df.attrs["n_bootstrap"] = int(n_bootstrap)
            stability_df.attrs["q_threshold"] = float(q_threshold)
            return {"main": main_df, "stability": stability_df}

        def _one_iter(boot_seed: int) -> pd.DataFrame:
            indices = _bootstrap_indices(n_subj, seed=boot_seed)
            pb_boot = pseudobulk_arr[indices, :, :]
            # ``cohort_df.iloc`` followed by ``reset_index`` gives the wrapped
            # method a contiguous 0..n_subj-1 row index — required because
            # several Tier-A methods convert columns to NumPy arrays in row
            # order and would otherwise see duplicated index labels.
            cohort_boot = cohort_df.iloc[indices].reset_index(drop=True)
            boot_df = method_fn(pb_boot, cohort_boot, *args, **kwargs)
            return _selection_indicator(boot_df, q_threshold=q_threshold)

        per_iter = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_one_iter)(seed + i) for i in range(n_bootstrap)
        )

        # Sum-then-divide via groupby on a stacked frame; aligns on
        # (cell_type, gene) so unseen pairs in a given iteration contribute 0.
        stacked = pd.concat(per_iter, axis=0, ignore_index=True)
        sums = stacked.groupby(["cell_type", "gene"], as_index=False)[
            "selected"
        ].sum()
        merged = skeleton.merge(sums, on=["cell_type", "gene"], how="left")
        merged["selected"] = merged["selected"].fillna(0).astype(np.int64)
        merged["selection_freq"] = merged["selected"].to_numpy(
            dtype=np.float64
        ) / float(n_bootstrap)
        stability_df = merged[["cell_type", "gene", "selection_freq"]]
        stability_df.attrs["n_bootstrap"] = int(n_bootstrap)
        stability_df.attrs["q_threshold"] = float(q_threshold)

        return {"main": main_df, "stability": stability_df}

    return wrapped
