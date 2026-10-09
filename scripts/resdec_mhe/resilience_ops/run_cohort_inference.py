"""Unified driver for the 8 Tier-A cohort_inference statistical methods.

Dispatches one of the 8 helpers in :mod:`src.analysis.cohort_inference`,
applies the Meinshausen-Buhlmann subject-bootstrap stability wrapper, and
writes ``per_ct_gene.csv`` (always; per-CT methods broadcast to all genes
within each CT for cross-method-consensus parity), ``per_ct.csv`` (only
for the per-CT-only helpers ``causal_forest`` and ``mmd_permutation``),
``stability.csv``, and ``provenance.json`` under
``outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference/<method>/``.

A ``ManifestRecord`` is appended for each emitted CSV under
``tier="cohort_inference"`` so downstream Tier-D consensus audits
(``cross_method_consensus_audit.py`` queries ``file_type="per_ct_gene"``)
discover every method uniformly.

Per-CT helpers (causal_forest, mmd_permutation):
- Helper natively returns one row per CT.
- Driver broadcasts the per-CT row to per-(CT, gene) so the consensus audit
  treats them as gene-uninformative methods (effect_size, p, q identical
  across genes within each CT). The original per-CT row is also written to
  ``per_ct.csv`` for downstream readers that want the un-broadcast view.
- Stability runs on the broadcast frame so ``with_stability`` (which
  requires ``cell_type`` + ``gene`` columns) works uniformly.

Bayesian (long run): NumPyro NUTS 4 chains x 2000 draws on n_subj=516,
n_ct=31, n_gene=4785. Estimated ~3 hr; launched via tmux per
``feedback_long_runs_need_tmux.md``. The driver itself does NOT spawn
tmux — it is the binary launched inside the tmux session.

Two distinct bootstraps (do not conflate):

- INNER (method-specific): the helper's own ``n_bootstrap`` / ``n_perm``
  (quant=300, formal_mediation=1000, mmd=1000 perm, per_gene_cmi=100 perm).
  This is the ONLY source of those methods' p-value / CI and is load-bearing.
  The driver does NOT override it — each helper keeps its documented default —
  but the value is surfaced into provenance.json + the start-of-run log so it
  is auditable (see ``INNER_BOOTSTRAP``).
- OUTER (``--stability-bootstrap``): the Meinshausen-Buhlmann subject-bootstrap
  in ``with_stability`` that only produces the cosmetic ``selection_freq``
  column. Defaults to 0 (skip), a DEVIATION matching bayesian_hierarchical —
  see ``main`` / design doc §5. The deprecated ``--n-bootstrap`` alias maps to
  ``--stability-bootstrap``.

Per-helper joblib backend (measured GIL-bound status; see each helper's
``n_jobs`` docstring): loky for quantile_regression / formal_mediation /
interaction_term_de / mmd_permutation / per_gene_cmi (GIL-bound IRLS / HC3 /
Python permutation loops); threading for gcm_independence (default OLS releases
the GIL) and causal_forest (econml spawns sklearn-internal parallelism).

Usage:
    PYTHONPATH=$PWD uv run python scripts/resdec_mhe/resilience_ops/run_cohort_inference.py \
        --method interaction_term_de
"""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.cohort_inference import (  # noqa: E402
    bayesian_hierarchical,
    causal_forest,
    formal_mediation,
    gcm_independence,
    interaction_term_de,
    mmd_permutation,
    per_gene_cmi,
    quantile_regression,
)
from src.analysis.cohort_inference.stability import with_stability  # noqa: E402
from src.analysis.extract_helpers import (  # noqa: E402
    append_extraction_manifest_record,
    git_sha,
    write_provenance,
)
from src.analysis.manifest import config_hash_of, is_stale  # noqa: E402
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("run_cohort_inference")

_DEFAULT_OUT_BASE = (
    _ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cohort_inference"
)
_DEFAULT_MANIFEST = (
    _ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "manifest.json"
)
_DEFAULT_PRECOMPUTED = _ROOT / "data/precomputed"
_DEFAULT_GENE_NAMES = _ROOT / "data/precomputed/gene_names.npy"
_DEFAULT_COHORT_PARQUET = _ROOT / "cache/metadata_cohort_filtered.parquet"

# Deployed ROSMAP column names. They are the helper defaults too; naming them
# here lets the driver tell a default run from a retargeted one without
# repeating the literals at each use site.
_DEFAULT_OUTCOME_COL = "cogn_global"
_DEFAULT_PATHOLOGY_COL = "gpath"

# Helper -> (callable, per_ct_only bool, citation list)
METHOD_DISPATCH: dict[str, tuple[object, bool, list[dict[str, str]]]] = {
    "interaction_term_de": (
        interaction_term_de.fit_interaction_term_de,
        False,
        [
            {
                "author": "MacKinnon & White",
                "venue": "Journal of Econometrics 29(3)",
                "title": "Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties",
                "id": "DOI 10.1016/0304-4076(85)90158-7",
            },
        ],
    ),
    "formal_mediation": (
        formal_mediation.fit_formal_mediation,
        False,
        [
            {
                "author": "Imai, Keele, Tingley",
                "venue": "Psychological Methods 15(4)",
                "title": "A general approach to causal mediation analysis",
                "id": "PMID 20954780; DOI 10.1037/a0020761",
            },
            {
                "author": "Sobel",
                "venue": "Sociological Methodology 13",
                "title": "Asymptotic confidence intervals for indirect effects in structural equation models",
                "id": "DOI 10.2307/270723",
            },
        ],
    ),
    "quantile_regression": (
        quantile_regression.fit_quantile_regression,
        False,
        [
            {
                "author": "Koenker & Bassett",
                "venue": "Econometrica 46(1)",
                "title": "Regression quantiles",
                "id": "DOI 10.2307/1913643",
            },
        ],
    ),
    "gcm_independence": (
        gcm_independence.fit_gcm,
        False,
        [
            {
                "author": "Shah & Peters",
                "venue": "Annals of Statistics 48(3)",
                "title": "The hardness of conditional independence testing and the generalised covariance measure",
                "id": "DOI 10.1214/19-AOS1857",
            },
        ],
    ),
    "mmd_permutation": (
        mmd_permutation.fit_mmd_permutation,
        True,
        [
            {
                "author": "Gretton, Borgwardt, Rasch, Scholkopf, Smola",
                "venue": "JMLR 13",
                "title": "A kernel two-sample test",
                "id": "JMLR 13:723-773 (2012)",
            },
        ],
    ),
    "causal_forest": (
        causal_forest.fit_causal_forest,
        True,
        [
            {
                "author": "Athey, Tibshirani, Wager",
                "venue": "Annals of Statistics 47(2)",
                "title": "Generalized random forests",
                "id": "Annals of Statistics 47(2):1148-1178 (2019)",
            },
        ],
    ),
    "bayesian_hierarchical": (
        bayesian_hierarchical.fit_bayesian_hierarchical,
        False,
        [
            {
                "author": "Phan, Pradhan, Jankowiak",
                "venue": "arXiv",
                "title": "Composable effects for flexible and accelerated probabilistic programming in NumPyro",
                "id": "arXiv:1912.11554",
            },
            {
                "author": "Gelman et al.",
                "venue": "Bayesian Data Analysis 3rd ed., Ch. 5",
                "title": "Hierarchical models / partial pooling",
                "id": "BDA3 (2013)",
            },
        ],
    ),
    "per_gene_cmi": (
        per_gene_cmi.fit_per_gene_cmi,
        False,
        [
            {
                "author": "Frenzel & Pompe",
                "venue": "Physical Review Letters 99(20)",
                "title": "Partial mutual information for coupling analysis of multivariate time series",
                "id": "DOI 10.1103/PhysRevLett.99.204101",
            },
            {
                "author": "Vejmelka & Hlavackova-Schindler",
                "venue": "Physical Review E 82(6)",
                "title": "Mutual information estimation in higher dimensions",
                "id": "DOI 10.1103/PhysRevE.82.067201",
            },
        ],
    ),
}

# Per-method backend (for the start-of-run log + provenance audit trail). The
# authoritative backend string lives in each helper's Parallel call; this map
# mirrors it for observability so the log shows which backend each method used.
# See the per-helper ``n_jobs`` docstrings for the measured GIL-bound rationale.
BACKEND_BY_METHOD: dict[str, str] = {
    "interaction_term_de": "loky",
    "formal_mediation": "loky",
    "quantile_regression": "loky",
    "mmd_permutation": "loky",
    "per_gene_cmi": "loky",
    "gcm_independence": "threading",
    "causal_forest": "threading",
    "bayesian_hierarchical": "n/a",  # NumPyro NUTS, no joblib per-cell pool
}


def _inner_bootstrap_for(method: str) -> dict[str, int]:
    """Return the method's INNER (method-specific) bootstrap/perm DEFAULT(s).

    Derived live from the leaf helper's signature so it cannot drift from the
    helper's actual default. The INNER bootstrap is the helper's own
    ``n_bootstrap`` (quant CI, formal_mediation ACME CI) or ``n_perm``
    (mmd / per_gene_cmi permutation null) — the ONLY source of those methods'
    p-value / CI. It is distinct from the OUTER ``--stability-bootstrap``
    (selection_freq) and is NOT overridden by the driver: this function only
    REPORTS the value so it lands in provenance + the log rather than being
    invisibly hardcoded in the helper.

    Returns an empty dict for methods with no inner resampling (gcm /
    interaction_term_de / causal_forest analytic p; bayesian posterior).
    """
    helper_fn = METHOD_DISPATCH[method][0]
    sig = inspect.signature(helper_fn)
    out: dict[str, int] = {}
    for name in ("n_bootstrap", "n_perm"):
        if name in sig.parameters:
            default = sig.parameters[name].default
            if isinstance(default, int):
                out[name] = default
    return out


def _ver(pkg: str) -> str:
    """Return installed version of ``pkg`` or ``"unknown"`` (best-effort)."""
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _filter_kwargs_for_helper(
    helper: Callable[..., object], kwargs: dict[str, object],
) -> dict[str, object]:
    """Return only the entries of ``kwargs`` that ``helper`` declares as parameters.

    The 8 Tier-A helpers do not share a single common keyword set
    (e.g. ``fit_gcm`` does not take ``seed``, ``fit_bayesian_hierarchical``
    does not take ``n_jobs``). The driver therefore prepares a superset of
    kwargs for the bootstrap-stability wrapper and uses
    :func:`inspect.signature` to drop entries the leaf helper does not
    accept *before* the wrapper forwards them. Filtering here keeps the
    leaf helpers strict — passing an undeclared kwarg directly to a helper
    will raise :class:`TypeError`, surfacing real bugs (typos in arg names,
    forgotten kwargs after a refactor) instead of silently swallowing them
    via ``**_unused_kwargs``.

    Parameters
    ----------
    helper
        Callable whose signature determines the accepted keyword set. Both
        ``KEYWORD_ONLY`` and ``POSITIONAL_OR_KEYWORD`` parameters are
        considered acceptable; ``VAR_KEYWORD`` (``**kwargs``) is NOT — a
        helper that wants to opt out of strictness must declare ``**kwargs``
        explicitly and accept the cost.
    kwargs
        The keyword arguments the driver wants to pass.

    Returns
    -------
    dict
        Subset of ``kwargs`` with only keys present in ``helper``'s signature.
    """
    sig = inspect.signature(helper)
    accepted = {
        name for name, param in sig.parameters.items()
        if param.kind in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    }
    return {k: v for k, v in kwargs.items() if k in accepted}


def _broadcast_per_ct_to_per_ct_gene(
    df_per_ct: pd.DataFrame, *, gene_names: list[str]
) -> pd.DataFrame:
    """Broadcast a per-CT result row across every gene within that CT.

    Per-CT helpers (causal_forest, mmd_permutation) emit one row per CT.
    For cross-method consensus parity (the consensus audit queries
    ``file_type=per_ct_gene``), broadcast each per-CT row across all
    ``gene_names`` so the helper participates uniformly. The broadcast row
    has constant ``effect_size``, ``effect_sign``, ``p``, ``q_storey``,
    ``q_per_ct_bh`` across every gene within that CT.
    """
    if "cell_type" not in df_per_ct.columns:
        raise ValueError(
            "per-CT result missing 'cell_type' column; got "
            f"{list(df_per_ct.columns)}"
        )
    if "gene" in df_per_ct.columns:
        raise ValueError(
            "per-CT result already has a 'gene' column; broadcasting would "
            "produce duplicates. Caller logic error."
        )
    rows: list[pd.DataFrame] = []
    for _, row in df_per_ct.iterrows():
        rep = pd.DataFrame(
            {col: [row[col]] * len(gene_names) for col in df_per_ct.columns}
        )
        rep["gene"] = gene_names
        rows.append(rep)
    out = pd.concat(rows, axis=0, ignore_index=True)
    cols = ["cell_type", "gene"] + [
        c for c in out.columns if c not in ("cell_type", "gene")
    ]
    return out[cols]


def _wrap_per_ct_helper(helper_fn, *, gene_names: list[str]):
    """Adapt a per-CT helper into a per-(CT, gene) callable.

    The bootstrap stability wrapper requires ``cell_type`` AND ``gene`` in
    the helper's output. For per-CT helpers, the adapter calls the helper
    then broadcasts the result across ``gene_names``. The adapter's name and
    qualname are preserved so traceback / logger output identifies the
    underlying helper.
    """

    def adapted(*args, **kwargs):
        df_per_ct = helper_fn(*args, **kwargs)
        return _broadcast_per_ct_to_per_ct_gene(
            df_per_ct, gene_names=gene_names
        )

    adapted.__name__ = getattr(helper_fn, "__name__", "per_ct_helper")
    adapted.__qualname__ = getattr(helper_fn, "__qualname__", "per_ct_helper")
    adapted.__wrapped__ = helper_fn  # type: ignore[attr-defined]
    return adapted


def _utc_now_iso() -> str:
    """ISO 8601 UTC timestamp with second precision (canonical schema)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_inputs(
    *,
    cohort_parquet: Path,
    precomputed_dir: Path,
    gene_names_npy: Path,
    n_jobs: int | None,
    outcome_col: str = _DEFAULT_OUTCOME_COL,
    pathology_col: str = _DEFAULT_PATHOLOGY_COL,
) -> tuple[np.ndarray, pd.DataFrame, list[str], list[str]]:
    """Load pseudobulk + cohort_df + gene/ct names with row-aligned ordering.

    ``outcome_col`` / ``pathology_col`` name the two columns the helpers read.
    They are validated HERE as well as inside each helper so a mistyped column
    fails before the pseudobulk load, which is the expensive half.
    """
    if not cohort_parquet.is_file():
        raise FileNotFoundError(
            f"cohort metadata parquet missing: {cohort_parquet}; "
            "run scripts/resdec_mhe/resilience_ops/cache_metadata.py first"
        )
    if not gene_names_npy.is_file():
        raise FileNotFoundError(f"gene_names missing: {gene_names_npy}")
    if not precomputed_dir.is_dir():
        raise FileNotFoundError(
            f"precomputed dir missing: {precomputed_dir}"
        )

    cohort_df = pd.read_parquet(cohort_parquet)
    if "ROSMAP_IndividualID" not in cohort_df.columns:
        raise ValueError(
            "cohort parquet missing 'ROSMAP_IndividualID' column"
        )
    if outcome_col not in cohort_df.columns:
        raise ValueError(
            f"cohort parquet missing '{outcome_col}' column; it holds "
            f"{sorted(cohort_df.columns)[:12]}..."
        )
    if pathology_col not in cohort_df.columns:
        raise ValueError(
            f"cohort parquet missing '{pathology_col}' column; it holds "
            f"{sorted(cohort_df.columns)[:12]}..."
        )

    cohort_df = cohort_df.reset_index(drop=True)
    subject_ids = cohort_df["ROSMAP_IndividualID"].astype(str).tolist()
    n_finite = int(
        np.isfinite(pd.to_numeric(cohort_df[outcome_col], errors="coerce"))
        .to_numpy()
        .sum()
    )
    logger.info(
        "cohort: %d subjects loaded from %s; outcome '%s' finite for %d of them, "
        "pathology '%s'",
        len(subject_ids), cohort_parquet, outcome_col, n_finite, pathology_col,
    )

    gene_names = list(np.load(gene_names_npy, allow_pickle=True))
    cell_type_names = list(CELL_TYPE_ORDER)
    logger.info("gene_names: %d (%s ... %s); cell_type_names: %d",
                len(gene_names), gene_names[0], gene_names[-1],
                len(cell_type_names))

    pseudobulk = load_pseudobulk_matrix(
        precomputed_dir=precomputed_dir,
        subject_ids=subject_ids,
        n_jobs=n_jobs,
    )
    logger.info("pseudobulk loaded: shape=%s, dtype=%s",
                pseudobulk.shape, pseudobulk.dtype)
    n_subj, n_ct, n_gene = pseudobulk.shape
    if n_ct != len(cell_type_names):
        raise ValueError(
            f"pseudobulk n_ct={n_ct} != len(CELL_TYPE_ORDER)="
            f"{len(cell_type_names)}"
        )
    if n_gene != len(gene_names):
        raise ValueError(
            f"pseudobulk n_gene={n_gene} != len(gene_names)={len(gene_names)}"
        )
    if n_subj != len(cohort_df):
        raise ValueError(
            f"pseudobulk n_subj={n_subj} != len(cohort_df)={len(cohort_df)}"
        )

    n_nan = int(np.isnan(pseudobulk).any(axis=(1, 2)).sum())
    if n_nan:
        logger.warning(
            "pseudobulk: %d/%d subjects have at least one NaN cell across the "
            "(CT, gene) pseudobulk grid (per-(CT, gene) NaN drop applied "
            "downstream by the helper).",
            n_nan, n_subj,
        )

    return pseudobulk, cohort_df, cell_type_names, gene_names


def _run_one_method(
    *,
    method: str,
    pseudobulk: np.ndarray,
    cohort_df: pd.DataFrame,
    cell_type_names: list[str],
    gene_names: list[str],
    n_bootstrap: int,
    q_threshold: float,
    n_jobs: int,
    seed: int,
    quant_se_method: str = "analytic",
    outcome_col: str = _DEFAULT_OUTCOME_COL,
    pathology_col: str = _DEFAULT_PATHOLOGY_COL,
    covariate_cols: tuple[str, ...] | list[str] = (),
    ct_covariate_cols: dict[str, list[str]] | None = None,
    helper_overrides: dict[str, object] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None, float]:
    """Dispatch to the named helper, apply with_stability, return outputs.

    Returns:
        (result_dict, per_ct_native, runtime_sec)
        - result_dict: dict with keys 'main' (per-(CT, gene) DataFrame) and
          'stability' (per-(CT, gene) selection_freq).
        - per_ct_native: original per-CT result for the per-CT-only helpers
          (used to write per_ct.csv); ``None`` for per-(CT, gene) helpers.
        - runtime_sec: wall-clock seconds for the wrapped fit (main +
          n_bootstrap iterations).

    ``quant_se_method`` defaults to ``"analytic"`` to match the driver's
    ``--quant-se-method`` argparse default; it only affects
    ``quantile_regression`` (where it maps to the helper's ``se_method``)
    and is dropped by ``_filter_kwargs_for_helper`` for the other 7 helpers,
    none of which declare ``se_method``. The production caller in ``main()``
    always passes it explicitly, so behavior is unchanged; the default only
    keeps the helper callable without the kwarg.

    ``covariate_cols`` / ``ct_covariate_cols`` name cohort_df columns added as
    main effects (donor-level, and per cell type). Only the helpers that declare
    them accept them; naming a covariate for any other helper raises rather than
    being dropped by the kwarg filter, because a silently unadjusted fit would
    be labelled adjusted. Empty (the default) forwards nothing.

    ``helper_overrides`` are extra keyword arguments for the leaf helper, held to
    the same rule: a name the helper does not declare raises.
    """
    if method not in METHOD_DISPATCH:
        raise ValueError(
            f"unknown method '{method}'; expected one of "
            f"{sorted(METHOD_DISPATCH)}"
        )
    helper_fn, per_ct_only, _citations = METHOD_DISPATCH[method]

    # Helper kwargs: superset across all 8 Tier-A helpers. Each helper has a
    # different accepted-keyword set (e.g. fit_gcm has no `seed`,
    # fit_bayesian_hierarchical has no `n_jobs`); _filter_kwargs_for_helper
    # drops entries the leaf helper does not declare so the helpers stay
    # strict (unknown kwargs at the leaf raise TypeError, surfacing typos
    # and forgotten kwargs after a refactor). Per-CT-only helpers
    # (causal_forest, mmd_permutation) do not accept `gene_names`, so it is
    # only included when the helper is per-(CT, gene).
    helper_kwargs: dict[str, object] = {
        "cell_type_names": cell_type_names,
        "n_jobs": n_jobs,
        "seed": seed,
        # Which columns of cohort_df carry the outcome and the pathology. All 8
        # helpers declare both, so the filter below keeps them for every method;
        # they are listed here rather than at each call site so a new helper that
        # forgets them fails loudly at the leaf instead of silently reading the
        # deployed defaults.
        "outcome_col": outcome_col,
        "pathology_col": pathology_col,
        # quantile_regression-only: choice of inter-quantile SE. Other helpers
        # do not declare `se_method`, so _filter_kwargs_for_helper drops it for
        # them (and TypeError would surface if it leaked to one that didn't).
        "se_method": quant_se_method,
    }
    if not per_ct_only:
        helper_kwargs["gene_names"] = gene_names
    covariate_kwargs: dict[str, object] = {}
    if covariate_cols:
        covariate_kwargs["covariate_cols"] = list(covariate_cols)
    if ct_covariate_cols:
        covariate_kwargs["ct_covariate_cols"] = dict(ct_covariate_cols)
    if covariate_kwargs:
        accepted = _filter_kwargs_for_helper(helper_fn, covariate_kwargs)
        if accepted.keys() != covariate_kwargs.keys():
            raise ValueError(
                f"{method} does not accept covariates "
                f"{sorted(set(covariate_kwargs) - set(accepted))}"
            )
        helper_kwargs.update(covariate_kwargs)
    helper_kwargs = _filter_kwargs_for_helper(helper_fn, helper_kwargs)
    if helper_overrides:
        accepted = _filter_kwargs_for_helper(helper_fn, dict(helper_overrides))
        if accepted.keys() != helper_overrides.keys():
            raise ValueError(
                f"{method} does not accept {sorted(set(helper_overrides) - set(accepted))}"
            )
        helper_kwargs.update(accepted)

    # Time the full method cost: the per-CT native fit (for per-CT helpers) plus
    # the stability-wrapped call. Timing only the wrapped call would report ~0 for
    # per-CT methods, whose real cost is the native fit now reused as the main.
    t0 = time.time()
    # For per-CT helpers, capture the native per-CT result first: it is written
    # to per_ct.csv AND broadcast to per-(CT, gene) to serve as the stability
    # wrapper's main result, so the helper is fit once here rather than a second
    # time inside the wrapper.
    per_ct_native: pd.DataFrame | None = None
    precomputed_main: pd.DataFrame | None = None
    if per_ct_only:
        logger.info("computing per-CT native result for %s before stability",
                    method)
        per_ct_native = helper_fn(pseudobulk, cohort_df, **helper_kwargs)
        precomputed_main = _broadcast_per_ct_to_per_ct_gene(
            per_ct_native, gene_names=gene_names
        )

    # Build the function the stability wrapper sees.
    if per_ct_only:
        method_fn = _wrap_per_ct_helper(helper_fn, gene_names=gene_names)
    else:
        method_fn = helper_fn

    wrapped = with_stability(
        method_fn,
        n_bootstrap=n_bootstrap,
        q_threshold=q_threshold,
        n_jobs=n_jobs,
        seed=seed,
    )

    logger.info(
        "running %s (with_stability OUTER stability_bootstrap=%d, "
        "q_threshold=%.3f, n_jobs=%d)",
        method, n_bootstrap, q_threshold, n_jobs,
    )
    result = wrapped(
        pseudobulk, cohort_df, precomputed_main=precomputed_main, **helper_kwargs
    )
    runtime_sec = time.time() - t0
    logger.info("%s runtime: %.2f sec (native fit + main + %d OUTER stability "
                "bootstrap)", method, runtime_sec, n_bootstrap)
    return result, per_ct_native, runtime_sec


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--method", required=True, choices=sorted(METHOD_DISPATCH),
        help="One of the 8 Tier-A cohort_inference methods.",
    )
    p.add_argument(
        "--stability-bootstrap", type=int, default=0,
        help="OUTER subject-bootstrap iterations for the with_stability "
             "wrapper (produces the cosmetic per-(CT, gene) selection_freq "
             "column ONLY). Default 0 = skip the outer loop; selection_freq "
             "becomes an all-zeros placeholder, consistent with "
             "bayesian_hierarchical (DEVIATION FROM PLAN, see design doc §5). "
             "This does NOT change any method's p-value / CI — those come "
             "from each helper's INNER bootstrap (quant=300 etc.), which is "
             "surfaced into provenance + the start-of-run log.",
    )
    p.add_argument(
        "--n-bootstrap", type=int, default=None, dest="n_bootstrap_deprecated",
        help="DEPRECATED alias for --stability-bootstrap (the OUTER stability "
             "loop). Retained for backward-compat; emits a deprecation log "
             "line and maps to --stability-bootstrap. Prefer "
             "--stability-bootstrap.",
    )
    p.add_argument(
        "--q-threshold", type=float, default=0.10,
        help="Storey q-value cutoff for the stability indicator. "
             "Default 0.10.",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Master RNG seed propagated to helper + stability.",
    )
    p.add_argument(
        "--quant-se-method", choices=("analytic", "bootstrap"),
        default="analytic",
        help="quantile_regression ONLY: inter-quantile SE method for the "
             "Delta_delta p-value/CI. 'analytic' (default) = Koenker 2005 "
             "asymptotic SE (no floor); 'bootstrap' = subject-level resampling "
             "(structurally floor-limited at 2/(B+1), cannot clear FDR at "
             "~126K tests). Ignored by the other 7 methods. Surfaced into the "
             "EFFECTIVE CONFIG log + provenance.json.",
    )
    p.add_argument(
        "--n-jobs", type=int, default=-1,
        help="joblib worker count (helper + stability). Default -1 (all cores).",
    )
    p.add_argument(
        "--out-base", type=Path, default=_DEFAULT_OUT_BASE,
        help="Base directory; outputs go to <out-base>/<method>/.",
    )
    p.add_argument(
        "--manifest-path", type=Path, default=_DEFAULT_MANIFEST,
        help="Manifest JSON path; one record appended per emitted CSV.",
    )
    p.add_argument(
        "--cohort-parquet", type=Path, default=_DEFAULT_COHORT_PARQUET,
        help="Cohort metadata parquet (ROSMAP_IndividualID + covariates).",
    )
    p.add_argument(
        "--outcome-col", default=_DEFAULT_OUTCOME_COL,
        help="Column of the cohort parquet holding the outcome the pathology "
             "moderation is measured against. Default 'cogn_global', the "
             "global cognitive composite at the last visit before death. Point "
             "it at a rate-of-decline column to ask which cell types moderate "
             "pathology against the RATE instead of the level; the column must "
             "hold that quantity, since every downstream artifact is labelled "
             "by this name.",
    )
    p.add_argument(
        "--pathology-col", default=_DEFAULT_PATHOLOGY_COL,
        help="Column of the cohort parquet holding the pathology burden. "
             "Default 'gpath'.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_DEFAULT_PRECOMPUTED,
        help="Per-subject pseudobulk .pt directory.",
    )
    p.add_argument(
        "--gene-names-npy", type=Path, default=_DEFAULT_GENE_NAMES,
        help="gene_names.npy (length n_gene, axis-2 of pseudobulk).",
    )
    p.add_argument(
        "--load-jobs", type=int, default=None,
        help="Threads for the per-subject pseudobulk loader; default min(8, ncpu).",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Overwrite existing outputs. Without --force, the script "
             "skips when the output is fresh per the manifest, or errors "
             "if the file exists but no manifest record found.",
    )
    args = p.parse_args()

    method = args.method
    out_dir = args.out_base / method
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve the OUTER stability-bootstrap count, honoring the deprecated
    # --n-bootstrap alias. The deprecated flag (if explicitly passed) wins and
    # emits a deprecation line so old launch scripts keep working but the user
    # is steered to --stability-bootstrap.
    stability_bootstrap = args.stability_bootstrap
    if args.n_bootstrap_deprecated is not None:
        logger.warning(
            "--n-bootstrap is DEPRECATED; it sets the OUTER stability loop. "
            "Mapping --n-bootstrap=%d to --stability-bootstrap=%d. Prefer "
            "--stability-bootstrap going forward.",
            args.n_bootstrap_deprecated, args.n_bootstrap_deprecated,
        )
        stability_bootstrap = args.n_bootstrap_deprecated

    # INNER (method-specific) bootstrap/perm default(s) — surfaced for the log
    # + provenance so the load-bearing p-value/CI source is auditable rather
    # than invisibly hardcoded in the helper. NOT overridden by the driver.
    inner_bootstrap = _inner_bootstrap_for(method)
    backend = BACKEND_BY_METHOD.get(method, "unknown")

    # quant-only inter-quantile SE method (Koenker 2005 analytic vs bootstrap).
    # For non-quant methods this is reported as "n/a" so the config line stays
    # uniform; the helper-kwargs filter drops it for those methods.
    quant_se_method = (
        args.quant_se_method if method == "quantile_regression" else "n/a"
    )

    logger.info("=== run_cohort_inference: method=%s ===", method)
    logger.info("out_dir=%s", out_dir)
    logger.info(
        "EFFECTIVE CONFIG | method=%s backend=%s n_jobs=%d seed=%d "
        "q_threshold=%.3f | outcome=%s pathology=%s "
        "| OUTER stability_bootstrap=%d (selection_freq only) "
        "| INNER %s | quant_se_method=%s | max_iter=%s",
        method, backend, args.n_jobs, args.seed, args.q_threshold,
        args.outcome_col, args.pathology_col,
        stability_bootstrap,
        (", ".join(f"{k}={v}" for k, v in inner_bootstrap.items())
         if inner_bootstrap else "none (analytic p / posterior)"),
        quant_se_method,
        5000 if method == "quantile_regression" else "n/a",
    )
    if method == "quantile_regression" and args.quant_se_method == "analytic":
        logger.info(
            "quant_se_method=analytic: p/CI from Koenker 2005 asymptotic "
            "inter-quantile SE (no bootstrap floor); inner n_bootstrap=%d is "
            "UNUSED for inference under analytic SE.",
            inner_bootstrap.get("n_bootstrap", 0),
        )
    if stability_bootstrap == 0:
        logger.info(
            "stability_bootstrap=0: OUTER selection_freq loop skipped "
            "(all-zeros placeholder, consistent with bayesian_hierarchical); "
            "method p-value/CI unaffected (driven by INNER bootstrap above)."
        )

    # Pre-flight: --force / is_stale skip semantics. Builds the basis-config
    # dict (the parameters that determine staleness) BEFORE loading
    # pseudobulk so the skip path is fast. This SAME basis_config is later
    # passed to ``append_extraction_manifest_record`` so the
    # ``is_stale`` check on the next run finds a matching hash. Method-
    # specific defaults (n_estimators / n_chains etc.) are folded in below
    # so re-runs with different helper-level overrides also re-run.
    per_ct_gene_path = out_dir / "per_ct_gene.csv"
    stability_path = out_dir / "stability.csv"
    per_ct_path = out_dir / "per_ct.csv"
    # NOTE: the basis-hash key is kept as ``n_bootstrap`` (mapping to the OUTER
    # stability count) for backward-compat with already-computed methods'
    # is_stale hash on disk; renaming the key would invalidate every existing
    # manifest record. The default 0 matches bayesian_hierarchical's on-disk
    # n_bootstrap=0.
    basis_config: dict[str, object] = {
        "method": method,
        "n_bootstrap": stability_bootstrap,
        "q_threshold": args.q_threshold,
        "seed": args.seed,
        "n_jobs": args.n_jobs,
    }
    # A retargeted run answers a DIFFERENT question and must never be skipped as
    # fresh against a level-target artifact, so the column names enter the
    # staleness basis. They enter ONLY when non-default: adding two keys
    # unconditionally would change the hash of every already-computed method and
    # force the whole deployed consensus to recompute. The default path's
    # basis_config is therefore unchanged, key for key and value for value.
    if args.outcome_col != _DEFAULT_OUTCOME_COL:
        basis_config["outcome_col"] = args.outcome_col
    if args.pathology_col != _DEFAULT_PATHOLOGY_COL:
        basis_config["pathology_col"] = args.pathology_col
    # Fold method-specific helper defaults into the basis hash so a re-run
    # with a different helper-level parameter (e.g. causal_forest's
    # n_estimators / min_samples_leaf / top_k_genes) is correctly flagged as
    # stale by the next run's is_stale check.
    if method == "bayesian_hierarchical":
        # Mirrors the leaf helper's defaults (see fit_bayesian_hierarchical
        # signature). The actual chain run reports back the realized values
        # via main_df.attrs and overwrites these in `config` below for
        # provenance.json — the basis hash here uses the requested values.
        basis_config["n_chains"] = 4
        basis_config["n_samples"] = 2000
        basis_config["n_warmup"] = 1000
    elif method == "causal_forest":
        # Mirrors fit_causal_forest's defaults (n_estimators=200,
        # min_samples_leaf=10, top_k_genes=5). When the helper signature
        # gains new tuning parameters, this dict and the helper signature
        # must be kept in sync.
        basis_config["n_estimators"] = 200
        basis_config["min_samples_leaf"] = 10
        basis_config["top_k_genes"] = 5
    if not args.force:
        if per_ct_gene_path.is_file():
            if args.manifest_path.is_file() and not is_stale(
                args.manifest_path,
                per_ct_gene_path,
                config_hash_of(basis_config),
            ):
                logger.info(
                    "Output is fresh per manifest (path + config_hash match); "
                    "skipping. Pass --force to rerun."
                )
                return 0
            raise FileExistsError(
                f"{per_ct_gene_path} exists but no fresh manifest record. "
                "Pass --force to overwrite, or remove the file manually."
            )
    else:
        # --force: delete any pre-existing outputs so manifest records refer
        # to fresh data (avoids stale config_hash colliding with a stale CSV).
        for p_ in (per_ct_gene_path, stability_path, per_ct_path):
            if p_.is_file():
                p_.unlink()
                logger.info("--force: removed stale %s", p_)

    # Load inputs.
    pseudobulk, cohort_df, cell_type_names, gene_names = _load_inputs(
        cohort_parquet=args.cohort_parquet,
        precomputed_dir=args.precomputed_dir,
        gene_names_npy=args.gene_names_npy,
        n_jobs=args.load_jobs,
        outcome_col=args.outcome_col,
        pathology_col=args.pathology_col,
    )

    # Run the method. ``n_bootstrap`` here is the OUTER stability count
    # (selection_freq); the INNER method bootstrap is the helper's own default
    # and is NOT passed through (helper_kwargs omits it), so each method keeps
    # its load-bearing inner bootstrap (quant=300 etc.).
    result, per_ct_native, runtime_sec = _run_one_method(
        method=method,
        pseudobulk=pseudobulk,
        cohort_df=cohort_df,
        cell_type_names=cell_type_names,
        gene_names=gene_names,
        n_bootstrap=stability_bootstrap,
        q_threshold=args.q_threshold,
        n_jobs=args.n_jobs,
        seed=args.seed,
        quant_se_method=args.quant_se_method,
        outcome_col=args.outcome_col,
        pathology_col=args.pathology_col,
    )

    # Write outputs. Paths were pre-allocated above for the --force /
    # is_stale skip path; reuse them so manifest records and skip-check use
    # the SAME path strings.
    main_df = result["main"]
    stability_df = result["stability"]
    main_df.to_csv(per_ct_gene_path, index=False)
    stability_df.to_csv(stability_path, index=False)
    logger.info("wrote per_ct_gene.csv: rows=%d cols=%d -> %s",
                len(main_df), main_df.shape[1], per_ct_gene_path)
    logger.info("wrote stability.csv: rows=%d -> %s",
                len(stability_df), stability_path)

    per_ct_emitted = per_ct_native is not None
    if per_ct_emitted:
        per_ct_native.to_csv(per_ct_path, index=False)
        logger.info("wrote per_ct.csv: rows=%d -> %s",
                    len(per_ct_native), per_ct_path)

    # Provenance / manifest config dicts. ``basis_config`` (built pre-load
    # for the is_stale check) is the canonical hash basis; ``config``
    # extends it with data-shape metadata for provenance.json. The two MUST
    # share the same hash so the next run's is_stale check finds the record
    # — see ``append_extraction_manifest_record`` call below which passes
    # ``basis_config`` (NOT the data-shape-extended dict) so the hash is
    # stable across runs that produce identical-shape outputs.
    # Provenance config = hash-basis + data shape + AUDIT-ONLY keys. The audit
    # keys (stability_bootstrap / inner_bootstrap / backend / max_iter) are
    # added to provenance ONLY, not basis_config, so the is_stale hash stays
    # stable for already-computed methods. They make the load-bearing INNER
    # bootstrap + the chosen backend visible to a future reader instead of
    # being invisibly hardcoded in the helper.
    config: dict[str, object] = {
        **basis_config,
        "n_subj": int(pseudobulk.shape[0]),
        "n_ct": int(pseudobulk.shape[1]),
        "n_gene": int(pseudobulk.shape[2]),
        # OUTER stability loop (alias of basis_config['n_bootstrap'], named
        # unambiguously for provenance readers).
        "stability_bootstrap": int(stability_bootstrap),
        # Which columns the fit actually read. Recorded unconditionally here (a
        # provenance reader should never have to infer the estimand from a key's
        # absence) but only conditionally in basis_config above, which is what
        # the staleness hash is taken over.
        "outcome_col": args.outcome_col,
        "pathology_col": args.pathology_col,
        # INNER method-specific bootstrap/perm default(s) — the source of the
        # method's p-value / CI (e.g. quant n_bootstrap=300).
        "inner_bootstrap": inner_bootstrap,
        "backend": backend,
    }
    if method == "quantile_regression":
        # max_iter is a quant-only IRLS cap; surface its (unchanged) default.
        config["max_iter"] = 5000
        # Inter-quantile SE method (analytic Koenker 2005 vs bootstrap). Added
        # to provenance ONLY (not basis_config) so the is_stale hash stays
        # stable for already-computed methods; this records which inference
        # path produced the p-value/CI on disk.
        config["quant_se_method"] = args.quant_se_method
    bayesian_attrs: dict[str, object] = {}
    if method == "bayesian_hierarchical":
        # Surface NumPyro convergence metadata into provenance + the
        # acceptance gate (verify_acceptance.py reads rhat_max_hyperparams).
        # Realized n_chains/n_samples/n_warmup may differ from the basis
        # defaults if the helper internally adapts; provenance reports the
        # realized values, but the basis hash uses the requested defaults
        # so the is_stale skip remains stable across runs.
        attrs = dict(getattr(main_df, "attrs", {}))
        for k in (
            "rhat_max_hyperparams", "n_chains", "n_samples", "n_warmup",
        ):
            if k in attrs:
                bayesian_attrs[k] = attrs[k]
        config.update(
            {
                "n_chains_actual": int(attrs.get("n_chains", 4)),
                "n_samples_actual": int(attrs.get("n_samples", 2000)),
                "n_warmup_actual": int(attrs.get("n_warmup", 1000)),
            }
        )
    deps = {
        "statsmodels": _ver("statsmodels"),
        "joblib": _ver("joblib"),
        "scipy": _ver("scipy"),
        "numpy": _ver("numpy"),
        "pandas": _ver("pandas"),
        "econml": _ver("econml") if method == "causal_forest" else "n/a",
        "numpyro": _ver("numpyro") if method == "bayesian_hierarchical" else "n/a",
        "jax": _ver("jax") if method == "bayesian_hierarchical" else "n/a",
    }
    _, per_ct_only, citations = METHOD_DISPATCH[method]
    produced_at = _utc_now_iso()
    extra: dict[str, object] = {
        # OUTER stability bootstrap actually realized (the wrapper echoes its
        # n_bootstrap into attrs; falls back to the resolved request).
        "n_bootstrap_actual": int(
            stability_df.attrs.get("n_bootstrap", stability_bootstrap)
        ),
        "q_threshold_actual": float(stability_df.attrs.get("q_threshold", args.q_threshold)),
        "per_ct_only_helper": bool(per_ct_only),
        # INNER method bootstrap + backend echoed at top level for quick grep.
        "inner_bootstrap": inner_bootstrap,
        "backend": backend,
        "outcome_col": args.outcome_col,
        "pathology_col": args.pathology_col,
    }
    if method == "quantile_regression":
        extra["quant_se_method"] = args.quant_se_method
    if bayesian_attrs:
        extra["bayesian_diagnostics"] = bayesian_attrs

    write_provenance(
        out_dir,
        method=method,
        config=config,
        deps=deps,
        lit_citations=citations,
        runtime_sec=runtime_sec,
        produced_at=produced_at,
        splitter=None,
        extra=extra,
    )
    logger.info("wrote provenance.json -> %s", out_dir / "provenance.json")

    # Manifest records (one per emitted CSV).
    sha = git_sha(_ROOT)
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    csv_outputs: list[Path] = [per_ct_gene_path, stability_path]
    if per_ct_emitted:
        csv_outputs.append(per_ct_path)
    for csv_path in csv_outputs:
        append_extraction_manifest_record(
            args.manifest_path,
            tier="cohort_inference",
            method=method,
            out_npz=csv_path,
            # basis_config (NOT the data-shape-extended dict) so the
            # is_stale check on the next run matches across identical-shape
            # outputs.
            config=basis_config,
            git_sha=sha,
            produced_at=produced_at,
            runtime_sec=runtime_sec,
            deps=deps,
            lit_citations=citations,
        )
        logger.info("manifest record appended: tier=cohort_inference, "
                    "method=%s, file_type=%s", method, csv_path.stem)

    logger.info("DONE: %s in %.2f sec", method, runtime_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
