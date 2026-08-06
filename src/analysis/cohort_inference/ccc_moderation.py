"""Directed ligand-receptor channel moderation: per-channel parametric test of
whether a directed CCC channel score moderates the pathology-to-cognition slope
above a composition-and-size confound baseline.

Per channel, fits OLS with HC3 robust standard errors on a 10-column design:

    cogn = b0 + b1*gpath + b2*Xz + b3*(gpath*Xz)
           + b4*comp_s + b5*comp_t + b6*size
           + b7*(gpath*comp_s) + b8*(gpath*comp_t) + b9*(gpath*size) + eps

The target coefficient ``beta_int`` is ``b3``, the ``gpath*Xz`` interaction at
design-column index 3.

The composition (source/target subclass fractions) and size confounds, both as main
effects and as their own ``gpath`` interactions, absorb moderation that is driven by
cell-type abundance or library depth rather than by the directed channel itself.
``X`` (the channel score) and the three confounds are z-scored inside the fit;
``gpath`` stays raw so ``beta_int`` is on the channel-score scale per unit ``gpath``.

An optional ``gpath_squared`` flag (default OFF) APPENDS a ``gpath**2`` confound
column at the end, making the design 11 columns. It exists because the deployed
permutation null is non-uniform: curvature in the cognition-pathology relationship
that a design linear in ``gpath`` leaves in the residual is what breaks the shuffle,
and it is why the SEA-AD CCC replication is uninterpretable (EXP-092). It is
APPENDED so that ``_BETA_INT_COL`` keeps addressing ``gpath*Xz`` in every consumer,
and it defaults OFF because the registered ROSMAP result (EXP-070) was computed
under the linear specification. The two arms are meant to be reported beside each
other, not swapped.

Mirrors the NaN-guard and ``conf_int`` style of
:func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair` and
reuses :func:`src.analysis.cohort_inference._design.is_ill_conditioned` and
:func:`src.analysis.cohort_inference._helpers.consensus_sign`.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import joblib
import hashlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from numpy.typing import NDArray

from src.analysis.cohort_inference._design import is_ill_conditioned
from src.analysis.cohort_inference._helpers import consensus_sign
from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

# Directed-channel key: (source, target, ligand_complex, receptor_complex).
_CHANNEL_KEYS = ["source", "target", "ligand_complex", "receptor_complex"]
# CT-pair key, the prefix of the channel key used by the impute-weak rule.
_PAIR_KEYS = ["source", "target"]

# Design-column index of the gpath*Xz interaction (the moderation target b3).
_BETA_INT_COL = 3

# Condition-number cutoff for the z-scored 10-column CCC design, a validated
# non-binding safety net rather than a tuned knee. On the real cohort (n=516,
# 10542 tested channels) the z-scored design never produces a coefficient
# blow-up: max |beta_int| = 1.15 across all tested channels, and cross-pairs
# (source != target) sit at condition number ~18-30, four+ orders of magnitude
# below 1e3. (This differs from the gene-level 4-column [1, gpath, gene,
# gpath*gene] design, where near-constant-gene ill-conditioning drove |beta| to
# ~580k and 1e3 is the binding knee; see _design.COND_THRESHOLD.) The only
# structural ill-conditioning here is a self-pair, where source == target makes
# comp_s == comp_t exactly and the dual composition adjustment rank-deficient;
# that case is handled by the reduced-model branch in fit_ccc_channel (one
# composition term), not by this guard. The per-column variance floor in
# is_ill_conditioned remains the catch for a degenerate constant predictor.
CCC_COND_THRESHOLD = 1e3

# Substrate S6 excitatory / inhibitory split (exact cell_type_order names).
_S6_EXCITATORY = (
    "Deep-layer intratelencephalic",
    "Upper-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b",
)
_S6_INHIBITORY = (
    "MGE interneuron",
    "CGE interneuron",
    "LAMP5-LHX6 and Chandelier",
)

# Minimum finite permutation draws below which a channel's p_perm is flagged
# unreliable in its status (Section 5 of the design).
_PERM_RELIABLE_MIN = 100


def _zscore(v: NDArray) -> NDArray:
    """Z-score ``v``; mean-center only when the standard deviation is 0."""
    s = float(np.std(v))
    return (v - float(np.mean(v))) / s if s > 0 else v - float(np.mean(v))


def _nan_row() -> dict:
    """All-NaN result row, returned for an unusable or under-powered channel."""
    return {
        k: float("nan")
        for k in (
            "beta_int",
            "se_int",
            "ci_lo_95",
            "ci_hi_95",
            "t_stat",
            "p_hc3",
            "effect_sign",
        )
    }


def load_cell_counts(
    pt_dir: str | Path,
    subject_ids: Sequence[str],
) -> pd.DataFrame:
    """Load raw per-subject per-cell-type counts, keyed by name, from the ``.pt`` files.

    For each subject, reads ``cell_counts`` (a per-cell-type-name integer count
    vector aligned positionally to ``cell_type_order``) from the precomputed
    ``{subject_id}.pt`` and assembles the RAW counts into a subject-by-name
    frame. Cell types are keyed by NAME over the union of names seen across
    subjects (insertion order), so a name absent from a subject's
    ``cell_type_order`` is treated as a raw count of ``0``.

    Parameters
    ----------
    pt_dir
        Directory holding one ``{subject_id}.pt`` per subject. Each ``.pt`` is a
        dict (loaded with ``weights_only=False``) carrying ``cell_type_order``
        (a list of cell-type-name strings) and ``cell_counts`` (an int tensor
        aligned positionally to ``cell_type_order``).
    subject_ids
        Ordered cohort subject ids; the rows of the returned frame follow this
        order.

    Returns
    -------
    pandas.DataFrame
        Index ``subject_ids`` in order. Columns are one per cell-type name over
        the union of names seen across subjects (insertion order). Values are
        the raw count for that name, ``0`` for a name absent from the subject.
    """
    pt_dir = Path(pt_dir)
    subject_ids = list(subject_ids)

    per_subject_counts: list[dict[str, int]] = []
    name_union: list[str] = []
    seen: set[str] = set()
    for sid in subject_ids:
        try:
            rec = torch.load(pt_dir / f"{sid}.pt", weights_only=False)
        except Exception as e:
            raise RuntimeError(f"failed to load cell counts from {sid}.pt: {e}") from e
        order = list(rec["cell_type_order"])
        counts = np.asarray(rec["cell_counts"])
        per_subject_counts.append(dict(zip(order, counts.tolist())))
        for name in order:
            if name not in seen:
                seen.add(name)
                name_union.append(name)

    data = {
        name: np.array([c.get(name, 0) for c in per_subject_counts])
        for name in name_union
    }
    return pd.DataFrame(data, index=subject_ids)


def counts_to_confounds(counts: pd.DataFrame) -> pd.DataFrame:
    """Transform raw per-name cell counts into log1p composition and size confounds.

    Pure transform with no file IO. Given a raw-count frame (as from
    :func:`load_cell_counts`), emits one ``log1p_{name}`` column per input column
    ``name`` in the same order, plus ``log1p_total`` of the per-subject row sum.
    A count of ``0`` (a name absent from a subject) maps to ``log1p(0) == 0.0``.

    Parameters
    ----------
    counts
        Subject-by-name raw integer counts; columns are cell-type names.

    Returns
    -------
    pandas.DataFrame
        Index preserved from ``counts``. Columns are one ``log1p_{name}`` per
        input column ``name`` (same order), then ``log1p_total``.
    """
    data = {
        f"log1p_{name}": np.log1p(counts[name].to_numpy(dtype=float))
        for name in counts.columns
    }
    data["log1p_total"] = np.log1p(counts.sum(axis=1).to_numpy(dtype=float))
    return pd.DataFrame(data, index=counts.index)


def build_confounds(
    pt_dir: str | Path,
    subject_ids: Sequence[str],
) -> pd.DataFrame:
    """Build per-subject log1p cell-count composition and size confounds.

    Composes :func:`load_cell_counts` (raw per-name counts from each
    ``{subject_id}.pt``) with :func:`counts_to_confounds` (the log1p transform),
    emitting ``log1p`` of each named count plus ``log1p`` of the total. Cell
    types are keyed by NAME, the identity crosswalk from the 31-name precomputed
    order onto the moderation model's confound block, so a name absent from a
    subject's ``cell_type_order`` is treated as count 0 and its ``log1p`` is
    exactly ``0.0``.

    Parameters
    ----------
    pt_dir
        Directory holding one ``{subject_id}.pt`` per subject. Each ``.pt`` is a
        dict (loaded with ``weights_only=False``) carrying ``cell_type_order``
        (a list of cell-type-name strings) and ``cell_counts`` (an int tensor
        aligned positionally to ``cell_type_order``).
    subject_ids
        Ordered cohort subject ids; the rows of the returned frame follow this
        order.

    Returns
    -------
    pandas.DataFrame
        Index ``subject_ids`` in order. Columns are one ``log1p_{name}`` per
        cell-type name over the union of names seen across subjects, plus
        ``log1p_total``. ``log1p_{name}`` is ``np.log1p`` of that name's count
        (0 for a name absent from the subject), and ``log1p_total`` is
        ``np.log1p`` of the subject's total cell count.
    """
    return counts_to_confounds(load_cell_counts(pt_dir, subject_ids))


def assemble_channel_matrix(
    liana_dir: str | Path,
    subject_ids: Sequence[str],
    S6: Iterable[str],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Assemble a subject-by-channel ``lr_means`` matrix under the impute-weak rule.

    Reads one ``liana_{subject_id}.parquet`` per subject from ``liana_dir``, keeps
    only rows whose ``source`` and ``target`` both fall in the substrate set
    ``S6``, and pivots ``lr_means`` into a subject-by-channel wide matrix. A
    channel is the directed tuple
    ``(source, target, ligand_complex, receptor_complex)``.

    The impute-weak missingness rule distinguishes a below-detection-floor
    channel from a never-captured CT-pair. For subject ``i`` a CT-pair ``(s, t)``
    is "present" iff it appears as any ``source -> target`` row in ``i``'s
    filtered parquet. For each channel ``c = (s, t, L, R)``:

    - ``(s, t)`` present and the ``(L, R)`` row exists: the row's ``lr_means``
      (a detected value).
    - ``(s, t)`` present but the ``(L, R)`` row is absent: ``0.0`` (an imputed
      below-floor value).
    - ``(s, t)`` not present: ``NaN`` (the CT-pair was not captured for ``i``).

    Parameters
    ----------
    liana_dir
        Directory holding one ``liana_{subject_id}.parquet`` per subject.
    subject_ids
        Ordered cohort subject ids; the rows of ``Xwide`` follow this order.
    S6
        Substrate cell-type set; only rows with ``source`` and ``target`` both
        in ``S6`` are kept.

    Returns
    -------
    Xwide
        Subject-by-channel ``pandas.DataFrame``, index ``subject_ids`` in order,
        columns a ``MultiIndex`` over
        ``(source, target, ligand_complex, receptor_complex)``, values the
        post-imputation ``lr_means``.
    n_detected
        ``pandas.Series`` indexed by channel: the count of subjects whose
        ``(L, R)`` row actually appears in the parquet (the detected entries,
        before imputation).
    n_used
        ``pandas.Series`` indexed by channel: the count of subjects with a
        non-NaN value after imputation (detected plus imputed below-floor).
    """
    liana_dir = Path(liana_dir)
    subject_ids = list(subject_ids)
    S6 = set(S6)

    long_frames = []
    present_pairs: dict[str, set] = {}
    for sid in subject_ids:
        df = pd.read_parquet(liana_dir / f"liana_{sid}.parquet")
        df = df[df["source"].isin(S6) & df["target"].isin(S6)]
        present_pairs[sid] = set(map(tuple, df[_PAIR_KEYS].to_numpy()))
        frame = df[_CHANNEL_KEYS + ["lr_means"]].copy()
        frame["subject_id"] = sid
        long_frames.append(frame)

    long = pd.concat(long_frames, ignore_index=True)

    # Fail loud on a duplicated (subject, channel) row: the pivot assumes one
    # lr_means per (subject, channel), so a duplicate signals malformed input.
    dup = long.duplicated(subset=["subject_id"] + _CHANNEL_KEYS, keep=False)
    if dup.any():
        offenders = long.loc[dup, ["subject_id"] + _CHANNEL_KEYS].drop_duplicates()
        raise ValueError(
            f"Duplicate (subject, channel) rows in LIANA input "
            f"({int(dup.sum())} rows, {len(offenders)} keys); first:\n"
            f"{offenders.head().to_string(index=False)}"
        )

    # Original pre-impute pivot: NaN wherever a (subject, channel) row is absent.
    # pivot (not pivot_table) raises on a duplicate index/column pair, double-
    # guarding the check above.
    original = long.pivot(index="subject_id", columns=_CHANNEL_KEYS, values="lr_means")
    original = original.reindex(subject_ids)
    n_detected = original.notna().sum(axis=0)

    # Impute-weak: below-floor 0.0 where the CT-pair is present but the (L, R)
    # row is absent; leave NaN where the CT-pair was not captured at all. Build
    # the subject-by-channel pair-presence mask once and impute in one pass.
    col_pairs = list(zip(*[original.columns.get_level_values(i) for i in (0, 1)]))
    pair_present = pd.DataFrame(
        [[pair in present_pairs[sid] for pair in col_pairs] for sid in subject_ids],
        index=subject_ids,
        columns=original.columns,
        dtype=bool,
    )
    Xwide = original.mask(pair_present & original.isna(), 0.0)

    n_used = Xwide.notna().sum(axis=0)
    return Xwide, n_detected, n_used


def _build_ccc_design(
    *,
    cogn: NDArray,
    gpath: NDArray,
    X: NDArray,
    comp_s: NDArray,
    comp_t: NDArray,
    size: NDArray,
    min_n: int,
    gpath_squared: bool = False,
) -> tuple[NDArray, NDArray, NDArray] | None:
    """The moderation design matrix, built ONCE and shared by every consumer.

    Returns ``(cogn_valid, D, valid_mask)`` or ``None`` when the channel has fewer than
    ``min_n`` valid rows or the design is ill-conditioned.

    Extracted so :func:`fit_ccc_channel` and :func:`freedman_lane_null_channel` cannot
    drift: a Freedman-Lane null that dropped a column from a SEPARATELY constructed
    design would silently test a different coefficient than the one reported, and the
    two would agree on every synthetic fixture that happened to use the non-self-pair
    branch. ``beta_int`` is column ``_BETA_INT_COL`` in BOTH branches, which is the
    invariant the reduced model's column deletion depends on.

    ``gpath_squared`` APPENDS a ``gpath**2`` confound column at the END of whichever
    branch is taken. It is appended rather than inserted precisely so ``_BETA_INT_COL``
    keeps pointing at ``gpath*Xz``: every consumer indexes the reported coefficient, the
    reduced model and the permutation null by that constant, so inserting a column would
    silently re-point all three at a different term.

    **Why it exists, and why it defaults to False.** The deployed permutation null is
    non-uniform, which is what makes the SEA-AD CCC replication uninterpretable
    (EXP-092): the cognition-pathology relationship carries curvature that a design
    linear in ``gpath`` leaves in the residual, so shuffling does not produce the
    intended null. A quadratic term absorbs it. **The default is False because turning
    it on changes what the reported moderation coefficient is adjusted for, and the
    linear specification is what the registered ROSMAP result (EXP-070) was computed
    under.** The two are meant to be run and reported BESIDE each other, not swapped.

    Only the main effect is added. A ``gpath**2 * Xz`` term would make the MODERATION
    itself curvature-dependent, which is a different scientific claim and is not what a
    non-uniform null calls for.
    """
    cogn = np.asarray(cogn, float)
    gpath = np.asarray(gpath, float)
    X = np.asarray(X, float)
    comp_s = np.asarray(comp_s, float)
    comp_t = np.asarray(comp_t, float)
    size = np.asarray(size, float)
    valid = (
        np.isfinite(cogn)
        & np.isfinite(gpath)
        & np.isfinite(X)
        & np.isfinite(comp_s)
        & np.isfinite(comp_t)
        & np.isfinite(size)
    )
    # The SAME minimum the channel-selection gate applies, threaded in rather than
    # restated. These were two independent constants: the caller advertised an
    # ``n_min`` while this function enforced its own 50, so lowering the caller's
    # value passed channels through selection only for every fit to return nan.
    if int(valid.sum()) < min_n:
        return None
    c = cogn[valid]
    g = gpath[valid]
    # Z-score over the contributing (valid) subjects only (design Section 2):
    # z-scoring before masking would let a pair-absent subject's NaN propagate
    # through the mean/std and void the whole channel.
    x = _zscore(X[valid])
    cs = _zscore(comp_s[valid])
    ct = _zscore(comp_t[valid])
    sz = _zscore(size[valid])
    if np.array_equal(cs, ct):
        # Self-pair / identical source and target composition: comp_s == comp_t
        # makes the dual composition adjustment rank-deficient, so use one
        # composition term (the correct specification for an autocrine channel).
        # beta_int stays at design column 3 (the gpath*Xz interaction).
        D = np.column_stack([np.ones(c.size), g, x, g * x, cs, sz, g * cs, g * sz])
    else:
        D = np.column_stack(
            [np.ones(c.size), g, x, g * x, cs, ct, sz, g * cs, g * ct, g * sz]
        )
    if gpath_squared:
        # Appended, never inserted: see the note on _BETA_INT_COL above.
        D = np.column_stack([D, g**2])
    if is_ill_conditioned(D, cond_threshold=CCC_COND_THRESHOLD):
        return None
    return c, D, valid


def fit_ccc_channel(
    *,
    cogn: NDArray,
    gpath: NDArray,
    X: NDArray,
    comp_s: NDArray,
    comp_t: NDArray,
    size: NDArray,
    min_n: int = 50,
    gpath_squared: bool = False,
) -> dict:
    """Fit the 10-column confound-adjusted OLS-HC3 moderation model for one channel.

    Fits ``cogn = b0 + b1*gpath + b2*Xz + b3*(gpath*Xz) + b4*comp_s + b5*comp_t
    + b6*size + b7*(gpath*comp_s) + b8*(gpath*comp_t) + b9*(gpath*size) + eps``
    via :func:`statsmodels.api.OLS` with ``fit(cov_type="HC3")`` and reports the
    test of ``b3 != 0`` (the ``gpath*Xz`` interaction at design-column index 3).

    HC3 (MacKinnon-White) is a heteroskedasticity-robust SE estimator, used here
    because the per-subject CCC scores carry variance heterogeneity (varying
    per-subject cell counts drive sampling-noise variance), violating the
    homoskedasticity assumption of default OLS SEs.

    ``X`` (the directed channel score) and the three confounds ``comp_s``,
    ``comp_t``, ``size`` are z-scored inside the function over the contributing
    (valid) subjects only, after the non-finite rows are masked out; ``gpath``
    stays raw.

    When ``comp_s`` and ``comp_t`` are identical after z-scoring (a self /
    autocrine channel, where source and target are the same cell type so the
    two composition confounds are the same column), the dual composition
    adjustment is rank-deficient. The fit then drops the duplicate ``comp_t``
    and ``gpath*comp_t`` columns and uses the reduced 8-column design
    ``[1, gpath, Xz, gpath*Xz, comp_s, size, gpath*comp_s, gpath*size]``, the
    correct single-composition specification for an autocrine channel. The
    moderation target stays at design-column index 3 in both designs, so
    ``beta_int`` is read identically.

    Parameters
    ----------
    cogn
        Per-subject cognition outcome.
    gpath
        Per-subject pathology covariate (kept raw, not z-scored).
    X
        Per-subject directed-channel score (z-scored inside the fit).
    comp_s
        Per-subject source-subclass composition confound (z-scored).
    comp_t
        Per-subject target-subclass composition confound (z-scored).
    size
        Per-subject library-size confound (z-scored).

    Returns
    -------
    dict
        Result row with keys ``beta_int`` (OLS estimate of b3), ``se_int`` (HC3
        SE of b3), ``ci_lo_95`` / ``ci_hi_95`` (95% CI bounds for b3 from
        ``res.conf_int(alpha=0.05)``, z-based under HC3 since statsmodels sets
        ``use_t=False``, so internally consistent with ``t_stat`` / ``p_hc3``),
        ``t_stat`` (HC3 t-statistic for b3), ``p_hc3`` (two-sided p-value for
        b3 != 0), and ``effect_sign`` (``np.sign(b3)`` with +1 at exact 0, per
        the consensus contract). All keys are NaN when the channel has fewer
        than 50 valid rows, the design is ill-conditioned, or the fit returns a
        non-finite p/t.
    """
    built = _build_ccc_design(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
        min_n=min_n, gpath_squared=gpath_squared,
    )
    if built is None:
        return _nan_row()
    c, D, _valid = built
    try:
        res = sm.OLS(c, D).fit(cov_type="HC3")
        b = float(res.params[_BETA_INT_COL])
        se = float(res.bse[_BETA_INT_COL])
        t = float(res.tvalues[_BETA_INT_COL])
        p = float(res.pvalues[_BETA_INT_COL])
    except (np.linalg.LinAlgError, ValueError):
        return _nan_row()
    if not (np.isfinite(p) and np.isfinite(t)):
        return _nan_row()
    ci = np.asarray(res.conf_int(alpha=0.05))
    return {
        "beta_int": b,
        "se_int": se,
        "ci_lo_95": float(ci[_BETA_INT_COL, 0]),
        "ci_hi_95": float(ci[_BETA_INT_COL, 1]),
        "t_stat": t,
        "p_hc3": p,
        "effect_sign": float(consensus_sign(b)),
    }


def _permute_within_strata(
    x: NDArray, strata: NDArray, rng: np.random.Generator
) -> NDArray:
    """Permute ``x`` among subjects within each stratum, preserving per-stratum sets."""
    x_perm = np.asarray(x, float).copy()
    for lab in np.unique(strata):
        pos = np.flatnonzero(strata == lab)
        x_perm[pos] = x_perm[rng.permutation(pos)]
    return x_perm


def freedman_lane_null_channel(
    *,
    cogn: NDArray,
    gpath: NDArray,
    X: NDArray,
    comp_s: NDArray,
    comp_t: NDArray,
    size: NDArray,
    strata: NDArray | None = None,
    n_perm: int = 1000,
    seed: int = 42,
    min_n: int = 50,
    gpath_squared: bool = False,
) -> tuple[float, int]:
    """Freedman-Lane permutation null for the moderation coefficient (D200, #427).

    WHY THIS EXISTS. :func:`permutation_null_channel` permutes ``X`` itself, which
    decorrelates ``X`` from EVERY fixed variable including ``gpath`` (measured: mean
    ``|r(X, gpath)|`` 0.356 falling to 0.146). The design is linear in ``gpath`` with no
    ``gpath^2``, so any curvature in the pathology-to-cognition relation projects onto
    ``gpath*Xz`` in the OBSERVED fit and CANNOT in the permuted one. The null is
    therefore anti-conservative for exactly the channels whose ``X`` tracks pathology,
    which is what four of the seven testable SEA-AD regions showed (EXP-092).

    THE PROCEDURE, per draw:
      1. Fit the REDUCED model, the full design with the ``gpath*Xz`` column REMOVED and
         every other column (``gpath``, ``Xz``, both composition terms, ``size`` and all
         the ``gpath*nuisance`` interactions) RETAINED.
      2. Permute the reduced model's RESIDUALS within the composition strata.
      3. Add them back to the reduced model's FITTED values to form a null outcome.
      4. Refit the FULL design to that null outcome and read ``beta_int``.

    Because only the outcome is rebuilt, every predictor keeps its observed values and
    its observed correlations with every other predictor. ``r(X, gpath)`` is preserved
    exactly, which is the property the X-permutation destroys.

    THE ESTIMAND IS UNCHANGED. ``beta_int`` is the same coefficient of the same design as
    :func:`fit_ccc_channel` reports, so a p-value from here is directly comparable with
    every deployed effect size.

    **IT DOES NOT FIX THE CURVATURE LEAK, AND IT IS WORSE THAN THE X-PERMUTATION AT IT.**
    Measured (D202) with the true interaction at zero, ``r(X, gpath) = 0.35``, curvature
    present, n=120 over 25 channels: mean p **0.0291** with **92%** below 0.05, against
    the X-permutation's 0.0734 / 72% and a nominal 5%. The reason is that this permutes
    the reduced model's residuals within COMPOSITION strata, while the curvature lives in
    the residual's dependence on ``gpath``. Composition strata are not gpath strata, so
    the shuffle destroys exactly the structure that produces the leak in the observed
    fit, and the null cannot absorb what the observed coefficient does.

    Modelling the curvature is what works (mean p 0.4022 in the same experiment), and
    that is an estimand change requiring approval, tracked in #427.

    **USE THIS** where the NUISANCE COVARIANCE is the problem, i.e. where an
    X-permutation would break a correlation among predictors that the observed fit
    relies on. **DO NOT USE IT** as a remedy for functional-form misspecification, which
    is what the deployed CCC defect is.

    Returns ``(p_perm, n_finite_perm)`` with the same Phipson-Smyth form the X-permutation
    uses: ``(1 + #{|beta_perm| >= |beta_obs|}) / (n_finite_perm + 1)``.
    """
    # NOTE: this Freedman-Lane variant does not take `return_draws`; the deployed
    # X-permutation null does. Freedman-Lane was measured WORSE and rejected (D202), so
    # there is no live question its draws would answer.
    design = _build_ccc_design(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
        min_n=min_n, gpath_squared=gpath_squared,
    )
    if design is None:
        return float("nan"), 0
    c_valid, D_full, valid = design

    beta_obs = fit_ccc_channel(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
        min_n=min_n, gpath_squared=gpath_squared,
    )["beta_int"]
    if not np.isfinite(beta_obs):
        return float("nan"), 0

    # The reduced design: drop ONLY the tested interaction column.
    D_red = np.delete(D_full, _BETA_INT_COL, axis=1)
    try:
        red = sm.OLS(c_valid, D_red).fit()
    except Exception:
        return float("nan"), 0
    fitted = np.asarray(red.fittedvalues, dtype=float)
    resid = np.asarray(red.resid, dtype=float)

    if strata is None:
        strata_valid = np.zeros(c_valid.size, dtype=int)
    else:
        strata_valid = np.asarray(strata)[valid]

    rng = np.random.default_rng(seed)
    perm = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        y_null = fitted + _permute_within_strata(resid, strata_valid, rng)
        try:
            perm[i] = sm.OLS(y_null, D_full).fit().params[_BETA_INT_COL]
        except Exception:
            perm[i] = np.nan

    finite = perm[np.isfinite(perm)]
    n_finite_perm = int(finite.size)
    if n_finite_perm == 0:
        return float("nan"), 0
    p_perm = (1 + int(np.sum(np.abs(finite) >= abs(beta_obs)))) / (n_finite_perm + 1)
    return float(p_perm), n_finite_perm


def permutation_null_channel(
    *,
    cogn: NDArray,
    gpath: NDArray,
    X: NDArray,
    comp_s: NDArray,
    comp_t: NDArray,
    size: NDArray,
    n_perm: int = 1000,
    seed: int = 42,
    min_n: int = 50,
    gpath_squared: bool = False,
    return_draws: bool = False,
) -> tuple[float, int] | tuple[float, int, NDArray]:
    """Composition-stratified within-strata X-permutation null for one channel's ``beta_int``.

    Builds composition strata from PC1 of the standardized
    ``[comp_s, comp_t, size]`` confound matrix and, ``n_perm`` times, permutes the
    channel score ``X`` among subjects WITHIN each stratum, refitting the full
    10-column model (see :func:`fit_ccc_channel`) and recording the permuted
    ``beta_int``. The within-stratum shuffle PARTIALLY retains ``X``'s dependence on
    composition while breaking its link to cognition, so it is a composition-matched
    null only in the approximate sense: measured on SEA-AD it retains 57 to 65% of
    ``|r(X, size)|`` (MTG 0.478 to 0.312 at G=4, V1C 0.380 to 0.215 at G=2), not all of
    it. An earlier version of this paragraph said "preserves", which overstates a
    property that is roughly 60% true and which the tests do not measure.

    IT DOES NOT PRESERVE ``r(X, gpath)`` AT ALL, and that is the live defect (EXP-092,
    D200). The shuffle decorrelates ``X`` from EVERY fixed variable, gpath included
    (observed mean ``|r(X, gpath)|`` 0.356 falling to 0.146). Because the design is
    linear in ``gpath`` with no ``gpath^2``, unmodelled curvature in the
    pathology-to-cognition relation projects onto ``gpath*Xz`` in the OBSERVED fit but
    cannot in the permuted one, so this null is ANTI-CONSERVATIVE for exactly the
    channels whose ``X`` tracks pathology. Four of the seven testable SEA-AD regions show
    the resulting p-skew. The fix decided in D200 is a Freedman-Lane null (task #427),
    which preserves the nuisance covariance structure without changing the estimand.

    The permuted draws keep ``cogn``, ``gpath``, ``comp_s``, ``comp_t``, ``size``
    fixed; only ``X``'s assignment to subjects changes (and only within strata).
    A permutation whose permuted design is ill-conditioned yields a non-finite
    ``beta_int`` (a NaN row from :func:`fit_ccc_channel`) and is not a valid null
    draw, so it is dropped and the p-value denominator uses the count of
    successful (finite) permutations.

    Parameters
    ----------
    cogn
        Per-subject cognition outcome.
    gpath
        Per-subject pathology covariate.
    X
        Per-subject directed-channel score (the variable permuted within strata).
    comp_s
        Per-subject source-subclass composition confound.
    comp_t
        Per-subject target-subclass composition confound.
    size
        Per-subject library-size confound.
    n_perm
        Number of within-strata permutations to draw.
    seed
        Seed for the single ``numpy.random.default_rng`` driving all permutations.

    Returns
    -------
    p_perm
        Two-sided empirical p-value
        ``(1 + #{|beta_perm| >= |beta_obs|}) / (n_finite_perm + 1)``, or NaN when
        the null cannot be formed (fewer than 2 strata, a non-finite observed
        ``beta_int``, or zero finite permutations).
    n_finite_perm
        Count of permutations that yielded a finite ``beta_int``. A caller flags
        the channel's ``p_perm`` unreliable when this is below 100.
    draws
        Present ONLY when ``return_draws=True``: the raw ``[n_perm]`` permuted
        ``beta_int`` vector, non-finite entries included so the caller can see how many
        were dropped and why.

        **Why this option exists.** ``p_perm`` is a lossy reduction of these draws, and
        the open question about this null is not answerable from the reduction. Two
        design changes have now been tested against the p-VECTOR and both left its shape
        intact (Freedman-Lane, D202; a `gpath**2` curvature term, EXP-105), because the
        p-vector's LEFT SHIFT (mean 0.4374 against 0.5) cannot distinguish widespread
        weak true signal from permuted coefficients that run systematically small. That
        distinction lives in each channel's own draw SPREAD relative to its observed
        ``beta``, and nothing downstream retains it. Off by default: 1000 float64 per
        channel over 10542 channels is about 84 MB, worth keeping for a diagnostic
        SAMPLE rather than for every production run.
    """
    cogn = np.asarray(cogn, float)
    gpath = np.asarray(gpath, float)
    X = np.asarray(X, float)
    comp_s = np.asarray(comp_s, float)
    comp_t = np.asarray(comp_t, float)
    size = np.asarray(size, float)

    valid = (
        np.isfinite(cogn)
        & np.isfinite(gpath)
        & np.isfinite(X)
        & np.isfinite(comp_s)
        & np.isfinite(comp_t)
        & np.isfinite(size)
    )
    cogn = cogn[valid]
    gpath = gpath[valid]
    X = X[valid]
    comp_s = comp_s[valid]
    comp_t = comp_t[valid]
    size = size[valid]
    n_used = int(valid.sum())

    # Adaptive stratum count: at least ~20 subjects per stratum, capped at 10.
    G = min(10, n_used // 20)
    if G < 2:
        return (
            (float("nan"), 0, np.empty(0, dtype=float))
            if return_draws
            else (float("nan"), 0)
        )

    # Stratify by PC1 of the standardized confound matrix.
    M = np.column_stack([_zscore(comp_s), _zscore(comp_t), _zscore(size)])
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    pc1 = M @ Vt[0]
    strata = pd.qcut(pc1, G, labels=False, duplicates="drop")
    strata = np.asarray(strata)

    beta_obs = fit_ccc_channel(
        cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size,
        min_n=min_n, gpath_squared=gpath_squared,
    )["beta_int"]
    if not np.isfinite(beta_obs):
        return (
            (float("nan"), 0, np.empty(0, dtype=float))
            if return_draws
            else (float("nan"), 0)
        )

    rng = np.random.default_rng(seed)
    perm = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        x_perm = _permute_within_strata(X, strata, rng)
        perm[i] = fit_ccc_channel(
            cogn=cogn, gpath=gpath, X=x_perm, comp_s=comp_s, comp_t=comp_t, size=size,
            min_n=min_n, gpath_squared=gpath_squared,
        )["beta_int"]

    finite = perm[np.isfinite(perm)]
    n_finite_perm = int(finite.size)
    if n_finite_perm == 0:
        return (float("nan"), 0, perm) if return_draws else (float("nan"), 0)
    p_perm = (1 + int(np.sum(np.abs(finite) >= abs(beta_obs)))) / (n_finite_perm + 1)
    if return_draws:
        return float(p_perm), n_finite_perm, perm
    return float(p_perm), n_finite_perm


def _direction_class(source: str, target: str) -> str:
    """Tag a channel by the E/I class of its source and target endpoints.

    Each endpoint is "E" for an S6 excitatory cell type and "I" for an S6
    inhibitory one. Returns one of "E->E", "E->I", "I->E", "I->I". Raises
    ValueError on a name in neither set, since every substrate channel
    endpoint is in S6 by construction.
    """
    def _cls(name: str) -> str:
        if name in _S6_EXCITATORY:
            return "E"
        if name in _S6_INHIBITORY:
            return "I"
        raise ValueError(f"channel endpoint {name!r} is not an S6 cell type")
    return f"{_cls(source)}->{_cls(target)}"


def _fit_one_channel(
    channel: tuple,
    x: NDArray,
    cogn: NDArray,
    gpath: NDArray,
    comp_s: NDArray,
    comp_t: NDArray,
    size: NDArray,
    n_perm: int,
    seed: int,
    min_n: int = 50,
    gpath_squared: bool = False,
) -> dict:
    """Fit one tested channel and its permutation null (picklable loky worker).

    Runs :func:`fit_ccc_channel` for the observed ``beta_int`` row and
    :func:`permutation_null_channel` for the empirical ``p_perm`` of that channel,
    then returns a flat dict carrying the channel key, the fit row, ``p_perm`` and
    ``n_finite_perm``. Kept at module level so ``joblib`` (loky backend) can pickle
    it across processes.
    """
    row = fit_ccc_channel(
        cogn=cogn, gpath=gpath, X=x, comp_s=comp_s, comp_t=comp_t, size=size,
        min_n=min_n, gpath_squared=gpath_squared,
    )
    # A PER-CHANNEL seed, derived from the run seed and the channel key. Passing the run
    # seed straight through gave every channel the identical 1000 permutations: the
    # strata depend only on (comp_s, comp_t, size) restricted to the valid rows, and
    # `assemble_channel_matrix` makes the NaN pattern identical across every channel of a
    # (source, target) pair, so the draws coincided exactly rather than approximately.
    # That does not bias any single p-value, but it removes the last residual
    # independence in the p VECTOR, which is what pi0 estimation needs (EXP-092: pi0
    # collapsed to 0.1747 on a vector of ~7500 channels that were about one degree of
    # freedom). Deterministic in the channel key, so a re-run reproduces exactly.
    # blake2b, NOT the builtin hash(): Python randomizes string hashing per process
    # unless PYTHONHASHSEED is pinned, so hash() here would give a DIFFERENT null on
    # every run and silently destroy reproducibility. Verified: two interpreters give
    # different hash(("a","b")).
    channel_digest = hashlib.blake2b(
        "\x00".join(str(part) for part in channel).encode("utf-8"), digest_size=8
    ).digest()
    channel_seed = (int(seed) ^ int.from_bytes(channel_digest, "big")) & 0x7FFFFFFF
    p_perm, n_finite_perm = permutation_null_channel(
        cogn=cogn,
        gpath=gpath,
        X=x,
        comp_s=comp_s,
        comp_t=comp_t,
        size=size,
        n_perm=n_perm,
        seed=channel_seed,
        min_n=min_n,
        gpath_squared=gpath_squared,
    )
    source, target, ligand, receptor = channel
    return {
        "source": source,
        "target": target,
        "ligand_complex": ligand,
        "receptor_complex": receptor,
        **row,
        "p_perm": p_perm,
        "n_finite_perm": n_finite_perm,
    }


# Output schema (design Section 7), column order fixed.
_RESULT_COLUMNS = [
    "source",
    "target",
    "ligand_complex",
    "receptor_complex",
    "direction_class",
    "beta_int",
    "se_int",
    "ci_lo_95",
    "ci_hi_95",
    "t_stat",
    "p_hc3",
    "p_perm",
    "q_storey",
    "q_bh_per_pair",
    "n_used",
    "n_detected",
    # The permutation p-value's own DENOMINATOR. Without it `p_perm` cannot be audited
    # from the artifact: establishing that no draws were dropped required recomputing
    # the whole null, and the `perm_unreliable` status only tells you it fell below the
    # reliability floor, not what it actually was.
    "n_finite_perm",
    "effect_sign",
    "status",
]


def fit_all_channels(
    Xwide: pd.DataFrame,
    n_detected: pd.Series,
    n_used: pd.Series,
    cogn: NDArray,
    gpath: NDArray,
    confounds: pd.DataFrame,
    *,
    k_detected: int = 30,
    n_min: int = 50,
    n_perm: int = 1000,
    n_jobs: int = -1,
    seed: int = 42,
    gpath_squared: bool = False,
) -> pd.DataFrame:
    """Fit the moderation model for every directed channel, with FDR control.

    Applies the two inclusion gates, fits the confound-adjusted OLS-HC3
    moderation model plus its composition-stratified permutation null over the
    tested channels in parallel, assembles all channels (tested and untested)
    into the Section 7 schema, and adds two FDR controls over the permutation
    p-value: Storey q-values across all tested channels and per-CT-pair
    Benjamini-Hochberg within each ``(source, target)`` group.

    A channel ``c = (source, target, ligand_complex, receptor_complex)`` is
    TESTED iff ``n_detected[c] >= k_detected`` and ``n_used[c] >= n_min``. An
    untested channel keeps NaN statistics and a ``status`` of ``"too_sparse"``
    when ``n_detected[c] < k_detected`` and ``"too_few_subjects"`` otherwise. A
    tested channel whose observed ``beta_int`` is non-finite is flagged
    ``"ill_conditioned"`` (its ``p_perm`` is NaN and it drops out of the FDR set),
    one with fewer than 100 finite permutation draws is flagged
    ``"perm_unreliable"`` (its p_perm and q-values are kept), and an otherwise
    well-formed channel is ``"ok"``.

    ``p_perm`` is the test of record and feeds both FDR procedures; ``p_hc3`` is
    carried as a cross-check only.

    Parameters
    ----------
    Xwide
        Subject-by-channel imputed ``lr_means``. Columns are a ``MultiIndex`` over
        ``(source, target, ligand_complex, receptor_complex)``; the index is the
        subject ids. NaN marks a CT-pair absent for a subject.
    n_detected
        Per-channel count of subjects with the ``(L, R)`` row detected, indexed by
        the same channel ``MultiIndex`` as ``Xwide.columns``.
    n_used
        Per-channel count of subjects with a non-NaN imputed value, indexed by the
        same channel ``MultiIndex``.
    cogn
        Per-subject cognition outcome, aligned to ``Xwide.index`` order.
    gpath
        Per-subject pathology covariate, aligned to ``Xwide.index`` order.
    confounds
        Per-subject confound frame from :func:`build_confounds`: one
        ``log1p_{name}`` per cell-type name plus ``log1p_total``, indexed by
        subject id. Reindexed to ``Xwide.index`` so every per-subject vector
        aligns by position.
    k_detected
        Minimum ``n_detected`` for a channel to be tested.
    n_min
        Minimum ``n_used`` for a channel to be tested.
    n_perm
        Number of within-strata permutations per tested channel.
    n_jobs
        Requested worker count for the per-channel ``joblib`` pool. Resolved
        through :func:`resolve_inner_n_jobs` so a nested call runs serially.
    seed
        Seed forwarded to each channel's permutation null.

    Returns
    -------
    pandas.DataFrame
        One row per channel with the columns of the Section 7 schema in order,
        sorted by ``q_storey`` ascending with NaN (untested / ill-conditioned)
        rows last, index reset.
    """
    confounds = confounds.reindex(Xwide.index)
    size = confounds["log1p_total"].to_numpy()
    cogn = np.asarray(cogn, float)
    gpath = np.asarray(gpath, float)

    tested: list[tuple] = []
    untested: list[dict] = []
    for channel in Xwide.columns:
        source, target = channel[0], channel[1]
        if n_detected[channel] >= k_detected and n_used[channel] >= n_min:
            tested.append(channel)
        else:
            status = (
                "too_sparse"
                if n_detected[channel] < k_detected
                else "too_few_subjects"
            )
            untested.append(
                {
                    "source": source,
                    "target": target,
                    "ligand_complex": channel[2],
                    "receptor_complex": channel[3],
                    **_nan_row(),
                    "p_perm": float("nan"),
                    "n_finite_perm": 0,
                    "status": status,
                }
            )

    tested_rows = joblib.Parallel(
        n_jobs=resolve_inner_n_jobs(n_jobs), backend="loky"
    )(
        joblib.delayed(_fit_one_channel)(
            channel,
            Xwide[channel].to_numpy(),
            cogn,
            gpath,
            confounds[f"log1p_{channel[0]}"].to_numpy(),
            confounds[f"log1p_{channel[1]}"].to_numpy(),
            size,
            n_perm,
            seed,
            n_min,
            gpath_squared,
        )
        for channel in tested
    )

    for rec in tested_rows:
        if not np.isfinite(rec["beta_int"]):
            rec["status"] = "ill_conditioned"
        elif rec["n_finite_perm"] < _PERM_RELIABLE_MIN:
            rec["status"] = "perm_unreliable"
        else:
            rec["status"] = "ok"

    records = list(tested_rows) + untested
    df = pd.DataFrame.from_records(records)
    df["direction_class"] = [
        _direction_class(s, t) for s, t in zip(df["source"], df["target"])
    ]
    df["n_detected"] = [n_detected[tuple(c)] for c in df[_CHANNEL_KEYS].to_numpy()]
    df["n_used"] = [n_used[tuple(c)] for c in df[_CHANNEL_KEYS].to_numpy()]

    df["q_storey"] = storey_q_value(df["p_perm"].to_numpy())
    df["q_bh_per_pair"] = float("nan")
    for _, idx in df.groupby(_PAIR_KEYS, sort=False).groups.items():
        df.loc[idx, "q_bh_per_pair"] = bh_fdr(df.loc[idx, "p_perm"].to_numpy())

    df = df[_RESULT_COLUMNS]
    df = df.sort_values("q_storey", na_position="last").reset_index(drop=True)
    return df
