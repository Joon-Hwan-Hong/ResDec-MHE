"""Transport concordance + region-invariance for the raw-space layer (Task 2.7, P12/P2).

The raw-space attribution layer produces, per cohort/region, a per-UNIT importance
vector at three granularities (P2): per-CT (31 cell types), per-gene (the 4785 HVG
panel) and pathway (enriched terms). Transport concordance asks whether the SAME
units rank the same way in ROSMAP and in each SEA-AD region:

  concordance = Spearman(ROSMAP score vector, region score vector)          (P12)

with the units aligned by NAME (per-CT, pathway) or by PANEL INDEX (per-gene), never
by sorting the two vectors independently. The permutation null permutes the REGION
score labels and reads the observed value against that null with the add-one
upper-tail p reused from ``transport_permutation_null`` (P12, ``n >= 1000``). The
input-driven concordance is ``observed - floor`` (P12), where the floor concordance is
the SAME statistic computed on the two cohorts' structural-floor vectors, so it
requires a floor on BOTH sides.

Statistic + NaN policy
----------------------
Spearman is :func:`src.analysis.replication.transport_metrics.spearman`, reused rather
than re-derived: it drops pairs that are non-finite in EITHER vector (pairwise-complete
deletion) and returns NaN when fewer than 2 pairs survive. Pairwise deletion is the
policy here for the same reason it is there, a unit that is undefined on one side
carries no rank information on the pair, and dropping it is preferable to imputing a
rank. It is not a silent path: :func:`concordance_detail` reports the number of pairs
actually used, and the aligned vectors built by this module normally contain no
non-finite entries at all (an absent unit is an explicit fill, not a NaN). Spearman is
also NaN when either surviving vector is constant, which is reported as NaN rather than
coerced to 0. Under the permutation null the labels are permuted BEFORE the pairwise
deletion, so a non-finite entry travels with its (permuted) label.

Unit vectors
------------
* per-CT -- ``per_ct_importance[target]`` from the Task-2.1 occlusion json, keyed by the
  json's own ``cell_types`` list. Both cohorts must carry the SAME cell-type set (they
  are both the Siletti-31 order); a mismatch raises rather than silently intersecting.
* per-CT, gradient methods -- the IG / GradientSHAP / SmoothGrad summaries carry no
  ``per_ct_importance`` block, so :func:`gradient_per_ct_scores` adapts their own schema
  to the same cell-type-name keying with the P6 consensus score.
* per-CT, label-based methods -- the Wasserstein / CMI / LOCO summaries carry a THIRD
  shape, a ``per_cell_type`` LIST of records each naming its own cell type, so neither
  of the adapters above reads them; :func:`wasserstein_per_ct_scores`,
  :func:`cmi_per_ct_scores` and :func:`loco_per_ct_scores` are the adapters for it, one
  per method because each reads a different field.
* per-gene -- ``per_gene_importance[target]`` from the Task-2.3 json. That json records
  ``n_genes`` but no gene names, and both cohorts are scored on the one committed 4785
  HVG panel in panel order, so alignment is by PANEL INDEX with the declared panel length
  REQUIRED and checked (a length mismatch, or an absent declaration, means the panel the
  scores belong to cannot be established, and raises). Keys are
  formatted ``g{index}`` so the per-gene granularity flows through the same
  name-keyed machinery as the other two.
* pathway (the P2 PRIMARY unit) -- from the Task-2.4 ``pathway_gsea.json``
  ``per_target[target]["enrichment"][database]`` term records. Key = ``"{database}::{term}"``
  (databases are keyed in so an identically named term in two databases stays two
  units). Score = ``1 - adjusted_p_value``. Two judgment calls are recorded here:

    - The score is a monotone DECREASING function of the adjusted p, which is all
      Spearman uses: ``1 - p`` is rank-identical to the more familiar
      ``-log10(adjusted_p)`` for every p in (0, 1] ABOVE the float64 resolution of 1
      (~1e-16), and unlike it stays finite at ``p = 0`` (an exactly-zero adjusted p
      would otherwise give ``+inf``). No clipping or epsilon is introduced anywhere.
      The caveat is real but latent: two adjusted p below ~1e-16 both map to exactly
      1.0 and tie, where ``-log10`` would still separate them. The deployed term tables
      are far from that regime (the smallest deployed adjusted p is ~1e-2).
    - A term present for one cohort and absent for the other is filled with the score of
      "no enrichment evidence", ``1 - 1.0 = 0.0``, over the UNION of the two term sets,
      rather than being dropped. Dropping would restrict the comparison to terms both
      cohorts already agree on and inflate the concordance. Note the enrichment block
      of ``pathway_gsea.json`` is TRUNCATED to the top terms per database by adjusted p
      (``n_terms_total`` records the pre-truncation count, and the full table is written
      alongside as a CSV), so a fill can mean either "not enriched" or "enriched but
      below the retained cut" in that cohort. The truncated json is the pinned Task-2.7
      input and is what is read here; the fill direction (toward no evidence) is the
      conservative one for a rank comparison.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from src.analysis.replication.transport_metrics import _finite_pair, spearman
from src.analysis.whole_model import method_registry
from src.analysis.replication.transport_permutation_null import (
    _MIN_PERM,
    _add_one_upper_p,
)

# The score assigned to a unit one cohort does not report (adjusted p = 1).
_ABSENT_SCORE = 0.0

GRANULARITIES = ("per_ct", "per_gene", "pathway")

__all__ = [
    "GRANULARITIES",
    "align_scores",
    "attention_per_ct_scores",
    "cmi_per_ct_scores",
    "concordance",
    "concordance_detail",
    "concordance_with_null",
    "counterfactual_movement",
    "counterfactual_per_ct_scores",
    "gradient_per_ct_scores",
    "input_driven",
    "loco_per_ct_scores",
    "pathway_scores",
    "per_ct_scores",
    "per_gene_scores",
    "region_matrix",
    "wasserstein_per_ct_scores",
]


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def align_scores(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    fill: float | None = _ABSENT_SCORE,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Align two unit->score maps by unit NAME.

    Parameters
    ----------
    scores_a, scores_b
        Unit name -> score. Insertion order is irrelevant: the aligned order is the
        sorted UNION of the key sets, so the same two maps always produce the same
        pair of vectors however either was built.
    fill
        Score for a unit missing from one map (default 0.0 = "no evidence", see the
        module docstring). ``None`` requires the two key sets to be IDENTICAL and
        raises otherwise, which is the per-CT / per-gene contract (both cohorts are
        scored on the same fixed cell-type order / gene panel, so a difference is a
        wiring error, not an absence).

    Returns
    -------
    ``(names, vec_a, vec_b)`` with ``names`` the aligned unit order.
    """
    keys_a, keys_b = set(scores_a), set(scores_b)
    if fill is None and keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            "align_scores(fill=None) requires identical unit sets; "
            f"{len(keys_a - keys_b)} only in a (e.g. {only_a}), "
            f"{len(keys_b - keys_a)} only in b (e.g. {only_b})"
        )
    names = sorted(keys_a | keys_b)
    fill_value = float("nan") if fill is None else float(fill)
    vec_a = np.array([float(scores_a.get(k, fill_value)) for k in names], dtype=float)
    vec_b = np.array([float(scores_b.get(k, fill_value)) for k in names], dtype=float)
    return names, vec_a, vec_b


# --------------------------------------------------------------------------- #
# concordance
# --------------------------------------------------------------------------- #
def _as_pair(vec_a, vec_b) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(vec_a, dtype=float).ravel()
    b = np.asarray(vec_b, dtype=float).ravel()
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"concordance needs two ALIGNED per-unit vectors of equal length; got "
            f"{a.shape[0]} and {b.shape[0]}. Align by unit name/index with "
            "align_scores() first (never by sorting the two vectors independently)."
        )
    return a, b


def concordance(vec_a, vec_b) -> float:
    """Spearman rho between two ALIGNED per-unit score vectors (P12).

    The two vectors must already be aligned unit-for-unit (see :func:`align_scores`);
    a length mismatch raises. NaN policy per the module docstring (pairwise-complete
    deletion, NaN when fewer than 2 pairs survive or a surviving vector is constant).
    """
    a, b = _as_pair(vec_a, vec_b)
    return spearman(a, b)


def concordance_detail(vec_a, vec_b) -> dict:
    """:func:`concordance` plus the number of units actually used.

    ``{"spearman", "n_units", "n_used"}``: ``n_units`` is the aligned length and
    ``n_used`` the pairs finite in BOTH vectors, so a concordance computed on a reduced
    support is always visible in the output rather than implicit.
    """
    a, b = _as_pair(vec_a, vec_b)
    _, _, n_used = _finite_pair(a, b)
    return {
        "spearman": spearman(a, b),
        "n_units": int(a.shape[0]),
        "n_used": int(n_used),
    }


def concordance_with_null(vec_a, vec_b, *, n_perm: int = 1000, seed: int = 0) -> dict:
    """Concordance + its label-permutation null (P12).

    ``vec_b`` is the REGION score vector and its labels (the unit assignment) are
    permuted; ``vec_a`` (ROSMAP) is held fixed. The p is the add-one UPPER-tail p
    reused from ``transport_permutation_null._add_one_upper_p`` (a better-than-chance
    transport is a LARGER Spearman), so ``p >= 1 / (n_perm + 1)`` always. P12 requires
    ``n_perm >= 1000``; fewer raises. Deterministic given ``seed``.

    Returns ``{"spearman", "n_units", "n_used", "p", "n_perm", "null_mean",
    "null_std", "null"}`` with ``null`` the ``[n_perm]`` draws.
    """
    if n_perm < _MIN_PERM:
        raise ValueError(
            f"concordance_with_null requires n_perm >= {_MIN_PERM} draws for a stable "
            f"add-one empirical p (P12); got n_perm={n_perm}."
        )
    a, b = _as_pair(vec_a, vec_b)
    detail = concordance_detail(a, b)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        draws[i] = spearman(a, rng.permutation(b))

    return {
        **detail,
        "p": _add_one_upper_p(draws, detail["spearman"], n_perm),
        "n_perm": int(n_perm),
        # Summaries of the draws only; the p itself already counts a non-finite draw
        # as an exceedance (_add_one_upper_p), so the summary skipping them cannot
        # make the p look more significant.
        "null_mean": _nan_safe(np.nanmean, draws),
        "null_std": _nan_safe(np.nanstd, draws),
        "null": draws,
    }


def _nan_safe(fn, draws: np.ndarray) -> float:
    """``fn`` over the finite draws; NaN when none are finite (no warning, no zero)."""
    finite = draws[np.isfinite(draws)]
    return float(fn(finite)) if finite.size else float("nan")


def input_driven(observed_conc: float, floor_conc: float) -> float:
    """Input-driven concordance = observed - floor (P12).

    Both arguments are CONCORDANCES (the observed pair's Spearman and the same
    statistic computed on the two cohorts' structural-floor vectors), so the floor
    requires a floor run on BOTH sides; a caller without one must report the floor as
    missing rather than passing 0.
    """
    return float(observed_conc) - float(floor_conc)


def region_matrix(
    vectors_by_region: Mapping[str, Mapping[str, float]],
    *,
    fill: float | None = _ABSENT_SCORE,
) -> dict:
    """Symmetric region-to-region concordance matrix (region-invariance).

    Each region contributes a unit->score map; every pair is aligned by unit name
    (:func:`align_scores`) and scored with :func:`concordance`. The matrix is symmetric
    by construction (each off-diagonal is computed once and mirrored) with an exact 1.0
    diagonal, which is the self-concordance by definition and is set rather than
    computed so a constant vector's NaN self-Spearman cannot appear on the diagonal.

    ``fill`` is the SAME contract the caller uses for its ROSMAP-vs-region comparisons
    and must be passed through: with ``fill=None`` (the fixed cell-type order / gene
    panel granularities) a unit-set mismatch between two regions RAISES as the wiring
    error it is, instead of being silently unioned and filled.

    Returns ``{"regions": [...], "matrix": [[...]]}`` with ``regions`` in the given
    mapping's order.
    """
    regions = list(vectors_by_region)
    n = len(regions)
    mat = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(mat, 1.0)
    for i in range(n):
        for j in range(i + 1, n):
            _, va, vb = align_scores(
                vectors_by_region[regions[i]], vectors_by_region[regions[j]], fill=fill
            )
            rho = concordance(va, vb)
            mat[i, j] = mat[j, i] = rho
    return {"regions": regions, "matrix": mat.tolist()}


# --------------------------------------------------------------------------- #
# per-granularity unit vector builders
# --------------------------------------------------------------------------- #
def per_ct_scores(occlusion_json: Mapping, target: str) -> dict[str, float]:
    """Per-CT unit map from a Task-2.1 occlusion json, keyed by CELL-TYPE NAME.

    Uses the json's own ``cell_types`` list (never a positional assumption about the
    Siletti order), and raises when it disagrees in length with the score vector.
    """
    importance = _require(occlusion_json, "per_ct_importance")
    if target not in importance:
        raise KeyError(
            f"target {target!r} not in per_ct_importance (have {sorted(importance)})"
        )
    names = _require(occlusion_json, "cell_types")
    values = importance[target]
    if len(names) != len(values):
        raise ValueError(
            f"per_ct_importance[{target!r}] has {len(values)} entries but cell_types "
            f"has {len(names)}"
        )
    return {str(name): float(v) for name, v in zip(names, values)}


def gradient_per_ct_scores(summary: Mapping) -> dict[str, float]:
    """Per-CT unit map from a gradient-attribution summary json, keyed by CELL-TYPE NAME.

    Score = the mean of ``mean_abs_attribution`` over the cell type's retained top-K
    gene list. This is the P6 consensus definition. The reduction itself lives in
    :mod:`src.analysis.whole_model.method_registry` and is called from here, so a cell
    type is scored identically by every consumer including the deployed cross-method
    consensus figure. The gradient summaries carry no
    ``per_ct_importance``/``cell_types`` block, so :func:`per_ct_scores` cannot read
    them; this is the adapter for the IG / GradientSHAP / SmoothGrad schema.

    The same summary also carries ``cell_types_ranked_by_total_attribution`` with a
    ``total_abs_attribution`` field. That is a DIFFERENT statistic, a SUM over the whole
    gene panel rather than a mean over the retained top-K, and it is deliberately NOT
    read here: substituting it would silently depart from the P6 definition while still
    producing a plausible per-CT vector.

    A cell type whose top-gene list is EMPTY is absent from the returned map rather than
    scored 0, exactly as in the source. Combined with the per-CT ``fill=None`` alignment
    contract, a cohort-to-cohort asymmetry therefore raises instead of being filled.
    """
    return method_registry.score_captum(summary)


def attention_per_ct_scores(method_block: Mapping) -> dict[str, float]:
    """Per-CT unit map from ONE readout block of an attention-attribution summary.

    Score = ``mean_importance`` from that readout's ``rank_by_mean_importance`` list,
    keyed by cell-type name. This is the consensus definition, restated from
    ``scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py``
    through the shared registry, so a cell type is scored
    identically here and in the deployed cross-method consensus figure. The restatement
    is deliberate: that module imports matplotlib at module scope, and the transport
    drivers are CPU-only and figure-free. :func:`gradient_per_ct_scores` carries the
    same decision for the gradient schema.

    The argument is one READOUT's block, not the whole summary. A single attention
    producer run emits five readouts (AttnLRP, GMAR, and the three GAF variants) into
    one file, so the block selection belongs to the caller that knows which readout it
    is scoring.

    The same block also carries ``top_1_cell_type`` and ``top_k_cell_types``. Those are
    a DIFFERENT statistic, a TRUNCATED rank list rather than a score over the full
    cell-type roster, and they are deliberately not read: a vector built from them would
    cover only the retained head of the ranking while still looking like a per-CT vector.

    Every entry in the list is scored, so the returned map covers exactly the cell types
    the producer ranked. Combined with the per-CT ``fill=None`` alignment contract, a
    cohort-to-cohort asymmetry therefore raises instead of being filled.
    """
    ranked = _require(method_block, "rank_by_mean_importance")
    return method_registry.score_attention(
        {"_readout": method_block}, "_readout"
    )

def _per_cell_type_field(
    summary: Mapping, field: str, *, sign: float = 1.0
) -> dict[str, float]:
    """Per-CT unit map from a ``per_cell_type`` LIST of per-cell-type records.

    A third payload shape, distinct from the occlusion ``per_ct_importance`` vector and
    from the gradient / attention summaries: the label-based producers emit one record
    per cell type, each naming its own cell type. A duplicated cell type raises rather
    than silently keeping whichever record came last, because the two records would carry
    different scores and the surviving one would depend on file order alone.
    """
    records = _require(summary, "per_cell_type")
    scores: dict[str, float] = {}
    for record in records:
        cell_type = str(record["cell_type"])
        if cell_type in scores:
            raise ValueError(
                f"duplicate cell type {cell_type!r} in per_cell_type; the table must "
                "carry one record per cell type"
            )
        scores[cell_type] = sign * float(record[field])
    return scores


def wasserstein_per_ct_scores(summary: Mapping) -> dict[str, float]:
    """Per-CT unit map from a distributional-resilience summary, by CELL-TYPE NAME.

    Score = ``wasserstein_per_gene_mean``, the consensus definition restated from
    ``scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py``
    through the shared registry, so a cell type is scored
    identically here and in the deployed cross-method consensus figure, and this module
    stays free of that one's module-scope matplotlib import.

    The same record carries ``wasserstein_per_gene_top10``, a mean over the ten
    largest-shift genes rather than over the whole panel. It is deliberately not read: it
    is a different statistic, far more sensitive to the panel's tail, and it would still
    produce a plausible per-CT vector.
    """
    return method_registry.score_wasserstein(summary)


def cmi_per_ct_scores(summary: Mapping) -> dict[str, float]:
    """Per-CT unit map from a conditional-MI summary, by CELL-TYPE NAME.

    Score = ``conditional_mi_given_pathology``, read through the shared registry.

    The same record carries ``unconditional_mi`` and ``delta``, and NEITHER is the
    consensus score. ``unconditional_mi`` is the association before pathology is
    conditioned out, so it ranks cell types partly by how well they track pathology.
    ``delta`` is ``unconditional_mi - conditional_mi_given_pathology``, is frequently
    negative, and ranks cell types by how much conditioning MOVED them, which is a
    measure of pathology confounding rather than of residual association. Either would
    produce a perfectly finite per-CT vector of a different quantity.
    """
    return method_registry.score_cmi(summary)


def loco_per_ct_scores(summary: Mapping) -> dict[str, float]:
    """Per-CT unit map from a leave-one-cell-type-out summary, by CELL-TYPE NAME.

    Score = ``-delta_r2_vs_canonical``, read through the shared registry. The delta is POSITIVE when
    removing the cell type raised R2 and NEGATIVE when removing it hurt, so the sign is
    flipped to make "most load-bearing" the largest score and put this method on the same
    more-is-more-important orientation as every other one it is read beside. Scoring the
    raw delta would invert the ranking and turn a transported pattern into an
    anti-transported one.

    ``delta_r2_vs_canonical`` is the RESIDUAL target's delta-R2. The SEA-AD payload also
    carries ``base_delta_r2`` and ``true_composite_delta_r2`` from two further LOCO
    targets, which the ROSMAP payload does not, so scoring either would compare two
    cohorts on quantities only one of them reports.
    """
    return method_registry.score_loco(summary)


def counterfactual_per_ct_scores(summary: Mapping) -> dict[str, float]:
    """Per-CT unit map from a counterfactual summary json, keyed by CELL-TYPE NAME.

    Score = the mean over the run's subjects of that cell type's total absolute
    perturbation, ``sum_g |x_cf - x_init|`` within the cell type's gene block. Larger
    means the search had to move that cell type further to shift the prediction, which
    puts this method on the same more-is-more-important orientation as every other
    scorer read beside it.

    READS ``per_ct_abs_delta``, NOT ``top_k_features``. The top-K list is a diagnostic
    of the largest single features, and it is far too sparse to carry a 31-way vector:
    on the deployed ROSMAP fold-0 artifacts the retained 50 of 148335 features (0.034%)
    touch only 20 of 31 cell types, and 11 cell types appear for NO subject. Scoring
    from it would hand a third of the vector a structural zero that reflects the
    truncation rather than the biology, and a Spearman over that measures the truncation.
    The producer therefore emits a dense per-CT aggregate and this reads that.

    A subject whose entry is missing or non-finite is EXCLUDED from the mean for every
    cell type rather than counted as zero, so a failed search does not silently drag the
    whole vector toward the origin. A cell type absent from every subject is absent from
    the returned map rather than scored 0, matching the ``fill=None`` alignment contract
    used by the gradient and attention scorers, so a cohort-to-cohort asymmetry raises.

    THE SEARCH'S ``success`` FLAG IS NOT READ. The perturbation exists for every subject
    whether or not the target tolerance was met, and the deltas are what this estimand
    is about; filtering on success would make the vector's donor support depend on a
    target magnitude that is itself model-scale-dependent.
    """
    cell_types = _require(summary, "cell_types")
    results = _require(summary, "results")
    totals: dict[str, list[float]] = {ct: [] for ct in cell_types}
    for entry in results:
        per_ct = entry.get("per_ct_abs_delta")
        if per_ct is None:
            continue
        if len(per_ct) != len(cell_types):
            raise ValueError(
                f"subject {entry.get('subject_id')!r} carries {len(per_ct)} per-CT "
                f"deltas against {len(cell_types)} cell types; the vector cannot be "
                "aligned by name"
            )
        if not all(math.isfinite(float(v)) for v in per_ct):
            continue
        for ct, value in zip(cell_types, per_ct):
            totals[ct].append(float(value))
    return {
        ct: float(sum(vals) / len(vals)) for ct, vals in totals.items() if vals
    }


def counterfactual_movement(summary: Mapping) -> dict:
    """The counterfactual arm's CONTINUOUS readout, normalized by its own context.

    Reports, over the run's donors, how far the RESIDUAL moved and how far the INPUT had
    to move to do it, with no pass/fail. The search's ``success`` flag is deliberately
    absent from every number here.

    WHY THERE IS NO TARGET-REACHED RATE. The counterfactual optimizes the residual head
    alone (the frozen base is never added), so an absolute target is a target on the
    residual scale, and that scale is not a fixed quantity. Measured: the residual span
    varies 5.5x across folds of ONE model, 3.0x between two training runs of ONE config
    whose composite accuracies differ by 0.0018, and a single donor's residual moves by
    up to 0.209 depending only on which other donors share its inference batch. A rate
    computed against a fixed absolute target therefore reports the scale, not the model.

    THE THREE NORMALIZATIONS ARE ALL REPORTED, never one. ``raw`` is the movement in
    residual units. ``per_span`` and ``per_sd`` divide by the spread of ``y_init`` over
    THIS run's donors, i.e. the context the search actually ran in. Span is a two-point
    statistic and sd uses every donor; on the two checkpoints that motivated this they
    agreed in direction and disagreed in ratio (2.99x against 2.39x), so quoting either
    alone over- or under-states the compression depending on the pick.

    NORMALIZE WITHIN CONTEXT, ALWAYS. Two arms over the SAME donors (observed against its
    structural floor) share a batch context, so the batch dependence cancels and raw
    units are comparable between them. Two REGIONS do not share donors, so only the
    normalized figures are comparable across them.

    A degenerate context (one donor, or every ``y_init`` identical) has zero spread, and
    the normalized figures are NaN there rather than an infinity or a silent zero: the
    question "what fraction of the reachable range did it move" has no answer when the
    reachable range is zero.
    """
    results = _require(summary, "results")
    y_init = np.array(
        [float(r["y_init"]) for r in results if r.get("y_init") is not None],
        dtype=np.float64,
    )
    if y_init.size == 0:
        raise ValueError("summary carries no y_init values; the context has no scale")
    span = float(np.ptp(y_init))
    sd = float(y_init.std(ddof=1)) if y_init.size > 1 else 0.0

    moved = np.array(
        [abs(float(r["y_cf"]) - float(r["y_init"])) for r in results],
        dtype=np.float64,
    )
    l2 = np.array([float(r["l2_distance"]) for r in results], dtype=np.float64)

    def _norm(values: np.ndarray, scale: float) -> dict:
        if not np.isfinite(scale) or scale <= 0:
            return {"median": float("nan"), "mean": float("nan"), "max": float("nan")}
        v = values / scale
        return {
            "median": float(np.median(v)),
            "mean": float(np.mean(v)),
            "max": float(np.max(v)),
        }

    return {
        "n_donors": int(len(results)),
        "context": {"y_init_span": span, "y_init_sd": sd},
        "residual_movement": {
            "raw": {
                "median": float(np.median(moved)),
                "mean": float(np.mean(moved)),
                "max": float(np.max(moved)),
            },
            "per_span": _norm(moved, span),
            "per_sd": _norm(moved, sd),
        },
        "input_movement_l2": {
            "median": float(np.median(l2)),
            "mean": float(np.mean(l2)),
            "max": float(np.max(l2)),
        },
    }


def per_gene_scores(per_gene_json: Mapping, target: str) -> dict[str, float]:
    """Per-gene unit map from a Task-2.3 json, keyed by PANEL INDEX (``g{index}``).

    The json carries no gene names; both cohorts are scored on the one committed HVG
    panel in panel order, so the index IS the unit identity. ``n_genes`` is REQUIRED and
    is checked against the vector length, and the caller aligns two cohorts with
    ``fill=None`` so a panel-length disagreement raises instead of silently unioning.

    Required rather than checked-when-present, because a json without it cannot establish
    its panel at all. Skipped, the check is absent exactly where it is needed: two cohorts
    truncated the same way carry identical ``g{index}`` keys, align cleanly and report a
    Spearman over a reduced panel that nothing in the output distinguishes from the full
    one.
    """
    importance = _require(per_gene_json, "per_gene_importance")
    if target not in importance:
        raise KeyError(
            f"target {target!r} not in per_gene_importance (have {sorted(importance)})"
        )
    values = importance[target]
    declared = _require(per_gene_json, "n_genes")
    if int(declared) != len(values):
        raise ValueError(
            f"per_gene_importance[{target!r}] has {len(values)} entries but the json "
            f"declares n_genes={int(declared)}"
        )
    return {f"g{i}": float(v) for i, v in enumerate(values)}


def pathway_scores(
    gsea_json: Mapping, target: str, *, databases: Sequence[str] | None = None
) -> dict[str, float]:
    """Pathway unit map (the P2 PRIMARY unit) from a Task-2.4 ``pathway_gsea.json``.

    Key = ``"{database}::{term}"``; score = ``1 - adjusted_p_value`` (rank-identical to
    ``-log10(adjusted_p)`` and finite at p = 0, see the module docstring).

    Parameters
    ----------
    databases
        Restrict to these databases; default = every database present for the target.
        A database named here and absent from the target RAISES: it is a caller's typo or
        a mis-pathed input, and swallowed it yields no units, then a constant vector under
        the caller's union + fill, then a NaN Spearman with nothing saying why. The
        default (``None``) path reads whatever the target carries and so cannot name an
        absent one.
    """
    per_target = _require(gsea_json, "per_target")
    if target not in per_target:
        raise KeyError(f"target {target!r} not in per_target (have {sorted(per_target)})")
    enrichment = _require(per_target[target], "enrichment")
    if databases is None:
        wanted = list(enrichment)
    else:
        wanted = list(databases)
        missing = [db for db in wanted if db not in enrichment]
        if missing:
            raise KeyError(
                f"requested database(s) {missing} absent from target {target!r} "
                f"(have {sorted(enrichment)}); a requested database that contributes no "
                "units leaves a constant vector and a NaN Spearman"
            )

    scores: dict[str, float] = {}
    for db in wanted:
        for record in enrichment[db]:
            term = record["term"]
            key = f"{db}::{term}"
            if key in scores:
                raise ValueError(
                    f"duplicate pathway unit {key!r} in target {target!r}; the term "
                    "table must carry one record per (database, term)"
                )
            scores[key] = 1.0 - float(record["adjusted_p_value"])
    return scores


def _require(payload: Mapping, key: str):
    if key not in payload:
        raise KeyError(f"missing required key {key!r} (have {sorted(payload)[:12]})")
    return payload[key]
