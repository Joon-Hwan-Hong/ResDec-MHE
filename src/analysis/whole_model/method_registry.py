"""The single definition of where each interpretability method's summary lives.

The cross-method consensus reads one summary per method. Those locations were
restated in thirteen modules, and the copies diverged: one module resolved a
method to a different artifact class, another to a csv with no provenance stamps,
and two consumers read a file whose shape is shared by a different statistic
entirely. Nothing compared any two of the copies, which is why every divergence
survived.

This module owns the layout so there is one place to be right. It imports only the
standard library so a CPU-only driver can consume it: the reason the copies existed
at all is that the layout used to live in a module importing matplotlib at scope,
which no figure-free driver could import. That objection only ever blocked one
direction, and ``run_fidelity_anchor.py`` already imports across the boundary the
other way in production.

Cohort asymmetry is expressed in the TABLE rather than at call sites. Six of the
seven SEA-AD paths mirror the ROSMAP layout under a per-region interpretability
dir, because the attribution scripts write the same filenames on either cohort.
LOCO does not: its SEA-AD outputs sit in a sibling tree at a different depth, which
no shared subdirectory can express.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.analysis.whole_model.inputs import CorruptInputError


class MethodPaths(NamedTuple):
    """Where one method's summary sits under each cohort's ROOT.

    ``rosmap`` is relative to a ROSMAP root. ``seaad`` is a ``{region}``-templated
    path relative to the SEA-AD COHORT ROOT rather than to a per-region dir,
    because the two cohorts do not mirror each other for every method.

    ``rosmap_per_target`` exists for the methods whose ``rosmap`` path points into
    the refreshed CONSENSUS tree. That tree was produced for the composite target
    only, so its path is not target-relative and cannot be joined onto a residual
    target's root. Consumers that build per-target panels take this field for any
    root other than the composite one. ``None`` means ``rosmap`` is already
    target-relative and the same subpath serves every target.
    """

    rosmap: str
    seaad: str
    rosmap_per_target: str | None = None


# Keys are the CLI/argparse method names the consumers already use. The ROSMAP root
# joined with the ``rosmap`` subpaths reproduces the deployed argparse defaults
# exactly, so a rosmap resolve is byte-identical to what the deployed scripts read.
METHOD_PATHS: dict[str, MethodPaths] = {
    "captum_ig": MethodPaths(
        "captum_ig/composite_attribution_summary.json",
        "interpretability/{region}/captum_ig/composite_attribution_summary.json",
    ),
    "gradientshap": MethodPaths(
        "captum_robustness/gradientshap_attribution_summary.json",
        "interpretability/{region}/captum_robustness/"
        "gradientshap_attribution_summary.json",
    ),
    "smoothgrad": MethodPaths(
        "captum_robustness/smoothgrad_attribution_summary.json",
        "interpretability/{region}/captum_robustness/"
        "smoothgrad_attribution_summary.json",
    ),
    "attention": MethodPaths(
        "attention_attribution/attention_attribution_summary.json",
        "interpretability/{region}/attention_attribution/"
        "attention_attribution_summary.json",
    ),
    "wasserstein": MethodPaths(
        # The refreshed tree, not the deployed one: the deployed artifact was
        # computed against a superseded model, and this method consumes
        # model-defined labels, so retraining invalidated it while its filename
        # and config block stayed identical.
        "whole_model/consensus_refresh/rosmap/distributional_resilience/"
        "wasserstein_per_celltype_pseudobulk.json",
        "interpretability/{region}/distributional_resilience/"
        "wasserstein_per_celltype_pseudobulk.json",
        # The refresh covered the COMPOSITE target only. A residual target has its
        # own summary at the target-relative location below, and that one has NOT
        # been refreshed: its resilient/vulnerable label is defined from that
        # target's residual, so it is stale for exactly the reason the composite
        # artifact was rebuilt. Producing the refreshed residual summaries is
        # outstanding WORK, not a property of the residual targets.
        "distributional_resilience/wasserstein_per_celltype_pseudobulk.json",
    ),
    "cmi": MethodPaths(
        # Refreshed, for the same reason as wasserstein above.
        "whole_model/consensus_refresh/rosmap/"
        "conditional_mi_per_celltype_raw_max.json",
        "interpretability/{region}/conditional_mi_per_celltype_raw_max.json",
        "conditional_mi_per_celltype_raw_max.json",
    ),
    "loco": MethodPaths(
        "loco_zero_out/loco_per_celltype.json",
        "whole_model/loco/{region}/loco_per_celltype.json",
    ),
}

# Display labels of the methods whose per-cell-type RANK enters the consensus
# ON THE COMPOSITE (raw cogn_global) TARGET. Conditional MI is scored and reported
# but does NOT rank there: its per-cell-type ordering is not identifiable on that
# target (estimation error exceeds the between-cell-type spread, and no cell-type
# pair separates), so a rank column drawn from it carries no information while
# diluting every count that sums over methods. Its two resolvable sibling fields
# are not substitutes either, each correlating above 0.90 with raw cell abundance,
# which the consensus already carries as a model-free comparator.
#
# THE EXCLUSION IS TARGET-SPECIFIC, NOT A PROPERTY OF THE COHORT SIZE. Measured at
# the SAME n=516 with the same 200 Politis-Romano subsamples at m=400: on the
# composite target the implied true between-cell-type variance is NEGATIVE
# (-2.69e-04) with 0 of 465 pairs separating, while on the multi_axis RESIDUAL
# target it is POSITIVE (+2.92e-04) with 71 of 465 separating. On the composite
# every cell type sits near CMI 0.20 and there is nothing to separate; residualizing
# pathology out removes that shared component and the remainder varies by cell type.
# So this tuple is the COMPOSITE target's voting set. Pass ``rank_methods`` to
# ``compute_consensus`` for any other target rather than reusing this one, or a
# method carrying real signal is silently deleted (EXP-123, D357).
RANK_CONSENSUS_METHODS: tuple[str, ...] = (
    "IG", "GradientSHAP", "SmoothGrad", "AttnLRP", "GMAR",
    "GAF AF", "GAF AGF", "GAF GF", "Wasserstein", "LOCO",
)

# Display order of every method the consensus figures show, conditional MI
# included. This is deliberately WIDER than ``RANK_CONSENSUS_METHODS``: a reader
# must be able to see the ordering a non-ranking method produces without that
# ordering entering any count.
METHOD_ORDER: tuple[str, ...] = (
    "IG", "GradientSHAP", "SmoothGrad", "AttnLRP", "GMAR",
    "GAF AF", "GAF AGF", "GAF GF", "Wasserstein", "CMI", "LOCO",
)

# ROSMAP = the deployed canonical interpretability dir, the root all seven of its
# methods live under. SEA-AD = the replication COHORT ROOT, one level above its
# interpretability tree, because LOCO's SEA-AD artifacts are a sibling of that tree
# rather than inside it.
ROSMAP_INTERP_BASE = "outputs/canonical/interpretability"
SEAAD_COHORT_ROOT = "outputs/replication/seaad"
SEAAD_INTERP_BASE = f"{SEAAD_COHORT_ROOT}/interpretability"


def resolve_method_paths(
    cohort: str,
    region: str | None = None,
    rosmap_root: str | None = None,
    seaad_root: str | None = None,
) -> dict[str, str]:
    """Resolve every method's summary path for a cohort. Returns ``{name: path}``.

    ``cohort='rosmap'`` ignores ``region``. ``cohort='seaad'`` requires it.

    ``rosmap_root`` moves the ROSMAP root only, and ``seaad_root`` the SEA-AD root
    only, so an override on one cohort cannot silently move the other. The ROSMAP
    override exists because several drivers read a per-family ROSMAP arm that is
    deliberately NOT the deployed tree; declaring that root once here keeps the
    difference visible instead of spreading a private table per driver.

    Paths are returned as POSIX-style relative strings, matching what the deployed
    argparse defaults carry, so a caller comparing against those defaults compares
    like with like.
    """
    if cohort == "rosmap":
        if rosmap_root == "":
            raise ValueError(
                "rosmap_root='' would yield rooted relative paths like "
                "'/captum_ig/...', and Path(root) / '/a/b' DISCARDS root because "
                "pathlib reads a rooted string as absolute. To obtain the relative "
                "per-method locations, read METHOD_PATHS[name].rosmap directly."
            )
        root = rosmap_root if rosmap_root is not None else ROSMAP_INTERP_BASE
        return {
            name: f"{root}/{entry.rosmap}" for name, entry in METHOD_PATHS.items()
        }
    if cohort == "seaad":
        if not region:
            raise ValueError(
                "region is required when cohort='seaad' (the SEA-AD region whose "
                "per-method summaries are being resolved, e.g. DFC/MTG/MEC); got "
                f"region={region!r}."
            )
        root = seaad_root if seaad_root is not None else SEAAD_COHORT_ROOT
        return {
            name: f"{root}/{entry.seaad.format(region=region)}"
            for name, entry in METHOD_PATHS.items()
        }
    raise ValueError(f"unknown cohort {cohort!r} (expected 'rosmap' or 'seaad').")


# ---------------------------------------------------------------------------
# Scorers: summary -> {cell_type: score}, higher meaning more important.
#
# Each docstring names the field it reads AND the plausible alternative in the
# same file that it refuses. Those refusals are the estimand decision: every one
# of them would produce a per-cell-type vector that looks reasonable and ranks
# differently, so recording which was chosen is the only thing standing between a
# reader and a silent substitution.
# ---------------------------------------------------------------------------


def _per_cell_type_field(
    summary: Mapping, field: str, *, sign: float = 1.0
) -> dict[str, float]:
    """Read one field from a ``per_cell_type`` LIST of per-cell-type records.

    A duplicated cell type RAISES rather than silently keeping whichever record came
    last: the two records carry different scores, so the survivor would depend on file
    order alone. A missing ``per_cell_type`` block raises naming the keys that are
    present, because the same field name appears in several payload shapes and a bare
    KeyError does not say which shape was handed over.
    """
    if "per_cell_type" not in summary:
        raise KeyError(
            f"missing required key 'per_cell_type' (have {sorted(summary)[:12]})"
        )
    scores: dict[str, float] = {}
    for record in summary["per_cell_type"]:
        cell_type = str(record["cell_type"])
        if cell_type in scores:
            raise ValueError(
                f"duplicate cell type {cell_type!r} in per_cell_type; the table must "
                "carry one record per cell type"
            )
        scores[cell_type] = sign * float(record[field])
    return scores


def score_captum(summary: Mapping) -> dict[str, float]:
    """Score = mean of ``mean_abs_attribution`` over the retained top-K genes.

    NOT ``total_abs_attribution`` from ``cell_types_ranked_by_total_attribution``,
    which the same summary also carries. That is a SUM over the whole gene panel
    rather than a mean over each cell type's own retained list, so no common
    divisor relates the two and they rank cell types differently.

    A cell type whose top-gene list is EMPTY is omitted rather than scored zero,
    so a cohort-to-cohort roster asymmetry surfaces instead of being filled.
    """
    out: dict[str, float] = {}
    for cell_type, genes in summary["top_genes_per_cell_type"].items():
        if not genes:
            continue
        # ``np.mean``, not ``sum(...)/len(...)``: numpy sums pairwise and Python
        # sequentially, and the two disagree in the last bits on a majority of
        # inputs, so substituting one would be a reassociation wearing the name of
        # a simplification.
        out[str(cell_type)] = float(
            np.mean([g["mean_abs_attribution"] for g in genes])
        )
    return out


def score_attention(summary: Mapping, readout: str) -> dict[str, float]:
    """Score = ``mean_importance`` from one readout's ``rank_by_mean_importance``.

    The attention summary carries five readouts in one file, so the readout is a
    required argument: NOT a default, because silently scoring one readout while a
    caller believed it asked for another is unrecoverable from the output.
    """
    if readout not in summary:
        raise ValueError(
            f"attention summary carries no {readout!r} readout; available readouts "
            f"are {sorted(k for k in summary if isinstance(summary[k], dict))}"
        )
    scores: dict[str, float] = {}
    for item in summary[readout]["rank_by_mean_importance"]:
        cell_type = str(item["cell_type"])
        if cell_type in scores:
            raise ValueError(
                f"duplicate cell type {cell_type!r} in {readout!r} "
                "rank_by_mean_importance; the ranking must list each cell type once"
            )
        scores[cell_type] = float(item["mean_importance"])
    return scores


def score_wasserstein(summary: Mapping) -> dict[str, float]:
    """Score = ``wasserstein_per_gene_mean``.

    NOT a per-gene total or the top-gene list also present in the file. Callers
    must obtain this summary through the checking loader that verifies
    ``provenance.source``: a summary of this shape can be computed on raw
    pseudobulk expression or on an attribution tensor, the two differ by orders of
    magnitude, and ``per_cell_type`` alone does not tell them apart.
    """
    return _per_cell_type_field(summary, "wasserstein_per_gene_mean")


def score_cmi(summary: Mapping) -> dict[str, float]:
    """Score = ``conditional_mi_given_pathology``.

    NOT ``unconditional_mi`` and NOT ``delta``, both of which the same file
    carries. Those two drop or invert the pathology conditioning that motivated
    including a conditional-MI method at all, and each correlates above 0.90 with
    raw cell abundance, so substituting one exchanges this method's estimand for a
    restatement of the data profile.
    """
    return _per_cell_type_field(summary, "conditional_mi_given_pathology")


def score_loco(summary: Mapping) -> dict[str, float]:
    """Score = ``-delta_r2_vs_canonical``, so more-important sorts first.

    The raw delta is POSITIVE when removing a cell type improved R2 (adversarial)
    and NEGATIVE when removing it hurt (load-bearing), so the sign is flipped to
    make "largest score" mean "largest drop".

    NOT ``delta_r2_std`` or the per-fold vector, and on the SEA-AD branch NOT
    ``base_delta_r2`` or ``true_composite_delta_r2``: those exist on one cohort
    only, so scoring them would compare two cohorts on a quantity just one of them
    reports.
    """
    return _per_cell_type_field(summary, "delta_r2_vs_canonical", sign=-1.0)


_SCORERS = {
    "captum_ig": score_captum,
    "gradientshap": score_captum,
    "smoothgrad": score_captum,
    "wasserstein": score_wasserstein,
    "cmi": score_cmi,
    "loco": score_loco,
}


def score(method: str, summary: Mapping) -> dict[str, float]:
    """Score one method's summary. ``attention`` goes through :func:`score_attention`."""
    if method == "attention":
        raise ValueError(
            "the attention summary carries five readouts, so use "
            "score_attention(summary, readout) and name the one you mean"
        )
    if method not in _SCORERS:
        raise ValueError(
            f"unknown method {method!r}; known methods are {sorted(_SCORERS)} "
            "plus 'attention' via score_attention"
        )
    return _SCORERS[method](summary)


def check_loco_identity(
    summary: dict, path: str, cohort: str, region: str | None
) -> None:
    """Verify a LOCO summary came from the cohort and region its path implies.

    The directory a file sits in is a claim; the ``provenance`` stamps are the
    evidence. Without this check a DFC invocation that resolved or was handed
    another region's summary scores MTG's per-cell-type vector under DFC's name, and
    the resulting consensus column looks entirely reasonable while being wrong.

    The two branches are not symmetric, and the asymmetry is a property of the
    producers. The SEA-AD LOCO producer stamps ``cohort`` and ``region`` inside
    ``provenance``; the ROSMAP producer writes neither, so a ROSMAP artifact carries
    neither and its branch is checked for their ABSENCE. WHAT THAT CANNOT DO:
    establish the ROSMAP file's cohort POSITIVELY. It refuses a SEA-AD summary read
    from the ROSMAP path (a SEA-AD one names both keys) and it cannot distinguish a
    genuine ROSMAP artifact from any other unstamped file, so an unstamped input on
    the ROSMAP branch passes on the strength of its path alone.

    A ``provenance`` that is PRESENT but not a mapping is refused on both branches
    rather than read as an absence. Coercing it to an empty mapping would make a
    structurally broken file indistinguishable from an unstamped one: it would pass
    the ROSMAP absence check outright, and on the SEA-AD branch it would be reported
    as a missing stamp, which points at the producer instead of at the file.
    """
    block = summary.get("provenance")
    if block is not None and not isinstance(block, dict):
        raise CorruptInputError(
            f"{path} carries a provenance block of type "
            f"{type(block).__name__!r} rather than a mapping, so its cohort and "
            "region stamps cannot be read at all; this is a malformed summary "
            "rather than an unstamped one, and the file itself is what needs "
            "fixing"
        )
    block = block if isinstance(block, dict) else {}
    if cohort == "rosmap":
        present = sorted(key for key in ("cohort", "region") if key in block)
        if present:
            raise CorruptInputError(
                f"{path} carries {present} in its provenance stamps, which the LOCO "
                "producer writes on the SEA-AD branch only, but its path implies "
                "cohort='rosmap'; refusing to score a copied or mis-pathed input"
            )
        return
    tails = {
        "cohort": "refusing to score a copied or mis-pathed input",
        "region": "refusing to score one region's LOCO vector under another's name",
    }
    for key, expected in (("cohort", "seaad"), ("region", region)):
        if key not in block:
            raise CorruptInputError(
                f"{path} carries no provenance {key!r} stamp, so the {key} it was "
                f"produced for cannot be established; its path implies "
                f"{key}={expected!r}. The SEA-AD LOCO producer stamps this key on "
                "every run, so a summary without it did not come from that producer "
                "and must be REGENERATED rather than read leniently"
            )
        observed = block[key]
        if observed != expected:
            raise CorruptInputError(
                f"{path} carries {key}={observed!r} but its path implies "
                f"{key}={expected!r}; {tails[key]}"
            )


# ---------------------------------------------------------------------------
# Consensus computation. MOVED here from
# scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py, verbatim except for
# one import deferral noted below. A plotting script must not own data definitions: two
# production modules and three test modules imported these names, and BOTH production
# importers had already wrapped the import inside a function body to dodge that script's
# module-level matplotlib. The dependency ran backwards; this is the inversion the
# 2026-07-29 registry-centralization plan specified and only half-completed.
# ---------------------------------------------------------------------------
_SELECTION_NOTE = (
    "row_cts is a DISPLAY subset chosen for the figure; ranks and top5_counts "
    "span the FULL roster. Count membership over full_roster_cts, never over "
    "row_cts, because counting on the retained rows conditions on selection. "
    "n_cts_with_any_vote is the number of cell types receiving at least one "
    "top-5 vote and is the correct denominator for 'how many cell types are "
    "ranked at all'; hidden_voting_cts names the ones the figure omits."
)


def resolve_method_json_paths(
    cohort: str,
    region: str | None = None,
    base_dir: str | None = None,
) -> dict[str, str]:
    """Resolve the per-method summary paths for a cohort/region.

    Delegates to :mod:`src.analysis.whole_model.method_registry`, which owns the
    layout. Kept under this name because the argparse defaults below and several
    callers reference it.

    ``base_dir`` overrides the ROOT the cohort's relative paths are joined onto, and
    that root is a DIFFERENT LEVEL per cohort: the interpretability dir for ROSMAP,
    the cohort root one level above it for SEA-AD, because LOCO's SEA-AD artifacts
    are a sibling of the interpretability tree rather than inside it.
    """
    if cohort == "rosmap":
        return resolve_method_paths("rosmap", rosmap_root=base_dir)
    if cohort == "seaad":
        return resolve_method_paths("seaad", region=region, seaad_root=base_dir)
    return resolve_method_paths(cohort, region=region)

def _rank_dict(scores: dict[str, float]) -> dict[str, int]:
    """Convert score dict into rank dict (1 = highest)."""
    sorted_cts = sorted(scores.items(), key=lambda kv: -kv[1])
    return {ct: rank for rank, (ct, _) in enumerate(sorted_cts, start=1)}


def _load_all_rankings(
    paths: dict[str, str],
    cohort: str = "rosmap",
    region: str | None = None,
) -> dict[str, dict[str, int]]:
    """Compute per-method rank dicts. Returns {method_label: {ct: rank}}.

    ``paths`` maps the CLI/argparse method names (captum_ig, gradientshap,
    smoothgrad, attention, wasserstein, cmi, loco) to that method's per-method
    summary JSON path. The score-extraction + ranking math is identical for any
    cohort/region: only the file locations differ (see ``resolve_method_json_paths``).

    ``cohort``/``region`` are the identity the LOADED files are checked against, not
    a second way to locate them: they say which cohort and region the caller believes
    ``paths`` points at, and ``check_loco_identity`` refuses a LOCO summary whose own
    stamps disagree.
    """
    out: dict[str, dict[str, int]] = {}

    ig = json.loads(Path(paths["captum_ig"]).read_text())
    out["IG"] = _rank_dict(score_captum(ig))

    gs = json.loads(Path(paths["gradientshap"]).read_text())
    out["GradientSHAP"] = _rank_dict(score_captum(gs))

    sg = json.loads(Path(paths["smoothgrad"]).read_text())
    out["SmoothGrad"] = _rank_dict(score_captum(sg))

    attn = json.loads(Path(paths["attention"]).read_text())
    out["AttnLRP"] = _rank_dict(score_attention(attn, "attnlrp"))
    out["GMAR"] = _rank_dict(score_attention(attn, "gmar"))
    out["GAF AF"] = _rank_dict(score_attention(attn, "gaf_af"))
    out["GAF AGF"] = _rank_dict(score_attention(attn, "gaf_agf"))
    out["GAF GF"] = _rank_dict(score_attention(attn, "gaf_gf"))

    # Deferred: src.analysis.resilience_distributional costs +1429 modules (pandas, scipy,
    # sklearn). Importing it at module level here would make the registry heavy and break
    # test_importing_the_registry_is_cheap, which is the guard that keeps this module a
    # lookup table rather than a science stack.
    from src.analysis.resilience_distributional import load_wasserstein_summary
    wass = load_wasserstein_summary(paths["wasserstein"])
    out["Wasserstein"] = _rank_dict(score_wasserstein(wass))

    cmi = json.loads(Path(paths["cmi"]).read_text())
    out["CMI"] = _rank_dict(score_cmi(cmi))

    loco = json.loads(Path(paths["loco"]).read_text())
    check_loco_identity(loco, paths["loco"], cohort, region)
    out["LOCO"] = _rank_dict(score_loco(loco))

    return out


def _rank_all_cts(
    rankings: dict[str, dict[str, int]],
    rank_methods: tuple[str, ...] = RANK_CONSENSUS_METHODS,
) -> tuple[list[str], dict[str, int]]:
    """Order the FULL cell-type roster by top-5 frequency across the RANK methods.

    Returns ``(ordered_roster, freq)``. ``freq`` counts, per cell type, how many
    rank-consensus methods placed it in their own top 5; a cell type absent from
    ``freq`` received no vote at all.

    ``rank_methods`` is the set whose top-5 placements COUNT, defaulting to the
    registry's ``RANK_CONSENSUS_METHODS``. It is a parameter because the voting set is
    a property of the TARGET, not a global: CMI's per-cell-type ordering is not
    identifiable on the composite target (implied true between-CT variance NEGATIVE,
    0 of 465 pairs separating) but IS on the multi_axis residual target (+2.92e-04,
    71 of 465), so the same exclusion is right for one and wrong for the other
    (D357). Passing the wrong set silently deletes or admits a method's votes.

    Methods outside ``rank_methods`` are still displayed in the grid but
    do not vote for which rows appear, so a method whose ordering is not
    identifiable cannot pull a cell type into the figure.

    The ordering key is ``(-freq, rank_sum)`` applied to EVERY cell type rather
    than to the voters alone. Non-voters carry ``freq = 0`` and therefore sort
    strictly after every voter, so the head of this list is the voter list in
    voter order, and its first ``top_n`` entries are exactly the rows the figure
    displays. That is what lets the artifact carry the full roster without moving
    a single plotted row.
    """
    freq: dict[str, int] = {}
    for method, ranks in rankings.items():
        if method not in rank_methods:
            continue
        for ct, rank in ranks.items():
            if rank <= 5:
                freq[ct] = freq.get(ct, 0) + 1
    roster = {ct for ranks in rankings.values() for ct in ranks}
    # Tie-break on best (lowest) overall rank sum so Splatter beats CTs with
    # similar frequency. The "absent CT" rank fallback is one past the worst
    # possible rank (= max_rank + 1), where max_rank is the largest rank that
    # could appear given each method's CT universe. We compute this from the
    # rankings dict instead of hardcoding 32 (was: 31 CTs + 1) so the heatmap
    # tolerates expanded CT taxonomies.
    max_rank_per_method = max(
        (max(ranks.values(), default=0) for ranks in rankings.values()),
        default=0,
    )
    absent_rank_fallback = max_rank_per_method + 1
    rank_sum: dict[str, int] = {}
    for ct in roster:
        rank_sum[ct] = sum(
            ranks.get(ct, absent_rank_fallback) for ranks in rankings.values()
        )
    ordered = sorted(roster, key=lambda c: (-freq.get(c, 0), rank_sum[c]))
    return ordered, freq


def _extend_to_tie(roster: Sequence[str], freq: Mapping[str, int], n: int) -> list[str]:
    """Take the first ``n`` of ``roster``, then keep every entry TIED with the n-th.

    THE DEFECT THIS REMOVES. The roster is ordered by a tally of small integers over 10 or 11
    methods, so the boundary at any fixed ``n`` is routinely TIED. On the composite artifact two
    cell types sit on the same count at the cut and one is dropped; on multi_axis, four are tied
    and one is dropped. Which one survives is settled by an arbitrary tie-break among equals.

    That is not a presentation detail. The dropped cell type on the composite is Upper-layer
    intratelencephalic, which the moderation consensus ranks FOURTH, and the paper's crux is the
    comparison between what moderation implicates and what attribution ranks. A reader checking
    whether the moderation substrate appears in the attribution set finds it ABSENT while a cell
    type on the SAME vote count is present, so the absence reads as a result and is a coin flip.

    Returning a tied group whole makes the cut honest: the row count becomes data-dependent, which
    is the correct trade. A caller that needs a fixed count must decide the tie explicitly rather
    than inherit whatever ``sorted`` did.
    """
    roster = list(roster)
    if n >= len(roster):
        return roster
    # `.get(ct, 0)`, not `freq[ct]`: the roster spans the FULL cell-type set while `freq` holds
    # only those that received a vote, so a bare lookup raises KeyError on the first zero-vote
    # cell type past the cut (measured: 'Deep-layer near-projecting'). A zero-vote entry has a
    # frequency, and it is 0.
    cutoff = freq.get(roster[n - 1], 0)
    return roster[:n] + [ct for ct in roster[n:] if freq.get(ct, 0) == cutoff]


def _select_rows(rankings: dict[str, dict[str, int]], top_n: int) -> list[str]:
    """Select rows = top-N CTs by total top-5 frequency across the RANK methods.

    A truncation of :func:`_rank_all_cts`, which owns the ordering. This and
    ``compute_consensus`` BOTH route through :func:`_extend_to_tie`: truncating in two places
    is how the two disagree, which is the divergence the registry centralisation exists to
    remove. The returned length is therefore data-dependent and can exceed ``top_n``.
    """
    ordered, freq = _rank_all_cts(rankings)
    return _extend_to_tie(ordered, freq, top_n)


def _build_rank_grid(
    rankings: dict[str, dict[str, int]],
    rows: Iterable[str],
    methods: Iterable[str],
) -> np.ndarray:
    """Return integer grid (n_rows, n_methods) of ranks (NaN if not in top-5+plotted)."""
    rows = list(rows)
    methods = list(methods)
    grid = np.full((len(rows), len(methods)), np.nan, dtype=float)
    for i, ct in enumerate(rows):
        for j, m in enumerate(methods):
            r = rankings[m].get(ct)
            if r is None:
                continue
            grid[i, j] = r
    return grid


def compute_consensus(
    method_json_paths: dict[str, str],
    top_n_rows: int = 10,
    cohort: str = "rosmap",
    region: str | None = None,
    rank_methods: tuple[str, ...] = RANK_CONSENSUS_METHODS,
) -> dict:
    """Compute the P6 cross-method consensus ``matrix_summary`` for one cohort/region.

    ``method_json_paths`` maps the CLI/argparse method names (captum_ig,
    gradientshap, smoothgrad, attention, wasserstein, cmi, loco) to that method's
    per-method summary JSON path (same field names on any cohort/region; see
    ``resolve_method_json_paths``). The P6 score extraction (the registry scorers)
    and the rank grid (``_rank_dict``/``_build_rank_grid``) are reused verbatim.
    Row selection is NOT: it goes through ``_rank_all_cts``, which orders the full
    roster and truncates, where the original selected over the voters alone. That
    is a widening rather than a re-ordering, and the equality is MEASURED rather
    than inferred from code reuse: recomputing every deployed artifact reproduces
    its ``row_cts`` and every ``ranks``/``top5_counts`` value exactly, in ROSMAP
    and in all ten SEA-AD regions.

    ``cohort``/``region`` are the identity the loaded LOCO summary is checked against
    (see ``_load_all_rankings``), and they change no score and no ranking.

    They DEFAULT to the ROSMAP contract, so a caller that omits them has its LOCO
    input checked for the ABSENCE of the cohort/region stamps. That default is
    deliberate: ROSMAP is the PERMISSIVE branch (absence only, no positive identity),
    so an omitted argument cannot smuggle a SEA-AD summary past the SEA-AD checks,
    only decline to establish a ROSMAP one. The reverse default would refuse every
    legitimate ROSMAP call.

    Returns the ``matrix_summary`` dict written to ``consensus_heatmap_data.json``.
    ``row_cts`` is the DISPLAY subset the figure draws, in select order;
    ``full_roster_cts`` is every cell type any method ranked, in the same order
    extended past the truncation, so ``full_roster_cts[:len(row_cts)] == row_cts``.
    ``row_cts`` is a PREFIX of the roster but its length is data-dependent and may
    exceed ``top_n_rows``, because the cut is extended through a tied group.
    ``ranks`` and ``top5_counts`` are keyed on the FULL roster: a cell type's
    top-5 count is a function of its own rank vector alone, so widening the
    roster adds keys and changes no value that a narrower emission carried.
    Inner rank keys follow ``METHOD_ORDER``.
    """
    rankings = _load_all_rankings(method_json_paths, cohort, region)
    roster, freq = _rank_all_cts(rankings, rank_methods)
    # EXTENDED THROUGH TIES. A fixed cut at ``top_n_rows`` lands on a tied group routinely,
    # because the ordering is a tally of small integers over 10 or 11 methods, and then which
    # of the equals survives is settled by whatever ``sorted`` did. On the composite artifact
    # the dropped cell type was Upper-layer intratelencephalic, which the moderation consensus
    # ranks FOURTH and which the paper explicitly compares against, so its absence from the
    # displayed set read as a result while being a coin flip. ``row_cts`` is therefore
    # data-dependent in length, which is the correct trade: a caller needing a fixed count has
    # to decide the tie itself rather than inherit an arbitrary one.
    rows = _extend_to_tie(roster, freq, top_n_rows)
    # The grid spans the FULL roster. The figure is drawn from ``row_cts`` alone
    # (see ``_grid_from_matrix_summary``), so widening the emitted grid adds
    # counts and rank entries without moving a plotted row.
    grid = _build_rank_grid(rankings, roster, METHOD_ORDER)
    # Columns whose rank votes: the grid still DISPLAYS every method, so a reader
    # sees the non-ranking method's ordering, but it does not enter any count.
    rank_cols = [j for j, m in enumerate(METHOD_ORDER) if m in rank_methods]
    voting = [ct for ct in roster if freq.get(ct, 0) > 0]
    placements_total = sum(freq.values())
    placements_shown = sum(freq.get(ct, 0) for ct in rows)
    return {
        "row_cts": rows,
        # --- roster accounting -------------------------------------------------
        # ``row_cts`` is a DISPLAY subset. Counting membership over it conditions
        # on selection. Everything below describes what the subset leaves out so
        # the hazard travels with the artifact that has it.
        "n_display_rows": len(rows),
        "full_roster_cts": roster,
        "n_full_roster": len(roster),
        "voting_cts": voting,
        "n_cts_with_any_vote": len(voting),
        "hidden_voting_cts": {ct: freq[ct] for ct in voting[len(rows):]},
        # Two different quantities, both needed, because they differ whenever a
        # hidden cell type holds more than one vote: ITG hides 5 CELL TYPES
        # carrying 6 VOTES. Reporting one as the other is why a truncation count
        # is easy to misstate.
        "n_hidden_voting_cts": max(0, len(voting) - len(rows)),
        "n_placements_total": placements_total,
        "n_placements_shown": placements_shown,
        "n_hidden_placements": placements_total - placements_shown,
        "selection_note": _SELECTION_NOTE,
        # A list, matching the sibling key below and what a reader gets back after
        # a round trip: the registry owns the order as an immutable tuple, and the
        # emitted payload must have the shape it deserializes to.
        "methods": list(METHOD_ORDER),
        "rank_consensus_methods": list(rank_methods),
        "n_rank_methods": len(rank_methods),
        "ranks": {
            ct: {m: int(grid[i, j]) if not np.isnan(grid[i, j]) else None
                 for j, m in enumerate(METHOD_ORDER)}
            for i, ct in enumerate(roster)
        },
        # Full roster. A cell type's own count depends only on its own rank
        # vector, so widening the roster ADDS keys and changes no existing value.
        "top5_counts": {
            ct: int(np.sum((grid[i, rank_cols] >= 1) & (grid[i, rank_cols] <= 5)))
            for i, ct in enumerate(roster)
        },
    }
