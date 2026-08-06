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

from collections.abc import Mapping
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
