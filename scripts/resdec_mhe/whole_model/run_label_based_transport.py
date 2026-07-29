"""Label-based transport concordance, ROSMAP vs each SEA-AD region, with NO floor.

Asks whether the ROSMAP per-cell-type pattern of the three LABEL-based methods
(Wasserstein, conditional MI, LOCO) REAPPEARS or DISSOLVES out of cohort:

  observed = Spearman(ROSMAP per-CT score vector, region per-CT score vector)     (P12)

and nothing else. These methods get the P12 LABEL-permutation null rather than an input
shuffle (``structural_floor``'s module docstring pins which methods get which), so this
family has no structural-floor arm, reports NO ``floor_concordance`` and NO
``input_driven``, and its numbers must never be placed in an ``input_driven`` column
beside the two frozen-model families'. What IS comparable with those families is the
OBSERVED rho, the same statistic on a different score definition.

**None of the three is model-free, and none may be described as such.** CMI's Y is the
model's composite PREDICTION, Wasserstein's resilient/vulnerable split is quantiles of
the model's signed error, and LOCO ablates a cell type and re-runs the model. They are
MODEL-DEFINED probes of whether the structure of the model's own errors transports out of
cohort. The imposes-versus-reflects question, which needs a probe with no model in it at
all, is answered by the data-profile probe and not here.

The per-CT scores are the consensus definitions
(``transport_concordance.{wasserstein,cmi,loco}_per_ct_scores``), one per method because
each reads a different field of the same ``per_cell_type`` record shape. Alignment is by
CELL-TYPE NAME with ``fill=None``: both cohorts are scored on the same fixed cell-type
set, so a difference is a wiring error, not an absence, and it raises.

This family is written to its OWN file with its OWN BH family. Folding it into either
frozen-model family's output would enlarge that file's declared family and retroactively
move every ``p_bh`` already reported from it.

Everything from the input guards to the BH family lives in
``src.analysis.whole_model.transport_driver``, which this file specialises with a method
table, three scorers and a family name, so the guards are the SAME objects the sibling
drivers run rather than a second copy of them.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.inputs import SEAAD_REGIONS, CorruptInputError
from src.analysis.whole_model.transport_concordance import (
    cmi_per_ct_scores,
    loco_per_ct_scores,
    wasserstein_per_ct_scores,
)
from src.analysis.whole_model.transport_driver import (
    COHORT_STAMP_EXPLICIT,
    COHORT_STAMP_EXPLICIT_SEAAD_ONLY,
    EXPECTED_N_UNITS,
    STAMP_SCOPE_PROVENANCE,
    DegenerateResultError,
    MethodSpec,
    StampPolicy,
    TransportSpec,
    build_parser as _build_parser,
    build_summary as _build_summary,
    donor_overlap,
    load_ct_scores as _load_ct_scores,
    method_scorer,
    roster,
    run,
    summary_path as _summary_path,
)

logger = logging.getLogger("run_label_based_transport")

# The shared machinery's symbols are re-exported under this driver's name because they
# are part of ITS interface: a reader auditing this family reaches for the guard, the
# roster and the error classes through the driver that produced the file.
__all__ = [
    "BH_FAMILY",
    "EXPECTED_N_UNITS",
    "METHODS",
    "OUT_DEFAULT",
    "REGIONS",
    "ROSMAP_ROOT_DEFAULT",
    "SEAAD_PSEUDOBULK_ROOT_DEFAULT",
    "SEAAD_ROOT_DEFAULT",
    "SPEC",
    "CorruptInputError",
    "DegenerateResultError",
    "build_parser",
    "build_summary",
    "load_ct_scores",
    "main",
    "rosters",
    "summary_path",
]

REGIONS = SEAAD_REGIONS

# The ROSMAP root of the two DISTRIBUTIONAL methods is the consensus REFRESH tree, not
# their deployed copies. The deployed Wasserstein and CMI artifacts were produced by an
# earlier model generation than every other input this program reads, and a transport
# concordance assembled across two generations would compare a ROSMAP vector from one
# model against a SEA-AD vector from another while looking entirely well formed. The
# refresh tree holds the same two analyses regenerated from the current model. LOCO is
# read from its DEPLOYED artifact, which is current and has no refreshed counterpart.
ROSMAP_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/canonical/interpretability"
# The SEA-AD ROOT, not a per-region one: the three methods place the region at DIFFERENT
# depths under it, so each method's own ``seaad_relpath`` carries the region rather than
# the caller assembling a path the method table cannot see.
SEAAD_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/replication/seaad"
# The substrate the per-region donor ROSTERS come from, which is where the region-sharing
# structure of the replication cohort is visible; no summary in this family records the
# donors that went into it.
SEAAD_PSEUDOBULK_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/replication/seaad/pseudobulk"
ROSMAP_PSEUDOBULK_ROOT_DEFAULT = _WORKTREE_ROOT / "data/precomputed"
OUT_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/label_based_transport"
)

# method -> where its summary lives on each cohort, how its producer stamps identity, and
# which field its per-CT score reads. The relative paths are restated from
# ``scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py:75-90``, which is
# the authority for where these three jsons live, rather than imported: that module
# imports matplotlib at module scope and this driver is CPU-only and figure-free.
#
# The two cohorts do NOT mirror each other here, in two independent ways, and both are
# expressed in the table rather than worked around at a call site:
#   * Wasserstein and CMI sit under the ROSMAP refresh tree and under the SEA-AD
#     interpretability tree, so their two relative paths differ in their leading segments.
#   * LOCO sits under a different tree AND at a different depth on each side
#     (``loco_zero_out/`` against ``whole_model/loco/<REGION>/``), which no single shared
#     subdirectory can express at all.
#
# The identity stamps differ per producer too. The distributional producers stamp cohort,
# region and input_shuffle flat on BOTH branches. LOCO stamps cohort and region inside its
# provenance block on the SEA-AD branch and its ROSMAP artifact predates that seam and
# carries neither, so its ROSMAP side is checked for their ABSENCE: that still refuses a
# SEA-AD summary read from the ROSMAP path, and what it cannot do is recorded in the
# output's provenance rather than passed over. LOCO stamps no input_shuffle on either
# branch, which is declared here so the arm check stays STRICT for the two producers that
# do stamp one.
METHODS: dict[str, MethodSpec] = {
    "wasserstein": MethodSpec(
        "whole_model/consensus_refresh/rosmap/distributional_resilience",
        "wasserstein_per_celltype_pseudobulk.json",
        seaad_relpath="interpretability/{region}/distributional_resilience",
        stamps=StampPolicy(cohort=COHORT_STAMP_EXPLICIT),
        scorer=wasserstein_per_ct_scores,
    ),
    "cmi": MethodSpec(
        "whole_model/consensus_refresh/rosmap",
        "conditional_mi_per_celltype_raw_max.json",
        seaad_relpath="interpretability/{region}",
        stamps=StampPolicy(cohort=COHORT_STAMP_EXPLICIT),
        scorer=cmi_per_ct_scores,
    ),
    "loco": MethodSpec(
        "loco_zero_out",
        "loco_per_celltype.json",
        seaad_relpath="whole_model/loco/{region}",
        stamps=StampPolicy(
            cohort=COHORT_STAMP_EXPLICIT_SEAAD_ONLY,
            scope=STAMP_SCOPE_PROVENANCE,
            arm=False,
        ),
        scorer=loco_per_ct_scores,
    ),
}

BH_FAMILY = "label_based_observed_rosmap_vs_region"
BH_FAMILY_DESCRIPTION = (
    "every observed ROSMAP-vs-region per-CT concordance p in this file, one per "
    "(method, region); these methods have no structural-floor arm, so no floor "
    "comparison exists to enter or to be excluded from the family"
)

_SCORING = (
    "Label-based transport concordance (P12) = Spearman of the per-cell-type score "
    "vector, ROSMAP vs each SEA-AD region, for Wasserstein / conditional MI / LOCO. "
    "NONE OF THE THREE IS MODEL-FREE and none may be reported as such: CMI's Y is the "
    "model's composite PREDICTION, Wasserstein's resilient-vs-vulnerable split is "
    "quantiles of the model's signed error, and LOCO ablates a cell type and re-runs the "
    "model. What they measure is whether the structure of the model's own errors "
    "transports out of cohort; they cannot separate 'the model imposes a per-cell-type "
    "structure' from 'the data contains one', which needs a probe with no model in it. "
    "NO STRUCTURAL FLOOR EXISTS FOR THESE METHODS AND NONE IS REPORTED: by spec the "
    "label-based methods get the label-permutation null instead of an input shuffle, so "
    "this file carries no floor_concordance and no input_driven_concordance, and these "
    "numbers must not be placed in an input_driven column beside the gradient-trio or "
    "attention families. The comparison those families share with this one is "
    "OBSERVED rho against OBSERVED rho. "
    "Per-cell-type scores are the consensus definitions: Wasserstein reads "
    "wasserstein_per_gene_mean (not wasserstein_per_gene_top10), CMI reads "
    "conditional_mi_given_pathology (NOT unconditional_mi, which ranks cell types partly "
    "by how well they track pathology, and NOT delta = unconditional - conditional, "
    "which is frequently negative and ranks by pathology confounding), and LOCO reads "
    "-delta_r2_vs_canonical, the residual target's delta-R2 sign-flipped so that "
    "most-load-bearing is the largest score and the method shares the "
    "more-is-more-important orientation of everything it is read beside. "
    "CMI's CONDITIONING DIMENSION DIFFERS BY COHORT: ROSMAP conditions on 3 pathology "
    "constructs (gpath, amylsqrt, tangsqrt) and SEA-AD on the 1 harmonized neuropath "
    "gpath-mirror composite it carries, so the two conditional MIs residualize against "
    "covariate spaces of different dimension. That is what each cohort measures and it is "
    "the measurement rather than a defect, and it is stated once here rather than "
    "repeated per region. "
    "LOCO'S COLUMN IS THE LEAST STABLE VECTOR IN THIS FILE: the scored residual-target "
    "delta-R2 moved with Spearman 0.721 to 0.952 under a region-routing correction to its "
    "producer, and that correction changed the top-ranked cell type in 3 of 7 regions, so "
    "a LOCO transport rho carries more producer sensitivity than the other two and a "
    "cell-type ranking read off it should be treated accordingly. "
    "Units are aligned by CELL-TYPE NAME over identical unit sets (fill=None, so an "
    "asymmetry raises), never by independently sorting the two vectors. The permutation "
    "null permutes the REGION score labels with ROSMAP held fixed, n >= 1000 draws, "
    "add-one upper-tail p; ONE seed is reused for every method/region, so all comparisons "
    "share the same permutation orders, which preserves the cross-comparison correlation "
    "and keeps the family honestly wide at the cost of p-values that are dependent across "
    "regions. Multiplicity: p_bh is the Benjamini-Hochberg adjustment over the named "
    "family '" + BH_FAMILY + "' (" + BH_FAMILY_DESCRIPTION + "), with the family size "
    "recorded as bh_family.size. That family is exactly this file's own comparisons: "
    "folding them into either frozen-model family's file would enlarge its declared "
    "family and retroactively move every p_bh already reported from it. "
    "region_matrix is the same statistic between every pair of SEA-AD regions "
    "(region-invariance), and rosters.seaad gives, for each pair, the number of donors "
    "the two regions SHARE: the ten regions are drawn from a far smaller donor pool than "
    "their combined row count, so a high off-diagonal entry is read against the overlap "
    "beside it rather than as independent replication. No region is dropped and no donor "
    "deduplicated on account of it. "
    "IDENTITY CHECKS ARE NOT UNIFORM ACROSS THE THREE METHODS and provenance.identity_"
    "checks records which ran. Wasserstein and CMI stamp cohort, region and input_shuffle "
    "on both branches and are checked against all three. LOCO stamps cohort and region "
    "inside its provenance block on the SEA-AD branch only, so its ROSMAP artifact is "
    "checked for their ABSENCE (which still refuses a SEA-AD summary read from the ROSMAP "
    "path) rather than for a matching stamp, and LOCO stamps no input_shuffle on either "
    "branch, so its arm cannot be established from content at all. It also has no shuffle "
    "arm anywhere to be confused with. No fold-roster check applies to any method here: "
    "none of the three producers ensembles folds per donor, so --expected-folds governs "
    "nothing in this driver. WHAT THE IDENTITY CHECKS COVER: each compares a stamp "
    "against the path the file was read from, so it catches a MIS-PATHED artifact and not "
    "a MIS-STAMPED one. A producer that wrote the wrong cohort or region into an "
    "otherwise correctly named directory agrees with its path and is not detectable from "
    "content. THE ROSMAP DISTRIBUTIONAL INPUTS ARE THE REFRESH TREE, not the deployed "
    "copies of the same two analyses, which predate the current model generation; mixing "
    "them would compare a ROSMAP vector from one model against a SEA-AD vector from "
    "another. No non-finite value and no comparison scored on fewer than the full "
    "cell-type roster reaches this file: both raise instead."
)


def rosters(args: argparse.Namespace) -> dict:
    """The donor rosters behind the region matrix, as a top-level output block.

    Required, not best-effort: the region-to-region matrix is not interpretable without
    knowing how much of it is the same people, so a missing pseudobulk root is fatal with
    the root named rather than an omitted block.

    The overlap is over each region's full pseudobulk roster, which is the substrate all
    three producers read. The scored subsets are narrower in a producer-specific way (a
    quantile split for Wasserstein, the finite-outcome subset for LOCO), so this is the
    donor structure of the regions rather than of any one method's comparison.
    """
    region_ids = {
        region: roster(Path(args.seaad_pseudobulk_root) / region)
        for region in args.regions
    }
    return {
        "rosters": {
            "rosmap": {
                "root": str(args.rosmap_pseudobulk_root),
                "n_donors": len(roster(args.rosmap_pseudobulk_root)),
            },
            "seaad": donor_overlap(region_ids),
        }
    }


SPEC = TransportSpec(
    name="label_based_transport",
    methods=METHODS,
    # No family default: each method reads a different field of the same record shape, so
    # every member names its own scorer and a member that named none must raise rather
    # than fall back to whichever one happened to be reachable.
    scorer=None,
    bh_family=BH_FAMILY,
    bh_family_description=BH_FAMILY_DESCRIPTION,
    scoring=_SCORING,
    rosmap_root_default=ROSMAP_ROOT_DEFAULT,
    seaad_root_default=SEAAD_ROOT_DEFAULT,
    out_default=OUT_DEFAULT,
    regions=REGIONS,
    # These methods get the label-permutation null instead of an input shuffle, so the
    # family has no floor arms and writes no floor block at all.
    floors=(),
    extra_summary_blocks=rosters,
)


def summary_path(
    base: Path, method: str, shuffle: str | None = None, *, region: str | None = None
) -> Path:
    """This driver's method table, bound to the shared path derivation."""
    return _summary_path(base, method, shuffle, methods=METHODS, region=region)


def load_ct_scores(path: Path, method: str, **kwargs):
    """One method's per-CT scores, through the shared loader and its identity guards.

    ``method`` selects both the scorer and the stamp policy, which are per method here,
    so a summary read under the wrong method's name fails on the field it does not carry
    rather than being scored on whichever field the two happen to share.
    """
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; expected one of {sorted(METHODS)}")
    return _load_ct_scores(
        path,
        scorer=method_scorer(SPEC, method),
        stamps=METHODS[method].stamps,
        **kwargs,
    )


def build_summary(args: argparse.Namespace):
    return _build_summary(args, SPEC)


def build_parser() -> argparse.ArgumentParser:
    p = _build_parser(SPEC, description=__doc__.split("\n")[0])
    p.add_argument(
        "--seaad-pseudobulk-root", type=Path, default=SEAAD_PSEUDOBULK_ROOT_DEFAULT,
        help="Per-region SEA-AD pseudobulk substrate; the per-region donor rosters "
             "reported beside the region matrix are read from it.",
    )
    p.add_argument(
        "--rosmap-pseudobulk-root", type=Path, default=ROSMAP_PSEUDOBULK_ROOT_DEFAULT,
        help="ROSMAP pseudobulk substrate, read for its donor count only.",
    )
    return p


def main(args: argparse.Namespace) -> int:
    return run(args, SPEC, logger)


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
