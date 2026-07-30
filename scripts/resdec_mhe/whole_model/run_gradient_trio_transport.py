"""Gradient-trio transport concordance, ROSMAP vs each SEA-AD region, with both floors.

Asks whether the ROSMAP gradient-attribution pattern REAPPEARS or DISSOLVES out of
cohort, for each of the three gradient methods (IG, GradientSHAP, SmoothGrad):

  observed  = Spearman(ROSMAP per-CT score vector, region per-CT score vector)   (P12)
  floor     = the SAME statistic computed FLOOR-vs-FLOOR, i.e. ROSMAP's shuffle-arm
              vector against the region's shuffle-arm vector, per shuffle kind
  input_driven = observed - floor                                               (P12)

The floor is floor-vs-floor and never observed-vs-floor: what is being subtracted is
how much two cohorts' attribution vectors already agree when the input signal has been
destroyed on BOTH sides. A concordance reported without its floor is not a result, so
both floors are computed for every comparison and a missing floor arm is a hard failure
rather than an omitted field.

The per-CT score is the P6 consensus definition,
``transport_concordance.gradient_per_ct_scores`` (mean of ``mean_abs_attribution`` over
a cell type's retained top-K genes), shared with the deployed consensus figure.
Alignment is by CELL-TYPE NAME with ``fill=None``: both cohorts are scored on the same
fixed cell-type set, so a difference is a wiring error, not an absence, and it raises.

Everything from the input guards to the BH family lives in
``src.analysis.whole_model.transport_driver``, which this file specialises with a
method table, a scorer and a family name. The guards are documented there; what matters
here is that they are the SAME objects a sibling driver uses, so a guard cannot be
reasoned about once and drift in a second copy.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.method_registry import METHOD_PATHS
from src.analysis.whole_model.inputs import SEAAD_REGIONS, CorruptInputError
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.analysis.whole_model.transport_concordance import gradient_per_ct_scores
from src.analysis.whole_model.transport_driver import (
    EXPECTED_FOLDS,
    EXPECTED_N_UNITS,
    DegenerateResultError,
    MethodSpec,
    TransportSpec,
    build_parser as _build_parser,
    build_summary as _build_summary,
    check_fold_agreement,
    load_ct_scores as _load_ct_scores,
    run,
    summary_path as _summary_path,
)

logger = logging.getLogger("run_gradient_trio_transport")

# The shared machinery's symbols are re-exported under this driver's name because they
# are part of ITS interface: a reader auditing this family reaches for the guard, the
# roster and the error classes through the driver that produced the file.
__all__ = [
    "BH_FAMILY",
    "EXPECTED_FOLDS",
    "EXPECTED_N_UNITS",
    "METHODS",
    "OUT_DEFAULT",
    "REGIONS",
    "ROSMAP_ROOT_DEFAULT",
    "SEAAD_ROOT_DEFAULT",
    "SHUFFLE_KINDS",
    "SPEC",
    "CorruptInputError",
    "DegenerateResultError",
    "build_parser",
    "build_summary",
    "check_fold_agreement",
    "load_ct_scores",
    "main",
    "summary_path",
]

REGIONS = SEAAD_REGIONS

# method -> (subdirectory of the cohort/region root, summary filename). Restated from
# ``scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py:73-86``, which
# is the authority for where these three jsons live, rather than imported: that module
# imports matplotlib at module scope and this driver is CPU-only and figure-free. Only
# the OBSERVED subdirectory is named here; a floor arm's directory name comes from
# ``inputs.shuffle_arm_dir_name``, the single home the producers derive it from too.
# GradientSHAP and SmoothGrad share the ``captum_robustness`` directory and are told
# apart by filename, so no readout BLOCK is named: each of these files holds one method.
# The subdir and filename are DERIVED from the shared registry rather than restated,
# so this driver and the consensus builder cannot disagree about where a method's
# summary lives. Only the ROOT differs here, deliberately, and it is declared below.
METHODS: dict[str, MethodSpec] = {
    driver_name: MethodSpec(*METHOD_PATHS[registry_name].rosmap.rsplit("/", 1))
    for driver_name, registry_name in (
        ("ig", "captum_ig"),
        ("gradientshap", "gradientshap"),
        ("smoothgrad", "smoothgrad"),
    )
}

BH_FAMILY = "gradient_trio_observed_rosmap_vs_region"
BH_FAMILY_DESCRIPTION = (
    "every observed ROSMAP-vs-region per-CT concordance p in this file, one per "
    "(method, region); the floor-vs-floor concordances are reported alongside but are "
    "not members of the tested family"
)

# The pilot's OWN ROSMAP tree, deliberately NOT the deployed
# ``outputs/canonical/interpretability/{captum_ig,captum_robustness}/``. That deployed
# tree is read by 20+ committed scripts including ``run_fidelity_anchor.py`` (the G1
# gate), the supplementary-table builders, the figure scripts and the consensus builder,
# so writing the pilot's ROSMAP arm into it would destroy the G1 reference and silently
# change the inputs of analyses already published from it. Kept separate, the deployed
# tree stays the G1 REFERENCE and the pilot's fresh per-CT vector is checked against it
# at Spearman >= 0.99, making G1 a real before/after pair instead of a self-comparison.
ROSMAP_ROOT_DEFAULT = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap"
)
# The per-region SEA-AD mirror, set by ``make_consensus_heatmap_figure.py:85-86``: the
# region is appended to this root and the SAME per-method relpaths apply beneath it, so
# the runs this driver scores are exactly the ones the P6 consensus builder reads.
SEAAD_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/replication/seaad/interpretability"
OUT_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/gradient_trio_transport"
)

_SCORING = (
    "Gradient-trio transport concordance (P12) = Spearman of the per-cell-type score "
    "vector, ROSMAP vs each SEA-AD region, for IG / GradientSHAP / SmoothGrad. The "
    "per-CT score is the P6 consensus definition, the mean of mean_abs_attribution "
    "over the cell type's retained top-K genes (NOT the summary's "
    "total_abs_attribution, which sums over the whole panel). Units are aligned by "
    "CELL-TYPE NAME over identical unit sets (fill=None, so an asymmetry raises), "
    "never by independently sorting the two vectors. The permutation null permutes the "
    "REGION score labels with ROSMAP held fixed, n >= 1000 draws, add-one upper-tail p; "
    "ONE seed is reused for every method/region, so all comparisons share the same "
    "permutation orders (the EXP-073 shared-permutation pattern: it preserves the "
    "cross-comparison correlation and keeps the family honestly wide, at the cost of "
    "p-values that are dependent across regions). "
    "Multiplicity: p_bh is the Benjamini-Hochberg adjustment over "
    "the named family '" + BH_FAMILY + "' (" + BH_FAMILY_DESCRIPTION + "), with the "
    "family size recorded as bh_family.size. Structural floor: for each shuffle kind "
    "(gene_axis, marginal_matched) the SAME Spearman is computed FLOOR-vs-FLOOR, "
    "ROSMAP's shuffle-arm vector against that region's shuffle-arm vector, and "
    "input_driven = observed - floor. The floor is never observed-vs-floor: what is "
    "subtracted is the agreement the two cohorts retain once the input signal is "
    "destroyed on BOTH sides. WHAT THE INFERENCE COVERS: the reported p and p_bh test "
    "the OBSERVED concordance against the label-permutation null, NOT the "
    "floor-subtracted value; input_driven_concordance is a point difference and carries "
    "no p, no interval and no multiplicity correction of its own, so a small p_bh beside "
    "a small input_driven does not make the corrected number significant. region_matrix "
    "is the same statistic between every pair of regions computed on the OBSERVED "
    "vectors only (region-invariance) and is likewise not floor-subtracted. "
    "gradientshap and smoothgrad are read from the same captum_robustness directory and "
    "therefore share the identical shuffled input draw on each floor arm, so those two "
    "methods' family members are strongly dependent; BH remains valid under positive "
    "dependence, and this is disclosure rather than a defect. Every input is required "
    "and is checked from its own content to come from the cohort its path implies "
    "(SEA-AD summaries carry the fold_ensembled stamp and the full fold roster, ROSMAP "
    "summaries carry neither), from the arm its path implies (the producers stamp "
    "input_shuffle on every run, 'none' on an observed arm and the shuffle kind on a "
    "floor arm), and from the REGION its path implies (the producers stamp the region "
    "name on SEA-AD and None on ROSMAP), so a summary copied into another arm's or "
    "another region's directory raises rather than being scored under the wrong name. "
    "WHAT THOSE IDENTITY CHECKS COVER: each compares a stamp against the path the file "
    "was read from, so it catches a MIS-PATHED artifact and not a MIS-STAMPED one. A "
    "producer that wrote the wrong cohort, arm or region into an otherwise correctly "
    "named directory agrees with its path and is not detectable from content. "
    "No non-finite value and no comparison scored on fewer than the full cell-type "
    "roster reaches this file: both raise instead."
)

SPEC = TransportSpec(
    name="gradient_trio_transport",
    methods=METHODS,
    scorer=gradient_per_ct_scores,
    bh_family=BH_FAMILY,
    bh_family_description=BH_FAMILY_DESCRIPTION,
    scoring=_SCORING,
    rosmap_root_default=ROSMAP_ROOT_DEFAULT,
    seaad_root_default=SEAAD_ROOT_DEFAULT,
    out_default=OUT_DEFAULT,
    regions=REGIONS,
)


def summary_path(base: Path, method: str, shuffle: str | None = None) -> Path:
    """This driver's method table, bound to the shared path derivation."""
    return _summary_path(base, method, shuffle, methods=METHODS)


def load_ct_scores(path: Path, **kwargs):
    """This driver's P6 scorer, bound to the shared loader and its identity guards."""
    return _load_ct_scores(path, scorer=gradient_per_ct_scores, **kwargs)


def build_summary(args: argparse.Namespace):
    return _build_summary(args, SPEC)


def build_parser() -> argparse.ArgumentParser:
    return _build_parser(SPEC, description=__doc__.split("\n")[0])


def main(args: argparse.Namespace) -> int:
    return run(args, SPEC, logger)


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
