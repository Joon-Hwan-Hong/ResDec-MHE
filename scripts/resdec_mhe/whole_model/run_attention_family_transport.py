"""Attention-family transport concordance, ROSMAP vs each SEA-AD region, with both floors.

Asks whether the ROSMAP attention-attribution pattern REAPPEARS or DISSOLVES out of
cohort, for each of the five attention readouts (AttnLRP, GMAR, GAF AF, GAF AGF,
GAF GF):

  observed  = Spearman(ROSMAP per-CT score vector, region per-CT score vector)   (P12)
  floor     = the SAME statistic computed FLOOR-vs-FLOOR, i.e. ROSMAP's shuffle-arm
              vector against the region's shuffle-arm vector, per shuffle kind
  input_driven = observed - floor                                               (P12)

The five readouts are peers. One producer run emits all five, so none of them costs
anything extra to score, and the deployed consensus figure already treats them as five
peer methods. Dropping one for how its result looks would be selecting methods on their
results.

The per-CT score is ``transport_concordance.attention_per_ct_scores``
(``mean_importance`` from a readout's ``rank_by_mean_importance``), shared with the
deployed consensus figure. Alignment is by CELL-TYPE NAME with ``fill=None``: both
cohorts are scored on the same fixed cell-type set, so a difference is a wiring error,
not an absence, and it raises.

This family is written to its OWN file with its OWN BH family. Folding it into the
gradient trio's output would enlarge that file's declared family and retroactively move
every ``p_bh`` already reported from it.

Everything from the input guards to the BH family lives in
``src.analysis.whole_model.transport_driver``, which this file specialises with a
method table, a scorer and a family name. It is therefore the SAME machinery the
gradient-trio driver runs, guard for guard, rather than a second copy of it.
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
from src.analysis.whole_model.transport_concordance import attention_per_ct_scores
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
    method_scorer,
    run,
    summary_path as _summary_path,
)

logger = logging.getLogger("run_attention_family_transport")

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

# readout -> (subdirectory of the cohort/region root, summary filename, block key).
# Restated from
# ``scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py:79,207-211``,
# which is the authority for where this json lives and how its five readouts are keyed,
# rather than imported: that module imports matplotlib at module scope and this driver
# is CPU-only and figure-free. Only the OBSERVED subdirectory is named here; a floor
# arm's directory name comes from ``inputs.shuffle_arm_dir_name``, the single home the
# producer derives it from too. All five readouts live in ONE file and are told apart by
# the BLOCK key, which is why each entry names one.
# The subdir and filename are DERIVED from the shared registry rather than restated,
# so this driver and the consensus builder cannot disagree about where a method's
# summary lives. Only the ROOT differs here, deliberately, and it is declared below.
METHODS: dict[str, MethodSpec] = {
    name: MethodSpec(
        *METHOD_PATHS["attention"].rosmap.rsplit("/", 1), name
    )
    for name in ("attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf")
}

BH_FAMILY = "attention_family_observed_rosmap_vs_region"
BH_FAMILY_DESCRIPTION = (
    "every observed ROSMAP-vs-region per-CT concordance p in this file, one per "
    "(readout, region); the floor-vs-floor concordances are reported alongside but are "
    "not members of the tested family"
)

# This family's OWN ROSMAP tree, deliberately NOT the deployed
# ``outputs/canonical/interpretability/attention_attribution/``. That deployed summary
# is read by the G1 fidelity anchor, the S3 interpretability panel, the supplementary
# table builders and the consensus builder, so writing this family's ROSMAP arm into it
# would destroy the G1 reference and silently change the inputs of analyses already
# published from it. Kept separate, the deployed tree stays the G1 REFERENCE.
ROSMAP_ROOT_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/attention_family/rosmap"
)
# The per-region SEA-AD mirror, set by ``make_consensus_heatmap_figure.py:85-86``: the
# region is appended to this root and the SAME per-method relpath applies beneath it, so
# the runs this driver scores are exactly the ones the consensus builder reads.
SEAAD_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/replication/seaad/interpretability"
OUT_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/attention_family_transport"
)

_SCORING = (
    "Attention-family transport concordance (P12) = Spearman of the per-cell-type score "
    "vector, ROSMAP vs each SEA-AD region, for AttnLRP / GMAR / GAF AF / GAF AGF / "
    "GAF GF. The per-CT score is mean_importance from each readout's "
    "rank_by_mean_importance block, the same definition the deployed cross-method "
    "consensus figure uses (NOT the block's top_1_cell_type / top_k_cell_types, which "
    "are a truncated rank list rather than a score over the full roster). Units are "
    "aligned by CELL-TYPE NAME over identical unit sets (fill=None, so an asymmetry "
    "raises), never by independently sorting the two vectors. The permutation null "
    "permutes the REGION score labels with ROSMAP held fixed, n >= 1000 draws, add-one "
    "upper-tail p; ONE seed is reused for every readout/region, so all comparisons "
    "share the same permutation orders (the EXP-073 shared-permutation pattern: it "
    "preserves the cross-comparison correlation and keeps the family honestly wide, at "
    "the cost of p-values that are dependent across regions). "
    "Multiplicity: p_bh is the Benjamini-Hochberg adjustment over "
    "the named family '" + BH_FAMILY + "' (" + BH_FAMILY_DESCRIPTION + "), with the "
    "family size recorded as bh_family.size. That family is this file's own "
    "comparisons and no others: the gradient-trio family is adjusted separately in its "
    "own file, so neither family's p_bh moves when the other is produced. Structural "
    "floor: for each shuffle kind (gene_axis, marginal_matched) the SAME Spearman is "
    "computed FLOOR-vs-FLOOR, ROSMAP's shuffle-arm vector against that region's "
    "shuffle-arm vector, and input_driven = observed - floor. The floor is never "
    "observed-vs-floor: what is subtracted is the agreement the two cohorts retain once "
    "the input signal is destroyed on BOTH sides. WHAT THE INFERENCE COVERS: the "
    "reported p and p_bh test the OBSERVED concordance against the label-permutation "
    "null, NOT the floor-subtracted value; input_driven_concordance is a point "
    "difference and carries no p, no interval and no multiplicity correction of its own, "
    "so a small p_bh beside a small input_driven does not make the corrected number "
    "significant. region_matrix is the same statistic between every pair of regions "
    "computed on the OBSERVED vectors only (region-invariance) and is likewise not "
    "floor-subtracted. DEPENDENCE WITHIN THE FAMILY: all five readouts are read from ONE "
    "file per arm, written by one producer run, so on each floor arm every readout is "
    "computed from the identical shuffled input draw and the five members are strongly "
    "dependent rather than five independent replications of the question. BH remains "
    "valid under positive dependence, and this is disclosure rather than a defect. "
    "Every input is required and is checked from its own content to come from the "
    "cohort its path implies (SEA-AD summaries carry the fold_ensembled stamp and the "
    "full fold roster, ROSMAP summaries carry neither), from the arm its path implies "
    "(the producer stamps input_shuffle on every run, 'none' on an observed arm and the "
    "shuffle kind on a floor arm), and from the REGION its path implies (the producer "
    "stamps the region name on SEA-AD and None on ROSMAP), so a summary copied into "
    "another arm's or another region's directory raises rather than being scored under "
    "the wrong name. WHAT THOSE IDENTITY CHECKS COVER: each compares a stamp against the "
    "path the file was read from, so it catches a MIS-PATHED artifact and not a "
    "MIS-STAMPED one. A producer that wrote the wrong cohort, arm or region into an "
    "otherwise correctly named directory agrees with its path and is not detectable from "
    "content. No non-finite value and no comparison scored on fewer than the full "
    "cell-type roster reaches this file: both raise instead."
)

SPEC = TransportSpec(
    name="attention_family_transport",
    methods=METHODS,
    scorer=attention_per_ct_scores,
    bh_family=BH_FAMILY,
    bh_family_description=BH_FAMILY_DESCRIPTION,
    scoring=_SCORING,
    rosmap_root_default=ROSMAP_ROOT_DEFAULT,
    seaad_root_default=SEAAD_ROOT_DEFAULT,
    out_default=OUT_DEFAULT,
    regions=REGIONS,
)


def summary_path(base: Path, method: str, shuffle: str | None = None) -> Path:
    """This driver's method table, bound to the shared path derivation.

    All five readouts resolve to the SAME path, which is the point: they are five blocks
    of one file, and the block key is what tells them apart.
    """
    return _summary_path(base, method, shuffle, methods=METHODS)


def load_ct_scores(path: Path, readout: str, **kwargs):
    """One readout's per-CT scores, through the shared loader and its identity guards.

    ``readout`` selects the block within the summary. A readout the file does not carry
    fails as the mis-pathed or truncated input it is, with the path named, rather than
    scoring an absent block as an empty vector.
    """
    if readout not in METHODS:
        raise KeyError(f"unknown readout {readout!r}; expected one of {sorted(METHODS)}")
    return _load_ct_scores(path, scorer=method_scorer(SPEC, readout), **kwargs)


def build_summary(args: argparse.Namespace):
    return _build_summary(args, SPEC)


def build_parser() -> argparse.ArgumentParser:
    return _build_parser(SPEC, description=__doc__.split("\n")[0])


def main(args: argparse.Namespace) -> int:
    return run(args, SPEC, logger)


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
