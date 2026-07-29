"""Data-profile transport concordance, ROSMAP vs each SEA-AD region, model-free.

Asks whether the per-cell-type structure the frozen model's attributions transport is a
property of the DATA rather than of the model:

  observed = Spearman(ROSMAP per-CT data profile, region per-CT data profile)     (P12)

with the per-CT profile reduced from the RAW pseudobulk alone. Nothing here reads a
prediction, a residual, an attribution, an outcome or a pathology vector, so the probe
carries no model and no label. It is the quantity the frozen-model families cannot
supply: those families show that ROSMAP-to-SEA-AD attribution transport is almost
entirely structural, which leaves two readings open (the model IMPOSES a per-cell-type
structure unrelated to the data, or the DATA carries a per-cell-type structure both
cohorts share and the model reflects it), and a model-free profile separates them.

**This probe reports NO structural floor, and it must not be given one.** It IS a
floor-like quantity: the gene_axis floor of the gradient family destroys gene identity
while preserving each cell type's magnitude and shape, and the hypothesis under test is
that the floor is high because the DATA's own per-cell-type profile is shared. So the
comparison to make is this probe's observed rho against that floor's rho. Placing it
beside an ``input_driven`` value would subtract the very quantity it estimates.

The per-cell-type scalar is a research-method choice that nothing in this program pins,
so SEVERAL defensible reductions are computed and reported SIDE BY SIDE rather than one
being chosen. Disagreement between them is a result about the data, not a defect to
resolve by picking a winner.

SEA-AD's ten regions are built from a much smaller donor pool than their row counts
suggest (a single donor commonly contributes to many regions), which is a property of
the replication cohort and not something to correct toward ROSMAP. It does mean the
region-to-region matrix is computed on largely the same people, so the per-pair DONOR
OVERLAP is emitted beside that matrix and a reader can weigh a high off-diagonal entry
against the number of donors the two regions share.

Both cohorts are read through the one pseudobulk loader
(``src.analysis.pseudobulk_io.load_pseudobulk_matrix``), whose per-subject ``.pt``
layout the SEA-AD substrate shares, so no second loader exists to drift from the first.
Cell types are identified by NAME over the fixed roster and aligned with ``fill=None``,
so a unit-set asymmetry raises rather than being unioned.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.inputs import SEAAD_REGIONS, CorruptInputError
from src.analysis.whole_model.transport_concordance import (
    concordance_with_null,
    region_matrix,
)
from src.analysis.whole_model.transport_driver import (
    EXPECTED_N_UNITS,
    DegenerateResultError,
    align_named,
    verify_results,
)
from src.data.constants import CELL_TYPE_ORDER
from src.utils.cell_types import pad_cell_type_names
from src.utils.provenance import git_sha

logger = logging.getLogger("run_data_profile_transport")

__all__ = [
    "BH_FAMILY",
    "EXPECTED_N_UNITS",
    "OUT_DEFAULT",
    "REDUCTIONS",
    "REGIONS",
    "ROSMAP_ROOT_DEFAULT",
    "SEAAD_ROOT_DEFAULT",
    "CorruptInputError",
    "DegenerateResultError",
    "Reduction",
    "build_parser",
    "build_results",
    "build_summary",
    "donor_overlap",
    "load_reduction_inputs",
    "main",
    "per_ct_profile",
    "roster",
]

REGIONS = SEAAD_REGIONS

# Both cohorts are scored on the same fixed cell-type set, so a unit-set difference is a
# wiring error and must raise rather than be unioned and filled. This governs the
# REGION-TO-REGION matrix only: the ROSMAP-vs-region alignment goes through
# ``transport_driver.align_named``, which carries the same contract as its own module
# constant, and it runs for every region BEFORE the matrix is built, so a region whose
# cell-type set differs has already raised by the time this value is read. It is a
# declaration of the same contract at the one call site the shared helper does not cover,
# not a second chance to catch the asymmetry.
_FILL = None

ROSMAP_ROOT_DEFAULT = _WORKTREE_ROOT / "data/precomputed"
SEAAD_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/replication/seaad/pseudobulk"
OUT_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/data_profile_transport"
)


class Reduction(NamedTuple):
    """One per-cell-type scalar, its source field, and what it measures.

    ``field`` names the key inside each per-subject ``.pt``; ``ndim`` is the rank of the
    stacked ``[donors, ...]`` array the reduction consumes, checked before the reduction
    runs so a field whose shape is not what the reduction assumes fails as the wiring
    error it is rather than reducing over the wrong axis.
    """

    field: str
    ndim: int
    fn: Callable[[np.ndarray], np.ndarray]
    description: str


def _mean_expression(array: np.ndarray) -> np.ndarray:
    return array.mean(axis=2).mean(axis=0)


def _total_expression(array: np.ndarray) -> np.ndarray:
    return array.sum(axis=2).sum(axis=0)


def _gene_variance(array: np.ndarray) -> np.ndarray:
    return array.var(axis=0, ddof=1).mean(axis=1)


def _cell_abundance(array: np.ndarray) -> np.ndarray:
    return array.sum(axis=0)


# The reductions are reported side by side and are deliberately NOT ranked: nothing in
# this program pins how a [donors, cell_types, genes] pseudobulk reduces to one scalar per
# cell type, so a single choice here would be an unpinned method decision made silently.
REDUCTIONS: dict[str, Reduction] = {
    "mean_expression": Reduction(
        "pseudobulk",
        3,
        _mean_expression,
        "mean over the gene panel, then over donors; the cell type's average expression "
        "level",
    ),
    "total_expression": Reduction(
        "pseudobulk",
        3,
        _total_expression,
        "sum over the gene panel, then over donors. RANK-IDENTICAL to mean_expression "
        "whenever both cohorts are scored on one fixed gene panel and the donor axis is "
        "dense: the two differ by a factor (panel width times donor count) that is "
        "common to every cell type, and Spearman cannot see it. Reported because a "
        "total and a mean are different quantities in general, not because it is "
        "independent evidence here",
    ),
    "gene_variance": Reduction(
        "pseudobulk",
        3,
        _gene_variance,
        "per-gene variance ACROSS donors (ddof=1), averaged over the gene panel; the "
        "cell type's between-donor variability rather than its level",
    ),
    "cell_abundance": Reduction(
        "cell_counts",
        2,
        _cell_abundance,
        "cells contributing to the cell type, summed over donors; rank-identical to the "
        "per-donor mean count, and the only reduction that does not read expression at "
        "all",
    ),
}

BH_FAMILY = "data_profile_observed_rosmap_vs_region"
BH_FAMILY_DESCRIPTION = (
    "every observed ROSMAP-vs-region per-CT concordance p in this file, one per "
    "(reduction, region); this probe has no structural-floor arm, so no floor "
    "comparison exists to enter or to be excluded from the family"
)

_SCORING = (
    "Data-profile transport concordance (P12) = Spearman of the per-cell-type data "
    "profile, ROSMAP vs each SEA-AD region, over the fixed cell-type roster. The profile "
    "is reduced from the RAW per-subject pseudobulk alone: no model, no prediction, no "
    "residual, no outcome and no pathology enters any quantity in this file. The "
    "per-cell-type scalar is an UNPINNED method choice, so every reduction listed under "
    "'reductions' is computed and reported side by side and none is promoted; where they "
    "disagree, the disagreement is a property of the data. Units are aligned by "
    "CELL-TYPE NAME over identical unit sets (fill=None, so an asymmetry raises), never "
    "by independently sorting the two vectors. The permutation null permutes the REGION "
    "profile's cell-type labels with ROSMAP held fixed, n >= 1000 draws, add-one "
    "upper-tail p; ONE seed is reused for every reduction/region, so all comparisons "
    "share the same permutation orders, which preserves the cross-comparison correlation "
    "and keeps the family honestly wide at the cost of p-values that are dependent "
    "across regions. Multiplicity: p_bh is the Benjamini-Hochberg adjustment over the "
    "named family '" + BH_FAMILY + "' (" + BH_FAMILY_DESCRIPTION + "), with the family "
    "size recorded as bh_family.size; the family is exactly this file's own comparisons "
    "and is not folded into either frozen-model family, whose already-reported p_bh "
    "values it would otherwise move. NO STRUCTURAL FLOOR IS REPORTED AND NONE SHOULD BE "
    "COMPUTED: this probe IS a floor-like quantity, the data-side structure the "
    "gradient family's gene_axis floor (which destroys gene identity while preserving "
    "each cell type's magnitude and shape) is hypothesised to be reflecting, so the "
    "comparison to make is this observed rho against THAT floor's rho. Subtracting a "
    "floor here would subtract the quantity being estimated, and placing these numbers "
    "in an input_driven column would misreport them. The four reductions read the same "
    "donors and the same substrate, so their family members are strongly dependent; BH "
    "remains valid under positive dependence, and this is disclosure rather than a "
    "defect, and two of them are rank-identical by construction on a fixed gene panel "
    "(mean_expression and total_expression, see their descriptions), so the family is "
    "wider than the number of independent comparisons in it. region_matrix is the same "
    "statistic between every pair of SEA-AD regions "
    "(region-invariance), and region_donor_overlap gives, for each pair, the number of "
    "donors the two regions share: SEA-AD's regions are drawn from a far smaller donor "
    "pool than their combined row count, so a high off-diagonal entry is read against "
    "the overlap beside it rather than as independent replication. That overlap is a "
    "property of the replication cohort, not a defect, and no region is dropped and no "
    "donor deduplicated on account of it. Every root is required and every donor's "
    "per-subject file must load and be finite: a missing or non-finite input raises "
    "with the ROOT named rather than being skipped or filled. No non-finite value and "
    "no comparison scored on fewer than the full cell-type roster reaches this file: "
    "both raise instead."
)

# The shared machinery of the two summary-file drivers is reused where it FITS: the named
# fill=None alignment (align_named), the degeneracy verification (verify_results), the
# cell-type roster size, the concordance and its permutation null, and the region matrix.
# What does not fit is the input layer and the CLI built on it: TransportSpec, MethodSpec,
# summary_path, load_ct_scores and build_results all describe a per-method attribution
# SUMMARY JSON carrying cohort, arm, region and fold-roster stamps, and this probe has no
# such file anywhere in its inputs. Its inputs are the per-subject pseudobulk tensors
# themselves, its "methods" are reductions rather than producers, and it has no arms and
# no fold ensemble, so binding it to that spec would mean inventing stamp values and a
# --expected-folds flag that govern nothing. The two pieces restated below rather than
# imported, the BH family block and the duplicate-argument check, are the parts of the
# shared driver that take a TransportSpec or its argparse namespace; both delegate the
# actual adjustment to the same bh_fdr as the shared version.


def roster(root: Path) -> list[str]:
    """Sorted per-subject ``.pt`` stems under ``root``, which IS the donor roster.

    Taken from the substrate rather than from a cohort object on purpose: this probe is
    label-free, and a roster derived from an outcome index would silently restrict it to
    donors carrying that label.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"required pseudobulk root not found: {root}")
    ids = sorted(p.stem for p in root.glob("*.pt"))
    if not ids:
        raise CorruptInputError(
            f"no per-subject .pt files under {root}; a root that contributes no donors "
            "cannot be profiled and must not be reported as an empty comparison"
        )
    return ids


def load_reduction_inputs(
    root: Path, subject_ids: Sequence[str], fields: Sequence[str],
) -> dict[str, np.ndarray]:
    """Stacked ``[donors, ...]`` arrays for each required field, checked before use.

    A subject file that is absent loads as an all-NaN row (the loader's documented
    behaviour), and a NaN travels through a reduction into a NaN profile and a NaN
    Spearman, so non-finiteness is fatal here with the ROOT named. Fewer than two donors
    is fatal too: the between-donor variance reduction is undefined on one row and would
    otherwise report a whole profile of NaN.
    """
    root = Path(root)
    if len(subject_ids) < 2:
        raise CorruptInputError(
            f"{root} has {len(subject_ids)} donor(s); a per-cell-type profile needs at "
            "least 2 for the between-donor variance reduction to be defined"
        )
    arrays: dict[str, np.ndarray] = {}
    for field in dict.fromkeys(fields):
        array = load_pseudobulk_matrix(
            root, list(subject_ids), field=field, log_every=0
        )
        if not np.all(np.isfinite(array)):
            n_bad = int(np.count_nonzero(~np.isfinite(array)))
            raise CorruptInputError(
                f"{root} field {field!r} carries {n_bad} non-finite value(s) over "
                f"{len(subject_ids)} donors; a missing per-subject file loads as an "
                "all-NaN row, and a NaN reaches the reported Spearman as a quiet blank"
            )
        arrays[field] = array
    return arrays


def per_ct_profile(array: np.ndarray, reduction: Reduction, root: Path) -> dict[str, float]:
    """One reduction's cell-type-name -> scalar map for one cohort/region root.

    Names come from ``pad_cell_type_names(CELL_TYPE_ORDER, n_ct)``, the convention the
    attribution producers name their rows with, so a cell type carries the same identity
    here as in every other family this probe is read beside.

    The rank check is what keeps a reduction over the wrong axis out of the profile: each
    reduction names the rank it consumes, and every reduction in the table maps its
    declared rank to one scalar per cell type, so a rank that agrees is enough.
    """
    if array.ndim != reduction.ndim:
        raise CorruptInputError(
            f"{root} field {reduction.field!r} stacked to {array.ndim} axes but the "
            f"reduction consumes {reduction.ndim}; refusing to reduce over the wrong axis"
        )
    values = np.asarray(reduction.fn(array), dtype=float)
    names = pad_cell_type_names(CELL_TYPE_ORDER, int(values.shape[0]))
    return {name: float(v) for name, v in zip(names, values)}


def donor_overlap(rosters: Mapping[str, Sequence[str]]) -> dict:
    """Per-pair donor overlap counts, in the same region order as the region matrix.

    Emitted beside the region-to-region concordances because SEA-AD's regions share
    donors heavily, so the two matrices are read together: a region pair's concordance
    computed over largely the same people is not the same evidence as one computed over
    disjoint people. The diagonal is the region's own donor count.
    """
    regions = list(rosters)
    sets = {region: set(rosters[region]) for region in regions}
    matrix = [
        [len(sets[a] & sets[b]) for b in regions] for a in regions
    ]
    union = set().union(*sets.values()) if sets else set()
    return {
        "regions": regions,
        "matrix": matrix,
        "n_donors_per_region": {region: len(sets[region]) for region in regions},
        "n_donors_union": len(union),
        "n_donor_rows_total": sum(len(sets[region]) for region in regions),
    }


def build_results(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray], dict]:
    """Observed + null per (reduction, region), the null draws, and the roster block."""
    reductions = {name: REDUCTIONS[name] for name in args.reductions}
    fields = [red.field for red in reductions.values()]

    rosmap_ids = roster(args.rosmap_root)
    rosmap_arrays = load_reduction_inputs(args.rosmap_root, rosmap_ids, fields)
    rosmap_profiles = {
        name: per_ct_profile(rosmap_arrays[red.field], red, Path(args.rosmap_root))
        for name, red in reductions.items()
    }

    region_ids: dict[str, list[str]] = {}
    region_profiles: dict[str, dict[str, dict[str, float]]] = {}
    for region in args.regions:
        region_root = Path(args.seaad_root) / region
        ids = roster(region_root)
        arrays = load_reduction_inputs(region_root, ids, fields)
        for red in reductions.values():
            _check_gene_axis(
                rosmap_arrays[red.field], arrays[red.field],
                field=red.field,
                rosmap_root=Path(args.rosmap_root),
                region_root=region_root,
            )
        region_ids[region] = ids
        region_profiles[region] = {
            name: per_ct_profile(arrays[red.field], red, region_root)
            for name, red in reductions.items()
        }

    results: dict[str, dict] = {}
    null_arrays: dict[str, np.ndarray] = {}
    for name in reductions:
        per_region: dict[str, dict] = {}
        for region in args.regions:
            region_root = Path(args.seaad_root) / region
            ros_vec, reg_vec = align_named(
                rosmap_profiles[name],
                region_profiles[region][name],
                rosmap_path=Path(args.rosmap_root),
                region_path=region_root,
                method=name,
                region=region,
                arm="observed",
            )
            observed = concordance_with_null(
                ros_vec, reg_vec, n_perm=args.n_perm, seed=args.seed
            )
            null_arrays[f"{name}__{region}"] = observed.pop("null")
            per_region[region] = {"observed": observed}
        results[name] = {
            "description": reductions[name].description,
            "field": reductions[name].field,
            "rosmap_vs_region": per_region,
            "region_matrix": region_matrix(
                {region: region_profiles[region][name] for region in args.regions},
                fill=_FILL,
            ),
            "rosmap_profile": rosmap_profiles[name],
            "region_profiles": {
                region: region_profiles[region][name] for region in args.regions
            },
        }

    rosters = {
        "rosmap": {"root": str(args.rosmap_root), "n_donors": len(rosmap_ids)},
        "seaad": donor_overlap(region_ids),
    }
    return results, null_arrays, rosters


def _check_gene_axis(
    rosmap_array: np.ndarray,
    region_array: np.ndarray,
    *,
    field: str,
    rosmap_root: Path,
    region_root: Path,
) -> None:
    """The two cohorts must reduce over the SAME gene panel.

    A reduction over genes on two different panels produces two profiles of a different
    quantity, which still align by cell-type name and still yield a perfectly finite
    Spearman. Only the axes BEYOND the cell-type one are compared: the cell-type axis is
    the unit axis, and a difference there belongs to the fill=None alignment, which names
    the units that differ. Checking it here as well would mask that failure with a
    shape complaint. A field with no gene axis (a per-cell-type count) compares an empty
    tail, which is the correct no-op rather than a skipped check.
    """
    if rosmap_array.shape[2:] != region_array.shape[2:]:
        raise CorruptInputError(
            f"field {field!r} reduces over a gene axis of {rosmap_array.shape[2:]} under "
            f"{rosmap_root} but {region_array.shape[2:]} under {region_root}; two "
            "profiles reduced over different panels are not the same quantity"
        )


def _attach_bh(results: dict) -> dict:
    """Add ``p_bh`` to every observed record and return this file's NAMED family block.

    The family is exactly this file's own comparisons, one per (reduction, region). The
    shared driver's ``attach_bh`` takes a ``TransportSpec``, which this probe has no
    honest way to populate, so the assembly is restated here while the adjustment itself
    stays the one shared ``bh_fdr``.
    """
    members = [
        (f"{name}__{region}", block["observed"])
        for name, reduction_block in results.items()
        for region, block in reduction_block["rosmap_vs_region"].items()
    ]
    if members:
        adjusted = bh_fdr(np.array([rec["p"] for _, rec in members], dtype=float))
        for (_, rec), p_bh in zip(members, adjusted):
            rec["p_bh"] = float(p_bh)
    return {
        "name": BH_FAMILY,
        "description": BH_FAMILY_DESCRIPTION,
        "size": len(members),
        "members": [key for key, _ in members],
    }


def _verification_view(results: dict) -> dict:
    """``results`` reshaped for the shared verifier, which walks a floor block.

    This probe reports no floor, and an empty floor key in the artifact itself would read
    as floors that were computed and came back empty. So the empty block exists only in
    the view handed to ``verify_results``; the observed records are shared by reference,
    so what is verified is what is written.
    """
    return {
        name: {
            "rosmap_vs_region": {
                region: {**block, "floor": {}}
                for region, block in reduction_block["rosmap_vs_region"].items()
            }
        }
        for name, reduction_block in results.items()
    }


def _require_no_duplicates(name: str, values: Sequence[str]) -> None:
    """Reject a repeated ``--reductions``/``--regions`` entry rather than working twice.

    A duplicate enters the BH family twice, inflating the multiplicity correction with a
    comparison that carries no extra information, and is carried into the output's own
    roster so the file misdescribes itself.
    """
    seen = list(values)
    duplicates = sorted({v for v in seen if seen.count(v) > 1})
    if duplicates:
        raise ValueError(f"--{name} contains duplicate entries: {duplicates}")


def _require_n_perm(n_perm: int) -> None:
    if int(n_perm) < _MIN_PERM:
        raise ValueError(
            f"n_perm must be >= {_MIN_PERM} for a stable add-one empirical p (P12); "
            f"got {n_perm}."
        )


def build_summary(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """The output payload + the per-comparison permutation draws for the npz."""
    _require_n_perm(args.n_perm)
    _require_no_duplicates("reductions", args.reductions)
    _require_no_duplicates("regions", args.regions)
    results, null_arrays, rosters = build_results(args)
    bh_family = _attach_bh(results)
    suspicious = verify_results(
        _verification_view(results), int(args.expected_n_units)
    )
    summary = {
        "reductions": {
            name: {
                "field": REDUCTIONS[name].field,
                "description": REDUCTIONS[name].description,
            }
            for name in args.reductions
        },
        "regions": list(args.regions),
        "bh_family": bh_family,
        "results": results,
        "rosters": rosters,
        "suspicious": suspicious,
        "scoring": _SCORING,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            "expected_n_units": int(args.expected_n_units),
            # Overwritten by main() with the measured wall time; a direct
            # build_summary() call (tests, notebooks) reports 0.
            "elapsed_min": 0.0,
            "rosmap_root": str(args.rosmap_root),
            "seaad_root": str(args.seaad_root),
            "null_draws": (
                "data_profile_transport_nulls.npz, keyed <reduction>__<region>, so every "
                "add-one p can be re-derived from its draws"
            ),
        },
    }
    return summary, null_arrays


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rosmap-root", type=Path, default=ROSMAP_ROOT_DEFAULT)
    p.add_argument("--seaad-root", type=Path, default=SEAAD_ROOT_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument(
        "--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS),
    )
    p.add_argument(
        "--reductions", nargs="+", default=list(REDUCTIONS), choices=list(REDUCTIONS),
        help="Per-cell-type reductions to compute; all of them are reported side by "
             "side and none is primary.",
    )
    p.add_argument(
        "--n-perm", type=int, default=1000,
        help="Label-permutation draws for the concordance null (P12 requires >= 1000).",
    )
    p.add_argument(
        "--expected-n-units", type=int, default=EXPECTED_N_UNITS,
        help="Cell types every comparison must be scored on; a comparison built on any "
             "other number read a truncated substrate and raises.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(args: argparse.Namespace) -> int:
    """Score, verify and write the data-profile family's json + null npz."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    if int(args.expected_n_units) != EXPECTED_N_UNITS:
        logger.warning(
            "--expected-n-units=%d overrides the deployed cell-type roster of %d; a "
            "truncated substrate will pass the support check in this run",
            int(args.expected_n_units), EXPECTED_N_UNITS,
        )

    t_start = time.time()
    summary, null_arrays = build_summary(args)
    summary["provenance"]["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)

    # Serialise BEFORE either write: a json that cannot be encoded (allow_nan=False
    # rejects a NaN that slipped past verify_results) must not leave a fresh npz beside
    # the PREVIOUS run's json, a mismatched pair nothing in either file would reveal.
    payload = json.dumps(summary, indent=2, allow_nan=False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "data_profile_transport_nulls.npz", **null_arrays)
    (out_dir / "data_profile_transport.json").write_text(payload)

    logger.info("wrote %s", out_dir / "data_profile_transport.json")
    logger.info(
        "%d comparison(s) in family %s", summary["bh_family"]["size"], BH_FAMILY
    )
    for note in summary["suspicious"]:
        logger.warning("SUSPICIOUS: %s", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
