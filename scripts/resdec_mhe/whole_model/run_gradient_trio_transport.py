"""Gradient-trio transport concordance, ROSMAP vs each SEA-AD region, with both floors.

Asks whether the ROSMAP gradient-attribution pattern REAPPEARS or DISSOLVES out of
cohort, for each of the three gradient methods (IG, GradientSHAP, SmoothGrad):

  observed  = Spearman(ROSMAP per-CT score vector, region per-CT score vector)   (P12)
  floor     = the SAME statistic computed FLOOR-vs-FLOOR, i.e. ROSMAP's shuffle-arm
              vector against the region's shuffle-arm vector, per shuffle kind
  input_driven = observed - floor                                               (P12)

The floor is floor-vs-floor and never observed-vs-floor: what is being subtracted is
how much two cohorts' attribution vectors already agree when the input signal has been
destroyed on BOTH sides. A concordance reported without its floor is not a result (the
per-CT view in an earlier phase read +0.951 and dissolved to about 0 once its own floor
was subtracted), so both floors are computed for every comparison and a missing floor
arm is a hard failure rather than an omitted field.

The per-CT score is the P6 consensus definition,
``transport_concordance.gradient_per_ct_scores`` (mean of ``mean_abs_attribution`` over
a cell type's retained top-K genes), shared with the deployed consensus figure.
Alignment is by CELL-TYPE NAME with ``fill=None``: both cohorts are scored on the same
fixed cell-type set, so a difference is a wiring error, not an absence, and it raises.

Every input path is REQUIRED. A missing or unparseable summary raises with the path
named, because a silently skipped arm would drop a floor subtraction and leave a bare
concordance in the output.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance_detail,
    concordance_with_null,
    gradient_per_ct_scores,
    input_driven,
    region_matrix,
)
from src.utils.provenance import git_sha

logger = logging.getLogger("run_gradient_trio_transport")

REGIONS = ("AnG", "DFC", "FI", "HIP", "ITG", "LEC", "MEC", "MTG", "STG", "V1C")

# method -> (subdirectory of the cohort/region root, summary filename). The shuffle
# arms live in a SIBLING directory of the observed one, suffixed ``_shuffle_<kind>``;
# GradientSHAP and SmoothGrad share the ``captum_robustness`` directory and are told
# apart by filename.
METHODS: dict[str, tuple[str, str]] = {
    "ig": ("captum_ig", "composite_attribution_summary.json"),
    "gradientshap": ("captum_robustness", "gradientshap_attribution_summary.json"),
    "smoothgrad": ("captum_robustness", "smoothgrad_attribution_summary.json"),
}

# Both cohorts are scored on the same fixed cell-type set, so a unit-set difference is
# a wiring error and must raise rather than be unioned and filled.
_FILL = None

BH_FAMILY = "gradient_trio_observed_rosmap_vs_region"
BH_FAMILY_DESCRIPTION = (
    "every observed ROSMAP-vs-region per-CT concordance p in this file, one per "
    "(method, region); the floor-vs-floor concordances are reported alongside but are "
    "not members of the tested family"
)

ROSMAP_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/canonical/interpretability"
SEAAD_ROOT_DEFAULT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/gradient_trio"
)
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
    "ONE seed is reused across every method/region, so the comparisons share their "
    "permutation orders. Multiplicity: p_bh is the Benjamini-Hochberg adjustment over "
    "the named family '" + BH_FAMILY + "' (" + BH_FAMILY_DESCRIPTION + "), with the "
    "family size recorded as bh_family.size. Structural floor: for each shuffle kind "
    "(gene_axis, marginal_matched) the SAME Spearman is computed FLOOR-vs-FLOOR, "
    "ROSMAP's shuffle-arm vector against that region's shuffle-arm vector, and "
    "input_driven = observed - floor. The floor is never observed-vs-floor: what is "
    "subtracted is the agreement the two cohorts retain once the input signal is "
    "destroyed on BOTH sides. region_matrix is the same statistic between every pair "
    "of regions on the observed vectors (region-invariance)."
)


class CorruptInputError(RuntimeError):
    """A required summary json exists but could not be parsed (e.g. a partial write)."""


# --------------------------------------------------------------------------- #
# input loading
# --------------------------------------------------------------------------- #
def summary_path(base: Path, method: str, shuffle: str | None = None) -> Path:
    """Path of one method's attribution summary under a cohort/region root.

    ``shuffle=None`` is the observed arm; a shuffle kind resolves the sibling
    ``<subdir>_shuffle_<kind>`` directory holding that structural-floor arm.
    """
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; expected one of {sorted(METHODS)}")
    subdir, filename = METHODS[method]
    if shuffle is not None:
        if shuffle not in SHUFFLE_KINDS:
            raise ValueError(
                f"unknown shuffle kind {shuffle!r}; expected one of {SHUFFLE_KINDS}"
            )
        subdir = f"{subdir}_shuffle_{shuffle}"
    return Path(base) / subdir / filename


def load_ct_scores(path: Path) -> dict[str, float]:
    """P6 per-CT score map from a REQUIRED gradient-attribution summary json.

    A missing or unparseable file raises with the path named. Nothing here is optional:
    an absent floor arm would silently turn an input-driven concordance into a bare
    observed one, so it must stop the run instead.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"required gradient-attribution summary not found: {path}"
        )
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CorruptInputError(
            f"required gradient-attribution summary at {path} did not parse: {exc}"
        ) from exc
    return gradient_per_ct_scores(payload)


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def build_results(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """Observed + both floors + input-driven per (method, region), plus the null draws."""
    results: dict[str, dict] = {}
    null_arrays: dict[str, np.ndarray] = {}
    for method in args.methods:
        ros_observed = load_ct_scores(summary_path(args.rosmap_root, method))
        # Built ONCE per method: the ROSMAP floor vectors do not vary by region.
        ros_floors = {
            kind: load_ct_scores(summary_path(args.rosmap_root, method, kind))
            for kind in SHUFFLE_KINDS
        }

        per_region: dict[str, dict] = {}
        observed_vectors: dict[str, dict[str, float]] = {}
        for region in args.regions:
            region_root = Path(args.seaad_root) / region
            region_observed = load_ct_scores(summary_path(region_root, method))
            observed_vectors[region] = region_observed

            _, ros_vec, reg_vec = align_scores(ros_observed, region_observed, fill=_FILL)
            observed = concordance_with_null(
                ros_vec, reg_vec, n_perm=args.n_perm, seed=args.seed
            )
            null_arrays[f"{method}__{region}"] = observed.pop("null")

            floor_block: dict[str, dict] = {}
            for kind in SHUFFLE_KINDS:
                region_floor = load_ct_scores(summary_path(region_root, method, kind))
                # FLOOR-vs-FLOOR: ROSMAP's floor vector against the REGION's floor
                # vector. Pairing an observed vector with a floor vector would measure
                # something else entirely and is the defect this wiring exists to avoid.
                _, ros_floor_vec, reg_floor_vec = align_scores(
                    ros_floors[kind], region_floor, fill=_FILL
                )
                floor = concordance_detail(ros_floor_vec, reg_floor_vec)
                floor_block[kind] = {
                    "floor_concordance": floor,
                    "input_driven_concordance": input_driven(
                        observed["spearman"], floor["spearman"]
                    ),
                }
            per_region[region] = {"observed": observed, "floor": floor_block}

        results[method] = {
            "rosmap_vs_region": per_region,
            "region_matrix": region_matrix(observed_vectors, fill=_FILL),
        }
    return results, null_arrays


def _observed_records(results: dict) -> list[tuple[str, dict]]:
    """``(member key, observed record)`` for every (method, region), in a stable order."""
    return [
        (f"{method}__{region}", block["observed"])
        for method, method_block in results.items()
        for region, block in method_block["rosmap_vs_region"].items()
    ]


def attach_bh(results: dict) -> dict:
    """Add ``p_bh`` to every observed record and return the NAMED family block.

    Multiplicity is real (3 methods x up to 10 regions), and the project precedent
    reports an FDR-adjusted p as primary, so the adjustment spans the whole family of
    observed ROSMAP-vs-region comparisons written to this file. The members are listed
    so the family is auditable rather than merely counted.
    """
    members = _observed_records(results)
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


def build_summary(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """The output payload + the per-comparison permutation draws for the npz."""
    _require_n_perm(args.n_perm)
    results, null_arrays = build_results(args)
    bh_family = attach_bh(results)
    summary = {
        "methods": list(args.methods),
        "regions": list(args.regions),
        "shuffle_kinds": list(SHUFFLE_KINDS),
        "bh_family": bh_family,
        "results": results,
        "scoring": _SCORING,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            # Overwritten by main() with the measured wall time; a direct
            # build_summary() call (tests, notebooks) reports 0.
            "elapsed_min": 0.0,
            "rosmap_root": str(args.rosmap_root),
            "seaad_root": str(args.seaad_root),
            "null_draws": (
                "gradient_trio_transport_nulls.npz, keyed <method>__<region>, so every "
                "add-one p can be re-derived from its draws"
            ),
            "inputs": {
                method: {
                    "rosmap_observed": str(summary_path(args.rosmap_root, method)),
                    "rosmap_floor": {
                        kind: str(summary_path(args.rosmap_root, method, kind))
                        for kind in SHUFFLE_KINDS
                    },
                    "seaad_observed": str(
                        summary_path(Path(args.seaad_root) / "<region>", method)
                    ),
                    "seaad_floor": {
                        kind: str(
                            summary_path(
                                Path(args.seaad_root) / "<region>", method, kind
                            )
                        )
                        for kind in SHUFFLE_KINDS
                    },
                }
                for method in args.methods
            },
        },
    }
    return summary, null_arrays


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _require_n_perm(n_perm: int) -> None:
    if int(n_perm) < _MIN_PERM:
        raise ValueError(
            f"n_perm must be >= {_MIN_PERM} for a stable add-one empirical p (P12); "
            f"got {n_perm}."
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rosmap-root", type=Path, default=ROSMAP_ROOT_DEFAULT)
    p.add_argument("--seaad-root", type=Path, default=SEAAD_ROOT_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--regions", nargs="+", default=list(REGIONS))
    p.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(METHODS),
        help="Gradient methods to score.",
    )
    p.add_argument(
        "--n-perm", type=int, default=1000,
        help="Label-permutation draws for the concordance null (P12 requires >= 1000).",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(args: argparse.Namespace) -> int:
    _require_n_perm(args.n_perm)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    t_start = time.time()
    summary, null_arrays = build_summary(args)
    summary["provenance"]["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "gradient_trio_transport_nulls.npz", **null_arrays)
    (out_dir / "gradient_trio_transport.json").write_text(json.dumps(summary, indent=2))

    logger.info("wrote %s", out_dir / "gradient_trio_transport.json")
    logger.info(
        "%d comparison(s) in family %s", summary["bh_family"]["size"], BH_FAMILY
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
