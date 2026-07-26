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

Every input path is REQUIRED. A missing summary, an unparseable one, one that does not
carry the expected schema, and one whose content identifies it as the wrong COHORT all
raise with the path named, because a silently skipped arm would drop a floor
subtraction and leave a bare concordance in the output, and a mis-pathed file would
manufacture a specific wrong conclusion rather than an absence a reader would question.

IDENTITY IS CHECKED FROM CONTENT, on both axes. Cohort: the SEA-AD runs ensemble the
ROSMAP-trained folds per donor and stamp ``fold_ensembled``, the ROSMAP runs partition
and do not, so a summary from the wrong cohort is caught by that key's presence, and the
fold ROSTER is checked too because a one-fold ``--smoke`` artifact carries the same
stamp. ARM: every producer run stamps ``input_shuffle`` (``"none"`` on an observed arm,
the shuffle kind on a floor arm), so a summary is matched against the arm its DIRECTORY
claims. That closes the case where a floor directory holds a copy of the observed
summary from the same cohort, which would otherwise score as a floor and report
``input_driven`` of about 0, the "entirely structural" headline, without raising. The
check is strict rather than lenient-when-absent: the producers stamp the key on every
run, so a missing one is a stale artifact and must fail rather than pass quietly.

That strictness costs nothing, because ROSMAP is read from this driver's own tree
(``ROSMAP_ROOT_DEFAULT``) rather than from the deployed attribution tree. The grid is
3 methods x 11 runs (ROSMAP plus the 10 SEA-AD regions) x 3 arms, and every ROSMAP arm
is produced by it: observed and floor must come from one driver and one device for the
floor-vs-floor subtraction to be internally consistent, so an unstamped ROSMAP summary
is refused rather than reused.

Results are verified before they are written: any non-finite reported concordance, p or
input-driven value, and any comparison scored on the wrong number of units, raises and
names the offenders rather than reaching the output file as a NaN.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.fold_ensemble import N_FOLDS
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    CorruptInputError,
    shuffle_arm_dir_name,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance_detail,
    concordance_with_null,
    gradient_per_ct_scores,
    input_driven,
    region_matrix,
)
from src.data.constants import CELL_TYPE_ORDER
from src.utils.provenance import git_sha

logger = logging.getLogger("run_gradient_trio_transport")

REGIONS = SEAAD_REGIONS

# method -> (subdirectory of the cohort/region root, summary filename). Restated from
# ``scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py:73-86``, which
# is the authority for where these three jsons live, rather than imported: that module
# imports matplotlib at module scope and this driver is CPU-only and figure-free. Only
# the OBSERVED subdirectory is named here; a floor arm's directory name comes from
# ``inputs.shuffle_arm_dir_name``, the single home the producers derive it from too.
# GradientSHAP and SmoothGrad share the ``captum_robustness`` directory and are told
# apart by filename.
METHODS: dict[str, tuple[str, str]] = {
    "ig": ("captum_ig", "composite_attribution_summary.json"),
    "gradientshap": ("captum_robustness", "gradientshap_attribution_summary.json"),
    "smoothgrad": ("captum_robustness", "smoothgrad_attribution_summary.json"),
}

# Both cohorts score the one fixed cell-type roster (the attribution producers name
# their rows with ``pad_cell_type_names(CELL_TYPE_ORDER, n_ct)``), so a comparison built
# on fewer units read a truncated summary and must not be reported.
EXPECTED_N_UNITS = len(CELL_TYPE_ORDER)

COHORTS = ("rosmap", "seaad")

# The fold ROSTER a SEA-AD summary must have been ensembled over, from the ``N_FOLDS``
# the attribution producers themselves enforce (``fold_ensemble.py``, its single home)
# rather than restated here, so the roster this consumer demands and the one the
# producers average cannot drift apart. No import-cost claim is
# intended: this driver already pulls torch transitively via src.analysis and via
# structural_floor's SHUFFLE_KINDS.
EXPECTED_FOLDS = tuple(range(N_FOLDS))

# Both cohorts are scored on the same fixed cell-type set, so a unit-set difference is
# a wiring error and must raise rather than be unioned and filled.
_FILL = None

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
    "summaries carry neither) AND from the arm its path implies (the producers stamp "
    "input_shuffle on every run, 'none' on an observed arm and the shuffle kind on a "
    "floor arm), so a summary copied into another arm's directory raises. "
    "No non-finite value and no comparison scored on fewer than the full cell-type "
    "roster reaches this file: both raise instead."
)


class DegenerateResultError(RuntimeError):
    """A computed comparison is non-finite or was scored on the wrong support."""


# --------------------------------------------------------------------------- #
# input loading
# --------------------------------------------------------------------------- #
def summary_path(base: Path, method: str, shuffle: str | None = None) -> Path:
    """Path of one method's attribution summary under a cohort/region root.

    ``shuffle=None`` is the observed arm, which keeps the method's subdirectory. A
    shuffle kind resolves the sibling directory holding that structural-floor arm, whose
    name is taken from ``inputs.shuffle_arm_dir_name``: that function is the single home
    of the arm-naming convention, and the producers that WRITE these directories derive
    their names from it, so the two ends cannot drift apart.
    """
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; expected one of {sorted(METHODS)}")
    subdir, filename = METHODS[method]
    if shuffle is not None:
        if shuffle not in SHUFFLE_KINDS:
            raise ValueError(
                f"unknown shuffle kind {shuffle!r}; expected one of {SHUFFLE_KINDS}"
            )
        subdir = shuffle_arm_dir_name(subdir, shuffle)
    return Path(base) / subdir / filename


def _check_cohort(
    payload: dict, path: Path, expected_cohort: str, expected_folds: Sequence[int]
) -> tuple[int, ...] | None:
    """Verify a summary's COHORT and, on SEA-AD, the fold ROSTER it was built from.

    The attribution producers ensemble the ROSMAP-trained folds per donor on the SEA-AD
    branch only and stamp ``fold_ensembled`` there; the ROSMAP folds partition the
    cohort and carry no such stamp. So the presence of that key is a content-derived
    cohort discriminator, and a payload disagreeing with its path is a copied or
    mis-pathed file.

    Presence alone is not enough. A ``--smoke`` producer run ensembles a SINGLE fold and
    still stamps ``fold_ensembled=True`` (a ``captum_robustness_smoke/`` directory
    already exists in the deployed ROSMAP tree, so these artifacts are real), and a
    concordance computed against a one-fold attribution looks entirely plausible. Worse,
    two regions ensembled over DIFFERENT fold counts would make the per-region
    concordances and the region matrix quietly incomparable. So the roster is checked,
    and via ``folds_ensembled`` rather than ``n_folds_ensembled``: the producers record
    the ids precisely because the count alone cannot separate a one-fold smoke artifact
    from a resumed run that lost a fold (``fold_ensemble.stamp_fold_ensemble``).

    Returns the observed roster (``None`` on the ROSMAP branch) so the caller can record
    it in provenance instead of discarding the one piece of data that proves the point.
    """
    if expected_cohort not in COHORTS:
        # Not pedantry: the check reads as "stamped iff seaad", so an unrecognised
        # cohort string would quietly degrade to "expect no stamp" and pass.
        raise ValueError(
            f"unknown cohort {expected_cohort!r}; expected one of {sorted(COHORTS)}"
        )
    stamped = "fold_ensembled" in payload
    if stamped != (expected_cohort == "seaad"):
        raise CorruptInputError(
            f"{path} carries {'a' if stamped else 'no'} 'fold_ensembled' stamp, so its "
            f"content says cohort={'seaad' if stamped else 'rosmap'}, but its path "
            f"implies cohort={expected_cohort!r}; refusing to score a copied or "
            "mis-pathed input"
        )
    if not stamped:
        return None
    raw = payload.get("folds_ensembled")
    if not isinstance(raw, (list, tuple)):
        raise CorruptInputError(
            f"{path} is stamped fold_ensembled but carries no 'folds_ensembled' roster "
            f"(got {raw!r}); the fold ids are what distinguish a full ensemble from a "
            "one-fold smoke artifact, so an unrostered summary cannot be scored"
        )
    observed = tuple(int(f) for f in raw)
    if observed != tuple(int(f) for f in expected_folds):
        raise CorruptInputError(
            f"{path} was ensembled over folds {list(observed)} but this run expects "
            f"{list(expected_folds)}; a partial roster (a --smoke one-fold artifact, or "
            "a resumed run that lost a fold) would be scored as if it were the full "
            "ensemble"
        )
    return observed


def _check_arm(payload: dict, path: Path, expected_shuffle: str) -> None:
    """Verify a summary came from the ARM its path implies, from its own content.

    Every producer run stamps ``input_shuffle``: ``INPUT_SHUFFLE_NONE`` on an observed
    arm and the shuffle kind on a floor arm, on BOTH cohorts. The directory a file sits
    in is a claim; this stamp is the evidence. Without it a floor directory holding a
    copy of the observed summary scored as a floor and reported an ``input_driven`` of
    about 0, which reads as "the concordance is entirely structural", a specific
    plausible wrong conclusion rather than an absence anyone would question.

    Strict, not lenient-when-absent. The producers stamp the key unconditionally, so a
    payload without it predates the stamp and its arm cannot be established at all. A
    guard that passed in that case would look closed while never firing.
    """
    observed = payload.get("input_shuffle")
    if observed != expected_shuffle:
        reason = (
            "the producers stamp this key on every run, so an unstamped summary "
            "predates the input-shuffle seam and must be REGENERATED rather than read "
            "leniently"
            if observed is None
            else "refusing to score a summary from another arm"
        )
        raise CorruptInputError(
            f"{path} carries input_shuffle={observed!r} but its path implies the "
            f"{expected_shuffle!r} arm; {reason}"
        )


class LoadedSummary(NamedTuple):
    """One attribution summary's P6 per-CT scores and the fold roster behind them."""

    scores: dict[str, float]
    folds_ensembled: tuple[int, ...] | None


def load_ct_scores(
    path: Path,
    *,
    expected_cohort: str,
    expected_shuffle: str = INPUT_SHUFFLE_NONE,
    expected_folds: Sequence[int] = EXPECTED_FOLDS,
) -> LoadedSummary:
    """P6 per-CT score map from a REQUIRED gradient-attribution summary json.

    A file that is missing, unparseable, from the wrong cohort, from the wrong ARM,
    ensembled over the wrong fold roster, or not shaped like a gradient-attribution
    summary raises with the PATH named. Nothing here is optional: an absent floor arm
    would silently turn an input-driven concordance into a bare observed one, and with
    three methods over eleven roots and three arms an unnamed failure leaves up to 99
    candidates to search by hand.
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
    _check_arm(payload, path, expected_shuffle)
    folds = _check_cohort(payload, path, expected_cohort, expected_folds)
    try:
        scores = gradient_per_ct_scores(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise CorruptInputError(
            f"required gradient-attribution summary at {path} does not carry a usable "
            f"P6 per-cell-type block: {exc}"
        ) from exc
    return LoadedSummary(scores, folds)


def align_named(
    rosmap_scores: dict[str, float],
    region_scores: dict[str, float],
    *,
    rosmap_path: Path,
    region_path: Path,
    method: str,
    region: str,
    arm: str,
) -> tuple[np.ndarray, np.ndarray]:
    """``align_scores(fill=None)`` with the failure named the way every other one is.

    This is the failure most likely to actually fire on real data: a rare cell type in a
    small region can have an empty top-gene list, which ``gradient_per_ct_scores``
    deliberately turns into an ABSENT unit, and the bare library error reports only which
    unit differed. It names no path, method, region or arm, which is exactly the
    up-to-99-candidate search the rest of this loader exists to avoid.
    """
    try:
        _, vec_a, vec_b = align_scores(rosmap_scores, region_scores, fill=_FILL)
    except ValueError as exc:
        raise CorruptInputError(
            f"cell-type set mismatch for method={method!r} region={region!r} "
            f"arm={arm!r}: {exc} | rosmap={rosmap_path} | region={region_path}"
        ) from exc
    return vec_a, vec_b


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def build_results(
    args: argparse.Namespace, folds_seen: dict[str, list[int]] | None = None
) -> tuple[dict, dict[str, np.ndarray]]:
    """Observed + both floors + input-driven per (method, region), plus the null draws.

    ``folds_seen`` collects the fold roster every SEA-AD input reported, keyed by path,
    so the run records what it actually read rather than only what it demanded.
    """
    folds_seen = {} if folds_seen is None else folds_seen
    results: dict[str, dict] = {}
    null_arrays: dict[str, np.ndarray] = {}
    for method in args.methods:
        ros_observed_path = summary_path(args.rosmap_root, method)
        ros_observed = load_ct_scores(
            ros_observed_path,
            expected_cohort="rosmap",
            expected_shuffle=INPUT_SHUFFLE_NONE,
            expected_folds=args.expected_folds,
        ).scores
        # Built ONCE per method: the ROSMAP floor vectors do not vary by region.
        ros_floor_paths = {
            kind: summary_path(args.rosmap_root, method, kind) for kind in SHUFFLE_KINDS
        }
        ros_floors = {
            kind: load_ct_scores(
                path,
                expected_cohort="rosmap",
                expected_shuffle=kind,
                expected_folds=args.expected_folds,
            ).scores
            for kind, path in ros_floor_paths.items()
        }

        per_region: dict[str, dict] = {}
        observed_vectors: dict[str, dict[str, float]] = {}
        for region in args.regions:
            region_root = Path(args.seaad_root) / region
            region_observed_path = summary_path(region_root, method)
            loaded = load_ct_scores(
                region_observed_path,
                expected_cohort="seaad",
                expected_shuffle=INPUT_SHUFFLE_NONE,
                expected_folds=args.expected_folds,
            )
            folds_seen[str(region_observed_path)] = list(loaded.folds_ensembled or ())
            observed_vectors[region] = loaded.scores

            ros_vec, reg_vec = align_named(
                ros_observed,
                loaded.scores,
                rosmap_path=ros_observed_path,
                region_path=region_observed_path,
                method=method,
                region=region,
                arm="observed",
            )
            observed = concordance_with_null(
                ros_vec, reg_vec, n_perm=args.n_perm, seed=args.seed
            )
            null_arrays[f"{method}__{region}"] = observed.pop("null")

            floor_block: dict[str, dict] = {}
            for kind in SHUFFLE_KINDS:
                region_floor_path = summary_path(region_root, method, kind)
                region_floor = load_ct_scores(
                    region_floor_path,
                    expected_cohort="seaad",
                    expected_shuffle=kind,
                    expected_folds=args.expected_folds,
                )
                folds_seen[str(region_floor_path)] = list(
                    region_floor.folds_ensembled or ()
                )
                # FLOOR-vs-FLOOR: ROSMAP's floor vector against the REGION's floor
                # vector. Pairing an observed vector with a floor vector would measure
                # something else entirely and is the defect this wiring exists to avoid.
                ros_floor_vec, reg_floor_vec = align_named(
                    ros_floors[kind],
                    region_floor.scores,
                    rosmap_path=ros_floor_paths[kind],
                    region_path=region_floor_path,
                    method=method,
                    region=region,
                    arm=kind,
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


def verify_results(results: dict, expected_n_units: int) -> list[str]:
    """Raise on any degenerate PRIMARY quantity; return the non-fatal suspicions.

    Walks, per (method, region): ``observed.spearman/p/p_bh`` and its unit counts, and
    per shuffle arm ``floor_concordance.spearman``, its unit counts, and
    ``input_driven_concordance``. It does NOT walk ``region_matrix`` or the null
    summaries ``null_mean``/``null_std``, which are reported but not the subject of this
    check.

    A degenerate comparison must stop the run rather than reach the output file: a NaN
    concordance travels through ``input_driven`` and through ``bh_fdr`` (which passes
    non-finite p straight back) and lands in the json as a quiet blank the reader has to
    notice. Unit counts are checked against the fixed cell-type roster in the same pass,
    because a truncated summary yields a perfectly finite Spearman over the wrong
    support, which is the harder failure to spot. An EMPTY family is degenerate too:
    producing nothing at all must not read as producing nothing wrong.

    Two floor arms with exactly equal Spearman are RECORDED, not raised: that is what a
    ``gene_axis`` summary copied into the ``marginal_matched`` directory looks like, and
    it leaves two identical ``input_driven`` values carrying no independent signal. Exact
    equality is conceivable on genuinely distinct arms, so it is a suspicion for the
    operator rather than a hard stop.
    """
    bad: list[str] = []
    suspicious: list[str] = []

    def check_finite(value, path: str) -> None:
        if value is None or not np.isfinite(float(value)):
            bad.append(f"{path}={value} (non-finite)")

    def check_support(detail: dict, path: str) -> None:
        for field in ("n_units", "n_used"):
            value = detail.get(field)
            if value is None:
                bad.append(f"{path}.{field} missing")
            elif int(value) != expected_n_units:
                bad.append(f"{path}.{field}={value} (expected {expected_n_units})")

    n_comparisons = 0
    for method, method_block in results.items():
        for region, block in method_block["rosmap_vs_region"].items():
            n_comparisons += 1
            stem = f"{method}.{region}"
            observed = block["observed"]
            for field in ("spearman", "p", "p_bh"):
                check_finite(observed.get(field), f"{stem}.observed.{field}")
            check_support(observed, f"{stem}.observed")
            for kind, arm in block["floor"].items():
                floor = arm["floor_concordance"]
                check_finite(floor.get("spearman"), f"{stem}.floor.{kind}.spearman")
                check_support(floor, f"{stem}.floor.{kind}")
                check_finite(
                    arm.get("input_driven_concordance"),
                    f"{stem}.floor.{kind}.input_driven_concordance",
                )
            arm_rhos = {
                kind: arm["floor_concordance"].get("spearman")
                for kind, arm in block["floor"].items()
            }
            kinds = sorted(arm_rhos)
            for i, first in enumerate(kinds):
                for second in kinds[i + 1 :]:
                    if arm_rhos[first] == arm_rhos[second]:
                        suspicious.append(
                            f"{stem}: floor arms {first} and {second} have identical "
                            f"spearman={arm_rhos[first]}, which is what one arm's "
                            "summary copied into the other's directory looks like"
                        )
    if not n_comparisons:
        bad.append("no comparisons were produced (empty family)")
    if bad:
        raise DegenerateResultError(
            f"{len(bad)} degenerate reported value(s), refusing to write: "
            + "; ".join(bad[:20])
        )
    return suspicious


def check_fold_agreement(folds_seen: dict[str, list[int]]) -> None:
    """Every SEA-AD input in one run must report the SAME fold roster.

    Implied today by the per-input check against ``--expected-folds`` and kept as an
    explicit invariant: it is the property the region matrix actually depends on, and it
    would survive a future relaxation of the per-input check to a count or a presence
    test, which is exactly how this class of bug got in.
    """
    rosters = {tuple(v) for v in folds_seen.values()}
    if len(rosters) > 1:
        detail = "; ".join(f"{p}={v}" for p, v in sorted(folds_seen.items())[:10])
        raise CorruptInputError(
            "SEA-AD inputs disagree on the fold roster they were ensembled over, so "
            f"their concordances are not comparable: {detail}"
        )


def _require_no_duplicates(name: str, values) -> None:
    """Reject a repeated ``--methods``/``--regions`` entry rather than working twice.

    A duplicate does the whole comparison again, enters the BH family twice (inflating
    the multiplicity correction on a comparison that carries no extra information), and
    is carried into the output's own roster, so the file misdescribes itself.
    """
    seen = list(values)
    duplicates = sorted({v for v in seen if seen.count(v) > 1})
    if duplicates:
        raise ValueError(f"--{name} contains duplicate entries: {duplicates}")


def build_summary(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """The output payload + the per-comparison permutation draws for the npz."""
    _require_n_perm(args.n_perm)
    _require_no_duplicates("methods", args.methods)
    _require_no_duplicates("regions", args.regions)
    folds_seen: dict[str, list[int]] = {}
    results, null_arrays = build_results(args, folds_seen)
    check_fold_agreement(folds_seen)
    bh_family = attach_bh(results)
    suspicious = verify_results(results, int(args.expected_n_units))
    summary = {
        "methods": list(args.methods),
        "regions": list(args.regions),
        "shuffle_kinds": list(SHUFFLE_KINDS),
        "bh_family": bh_family,
        "results": results,
        "suspicious": suspicious,
        "scoring": _SCORING,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            "expected_n_units": int(args.expected_n_units),
            "expected_folds": [int(f) for f in args.expected_folds],
            "folds_ensembled_observed": dict(sorted(folds_seen.items())),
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
    p.add_argument(
        "--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS),
    )
    p.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(METHODS),
        help="Gradient methods to score.",
    )
    p.add_argument(
        "--n-perm", type=int, default=1000,
        help="Label-permutation draws for the concordance null (P12 requires >= 1000).",
    )
    p.add_argument(
        "--expected-n-units", type=int, default=EXPECTED_N_UNITS,
        help="Cell types every comparison must be scored on; a comparison built on "
             "any other number read a truncated summary and raises.",
    )
    p.add_argument(
        "--expected-folds", type=int, nargs="+", default=list(EXPECTED_FOLDS),
        help="Fold roster every SEA-AD summary must have been ensembled over; any "
             "other roster (a --smoke one-fold artifact, a resumed run that lost a "
             "fold) raises.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(args: argparse.Namespace) -> int:
    _require_n_perm(args.n_perm)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    if int(args.expected_n_units) != EXPECTED_N_UNITS:
        logger.warning(
            "--expected-n-units=%d overrides the deployed cell-type roster of %d; a "
            "truncated summary will pass the support check in this run",
            int(args.expected_n_units), EXPECTED_N_UNITS,
        )
    if tuple(int(f) for f in args.expected_folds) != EXPECTED_FOLDS:
        logger.warning(
            "--expected-folds=%s overrides the deployed roster %s; a partial-ensemble "
            "summary will pass the fold check in this run",
            list(args.expected_folds), list(EXPECTED_FOLDS),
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
    np.savez(out_dir / "gradient_trio_transport_nulls.npz", **null_arrays)
    (out_dir / "gradient_trio_transport.json").write_text(payload)

    logger.info("wrote %s", out_dir / "gradient_trio_transport.json")
    logger.info(
        "%d comparison(s) in family %s", summary["bh_family"]["size"], BH_FAMILY
    )
    for note in summary["suspicious"]:
        logger.warning("SUSPICIOUS: %s", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
