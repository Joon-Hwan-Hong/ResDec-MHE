"""The method-agnostic machinery of a per-cell-type transport-concordance driver.

A transport driver asks whether a ROSMAP per-cell-type attribution pattern REAPPEARS
or DISSOLVES out of cohort, for each SEA-AD region and each attribution method:

  observed  = Spearman(ROSMAP per-CT score vector, region per-CT score vector)   (P12)
  floor     = the SAME statistic computed FLOOR-vs-FLOOR, i.e. ROSMAP's shuffle-arm
              vector against the region's shuffle-arm vector, per shuffle kind
  input_driven = observed - floor                                               (P12)

The floor arms are OPTIONAL, because whether a method has one is a property of the
method rather than of this machinery: the prediction-attributing methods get an input
shuffle, and the LABEL-based ones get the label-permutation null instead
(``structural_floor``'s module docstring pins which is which). A spec that declares no
floor arms reports the observed concordance and its null and writes no ``floor`` block
and no ``input_driven_concordance`` at all, rather than an empty or zero one that would
read as a floor that was computed and came back at nothing.

Everything in that computation except three things is independent of which attribution
method produced the summaries: the METHOD TABLE saying where each method's summary
lives, the SCORER turning one summary payload into a per-CT score map, and the BH
FAMILY the observed p-values are adjusted within. Those three are what a
:class:`TransportSpec` supplies, and a driver script is that spec plus a CLI.

The rest lives here so it exists ONCE. Every guard below encodes a defect that a
transport driver can actually produce, and a second copy of a guard is a guard that can
drift away from the one that was reasoned about:

* the COHORT identity check, from content rather than from the path,
* the ARM identity check, likewise, which is what stands between a floor directory
  holding a copy of the observed summary and an ``input_driven`` of about 0 reported
  as "the concordance is entirely structural",
* the fold-ROSTER check, which separates a full ensemble from a one-fold smoke
  artifact that carries the same stamp,
* ``fill=None`` alignment, so a cell-type-set asymmetry raises instead of being unioned,
* FLOOR-vs-FLOOR composition of ``input_driven``,
* the degeneracy verification that keeps a NaN or a wrong-support comparison out of the
  output file,
* the named, sized, member-listed BH family.

Every raise names the offending PATH: a grid over several methods, eleven roots and
three arms leaves too many candidate files for an unnamed failure to be actionable.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.fold_ensemble import N_FOLDS
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    CorruptInputError,
    shuffle_arm_dir_name,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance_detail,
    concordance_with_null,
    input_driven,
    region_matrix,
)
from src.data.constants import CELL_TYPE_ORDER
from src.utils.provenance import git_sha

__all__ = [
    "COHORTS",
    "COHORT_STAMPS",
    "COHORT_STAMP_EXPLICIT",
    "COHORT_STAMP_EXPLICIT_SEAAD_ONLY",
    "COHORT_STAMP_FOLD_ENSEMBLED",
    "EXPECTED_FOLDS",
    "EXPECTED_N_UNITS",
    "STAMP_SCOPES",
    "STAMP_SCOPE_FLAT",
    "STAMP_SCOPE_PROVENANCE",
    "DegenerateResultError",
    "LoadedSummary",
    "MethodSpec",
    "StampPolicy",
    "TransportSpec",
    "align_named",
    "attach_bh",
    "build_parser",
    "build_results",
    "build_summary",
    "check_fold_agreement",
    "donor_overlap",
    "load_ct_scores",
    "method_scorer",
    "roster",
    "run",
    "summary_path",
    "verify_results",
]

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]

# Both cohorts score the one fixed cell-type roster (the attribution producers name
# their rows with ``pad_cell_type_names(CELL_TYPE_ORDER, n_ct)``), so a comparison built
# on fewer units read a truncated summary and must not be reported.
EXPECTED_N_UNITS = len(CELL_TYPE_ORDER)

COHORTS = ("rosmap", "seaad")

# The fold ROSTER a SEA-AD summary must have been ensembled over, from the ``N_FOLDS``
# the attribution producers themselves enforce (``fold_ensemble.py``, its single home)
# rather than restated here, so the roster this consumer demands and the one the
# producers average cannot drift apart.
EXPECTED_FOLDS = tuple(range(N_FOLDS))

# Both cohorts are scored on the same fixed cell-type set, so a unit-set difference is
# a wiring error and must raise rather than be unioned and filled.
_FILL = None


class DegenerateResultError(RuntimeError):
    """A computed comparison is non-finite or was scored on the wrong support."""


# How a summary's COHORT is established from its own content. Three producer families
# write three different realities, and a consumer that assumed one of them would either
# refuse a legitimate input or degrade into a check that cannot fire.
COHORT_STAMP_FOLD_ENSEMBLED = "fold_ensembled"
COHORT_STAMP_EXPLICIT = "explicit"
COHORT_STAMP_EXPLICIT_SEAAD_ONLY = "explicit_seaad_only"
COHORT_STAMPS = (
    COHORT_STAMP_FOLD_ENSEMBLED,
    COHORT_STAMP_EXPLICIT,
    COHORT_STAMP_EXPLICIT_SEAAD_ONLY,
)

# Where the cohort/region stamps sit within the payload.
STAMP_SCOPE_FLAT = "flat"
STAMP_SCOPE_PROVENANCE = "provenance"
STAMP_SCOPES = (STAMP_SCOPE_FLAT, STAMP_SCOPE_PROVENANCE)


class StampPolicy(NamedTuple):
    """How one method's summaries carry the identity a consumer checks them against.

    ``cohort`` names the EVIDENCE the cohort is established from:

    * ``fold_ensembled`` -- the attribution producers ensemble the ROSMAP-trained folds
      per donor on the SEA-AD branch only, so the presence of that stamp IS the cohort
      discriminator, and the fold ROSTER is checked along with it.
    * ``explicit`` -- the producer writes a ``cohort`` stamp on BOTH branches, which is
      direct evidence rather than a proxy, and no fold ensemble exists to check.
    * ``explicit_seaad_only`` -- the producer writes ``cohort``/``region`` on the SEA-AD
      branch while the ROSMAP artifact predates that seam and carries neither. The
      ROSMAP branch is then checked for their ABSENCE, which still refuses a SEA-AD
      summary copied into the ROSMAP path, and what it cannot do (establish the ROSMAP
      cohort POSITIVELY) is recorded in the output rather than passed over.

    ``scope`` names where those stamps sit: flat in the payload, or inside its
    ``provenance`` block.

    ``arm`` says whether the producer stamps ``input_shuffle`` at all. A method that has
    no structural-floor arm anywhere legitimately stamps none, and declaring that per
    method is what lets the arm check stay STRICT for the producers that do stamp one,
    instead of being softened to lenient-when-absent for every method at once.
    """

    cohort: str = COHORT_STAMP_FOLD_ENSEMBLED
    scope: str = STAMP_SCOPE_FLAT
    arm: bool = True


class MethodSpec(NamedTuple):
    """Where one method's summary lives under each cohort's root, and what to read.

    ``subdir``/``filename`` are the OBSERVED arm's location under the ROSMAP root, and
    ``seaad_relpath`` is its counterpart under the SEA-AD root: a ``{region}``-templated
    RELATIVE PATH rather than a second subdirectory, because the two cohorts do not
    always mirror each other. A method whose SEA-AD outputs live under a different tree,
    or place the region at a different depth than ``<root>/<region>/<subdir>``, cannot be
    expressed by one shared subdirectory at all. ``None`` means exactly that mirrored
    default, so a method whose two cohorts do agree still names its location once.

    A floor arm's directory name comes from ``inputs.shuffle_arm_dir_name`` applied to
    the LAST component of either path, the single home the producers derive it from too.

    ``block`` names the key WITHIN the payload holding this method's own readout, for
    producers that emit several methods into one file. Its default of ``None`` means the
    payload IS the method's block, which is the one-file-per-method case, so a driver
    with no nested readouts writes no placeholder.

    ``stamps`` declares how this method's producers record identity; see
    :class:`StampPolicy`. Its default is the attribution producers' convention.

    ``scorer`` overrides :attr:`TransportSpec.scorer` for this method alone, for a family
    whose members are different METHODS rather than several readouts of one, and whose
    per-cell-type score therefore has a different definition per member. ``None`` takes
    the spec's, which is the one-scorer-per-family case.
    """

    subdir: str
    filename: str
    block: str | None = None
    seaad_relpath: str | None = None
    stamps: StampPolicy = StampPolicy()
    scorer: Callable[[Mapping], dict[str, float]] | None = None


class TransportSpec(NamedTuple):
    """Everything a transport driver supplies beyond the shared machinery.

    ``name`` is the output stem: the driver writes ``{name}.json`` and
    ``{name}_nulls.npz``, so a family that must not be folded into another family's
    file and BH adjustment gets its own pair by construction.

    ``scorer`` maps one method BLOCK (the payload itself when
    :attr:`MethodSpec.block` is ``None``) to a cell-type-name -> score map. It is the
    family DEFAULT and may be ``None`` when every method names its own
    (:attr:`MethodSpec.scorer`); a method left with neither raises rather than scoring
    with whichever one happened to be reachable.

    ``extra_summary_blocks`` contributes top-level blocks to the output beyond the shared
    ones, for a family that must report something about its inputs the shared machinery
    does not read. It is called with the parsed arguments and its blocks are merged in
    before ``provenance``.

    ``floors`` is the structural-floor arms this family HAS. Empty means the family has
    none, and the driver then reports the observed concordance and its label-permutation
    null with no ``floor`` block and no ``input_driven_concordance`` anywhere in its
    output: for a label-based method those quantities do not exist, and an empty or zero
    one would read as a floor that was computed and came back at nothing.
    """

    name: str
    methods: Mapping[str, MethodSpec]
    scorer: Callable[[Mapping], dict[str, float]] | None
    bh_family: str
    bh_family_description: str
    scoring: str
    rosmap_root_default: Path
    seaad_root_default: Path
    out_default: Path
    regions: Sequence[str]
    floors: Sequence[str] = SHUFFLE_KINDS
    extra_summary_blocks: Callable[[argparse.Namespace], Mapping] | None = None


# --------------------------------------------------------------------------- #
# input loading
# --------------------------------------------------------------------------- #
def summary_path(
    base: Path,
    method: str,
    shuffle: str | None = None,
    *,
    methods: Mapping[str, MethodSpec],
    region: str | None = None,
) -> Path:
    """Path of one method's attribution summary under a cohort root.

    ``region=None`` resolves the ROSMAP branch, ``base / subdir / filename``. A region
    resolves the SEA-AD branch under the SEA-AD ROOT (not under an already-region-scoped
    root), through :attr:`MethodSpec.seaad_relpath`, so a method whose SEA-AD outputs sit
    in another tree or at another depth is expressed where that fact belongs rather than
    by the caller assembling a path the method table cannot see.

    ``shuffle=None`` is the observed arm, which keeps the method's own directory. A
    shuffle kind resolves the sibling directory holding that structural-floor arm, whose
    name is taken from ``inputs.shuffle_arm_dir_name``: that function is the single home
    of the arm-naming convention, and the producers that WRITE these directories derive
    their names from it, so the two ends cannot drift apart.
    """
    if method not in methods:
        raise KeyError(f"unknown method {method!r}; expected one of {sorted(methods)}")
    entry = methods[method]
    if region is None:
        relpath = Path(entry.subdir)
    else:
        template = entry.seaad_relpath
        if template is None:
            template = f"{{region}}/{entry.subdir}"
        relpath = Path(template.format(region=region))
    if shuffle is not None:
        if shuffle not in SHUFFLE_KINDS:
            raise ValueError(
                f"unknown shuffle kind {shuffle!r}; expected one of {SHUFFLE_KINDS}"
            )
        relpath = relpath.parent / shuffle_arm_dir_name(relpath.name, shuffle)
    return Path(base) / relpath / entry.filename


def method_scorer(spec: TransportSpec, method: str) -> Callable[[Mapping], dict[str, float]]:
    """The scorer for one method, with its block selection applied.

    Several methods emitted into one file are told apart by :attr:`MethodSpec.block`, so
    the block lookup belongs with the score extraction rather than at every call site. A
    missing block raises ``KeyError``, which :func:`load_ct_scores` converts into a
    ``CorruptInputError`` naming the path, so a summary from a producer that did not
    emit this readout fails as the mis-pathed input it is.
    """
    entry = spec.methods[method]
    scorer = spec.scorer if entry.scorer is None else entry.scorer
    if scorer is None:
        raise ValueError(
            f"method {method!r} names no scorer and its spec carries no default; a "
            "per-cell-type score cannot be extracted from its summary"
        )
    block = entry.block
    if block is None:
        return scorer
    return lambda payload: scorer(payload[block])


def _require_policy(stamps: StampPolicy, path: Path) -> None:
    """Reject an unrecognised stamp policy rather than falling through a branch.

    Each policy value selects a DIFFERENT check, so an unrecognised one would otherwise
    reach whichever branch happens to be last and silently apply the wrong evidence
    standard to the wrong producer.
    """
    if stamps.cohort not in COHORT_STAMPS:
        raise ValueError(
            f"unknown cohort-stamp policy {stamps.cohort!r} for {path}; expected one of "
            f"{list(COHORT_STAMPS)}"
        )
    if stamps.scope not in STAMP_SCOPES:
        raise ValueError(
            f"unknown stamp scope {stamps.scope!r} for {path}; expected one of "
            f"{list(STAMP_SCOPES)}"
        )


def _stamp_block(payload: dict, stamps: StampPolicy) -> Mapping:
    """The mapping the cohort/region stamps are read from.

    A ``provenance``-scoped payload that carries no such block yields an EMPTY mapping
    rather than raising here, so the absence is judged by the check that knows what the
    branch expects: on ROSMAP under ``explicit_seaad_only`` an absent stamp is the
    expected state, and on every other branch the stamp is required and its absence
    raises there with the reason attached.
    """
    if stamps.scope == STAMP_SCOPE_FLAT:
        return payload
    block = payload.get(STAMP_SCOPE_PROVENANCE)
    return block if isinstance(block, Mapping) else {}


def _check_explicit_cohort(
    payload: dict, path: Path, expected_cohort: str, stamps: StampPolicy
) -> None:
    """The COHORT check for a producer that names the cohort rather than implying it.

    Under ``explicit_seaad_only`` the ROSMAP artifact carries no identity stamps at all,
    so what is checked there is their ABSENCE. That still refuses the defect this guard
    exists for, a SEA-AD summary read from the ROSMAP path, because a SEA-AD one names
    both its cohort and its region. What it CANNOT do is establish the ROSMAP file's own
    cohort positively, and that limit belongs in the output text rather than in a check
    that quietly passes on anything.
    """
    block = _stamp_block(payload, stamps)
    if stamps.cohort == COHORT_STAMP_EXPLICIT_SEAAD_ONLY and expected_cohort == "rosmap":
        present = sorted(key for key in ("cohort", "region") if key in block)
        if present:
            raise CorruptInputError(
                f"{path} carries {present} in its {stamps.scope} stamps, which this "
                "method's producer writes on the SEA-AD branch only, but its path "
                f"implies cohort='rosmap'; refusing to score a copied or mis-pathed input"
            )
        return None
    if "cohort" not in block:
        raise CorruptInputError(
            f"{path} carries no {stamps.scope} 'cohort' stamp, so the cohort it was "
            f"produced for cannot be established; its path implies "
            f"cohort={expected_cohort!r}. This method's producer stamps the key on every "
            "run, so an unstamped summary predates the seam and must be REGENERATED "
            "rather than read leniently"
        )
    observed = block["cohort"]
    if observed != expected_cohort:
        raise CorruptInputError(
            f"{path} carries cohort={observed!r} but its path implies "
            f"cohort={expected_cohort!r}; refusing to score a copied or mis-pathed input"
        )
    return None


def _check_cohort(
    payload: dict,
    path: Path,
    expected_cohort: str,
    expected_folds: Sequence[int],
    stamps: StampPolicy = StampPolicy(),
) -> tuple[int, ...] | None:
    """Verify a summary's COHORT and, where one exists, the fold ROSTER behind it.

    Which evidence establishes the cohort is a property of the producer and is declared
    by :class:`StampPolicy`; all three readings refuse a summary whose content disagrees
    with the path it was read from, which is the defect this check exists for.

    Under ``fold_ensembled``, the attribution producers ensemble the ROSMAP-trained folds
    per donor on the SEA-AD branch only and stamp ``fold_ensembled`` there; the ROSMAP
    folds partition the cohort and carry no such stamp. So the presence of that key is a
    content-derived cohort discriminator, and a payload disagreeing with its path is a
    copied or mis-pathed file.

    Presence alone is not enough. A ``--smoke`` producer run ensembles a SINGLE fold and
    still stamps ``fold_ensembled=True`` (a ``captum_robustness_smoke/`` directory
    already exists in the deployed ROSMAP tree, so these artifacts are real), and a
    concordance computed against a one-fold attribution looks entirely plausible. Worse,
    two regions ensembled over DIFFERENT fold counts would make the per-region
    concordances and the region matrix quietly incomparable. So the roster is checked,
    and via ``folds_ensembled`` rather than ``n_folds_ensembled``: the producers record
    the ids precisely because the count alone cannot separate a one-fold smoke artifact
    from a resumed run that lost a fold (``fold_ensemble.stamp_fold_ensemble``).

    Returns the observed roster (``None`` on the ROSMAP branch, and on every policy that
    has no fold ensemble to report) so the caller can record it in provenance instead of
    discarding the one piece of data that proves the point.
    """
    if expected_cohort not in COHORTS:
        # Not pedantry: the check reads as "stamped iff seaad", so an unrecognised
        # cohort string would quietly degrade to "expect no stamp" and pass.
        raise ValueError(
            f"unknown cohort {expected_cohort!r}; expected one of {sorted(COHORTS)}"
        )
    _require_policy(stamps, path)
    if stamps.cohort != COHORT_STAMP_FOLD_ENSEMBLED:
        return _check_explicit_cohort(payload, path, expected_cohort, stamps)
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


def _check_arm(
    payload: dict,
    path: Path,
    expected_shuffle: str,
    stamps: StampPolicy = StampPolicy(),
) -> None:
    """Verify a summary came from the ARM its path implies, from its own content.

    Skipped only where :attr:`StampPolicy.arm` declares that this method's producer
    stamps no arm at all, which is the case for a method that has no structural-floor arm
    anywhere and so has no other arm to be confused with. Declaring that per method is
    what keeps the check below STRICT for every producer that does stamp one.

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
    if not stamps.arm:
        return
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


def _check_region(
    payload: dict,
    path: Path,
    expected_region: str | None,
    stamps: StampPolicy = StampPolicy(),
) -> None:
    """Verify a summary came from the REGION its path implies, from its own content.

    Every producer run stamps ``region``: the region name on the SEA-AD branch and
    ``None`` on ROSMAP, which ``stamp_provenance`` enforces rather than leaves to a
    caller's flag. The directory a file sits in is a claim; this stamp is the evidence.

    The one branch that reads no stamp is the ROSMAP side of ``explicit_seaad_only``,
    where the artifact carries no identity stamps at all and their ABSENCE has ALREADY
    been required by the cohort check. Requiring the key here as well would refuse that
    legitimate artifact outright.

    Without it a summary written for one region and read from another's directory scores
    that region's per-CT vector under the other's name, and BOTH regions' reported
    numbers are then wrong while looking entirely reasonable. That is a specific
    plausible wrong conclusion rather than an absence anyone would question, the same
    shape as the arm-identity defect, and the region matrix carries it further still: a
    single mis-pathed file moves a whole row and column of it.

    Strict, not lenient-when-absent, for the reason the arm check is: the producers stamp
    the key unconditionally, so a payload without it predates the stamp and its region
    cannot be established at all. A guard that passed in that case would look closed
    while never firing.
    """
    _require_policy(stamps, path)
    if (
        stamps.cohort == COHORT_STAMP_EXPLICIT_SEAAD_ONLY
        and expected_region is None
    ):
        return
    payload = _stamp_block(payload, stamps)
    if "region" not in payload:
        raise CorruptInputError(
            f"{path} carries no 'region' stamp, so the region it was produced for "
            f"cannot be established; its path implies region={expected_region!r}. The "
            "producers stamp this key on every run, so an unstamped summary predates "
            "the seam and must be REGENERATED rather than read leniently"
        )
    observed = payload["region"]
    if observed != expected_region:
        raise CorruptInputError(
            f"{path} carries region={observed!r} but its path implies "
            f"region={expected_region!r}; refusing to score one region's attribution "
            "vector under another's name (ROSMAP summaries carry region=None, so a "
            "region on that branch is a mis-pathed or hand-edited file)"
        )


class LoadedSummary(NamedTuple):
    """One attribution summary's P6 per-CT scores and the fold roster behind them."""

    scores: dict[str, float]
    folds_ensembled: tuple[int, ...] | None


def load_ct_scores(
    path: Path,
    *,
    scorer: Callable[[Mapping], dict[str, float]],
    expected_cohort: str,
    expected_shuffle: str = INPUT_SHUFFLE_NONE,
    expected_folds: Sequence[int] = EXPECTED_FOLDS,
    expected_region: str | None = None,
    stamps: StampPolicy = StampPolicy(),
) -> LoadedSummary:
    """Per-CT score map from a REQUIRED attribution summary json.

    A file that is missing, unparseable, from the wrong cohort, from the wrong ARM, from
    the wrong REGION, ensembled over the wrong fold roster, or not shaped like the
    summary ``scorer`` expects raises with the PATH named. Nothing here is optional: an
    absent floor arm would silently turn an input-driven concordance into a bare observed
    one, and a grid over several methods, eleven roots and three arms leaves too many
    candidates to search by hand after an unnamed failure.

    ``expected_region`` defaults to ``None``, which is the ROSMAP branch's own stamp, so
    a caller that names no region is asserting the ROSMAP one rather than opting out of
    the check. ``stamps`` declares which evidence this method's producer records
    (:class:`StampPolicy`); its default is the attribution producers' convention.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"required attribution summary not found: {path}")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CorruptInputError(
            f"required attribution summary at {path} did not parse: {exc}"
        ) from exc
    _check_arm(payload, path, expected_shuffle, stamps)
    # Cohort BEFORE region: a summary from the other cohort disagrees on both axes, and
    # the cohort message is the one that names the actual defect. Region last therefore
    # fires only when cohort and arm already agree, which is exactly the mis-pathed-region
    # case it is here to catch.
    folds = _check_cohort(payload, path, expected_cohort, expected_folds, stamps)
    _check_region(payload, path, expected_region, stamps)
    try:
        scores = scorer(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise CorruptInputError(
            f"required attribution summary at {path} does not carry a usable "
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
    small region can have an empty top-gene list, which the gradient scorer deliberately
    turns into an ABSENT unit, and the bare library error reports only which unit
    differed. It names no path, method, region or arm, which is exactly the many-candidate
    search the rest of this loader exists to avoid.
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
    args: argparse.Namespace,
    spec: TransportSpec,
    folds_seen: dict[str, list[int]] | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Observed + any floors + input-driven per (method, region), plus the null draws.

    ``folds_seen`` collects the fold roster every SEA-AD input reported, keyed by path,
    so the run records what it actually read rather than only what it demanded.

    A spec declaring no floor arms writes no ``floor`` key at all, so the absence of an
    ``input_driven_concordance`` in the output is the absence of the quantity rather than
    a floor that came back empty.
    """
    folds_seen = {} if folds_seen is None else folds_seen
    floors = tuple(spec.floors)
    results: dict[str, dict] = {}
    null_arrays: dict[str, np.ndarray] = {}
    for method in args.methods:
        scorer = method_scorer(spec, method)
        stamps = spec.methods[method].stamps
        ros_observed_path = summary_path(args.rosmap_root, method, methods=spec.methods)
        ros_observed = load_ct_scores(
            ros_observed_path,
            scorer=scorer,
            expected_cohort="rosmap",
            expected_shuffle=INPUT_SHUFFLE_NONE,
            expected_folds=args.expected_folds,
            # Named rather than defaulted: this is the ROSMAP branch ASSERTING that its
            # summaries carry no region, not a caller declining to check.
            expected_region=None,
            stamps=stamps,
        ).scores
        # Built ONCE per method: the ROSMAP floor vectors do not vary by region.
        ros_floor_paths = {
            kind: summary_path(args.rosmap_root, method, kind, methods=spec.methods)
            for kind in floors
        }
        ros_floors = {
            kind: load_ct_scores(
                path,
                scorer=scorer,
                expected_cohort="rosmap",
                expected_shuffle=kind,
                expected_folds=args.expected_folds,
                expected_region=None,
                stamps=stamps,
            ).scores
            for kind, path in ros_floor_paths.items()
        }

        per_region: dict[str, dict] = {}
        observed_vectors: dict[str, dict[str, float]] = {}
        for region in args.regions:
            region_observed_path = summary_path(
                args.seaad_root, method, methods=spec.methods, region=region
            )
            loaded = load_ct_scores(
                region_observed_path,
                scorer=scorer,
                expected_cohort="seaad",
                expected_shuffle=INPUT_SHUFFLE_NONE,
                expected_folds=args.expected_folds,
                expected_region=region,
                stamps=stamps,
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
            for kind in floors:
                region_floor_path = summary_path(
                    args.seaad_root, method, kind, methods=spec.methods, region=region
                )
                region_floor = load_ct_scores(
                    region_floor_path,
                    scorer=scorer,
                    expected_cohort="seaad",
                    expected_shuffle=kind,
                    expected_folds=args.expected_folds,
                    expected_region=region,
                    stamps=stamps,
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
            per_region[region] = {"observed": observed}
            if floors:
                per_region[region]["floor"] = floor_block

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


def attach_bh(results: dict, spec: TransportSpec) -> dict:
    """Add ``p_bh`` to every observed record and return the NAMED family block.

    Multiplicity is real (several methods x up to 10 regions), and the project precedent
    reports an FDR-adjusted p as primary, so the adjustment spans the whole family of
    observed ROSMAP-vs-region comparisons written to this file. The members are listed
    so the family is auditable rather than merely counted.

    The family is exactly this file's own comparisons. A driver whose members were
    folded into another driver's file would enlarge that file's declared family and
    retroactively move every ``p_bh`` already reported from it, which is why the output
    stem and the family name travel together on the spec.
    """
    members = _observed_records(results)
    if members:
        adjusted = bh_fdr(np.array([rec["p"] for _, rec in members], dtype=float))
        for (_, rec), p_bh in zip(members, adjusted):
            rec["p_bh"] = float(p_bh)
    return {
        "name": spec.bh_family,
        "description": spec.bh_family_description,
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

    Two floor arms with exactly equal Spearman are RECORDED, not raised. Two causes
    produce it and they call for opposite responses, so the note names both. One is a
    ``gene_axis`` summary copied into the ``marginal_matched`` directory, which leaves
    two identical ``input_driven`` values carrying no independent signal. The other is
    benign: a cell type that is structurally absent from a region scores as a tie, and a
    per-CT vector carrying a large tie block ranks on a much coarser lattice than an
    untied one, on which two genuinely distinct arms collide often enough for an exact
    match to be unremarkable. The two are told apart by the arms' per-CT score VECTORS,
    which a copy leaves identical and a coarse lattice does not, and that comparison is
    outside this function's inputs. Hence a suspicion for the operator, not a hard stop.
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
            # A family with no floor arms carries no floor block at all, which is the
            # absence of the quantity rather than an unverified one; the observed record
            # above is checked identically either way.
            floor_block = block.get("floor", {})
            for kind, arm in floor_block.items():
                floor = arm["floor_concordance"]
                check_finite(floor.get("spearman"), f"{stem}.floor.{kind}.spearman")
                check_support(floor, f"{stem}.floor.{kind}")
                check_finite(
                    arm.get("input_driven_concordance"),
                    f"{stem}.floor.{kind}.input_driven_concordance",
                )
            arm_rhos = {
                kind: arm["floor_concordance"].get("spearman")
                for kind, arm in floor_block.items()
            }
            kinds = sorted(arm_rhos)
            for i, first in enumerate(kinds):
                for second in kinds[i + 1 :]:
                    if arm_rhos[first] == arm_rhos[second]:
                        suspicious.append(
                            f"{stem}: floor arms {first} and {second} have identical "
                            f"spearman={arm_rhos[first]}. That is what one arm's summary "
                            "copied into the other's directory looks like, and it is "
                            "also what two genuinely distinct arms produce when the "
                            "per-cell-type vectors carry a large tie block (cell types "
                            "structurally absent from the region), which coarsens the "
                            "rank lattice until exact collisions are unremarkable. "
                            "Compare the two arms' per-cell-type score VECTORS before "
                            "concluding a copy: a copy leaves them identical, a coarse "
                            "lattice leaves them different"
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


def roster(root: Path) -> list[str]:
    """Sorted per-subject ``.pt`` stems under ``root``, which IS the donor roster.

    Taken from the substrate rather than from a cohort object on purpose: a roster
    derived from an outcome index would silently restrict it to the donors carrying that
    label, and the donor structure of a region is a property of the region.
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


def build_summary(
    args: argparse.Namespace, spec: TransportSpec
) -> tuple[dict, dict[str, np.ndarray]]:
    """The output payload + the per-comparison permutation draws for the npz."""
    _require_n_perm(args.n_perm)
    _require_no_duplicates("methods", args.methods)
    _require_no_duplicates("regions", args.regions)
    folds_seen: dict[str, list[int]] = {}
    results, null_arrays = build_results(args, spec, folds_seen)
    check_fold_agreement(folds_seen)
    bh_family = attach_bh(results, spec)
    suspicious = verify_results(results, int(args.expected_n_units))
    summary = {
        "methods": list(args.methods),
        "regions": list(args.regions),
        "shuffle_kinds": list(spec.floors),
        "bh_family": bh_family,
        "results": results,
        "suspicious": suspicious,
        **(spec.extra_summary_blocks(args) if spec.extra_summary_blocks else {}),
        "scoring": spec.scoring,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            "expected_n_units": int(args.expected_n_units),
            "expected_folds": [int(f) for f in args.expected_folds],
            "folds_ensembled_observed": dict(sorted(folds_seen.items())),
            # Overwritten by run() with the measured wall time; a direct
            # build_summary() call (tests, notebooks) reports 0.
            "elapsed_min": 0.0,
            "rosmap_root": str(args.rosmap_root),
            "seaad_root": str(args.seaad_root),
            "null_draws": (
                f"{spec.name}_nulls.npz, keyed <method>__<region>, so every "
                "add-one p can be re-derived from its draws"
            ),
            "inputs": {
                method: _input_provenance(args, spec, method)
                for method in args.methods
            },
            # What each method's identity guards were able to establish FROM CONTENT.
            # Recorded because it varies by producer: a method whose ROSMAP artifact
            # carries no stamps is checked only for the ABSENCE of the other cohort's,
            # and a reader auditing this file should not have to infer which guard ran.
            "identity_checks": {
                method: {
                    "cohort_stamp": spec.methods[method].stamps.cohort,
                    "stamp_scope": spec.methods[method].stamps.scope,
                    "input_shuffle_stamped": bool(spec.methods[method].stamps.arm),
                }
                for method in args.methods
            },
        },
    }
    return summary, null_arrays


def _input_provenance(
    args: argparse.Namespace, spec: TransportSpec, method: str
) -> dict:
    """One method's input paths, with the floor entries present only if it has floors.

    ``<region>`` stands in for the region in the SEA-AD paths, which are one template per
    method rather than one path per region.
    """
    block = {
        "rosmap_observed": str(
            summary_path(args.rosmap_root, method, methods=spec.methods)
        ),
    }
    if spec.floors:
        block["rosmap_floor"] = {
            kind: str(
                summary_path(args.rosmap_root, method, kind, methods=spec.methods)
            )
            for kind in spec.floors
        }
    block["seaad_observed"] = str(
        summary_path(args.seaad_root, method, methods=spec.methods, region="<region>")
    )
    if spec.floors:
        block["seaad_floor"] = {
            kind: str(
                summary_path(
                    args.seaad_root, method, kind, methods=spec.methods,
                    region="<region>",
                )
            )
            for kind in spec.floors
        }
    return block


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _require_n_perm(n_perm: int) -> None:
    if int(n_perm) < _MIN_PERM:
        raise ValueError(
            f"n_perm must be >= {_MIN_PERM} for a stable add-one empirical p (P12); "
            f"got {n_perm}."
        )


def build_parser(spec: TransportSpec, description: str) -> argparse.ArgumentParser:
    """The shared CLI, with the roots, the method roster and the defaults from ``spec``."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--rosmap-root", type=Path, default=spec.rosmap_root_default)
    p.add_argument("--seaad-root", type=Path, default=spec.seaad_root_default)
    p.add_argument("--out-dir", type=Path, default=spec.out_default)
    p.add_argument(
        "--regions", nargs="+", default=list(spec.regions), choices=list(spec.regions),
    )
    p.add_argument(
        "--methods", nargs="+", default=list(spec.methods), choices=list(spec.methods),
        help="Attribution methods to score.",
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


def run(args: argparse.Namespace, spec: TransportSpec, logger: logging.Logger) -> int:
    """Score, verify and write one transport family's json + null npz."""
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
    summary, null_arrays = build_summary(args, spec)
    summary["provenance"]["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)

    # Serialise BEFORE either write: a json that cannot be encoded (allow_nan=False
    # rejects a NaN that slipped past verify_results) must not leave a fresh npz beside
    # the PREVIOUS run's json, a mismatched pair nothing in either file would reveal.
    payload = json.dumps(summary, indent=2, allow_nan=False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{spec.name}_nulls.npz", **null_arrays)
    (out_dir / f"{spec.name}.json").write_text(payload)

    logger.info("wrote %s", out_dir / f"{spec.name}.json")
    logger.info(
        "%d comparison(s) in family %s", summary["bh_family"]["size"], spec.bh_family
    )
    for note in summary["suspicious"]:
        logger.warning("SUSPICIOUS: %s", note)
    return 0
