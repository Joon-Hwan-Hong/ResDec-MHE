"""The shared ARTIFACT SCHEMA for the whole-model ROSMAP-vs-SEA-AD transport work.

Three things every one of those drivers needs: the SEA-AD region roster they score
against ROSMAP, the error raised when a REQUIRED input file is present but cannot be
turned into scores, and the run-provenance stamps a producer writes into its summary
json so a consumer can tell one arm from another.

``SEAAD_REGIONS`` order is deliberate rather than alphabetical: it is written into
committed output (region matrices are emitted in this order), so reordering it
silently permutes the rows and columns of an existing artifact.

Provenance lives here rather than beside the fold-ensemble reduction because the two
are different concerns: ``fold_ensemble`` collapses per-fold rows, this module says
what an artifact IS. Kept free of numpy, torch and captum, so the CPU-only consumer
driver can import the schema without paying for a producer's dependencies.

Three further symbols live here for a structural reason rather than a topical one: the
arm-directory naming convention (:func:`shuffle_arm_dir_name`), the seed-rule stamp text
(``SHUFFLE_SEED_RULE``) and the deployed-tree write guard
(:func:`refuse_canonical_interpretability_write`) are each needed by BOTH the attribution
producers under ``scripts/`` and the consumer that reads their output, and neither side
may import the other (``src/`` never imports ``scripts/``; the CPU-only consumer never
imports a producer, which pulls torch and captum at module scope). This module is
therefore the only legal shared home.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

__all__ = [
    "CANONICAL_INTERPRETABILITY_DIR",
    "CANONICAL_INTERPRETABILITY_PARTS",
    "DEPLOYED_ATTRIBUTION_DIRS",
    "INPUT_SHUFFLE_NONE",
    "SEAAD_REGIONS",
    "SHUFFLE_SEED_RULE",
    "CorruptInputError",
    "is_canonical_interpretability_child",
    "refuse_canonical_interpretability_write",
    "refuse_existing_outputs",
    "shuffle_arm_dir_name",
    "stamp_provenance",
]

SEAAD_REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")

# Value of the ``input_shuffle`` stamp for an OBSERVED (unshuffled) arm. The producers
# stamp this key on every run, so introducing a floor arm changes a VALUE rather than
# adding a key. A key that only appears on some runs forces every consumer guard to
# stay lenient in the meantime, and lenient guards do not get tightened.
INPUT_SHUFFLE_NONE = "none"

# The ``shuffle_seed_rule`` stamp, describing the P-floor seeding a structural-floor
# shuffle actually uses. THREE production writers stamp it (both
# gradient producers via ``shuffle_stamps``, and ``run_structural_floor``), and a fourth
# writer, ``run_donor_attention``, carries a DIVERGENT variant that describes its own
# query-shuffle plus a negative-control permutation. That variant is stamped into
# committed artifacts, so it is deliberately left alone rather than folded in here:
# rewriting it would invalidate output already on disk.
SHUFFLE_SEED_RULE = "np.random.default_rng(fold_index) per shuffle (P-floor)"

# The DEPLOYED v8 attribution tree. Its two directories hold the 306 MB per-subject
# npzs and the summaries that 20+ committed
# scripts read, including ``run_fidelity_anchor`` (the G1 gate itself), the two
# supplementary-table builders, the S3 interpretability panel and the consensus builder.
# Overwriting it destroys the G1 reference and silently changes the inputs of analyses
# already published from it.
CANONICAL_INTERPRETABILITY_PARTS = ("outputs", "canonical", "interpretability")
CANONICAL_INTERPRETABILITY_DIR = "/".join(CANONICAL_INTERPRETABILITY_PARTS)
DEPLOYED_ATTRIBUTION_DIRS = tuple(
    f"{CANONICAL_INTERPRETABILITY_DIR}/{name}"
    for name in ("captum_ig", "captum_robustness")
)


class CorruptInputError(RuntimeError):
    """A required input file exists but could not be read as the payload it must be.

    What BOTH users raise it for, and all this class promises: a partial write
    (unparseable json), and a payload that does not carry the schema its consumer
    requires.

    A path-vs-content IDENTITY mismatch (a copied, symlinked or mis-pathed input) is
    each driver's OWN check, and the class it raises differs between the two on purpose.
    ``run_transport_concordance.py:183`` raises a plain ``ValueError`` and must keep
    doing so: that driver CATCHES ``CorruptInputError`` and continues past it, so
    reclassifying its identity raise here would turn a hard crash into a soft skip, and
    its gate would not notice because ``verify_g2`` is told the roster that was
    REQUESTED rather than the roster actually scored. Whatever class a driver picks, an
    identity mismatch must stay FATAL for that driver.
    """


def shuffle_arm_dir_name(name: str, kind: str) -> str:
    """Directory name of one structural-floor arm.

    A shuffle arm is a SIBLING directory suffixed ``_shuffle_<kind>``, never a nested
    subdirectory and never a filename suffix. Returns the NAME only, so the producer
    (which resolves it against ``out_dir.parent``) and the consumer (which resolves it
    against a cohort/region root) share the convention without sharing a base path.
    """
    return f"{name}_shuffle_{kind}"


def is_canonical_interpretability_child(out_dir: Path | str) -> bool:
    """True when ``out_dir`` is a DIRECT CHILD of ``outputs/canonical/interpretability``.

    One rule covers both hazards the producers face. The two deployed directories are
    direct children; a shuffle arm derived from a deployed ``--out-dir``
    (``captum_ig_shuffle_gene_axis``) would be one too, and would land beside the
    artifacts it must not go near. The gradient-trio pilot's own root sits three levels
    deeper (``.../interpretability/whole_model/gradient_trio/rosmap/captum_ig``) and the
    G1 anchor's root two levels deeper
    (``.../interpretability/_fidelity_anchor/captum_ig``), so neither is affected.

    Resolved before the comparison because both producers default ``--out-dir`` to a
    RELATIVE path and are run from the repo root, so a predicate that only understood
    absolute paths would never fire on the invocation that matters.
    """
    return (
        Path(out_dir).resolve().parent.parts[-3:] == CANONICAL_INTERPRETABILITY_PARTS
    )


def refuse_canonical_interpretability_write(
    out_dir: Path | str, *, allow_canonical_overwrite: bool,
) -> None:
    """Refuse a write into the deployed attribution tree unless it was asked for.

    Checked on the FINAL write directory, after the ``_shuffle_<kind>`` derivation, so
    an arm cannot slip past a check made on the un-derived ``--out-dir``.

    The escape hatch exists because deliberately regenerating the canonical artifacts is
    a legitimate operation. It just must be intentional: the hazard is a missing
    ``--out-dir`` on one of the 99 pilot invocations, which silently lands on the
    published npz rather than failing.

    Raises
    ------
    ValueError
        Naming the offending path and the flag that permits it.
    """
    if allow_canonical_overwrite or not is_canonical_interpretability_child(out_dir):
        return
    raise ValueError(
        f"refusing to write attribution output into {out_dir}: it is a direct child of "
        f"{CANONICAL_INTERPRETABILITY_DIR}/, the DEPLOYED v8 attribution tree "
        f"({', '.join(DEPLOYED_ATTRIBUTION_DIRS)}) that run_fidelity_anchor, the "
        "supplementary-table builders and the consensus figure all read. Pass an "
        "--out-dir under your own run's root instead, or pass "
        "--allow-canonical-overwrite to regenerate the canonical artifacts on purpose."
    )


def refuse_existing_outputs(
    out_dir: Path | str, filenames: Iterable[str], *, allow_overwrite: bool,
) -> None:
    """Refuse to clobber this producer's own artifacts in ``out_dir``.

    A retry writes to a NEW suffixed directory. Without this, a re-run of a partially
    failed arm silently replaces whatever the previous attempt
    left behind, and a consumer that already read the old file has no way to tell.

    Raises
    ------
    FileExistsError
        Naming every offending path, since a run whose npz and summary both exist should
        not have to be re-run once per file to discover that.
    """
    if allow_overwrite:
        return
    root = Path(out_dir)
    existing = [str(root / name) for name in filenames if (root / name).exists()]
    if not existing:
        return
    raise FileExistsError(
        f"refusing to overwrite existing attribution output in {root}: "
        f"{', '.join(existing)}. A retry must write to a NEW suffixed directory so a "
        "rerun cannot silently replace an artifact a consumer has already read. Pass "
        "--allow-overwrite to replace it on purpose."
    )


def stamp_provenance(
    summary: dict,
    *,
    cohort: str,
    region: str | None,
    smoke: bool,
    estimand: str,
    input_shuffle: str,
    shuffle_seed_rule: str | None = None,
) -> None:
    """Record IN PLACE which run produced a summary, on EITHER cohort.

    Written flat rather than as a nested provenance block, matching the existing
    ``_no_gene_names`` convention.

    Unlike the fold-ensemble stamps (``fold_ensemble.stamp_fold_ensemble``) this is
    cohort-symmetric: a consumer must be able to identify the arm a summary came from
    without first knowing its cohort, and the seaad-only keys cannot serve that
    purpose precisely because their absence is what identifies ROSMAP.

    ``region`` is forced to ``None`` off the seaad path. Both gradient producers
    accept ``--region`` unconditionally and document it as ignored on rosmap, so
    normalising here keeps a stray flag from stamping a region onto a ROSMAP artifact
    that has no region.

    ``estimand`` is the primary one on ROSMAP too. There is no fold collapse there, so
    the per-cell-type score reads ``|attr|`` of one out-of-fold row, which is the
    one-fold case of mean-then-abs rather than a different estimand.

    ``input_shuffle`` and ``shuffle_seed_rule`` describe the structural-floor arm. They
    are stamped on every run, with ``"none"`` / ``None`` on an observed arm, so a
    consumer's arm-identity guard can be strict.

    ``input_shuffle`` is REQUIRED, deliberately, while every other floor-related default
    in this package is permissive. It is an ARM IDENTITY: a producer that omitted it
    would stamp its floor summary ``"none"``, and every downstream arm guard would then
    agree that a shuffled attribution is the observed one. A missing arm must be a
    ``TypeError`` at the call site, not a plausible artifact. ``shuffle_seed_rule`` keeps
    its default because it is DERIVED from the arm rather than chosen (see the producers'
    ``shuffle_stamps``), and an observed arm has no draw to describe.
    """
    summary["cohort"] = cohort
    summary["region"] = region if cohort == "seaad" else None
    summary["input_shuffle"] = input_shuffle
    summary["shuffle_seed_rule"] = shuffle_seed_rule
    summary["smoke"] = smoke
    summary["estimand"] = estimand
