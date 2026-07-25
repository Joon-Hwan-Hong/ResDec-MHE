"""The shared ARTIFACT SCHEMA for the whole-model ROSMAP-vs-SEA-AD transport work.

Three things every one of those drivers needs and had been restating independently:
the SEA-AD region roster they score against ROSMAP, the error raised when a REQUIRED
input file is present but cannot be turned into scores, and the run-provenance stamps
a producer writes into its summary json so a consumer can tell one arm from another.

``SEAAD_REGIONS`` order is the one already deployed by the Task-2.7 transport driver,
kept rather than alphabetised because it is written into committed output (region
matrices are emitted in this order) and reordering it would silently permute the rows
and columns of an existing artifact.

Provenance lives here rather than beside the fold-ensemble reduction because the two
are different concerns: ``fold_ensemble`` collapses per-fold rows, this module says
what an artifact IS. Kept free of numpy, torch and captum, so the CPU-only consumer
driver can import the schema without paying for a producer's dependencies.
"""
from __future__ import annotations

__all__ = [
    "INPUT_SHUFFLE_NONE",
    "SEAAD_REGIONS",
    "CorruptInputError",
    "stamp_provenance",
]

SEAAD_REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")

# Value of the ``input_shuffle`` stamp for an OBSERVED (unshuffled) arm. The producers
# stamp this key on every run, so introducing a floor arm changes a VALUE rather than
# adding a key. A key that only appears on some runs forces every consumer guard to
# stay lenient in the meantime, and lenient guards do not get tightened.
INPUT_SHUFFLE_NONE = "none"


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


def stamp_provenance(
    summary: dict,
    *,
    cohort: str,
    region: str | None,
    smoke: bool,
    estimand: str,
    input_shuffle: str = INPUT_SHUFFLE_NONE,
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
    consumer's arm-identity guard can be strict from the start.
    """
    summary["cohort"] = cohort
    summary["region"] = region if cohort == "seaad" else None
    summary["input_shuffle"] = input_shuffle
    summary["shuffle_seed_rule"] = shuffle_seed_rule
    summary["smoke"] = smoke
    summary["estimand"] = estimand
