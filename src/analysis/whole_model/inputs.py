"""Shared input contracts for the whole-model ROSMAP-vs-SEA-AD transport drivers.

Two things every one of those drivers needs and had been restating independently: the
SEA-AD region roster they score against ROSMAP, and the error raised when a REQUIRED
input file is present but cannot be turned into scores.

``SEAAD_REGIONS`` order is the one already deployed by the Task-2.7 transport driver,
kept rather than alphabetised because it is written into committed output (region
matrices are emitted in this order) and reordering it would silently permute the rows
and columns of an existing artifact.
"""
from __future__ import annotations

__all__ = ["SEAAD_REGIONS", "CorruptInputError"]

SEAAD_REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")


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
