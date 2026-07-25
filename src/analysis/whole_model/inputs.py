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

    Covers a partial write (unparseable json), a payload that does not carry the schema
    its consumer requires, and a file whose CONTENT identifies it as something other
    than what its path claims (a copied or mis-pathed input). All three are raised
    rather than skipped: an input silently dropped from a floor-subtracted comparison
    turns a corrected number back into an uncorrected one without saying so.
    """
