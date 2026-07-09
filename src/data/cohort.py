"""Cohort abstraction for cross-cohort moderation replication.

Separates the cohort-agnostic ESTIMAND
(:func:`src.analysis.cohort_inference.interaction_term_de.fit_interaction_term_de`)
from per-cohort DATA ADAPTERS. ROSMAP is the reference adapter
(:class:`src.data.cohorts.rosmap.RosmapCohort`); SEA-AD, and later PsychAD /
DiverseCohorts, are new adapters that implement the same :class:`Cohort`
Protocol rather than bespoke rewrites.

Design invariant (the load-bearing one): the pseudobulk array and the
outcome/pathology Series are joined by SUBJECT ID, never by position across
two calls. ``pseudobulk()`` returns ``(array, subject_ids, cell_types,
genes)`` with ``array[i]`` the block for ``subject_ids[i]``; ``outcome(name)``
/ ``pathology(name)`` return per-subject Series INDEXED BY subject_id, so a
caller aligns them with ``series.reindex(subject_ids)``. This mirrors ROSMAP's
``run_cohort_inference._load_inputs`` alignment, promoted to an interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class CohortProvenance:
    """Where a cohort's cells and cell-type labels came from.

    Recorded so a downstream comparison is reproducible and so the annotation
    version can be gated (the SEA-AD replication requires ROSMAP and SEA-AD to
    share the same MapMyCells / ``cell_type_mapper`` version + Siletti stats;
    see the P3 provenance gate).

    Parameters
    ----------
    annotation_tool_version
        Version string of the annotation tool that produced the cell-type
        labels (e.g. ``"1.6.1"`` for ``cell_type_mapper``).
    annotation_config
        Identifier for the annotation configuration used (config path or a
        short label), so the exact marker set / stats are traceable.
    data_date
        ISO date (``YYYY-MM-DD``) stamping which data release this cohort is
        built from.
    source_paths
        Mapping of role -> path for the inputs backing this cohort (e.g.
        ``{"pseudobulk": ..., "metadata": ..., "annotation": ...}``).
    taxonomy
        Cell-type taxonomy the labels live in. Defaults to ``"siletti-31"``
        (the 31 Siletti Whole-Human-Brain superclusters used by ROSMAP).
    notes
        Free-text provenance notes (caveats, known gaps).
    """

    annotation_tool_version: str
    annotation_config: str
    data_date: str
    source_paths: dict[str, str]
    taxonomy: str = "siletti-31"
    notes: str = ""


@dataclass(frozen=True)
class ConstructMeta:
    """Measurement metadata for a single outcome or pathology construct.

    Carries the instrument, its units, and an explicit cross-cohort
    comparability caveat so a downstream pool never SILENTLY conflates two
    differently-measured constructs (RADC ``cogn_global`` vs a SEA-AD
    harmonized 4-domain composite; silver-stain ``gpath`` vs IHC AT8 burden).
    The caveat is a required, human-readable string, not an optional
    afterthought: an adapter must state how its construct differs from the
    ROSMAP reference.

    Parameters
    ----------
    instrument
        What was measured and how (e.g. ``"RADC global cognition composite"``,
        ``"harmonized IRT 4-domain z-mean"``, ``"AT8 percent-positive area"``).
    units
        Units of the returned Series (e.g. ``"z"``, ``"composite score"``,
        ``"percent area"``).
    comparability_caveat
        A one-line statement of how this construct compares to the ROSMAP
        reference it mirrors (or ``"reference"`` for ROSMAP itself). Required.
    """

    instrument: str
    units: str
    comparability_caveat: str


@runtime_checkable
class Cohort(Protocol):
    """Structural interface every cohort adapter implements.

    A cohort exposes per-subject cognition outcomes, pathology measures, and
    covariates, plus a ``(n_subj, n_ct, n_gene)`` pseudobulk tensor with its
    axis labels, and provenance + per-construct measurement metadata. Adapters
    need not subclass ``Cohort`` (this is a ``runtime_checkable`` Protocol);
    they only need to provide these members.

    The positional contract: ``pseudobulk()[0][i]`` is the pseudobulk block for
    ``pseudobulk()[1][i]`` (subject id ``i``). ``outcome``/``pathology`` return
    Series indexed by subject id; align to the pseudobulk rows with
    ``.reindex(subject_ids)``, never by a positional zip of two calls.
    """

    def outcome(self, name: str) -> pd.Series:
        """Per-subject cognition outcome ``name``, indexed by subject id."""
        ...

    def pathology(self, name: str) -> pd.Series:
        """Per-subject pathology measure ``name``, indexed by subject id."""
        ...

    def covariates(self) -> pd.DataFrame:
        """Per-subject covariate table, indexed by subject id."""
        ...

    def pseudobulk(self) -> tuple[NDArray, list[str], list[str], list[str]]:
        """Return ``(array, subject_ids, cell_types, genes)``.

        ``array`` has shape ``(n_subj, n_ct, n_gene)``; ``array[i]`` is the
        per-(CT, gene) pseudobulk for ``subject_ids[i]``. ``cell_types`` labels
        axis 1, ``genes`` labels axis 2.
        """
        ...

    def outcome_meta(self, name: str) -> ConstructMeta:
        """Measurement metadata for outcome ``name`` (construct caveat)."""
        ...

    def pathology_meta(self, name: str) -> ConstructMeta:
        """Measurement metadata for pathology ``name`` (construct caveat)."""
        ...

    @property
    def cell_types(self) -> list[str]:
        """Cell-type order labelling axis 1 of the pseudobulk array."""
        ...

    @property
    def genes(self) -> list[str]:
        """Gene order labelling axis 2 of the pseudobulk array."""
        ...

    @property
    def provenance(self) -> CohortProvenance:
        """Data + annotation provenance for this cohort."""
        ...


__all__ = ["Cohort", "CohortProvenance", "ConstructMeta"]
