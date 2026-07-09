"""Per-cohort adapters implementing the :class:`src.data.cohort.Cohort` Protocol.

Each module here (``rosmap``, later ``seaad`` / ``psychad`` / ...) wraps one
cohort's data behind the common Cohort interface so the cohort-agnostic
estimand (``interaction_term_de``) and pooling code stay cohort-blind. Import
the specific adapter (``from src.data.cohorts.rosmap import RosmapCohort``)
rather than eagerly pulling every adapter's dependencies through this package.
"""
