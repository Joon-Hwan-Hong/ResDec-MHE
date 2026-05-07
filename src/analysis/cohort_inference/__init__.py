"""Cohort-level statistical inference helpers for the resilience operationalization rework.

These methods operate on the continuous all-516 cohort with raw cogn + pathology +
per-(subject, CT, gene) pseudobulk; no subject-binning required. Each module
exports a top-level ``fit_<method>`` function returning a DataFrame with at
least cell_type, gene, p, q_storey, q_per_ct_bh columns.

See ``README.md`` in this directory for the extension contract.
"""
