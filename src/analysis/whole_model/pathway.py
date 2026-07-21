"""Pathway (GSEA) layer over the per-gene attribution (whole-model Task 2.4, P2).

P2 makes PATHWAY the primary reported unit, with the per-gene layer (``per_gene.py``)
feeding it. This module is a THIN WRAPPER around the already-deployed GSEA recipe in
``scripts/resdec_mhe/interpretability/gsea_from_captum.py``: the Enrichr
over-representation call (:func:`run_enrichr_for_gene_list`) and the AD-GWAS
hypergeometric (:func:`compute_ad_gwas_overlap` against the curated Bellenguez-2022 +
Wightman-2021 :data:`AD_GWAS_GENES`) are IMPORTED, never reimplemented, so the per-gene
layer and the Captum-IG layer are scored by the identical statistic.

RANKING RULE. The per-gene importance vector produced by Task 2.3 is already the mean of
``|Delta_g|`` over subjects, i.e. the same statistic the Captum layer's ``global`` scope
ranks on (``build_gene_list_from_npz``, mean of ``|attr|`` over subjects). So the queried
gene list is simply the top-K genes by DESCENDING per-gene importance, mapped through the
HVG panel order (:func:`top_k_gene_list`). The per-gene layer has NO cell-type axis, so
only the global scope exists here (there is no per-cell-type gene list to build).

BACKGROUND. The enrichment background is the FULL HVG panel the model actually saw, not
the global Enrichr background. Supplying ``background`` makes gseapy switch to its LOCAL
hypergeometric over-representation path; that is deliberate (see the ``background``
docstring in ``gsea_from_captum.run_enrichr_for_gene_list``) and is preserved here.

FAILURE VISIBILITY. ``run_enrichr_for_gene_list`` swallows every exception into an EMPTY
frame, so a network/HTTP failure is shaped exactly like a genuine "no enriched terms"
result. :func:`pathway_enrichment` therefore reports ``n_terms_total`` (the PRE-truncation
filtered row count) per database so the caller can distinguish the two; the driver halts
when every call across every target returns zero.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from scripts.resdec_mhe.interpretability.gsea_from_captum import (
    AD_GWAS_GENES,
    compute_ad_gwas_overlap,
    run_enrichr_for_gene_list,
)

# Pinned parameters, identical to the ``gsea_from_captum`` CLI defaults so the per-gene
# pathway layer is scored exactly like the deployed Captum-IG pathway layer.
DEFAULT_DATABASES = [
    "MSigDB_Hallmark_2020",
    "Reactome_2022",
    "KEGG_2021_Human",
]
DEFAULT_TOP_K_GLOBAL = 200
DEFAULT_MIN_OVERLAP = 3
DEFAULT_TOP_TERMS_PER_DB = 10


def top_k_gene_list(
    importance: np.ndarray, gene_names: Sequence[str], top_k: int
) -> list[str]:
    """Top-``top_k`` HUGO symbols by DESCENDING per-gene importance.

    ``importance`` is the ``[n_genes]`` vector from the Task-2.3 per-gene layer (mean over
    subjects of ``|Delta_g|``), positionally aligned with ``gene_names`` (the HVG panel
    order in ``gene_names.npy``).

    Tie-breaking is DETERMINISTIC: the descending order comes from a STABLE argsort of the
    negated importance, so genes with equal importance keep their panel (index) order. This
    is the same rule ``gsea_from_captum.build_gene_list_from_npz`` uses.

    ``top_k`` is clipped to the number of genes available.

    Raises:
        ValueError: ``importance`` is not 1-D, its length differs from ``gene_names``, or
            it contains a non-finite value (NaN/Inf would make the ranking meaningless
            rather than merely unlucky, so it must STOP the run).
    """
    imp = np.asarray(importance, dtype=np.float64)
    if imp.ndim != 1:
        raise ValueError(f"importance must be 1-D [n_genes]; got shape {imp.shape}")
    if imp.shape[0] != len(gene_names):
        raise ValueError(
            f"importance has {imp.shape[0]} entries but gene_names has "
            f"{len(gene_names)} entries; the per-gene vector must be positionally "
            "aligned with the HVG panel"
        )
    if not np.all(np.isfinite(imp)):
        n_bad = int((~np.isfinite(imp)).sum())
        raise ValueError(
            f"importance contains {n_bad} non-finite value(s); the gene ranking must be "
            "computed on a finite importance vector"
        )
    k = min(int(top_k), imp.shape[0])
    order = np.argsort(-imp, kind="stable")[:k]
    return [str(gene_names[i]) for i in order]


def _jsonable(value):
    """Coerce numpy scalars to plain Python so the returned dict survives ``json.dumps``."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _records(df: pd.DataFrame, top_terms_per_db: int) -> list[dict]:
    """Top-N term records, JSON-safe.

    Two coercions, both presentation-only (no statistic is touched):
      * pandas nulls (``NaN`` / ``pd.NA`` / ``NaT``, which gseapy can emit in
        ``odds_ratio`` / ``combined_score``) become ``None``, so a numeric field never
        serialises as the STRING ``"<NA>"`` through ``json.dumps(default=str)``;
      * numpy scalars become Python scalars.
    The null mask is taken on the TRUNCATED frame so it is index-aligned with it.
    """
    head = df.head(int(top_terms_per_db))
    nulled = head.astype(object).where(head.notna(), None)
    return [
        {k: _jsonable(v) for k, v in record.items()}
        for record in nulled.to_dict(orient="records")
    ]


def pathway_enrichment(
    gene_list: Sequence[str],
    background: Sequence[str],
    databases: Iterable[str],
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    top_terms_per_db: int = DEFAULT_TOP_TERMS_PER_DB,
    gwas_genes: Iterable[str] | None = None,
    on_frame: Callable[[str, pd.DataFrame], None] | None = None,
) -> dict:
    """Run the pinned GSEA recipe for ONE gene list: Enrichr per database + AD-GWAS overlap.

    Calls :func:`run_enrichr_for_gene_list` once per database with the HVG ``background``
    (the local-hypergeometric path) and the pinned ``min_overlap``, then keeps the
    ``top_terms_per_db`` most significant terms. The imported runner already returns its
    frame sorted ASCENDING by ``adjusted_p_value``, so ``head`` is the top-N by adjusted p
    (identical to ``gsea_from_captum.main``). The AD-GWAS hypergeometric always runs (it
    needs no network), so passing an empty ``databases`` yields an AD-GWAS-only result.

    Args:
        gene_list: The ranked top-K symbols to query.
        background: The full HVG panel (the universe the model saw). Used BOTH as the
            Enrichr background (gseapy needs the LIST form) and, as a frozenset, as the
            AD-GWAS hypergeometric universe (the reference's documented caller contract:
            pass the universe already in set form so the overlap does not rebuild it).
        databases: Enrichr library names. Empty = skip the network entirely.
        min_overlap: Minimum gene overlap for a term to be reported.
        top_terms_per_db: Number of terms kept per database in the returned records.
        gwas_genes: Reference GWAS set; defaults to the curated :data:`AD_GWAS_GENES`.
        on_frame: Optional sink called as ``on_frame(database, df)`` with the FULL
            post-``min_overlap`` frame BEFORE truncation, so the caller can persist the
            complete term table (the reference writes one CSV per (list, database)).
            Enrichr libraries are versioned server-side, so a discarded 11th-ranked term
            and the total term count are not recoverable on a later rerun.

    Returns:
        A JSON-serialisable dict ``{"enrichment": {db: [term records]}, "n_terms_total":
        {db: int}, "ad_gwas_overlap": {...}}``. ``n_terms_total`` is the PRE-truncation
        filtered row count, which is what distinguishes a genuine null result from the
        empty frame ``run_enrichr_for_gene_list`` returns when a network call fails.
    """
    reference = AD_GWAS_GENES if gwas_genes is None else gwas_genes
    # gseapy needs the LIST form for its ``background=`` argument; the AD-GWAS overlap
    # wants the already-set form (gsea_from_captum's documented caller contract).
    background_list = list(background)
    universe = frozenset(background_list)

    enrichment: dict[str, list[dict]] = {}
    n_terms_total: dict[str, int] = {}
    for database in databases:
        df = run_enrichr_for_gene_list(
            gene_list=list(gene_list),
            database=database,
            background=background_list,
            min_overlap=min_overlap,
        )
        n_terms_total[database] = int(len(df))
        if on_frame is not None:
            on_frame(database, df)
        enrichment[database] = _records(df, top_terms_per_db)

    overlap = compute_ad_gwas_overlap(
        gene_list=list(gene_list), universe=universe, gwas_genes=reference
    )
    return {
        "enrichment": enrichment,
        "n_terms_total": n_terms_total,
        "ad_gwas_overlap": {k: _jsonable(v) for k, v in overlap.items()},
    }


__all__ = [
    "AD_GWAS_GENES",
    "DEFAULT_DATABASES",
    "DEFAULT_MIN_OVERLAP",
    "DEFAULT_TOP_K_GLOBAL",
    "DEFAULT_TOP_TERMS_PER_DB",
    "compute_ad_gwas_overlap",
    "pathway_enrichment",
    "run_enrichr_for_gene_list",
    "top_k_gene_list",
]
