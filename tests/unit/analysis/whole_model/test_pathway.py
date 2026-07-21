"""Tests for the per-gene pathway (GSEA) layer ``whole_model/pathway.py`` (Task 2.4, P2).

The module is a THIN WRAPPER: the enrichment statistic and the AD-GWAS hypergeometric come
from ``scripts/resdec_mhe/interpretability/gsea_from_captum.py`` (imported, never
reimplemented). These tests pin the wrapper contract, not the enrichment maths (which is
covered by ``tests/unit/analysis/test_gsea_from_captum.py``):

  * the ranking rule (descending per-gene importance, deterministic ties -> gene order),
  * the validation guards (length mismatch, non-finite importance),
  * the per-database loop + ``top_terms_per_db`` truncation,
  * the PRE-truncation ``n_terms_total`` that distinguishes a swallowed network failure
    from a genuine null result,
  * the full-frame ``on_frame`` sink used to persist the complete term table,
  * the AD-GWAS overlap block being present and finite.

Every test is network-free: the Enrichr call is monkeypatched at the module seam, which
exercises the REAL default wiring rather than a parallel injection parameter.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.resdec_mhe.interpretability.gsea_from_captum import (
    AD_GWAS_GENES,
    compute_ad_gwas_overlap,
    run_enrichr_for_gene_list,
)
from src.analysis.whole_model import pathway as mod


_GENES = ["G0", "G1", "G2", "G3", "G4", "APOE", "BIN1", "CLU"]


def _fake_enrichr_frame(database: str, n_terms: int) -> pd.DataFrame:
    """A frame shaped like ``run_enrichr_for_gene_list``'s return (sorted by adjusted p)."""
    return pd.DataFrame(
        {
            "term": [f"{database}_term{i}" for i in range(n_terms)],
            "overlap": [str(5 - i % 3) for i in range(n_terms)],
            "p_value": [0.001 * (i + 1) for i in range(n_terms)],
            "adjusted_p_value": [0.01 * (i + 1) for i in range(n_terms)],
            "odds_ratio": [3.0 - 0.1 * i for i in range(n_terms)],
            "combined_score": [20.0 - i for i in range(n_terms)],
            "genes": ["APOE;BIN1;CLU" for _ in range(n_terms)],
            "database": [database] * n_terms,
        }
    )


def _install_fake_enrichr(monkeypatch, fn):
    """Replace the REAL Enrichr runner at the module seam (no network, real wiring)."""
    monkeypatch.setattr(mod, "run_enrichr_for_gene_list", fn)


# --------------------------------------------------------------------------- #
# top_k_gene_list: the ranking rule
# --------------------------------------------------------------------------- #
def test_top_k_gene_list_descending_by_importance():
    importance = np.array([0.1, 0.9, 0.3, 0.7, 0.0, 0.5, 0.2, 0.4])
    got = mod.top_k_gene_list(importance, _GENES, top_k=3)
    assert got == ["G1", "G3", "APOE"]
    assert len(got) == 3


def test_top_k_gene_list_ties_broken_by_gene_order_deterministically():
    # All-equal importance -> the stable descending argsort preserves gene_names order.
    importance = np.ones(len(_GENES))
    got = mod.top_k_gene_list(importance, _GENES, top_k=4)
    assert got == _GENES[:4]
    # Repeat calls are identical (no RNG, no unstable sort).
    assert got == mod.top_k_gene_list(importance, _GENES, top_k=4)


def test_top_k_gene_list_partial_ties_keep_index_order_within_a_tie():
    importance = np.array([0.5, 0.9, 0.5, 0.9, 0.1, 0.1, 0.1, 0.1])
    got = mod.top_k_gene_list(importance, _GENES, top_k=4)
    assert got == ["G1", "G3", "G0", "G2"]


def test_top_k_gene_list_clips_to_available_genes():
    importance = np.arange(len(_GENES), dtype=float)
    got = mod.top_k_gene_list(importance, _GENES, top_k=999)
    assert len(got) == len(_GENES)


def test_top_k_gene_list_length_mismatch_raises():
    with pytest.raises(ValueError, match="gene_names"):
        mod.top_k_gene_list(np.zeros(3), _GENES, top_k=2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_top_k_gene_list_non_finite_raises(bad):
    importance = np.ones(len(_GENES))
    importance[2] = bad
    with pytest.raises(ValueError, match="finite"):
        mod.top_k_gene_list(importance, _GENES, top_k=3)


def test_top_k_gene_list_rejects_non_1d():
    with pytest.raises(ValueError, match="1-D"):
        mod.top_k_gene_list(np.ones((2, 4)), _GENES, top_k=2)


# --------------------------------------------------------------------------- #
# pathway_enrichment: the per-database loop + truncation + AD-GWAS block
# --------------------------------------------------------------------------- #
def test_pathway_enrichment_runs_every_database_and_truncates(monkeypatch):
    calls: list[dict] = []

    def _fake(gene_list, database, background=None, min_overlap=3):
        calls.append(
            {
                "n_genes": len(gene_list),
                "database": database,
                "background": None if background is None else len(background),
                "background_is_list": isinstance(background, list),
                "min_overlap": min_overlap,
            }
        )
        return _fake_enrichr_frame(database, n_terms=25)

    _install_fake_enrichr(monkeypatch, _fake)
    dbs = ["MSigDB_Hallmark_2020", "Reactome_2022"]
    out = mod.pathway_enrichment(
        gene_list=["APOE", "BIN1", "CLU"],
        background=_GENES,
        databases=dbs,
        min_overlap=3,
        top_terms_per_db=10,
    )

    # One call per database, each with the HVG background and the pinned min_overlap.
    assert [c["database"] for c in calls] == dbs
    assert all(c["background"] == len(_GENES) for c in calls)
    # gseapy needs the LIST form for background (a frozenset would not do)
    assert all(c["background_is_list"] for c in calls)
    assert all(c["min_overlap"] == 3 for c in calls)

    assert set(out["enrichment"]) == set(dbs)
    for db in dbs:
        terms = out["enrichment"][db]
        assert len(terms) == 10  # truncated from 25
        adj = [t["adjusted_p_value"] for t in terms]
        assert adj == sorted(adj)  # kept in ascending adjusted-p order
        # the 10 KEPT terms are the 10 smallest adjusted p, not an arbitrary slice
        assert adj[-1] == pytest.approx(0.10)
        # the PRE-truncation count survives, so 10 reported terms is not read as 10 total
        assert out["n_terms_total"][db] == 25


def test_pathway_enrichment_keeps_all_terms_when_fewer_than_top_n(monkeypatch):
    _install_fake_enrichr(
        monkeypatch,
        lambda gene_list, database, background=None, min_overlap=3: _fake_enrichr_frame(
            database, n_terms=4
        ),
    )
    out = mod.pathway_enrichment(
        gene_list=["APOE"],
        background=_GENES,
        databases=["KEGG_2021_Human"],
        min_overlap=3,
        top_terms_per_db=10,
    )
    assert len(out["enrichment"]["KEGG_2021_Human"]) == 4
    assert out["n_terms_total"]["KEGG_2021_Human"] == 4


def test_pathway_enrichment_reports_zero_terms_total_on_an_empty_frame(monkeypatch):
    """A swallowed Enrichr failure returns an EMPTY frame; n_terms_total makes it visible."""
    _install_fake_enrichr(
        monkeypatch,
        lambda gene_list, database, background=None, min_overlap=3: _fake_enrichr_frame(
            database, n_terms=0
        ),
    )
    out = mod.pathway_enrichment(
        gene_list=["APOE"],
        background=_GENES,
        databases=["Reactome_2022"],
        min_overlap=3,
        top_terms_per_db=10,
    )
    assert out["enrichment"]["Reactome_2022"] == []
    assert out["n_terms_total"]["Reactome_2022"] == 0


def test_pathway_enrichment_on_frame_receives_the_full_untruncated_frame(monkeypatch):
    seen: list[tuple[str, int]] = []
    _install_fake_enrichr(
        monkeypatch,
        lambda gene_list, database, background=None, min_overlap=3: _fake_enrichr_frame(
            database, n_terms=17
        ),
    )
    out = mod.pathway_enrichment(
        gene_list=["APOE"],
        background=_GENES,
        databases=["Reactome_2022", "KEGG_2021_Human"],
        min_overlap=3,
        top_terms_per_db=5,
        on_frame=lambda db, df: seen.append((db, len(df))),
    )
    # the sink sees all 17 rows per database; only the JSON records are truncated to 5
    assert seen == [("Reactome_2022", 17), ("KEGG_2021_Human", 17)]
    assert len(out["enrichment"]["Reactome_2022"]) == 5


def test_pathway_enrichment_ad_gwas_overlap_present_and_finite(monkeypatch):
    _install_fake_enrichr(
        monkeypatch,
        lambda gene_list, database, background=None, min_overlap=3: _fake_enrichr_frame(
            database, n_terms=2
        ),
    )
    out = mod.pathway_enrichment(
        gene_list=["APOE", "BIN1", "G0"],
        background=_GENES,
        databases=["Reactome_2022"],
        min_overlap=3,
        top_terms_per_db=10,
    )
    ov = out["ad_gwas_overlap"]
    assert ov["n_overlap"] == 2  # APOE + BIN1 are in the curated AD-GWAS reference
    assert sorted(ov["overlap_genes"]) == ["APOE", "BIN1"]
    assert np.isfinite(ov["p_hypergeometric"])
    assert 0.0 <= ov["p_hypergeometric"] <= 1.0
    assert ov["universe_size"] == len(_GENES)
    assert ov["n_gwas_in_universe"] == len(AD_GWAS_GENES & set(_GENES))
    assert ov["sample_size"] == 3


def test_pathway_enrichment_empty_databases_yields_gwas_only(monkeypatch):
    _install_fake_enrichr(
        monkeypatch,
        lambda *a, **k: pytest.fail("enrichr must not run with no databases"),
    )
    out = mod.pathway_enrichment(
        gene_list=["APOE"],
        background=_GENES,
        databases=[],
        min_overlap=3,
        top_terms_per_db=10,
    )
    assert out["enrichment"] == {}
    assert out["n_terms_total"] == {}
    assert out["ad_gwas_overlap"]["n_overlap"] == 1


def test_pathway_enrichment_output_is_json_serialisable(monkeypatch):
    _install_fake_enrichr(
        monkeypatch,
        lambda gene_list, database, background=None, min_overlap=3: _fake_enrichr_frame(
            database, n_terms=3
        ),
    )
    out = mod.pathway_enrichment(
        gene_list=["APOE", "CLU"],
        background=_GENES,
        databases=["Reactome_2022"],
        min_overlap=3,
        top_terms_per_db=10,
    )
    json.dumps(out)  # must not raise on numpy scalars


def test_pathway_enrichment_pandas_nulls_round_trip_as_none(monkeypatch):
    """gseapy can emit NaN/pd.NA in odds_ratio; json.dumps(default=str) would otherwise
    turn a numeric field into the STRING '<NA>'."""
    def _fake(gene_list, database, background=None, min_overlap=3):
        df = _fake_enrichr_frame(database, n_terms=3)
        df.loc[0, "odds_ratio"] = np.nan
        df["combined_score"] = pd.array([pd.NA, 1.0, 2.0], dtype="Float64")
        return df

    _install_fake_enrichr(monkeypatch, _fake)
    out = mod.pathway_enrichment(
        gene_list=["APOE"],
        background=_GENES,
        databases=["Reactome_2022"],
        min_overlap=3,
        top_terms_per_db=10,
    )
    terms = out["enrichment"]["Reactome_2022"]
    assert terms[0]["odds_ratio"] is None
    assert terms[0]["combined_score"] is None
    assert terms[1]["combined_score"] == pytest.approx(1.0)
    # and it survives the driver's json.dumps(default=str) without becoming "<NA>"
    assert '"<NA>"' not in json.dumps(out, default=str)
    assert "nan" not in json.dumps(out, default=str).lower()


def test_ad_gwas_universe_is_passed_in_already_set_form(monkeypatch):
    """gsea_from_captum's documented caller contract: pass the universe as a set/frozenset
    so the overlap does not rebuild it per call."""
    seen: list = []

    def _spy(gene_list, universe, gwas_genes):
        seen.append(universe)
        return compute_ad_gwas_overlap(
            gene_list=gene_list, universe=universe, gwas_genes=gwas_genes
        )

    monkeypatch.setattr(mod, "compute_ad_gwas_overlap", _spy)
    mod.pathway_enrichment(
        gene_list=["APOE"], background=_GENES, databases=[],
        min_overlap=3, top_terms_per_db=10,
    )
    assert len(seen) == 1
    assert isinstance(seen[0], frozenset)
    assert seen[0] == frozenset(_GENES)


def test_pathway_enrichment_custom_gwas_reference_is_honoured():
    out = mod.pathway_enrichment(
        gene_list=["G0", "G1"],
        background=_GENES,
        databases=[],
        min_overlap=3,
        top_terms_per_db=10,
        gwas_genes=frozenset({"G0"}),
    )
    assert out["ad_gwas_overlap"]["overlap_genes"] == ["G0"]


# --------------------------------------------------------------------------- #
# Reuse contract: the defaults ARE the gsea_from_captum symbols (no reimplementation)
# --------------------------------------------------------------------------- #
def test_enrichr_runner_is_the_real_gsea_runner():
    assert mod.run_enrichr_for_gene_list is run_enrichr_for_gene_list


def test_ad_gwas_overlap_is_the_real_gsea_hypergeometric():
    assert mod.compute_ad_gwas_overlap is compute_ad_gwas_overlap


def test_default_gwas_reference_is_the_curated_ad_gwas_set():
    assert mod.AD_GWAS_GENES is AD_GWAS_GENES


def test_pinned_defaults_match_gsea_from_captum():
    assert mod.DEFAULT_DATABASES == [
        "MSigDB_Hallmark_2020",
        "Reactome_2022",
        "KEGG_2021_Human",
    ]
    assert mod.DEFAULT_TOP_K_GLOBAL == 200
    assert mod.DEFAULT_MIN_OVERLAP == 3
    assert mod.DEFAULT_TOP_TERMS_PER_DB == 10
