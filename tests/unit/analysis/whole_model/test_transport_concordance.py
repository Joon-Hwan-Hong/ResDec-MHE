"""Tests for the transport-concordance primitives (Task 2.7, P12/P2).

They pin:
  * the Spearman statistic on fixtures with a KNOWN answer (identity -> +1, exact
    reversal -> -1),
  * NAME-based unit alignment: permuting the unit order of one input must not change
    the concordance (position-after-sorting alignment would),
  * the length-mismatch raise and the documented NaN policy,
  * the permutation null (add-one bounds, n >= 1000, determinism),
  * ``input_driven`` = observed - floor exactly,
  * the region matrix's symmetry + unit diagonal,
  * the three per-granularity unit-vector builders, including the pathway score
    construction (1 - adjusted p, database-qualified keys, absent-term fill).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance,
    concordance_detail,
    concordance_with_null,
    input_driven,
    pathway_scores,
    per_ct_scores,
    per_gene_scores,
    region_matrix,
)


# --------------------------------------------------------------------------- #
# concordance
# --------------------------------------------------------------------------- #
def test_identity_vector_is_perfect_concordance():
    vec = np.array([0.1, 0.5, 0.2, 0.9, 0.3])
    assert concordance(vec, vec) == pytest.approx(1.0)


def test_exact_reversal_is_minus_one():
    vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert concordance(vec, vec[::-1]) == pytest.approx(-1.0)


def test_monotone_transform_leaves_rank_concordance_at_one():
    vec = np.array([1.0, 2.0, 3.0, 4.0])
    assert concordance(vec, np.exp(vec) * 7.0 + 3.0) == pytest.approx(1.0)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="ALIGNED per-unit vectors"):
        concordance([1.0, 2.0, 3.0], [1.0, 2.0])


def test_nan_policy_is_pairwise_deletion_and_is_reported():
    # The NaN unit is dropped pairwise; the remaining 3 units are an exact reversal.
    a = [1.0, 2.0, 3.0, np.nan]
    b = [3.0, 2.0, 1.0, 100.0]
    detail = concordance_detail(a, b)
    assert detail["n_units"] == 4
    assert detail["n_used"] == 3
    assert detail["spearman"] == pytest.approx(-1.0)


def test_fewer_than_two_finite_pairs_is_nan():
    assert np.isnan(concordance([1.0, np.nan], [np.nan, 2.0]))


def test_constant_vector_is_nan_not_zero():
    assert np.isnan(concordance([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


# --------------------------------------------------------------------------- #
# alignment by NAME, not position
# --------------------------------------------------------------------------- #
_CT_NAMES = ["Astrocyte", "Microglia", "Oligodendrocyte", "MGE interneuron", "Splatter"]


def _occlusion_json(names, values, target="residual"):
    return {"cell_types": list(names), "per_ct_importance": {target: list(values)}}


def test_alignment_is_by_name_not_position():
    """A permuted-name input gives the SAME concordance as the aligned one."""
    ros_values = [0.5, 0.1, 0.9, 0.3, 0.7]
    seaad_values = [0.4, 0.2, 0.8, 0.35, 0.6]

    ros = per_ct_scores(_occlusion_json(_CT_NAMES, ros_values), "residual")
    seaad = per_ct_scores(_occlusion_json(_CT_NAMES, seaad_values), "residual")
    _, a, b = align_scores(ros, seaad, fill=None)
    aligned_rho = concordance(a, b)

    order = [3, 0, 4, 2, 1]
    shuffled = _occlusion_json(
        [_CT_NAMES[i] for i in order], [seaad_values[i] for i in order]
    )
    seaad_shuffled = per_ct_scores(shuffled, "residual")
    _, a2, b2 = align_scores(ros, seaad_shuffled, fill=None)

    assert concordance(a2, b2) == pytest.approx(aligned_rho)
    # and the permuted input is genuinely a different raw ORDER, so a positional
    # comparison would have given a different answer
    assert concordance(
        np.asarray(ros_values), np.asarray([seaad_values[i] for i in order])
    ) != pytest.approx(aligned_rho)


def test_alignment_is_not_sorting_each_vector_independently():
    """Sorting both vectors would force +1; name alignment must keep the true -1."""
    ros = {"A": 1.0, "B": 2.0, "C": 3.0}
    seaad = {"C": 1.0, "B": 2.0, "A": 3.0}
    _, a, b = align_scores(ros, seaad, fill=None)
    assert concordance(a, b) == pytest.approx(-1.0)


def test_align_scores_fill_none_requires_identical_unit_sets():
    with pytest.raises(ValueError, match="identical unit sets"):
        align_scores({"A": 1.0, "B": 2.0}, {"A": 1.0, "C": 2.0}, fill=None)


def test_align_scores_union_fills_absent_units():
    names, a, b = align_scores({"A": 1.0}, {"B": 2.0}, fill=0.0)
    assert names == ["A", "B"]
    assert a.tolist() == [1.0, 0.0]
    assert b.tolist() == [0.0, 2.0]


# --------------------------------------------------------------------------- #
# permutation null
# --------------------------------------------------------------------------- #
def _null_vectors(n=12, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return a, a + 0.05 * rng.normal(size=n)


def test_permutation_null_p_bounds_and_determinism():
    a, b = _null_vectors()
    res = concordance_with_null(a, b, n_perm=1000, seed=7)
    assert 0.0 < res["p"] <= 1.0
    assert res["p"] >= 1.0 / (res["n_perm"] + 1)
    assert res["n_perm"] == 1000
    assert res["null"].shape == (1000,)
    again = concordance_with_null(a, b, n_perm=1000, seed=7)
    assert again["p"] == res["p"]
    np.testing.assert_allclose(again["null"], res["null"])
    other = concordance_with_null(a, b, n_perm=1000, seed=8)
    assert not np.allclose(other["null"], res["null"])


def test_permutation_null_detects_a_strong_concordance():
    a, b = _null_vectors(n=20)
    res = concordance_with_null(a, b, n_perm=1000, seed=1)
    assert res["spearman"] > 0.9
    assert res["p"] == pytest.approx(1.0 / 1001.0)


def test_permutation_null_requires_at_least_1000_draws():
    a, b = _null_vectors()
    with pytest.raises(ValueError, match="n_perm >= 1000"):
        concordance_with_null(a, b, n_perm=999, seed=0)


# --------------------------------------------------------------------------- #
# floor subtraction + region matrix
# --------------------------------------------------------------------------- #
def test_input_driven_is_exact_subtraction():
    assert input_driven(0.82, 0.31) == pytest.approx(0.82 - 0.31)
    assert input_driven(-0.2, 0.4) == pytest.approx(-0.6)


def test_region_matrix_is_symmetric_with_unit_diagonal():
    vectors = {
        "DFC": {"A": 1.0, "B": 2.0, "C": 3.0},
        "MTG": {"A": 1.5, "B": 2.5, "C": 2.9},
        "MEC": {"A": 3.0, "B": 2.0, "C": 1.0},
    }
    out = region_matrix(vectors)
    mat = np.asarray(out["matrix"])
    assert out["regions"] == ["DFC", "MTG", "MEC"]
    assert mat.shape == (3, 3)
    np.testing.assert_allclose(np.diag(mat), 1.0)
    np.testing.assert_allclose(mat, mat.T)
    assert mat[0, 2] == pytest.approx(-1.0)


def test_region_matrix_honours_the_fill_none_contract():
    """A unit-set mismatch between two regions must RAISE under the fixed-panel contract."""
    vectors = {"DFC": {"A": 1.0, "B": 2.0}, "MTG": {"A": 1.0, "C": 2.0}}
    with pytest.raises(ValueError, match="identical unit sets"):
        region_matrix(vectors, fill=None)
    # the pathway contract (union + fill) still unions
    assert np.isfinite(np.asarray(region_matrix(vectors, fill=0.0)["matrix"])[0, 1])


def test_region_matrix_diagonal_stays_one_for_a_constant_vector():
    out = region_matrix({"DFC": {"A": 1.0, "B": 1.0}, "MTG": {"A": 1.0, "B": 2.0}})
    assert np.asarray(out["matrix"])[0, 0] == 1.0


# --------------------------------------------------------------------------- #
# granularity builders
# --------------------------------------------------------------------------- #
def test_per_ct_scores_keyed_by_cell_type_name():
    scores = per_ct_scores(_occlusion_json(_CT_NAMES, [1, 2, 3, 4, 5]), "residual")
    assert scores["Astrocyte"] == 1.0
    assert scores["Splatter"] == 5.0


def test_per_ct_scores_rejects_a_length_mismatch():
    with pytest.raises(ValueError, match="cell_types"):
        per_ct_scores(_occlusion_json(_CT_NAMES, [1, 2, 3]), "residual")


def test_per_ct_scores_rejects_an_unknown_target():
    with pytest.raises(KeyError):
        per_ct_scores(_occlusion_json(_CT_NAMES, [1, 2, 3, 4, 5]), "base")


def test_per_gene_scores_keyed_by_panel_index():
    payload = {"n_genes": 3, "per_gene_importance": {"base": [0.5, 0.1, 0.9]}}
    scores = per_gene_scores(payload, "base")
    assert scores == {"g0": 0.5, "g1": 0.1, "g2": 0.9}


def test_per_gene_scores_rejects_a_declared_length_mismatch():
    payload = {"n_genes": 4785, "per_gene_importance": {"base": [0.5, 0.1]}}
    with pytest.raises(ValueError, match="n_genes"):
        per_gene_scores(payload, "base")


def test_per_gene_scores_rejects_a_json_with_no_declared_panel_length():
    """``n_genes`` is what establishes the panel, so a json without it has no panel.

    Left optional, the length check is skipped exactly when it is needed: two cohorts
    truncated the same way carry identical index keys, align cleanly under ``fill=None``
    and report a Spearman over a reduced panel with nothing in the output saying so.
    """
    payload = {"per_gene_importance": {"base": [0.5, 0.1, 0.9]}}
    with pytest.raises(KeyError, match="n_genes"):
        per_gene_scores(payload, "base")


def test_per_gene_panel_mismatch_raises_at_alignment():
    a = per_gene_scores({"n_genes": 3, "per_gene_importance": {"base": [1, 2, 3]}}, "base")
    b = per_gene_scores({"n_genes": 2, "per_gene_importance": {"base": [1, 2]}}, "base")
    with pytest.raises(ValueError, match="identical unit sets"):
        align_scores(a, b, fill=None)


def _gsea_json(terms_by_db, target="residual"):
    return {
        "per_target": {
            target: {
                "enrichment": {
                    db: [
                        {"term": term, "adjusted_p_value": p, "database": db}
                        for term, p in terms
                    ]
                    for db, terms in terms_by_db.items()
                }
            }
        }
    }


def test_pathway_score_is_one_minus_adjusted_p_and_database_qualified():
    payload = _gsea_json(
        {
            "MSigDB_Hallmark_2020": [("Apoptosis", 0.25)],
            "KEGG_2021_Human": [("Apoptosis", 0.75)],
        }
    )
    scores = pathway_scores(payload, "residual")
    assert scores == {
        "MSigDB_Hallmark_2020::Apoptosis": pytest.approx(0.75),
        "KEGG_2021_Human::Apoptosis": pytest.approx(0.25),
    }


def test_pathway_score_is_rank_identical_to_neg_log10_adjusted_p():
    ps = [0.001, 0.02, 0.4, 1.0]
    payload = _gsea_json({"DB": [(f"T{i}", p) for i, p in enumerate(ps)]})
    scores = pathway_scores(payload, "residual")
    ours = [scores[f"DB::T{i}"] for i in range(len(ps))]
    neg_log = [-np.log10(p) for p in ps]
    assert concordance(ours, neg_log) == pytest.approx(1.0)


def test_pathway_score_is_finite_at_zero_adjusted_p():
    scores = pathway_scores(_gsea_json({"DB": [("T", 0.0)]}), "residual")
    assert np.isfinite(scores["DB::T"])
    assert scores["DB::T"] == pytest.approx(1.0)


def test_pathway_absent_term_fills_at_no_evidence():
    ros = pathway_scores(_gsea_json({"DB": [("A", 0.01), ("B", 0.5)]}), "residual")
    seaad = pathway_scores(_gsea_json({"DB": [("A", 0.02)]}), "residual")
    names, a, b = align_scores(ros, seaad, fill=0.0)
    assert names == ["DB::A", "DB::B"]
    # the term SEA-AD does not report is filled with the adjusted-p = 1 score
    assert b.tolist() == [pytest.approx(0.98), 0.0]


def test_pathway_database_restriction():
    payload = _gsea_json({"DB1": [("A", 0.1)], "DB2": [("B", 0.2)]})
    assert set(pathway_scores(payload, "residual", databases=["DB1"])) == {"DB1::A"}


def test_pathway_requested_database_absent_from_the_target_raises():
    """A typo in an explicitly requested database is a wrong result, not an absence: it
    contributes no units, the caller's union + fill then makes the vector constant, and
    Spearman returns NaN with nothing in the output naming the cause."""
    payload = _gsea_json({"DB1": [("A", 0.1)]})
    with pytest.raises(KeyError, match="DB2"):
        pathway_scores(payload, "residual", databases=["DB1", "DB2"])


def test_pathway_default_database_set_is_still_whatever_the_target_carries():
    """The silent path is kept for ``databases=None``, which names no database and so
    cannot name an absent one."""
    payload = _gsea_json({"DB1": [("A", 0.1)]})
    assert set(pathway_scores(payload, "residual")) == {"DB1::A"}


def test_pathway_duplicate_term_raises():
    payload = _gsea_json({"DB": [("A", 0.1), ("A", 0.2)]})
    with pytest.raises(ValueError, match="duplicate pathway unit"):
        pathway_scores(payload, "residual")
