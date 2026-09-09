"""Which Wasserstein summary Table S6's importance sheet ranks.

Two files on disk answer to the ``per_cell_type`` / ``wasserstein_per_gene_mean``
schema this sheet reads, and only one of them is the model-free distributional
statistic the column is defined as. The other is that same statistic computed on
an attribution tensor, so it is a summary of a different method's output. These
tests pin which one the sheet ranks, that the ``source_file`` provenance the
sheet records names the file actually read, and that the other is refused by path
rather than silently ranked.

Pure JSON read plus dataframe assembly: no model, no figure, no workbook write.
"""
from __future__ import annotations

import json
import re

import pytest

from scripts.resdec_mhe.resilience_ops import build_supp_table_s6 as mod
from src.analysis.whole_model.inputs import CorruptInputError
from tests.conftest import WORKTREE_ROOT

# The model-free statistic, computed on raw per-subject pseudobulk expression and
# carrying the provenance block that identifies it as such. Under the refreshed
# ROSMAP tree, which is the one the consensus is scored from.
_PSEUDOBULK_WASSERSTEIN = (
    "outputs/canonical/interpretability/whole_model/consensus_refresh/rosmap/"
    "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
)
# A summary of the same shape computed on the integrated-gradient attribution
# tensor, carrying no provenance block.
_ATTRIBUTION_WASSERSTEIN = "outputs/canonical/interpretability/wasserstein_per_celltype.json"


def _expected_ranks(rel_path: str) -> dict[str, int]:
    """Rank cell types by descending mean per-gene Wasserstein-1 from a summary."""
    payload = json.loads((WORKTREE_ROOT / rel_path).read_text())
    pairs = [
        (str(e["cell_type"]), float(e["wasserstein_per_gene_mean"]))
        for e in payload["per_cell_type"]
    ]
    pairs.sort(key=lambda kv: kv[1], reverse=True)
    return {ct: i for i, (ct, _v) in enumerate(pairs, start=1)}


def test_wasserstein_source_is_the_provenanced_pseudobulk_summary():
    # Compared after resolving, so the assertion is about WHICH FILE is read and not about which
    # spelling of the path reaches it. The producer derives an absolute root while a worktree
    # reaches the same artifact tree through a symlinked `outputs`, and both name one file on disk.
    assert mod._WASSERSTEIN.resolve() == (WORKTREE_ROOT / _PSEUDOBULK_WASSERSTEIN).resolve()
    payload = json.loads(mod._WASSERSTEIN.read_text())
    assert payload["provenance"]["source"] == "pseudobulk"


def test_recorded_provenance_names_the_file_that_is_read():
    """The ``source_file`` string on the sheet is the path the values came from."""
    assert mod._REL_WASSERSTEIN == _PSEUDOBULK_WASSERSTEIN
    assert str(mod._WASSERSTEIN).endswith(mod._REL_WASSERSTEIN)

    sheet = mod._build_importance_global()
    for value in sheet["source_file"]:
        assert mod._REL_WASSERSTEIN in value


def test_wasserstein_column_ranks_the_pseudobulk_statistic():
    sheet = mod._build_importance_global()
    expected = _expected_ranks(_PSEUDOBULK_WASSERSTEIN)
    actual = dict(zip(sheet["cell_type"], sheet["rank_wasserstein"]))
    assert actual == expected

    # The two files rank cell types differently, so agreeing with one is
    # evidence about which was read.
    assert expected != _expected_ranks(_ATTRIBUTION_WASSERSTEIN)


def test_importance_global_refuses_the_attribution_wasserstein_by_path(monkeypatch):
    """Pointed at the real unprovenanced file on disk, the builder names it and stops.

    Both files carry the ``per_cell_type`` block this sheet reads, so a consumer
    checking only that block would rank whichever one it was handed.
    """
    monkeypatch.setattr(mod, "_WASSERSTEIN", WORKTREE_ROOT / _ATTRIBUTION_WASSERSTEIN)

    with pytest.raises(CorruptInputError, match=re.escape(_ATTRIBUTION_WASSERSTEIN)):
        mod._build_importance_global()


def test_the_sheet_carries_twelve_rank_columns_for_eleven_methods():
    """Conditional MI is ranked under two aggregations, so columns exceed methods by one.

    Pinned because the docstring previously claimed "one rank column per method"
    while the sheet carried twelve, and nothing compared the two.
    """
    sheet = mod._build_importance_global()
    rank_cols = [c for c in sheet.columns if c.startswith("rank_")]
    assert len(rank_cols) == 12, sorted(rank_cols)
    cmi_cols = [c for c in rank_cols if "conditional_mi" in c]
    assert sorted(cmi_cols) == [
        "rank_conditional_mi_max",
        "rank_conditional_mi_vector",
    ]


def test_the_sheet_reports_more_methods_than_the_rank_consensus_counts():
    """Conditional MI is reported here and excluded from the consensus, deliberately.

    The registry owns consensus membership. This asserts the sheet is a SUPERSET,
    so dropping a method from the consensus cannot silently drop it from the table
    and a reader cannot infer the consensus denominator from the column count.
    """
    from src.analysis.whole_model.method_registry import RANK_CONSENSUS_METHODS

    assert len(RANK_CONSENSUS_METHODS) == 10
    assert "CMI" not in RANK_CONSENSUS_METHODS

    sheet = mod._build_importance_global()
    rank_cols = [c for c in sheet.columns if c.startswith("rank_")]
    assert len(rank_cols) > len(RANK_CONSENSUS_METHODS)
    assert any("conditional_mi" in c for c in rank_cols)


def test_the_magnitude_column_reports_the_same_estimand_as_its_rank():
    """The value column and the rank beside it must be the same statistic.

    It previously divided the whole-panel SUM by a constant gene count while the
    rank used the top-K mean, so a reader comparing the value against the ordering
    was comparing two different quantities. Measured at the time of the change, the
    two disagree on the ordering of 24 of 31 cell types on the global target.
    """
    from src.analysis.whole_model.method_registry import score_captum

    expected = score_captum(json.loads(mod._IG_GLOBAL.read_text()))
    sheet = mod._build_importance_global()
    got = dict(zip(sheet["cell_type"], sheet["mean_abs_ig_global"]))
    assert got == pytest.approx(expected)

    # The sheet is ordered by the IG rank, so the value column must be monotone
    # non-increasing down the sheet. That is the property the mismatch broke.
    values = list(sheet["mean_abs_ig_global"])
    assert values == sorted(values, reverse=True)


def test_the_residual_magnitude_column_reports_the_same_estimand_as_its_rank():
    from src.analysis.whole_model.method_registry import score_captum

    expected = score_captum(json.loads(mod._RESIDUAL_IG.read_text()))
    sheet = mod._build_importance_residual()
    got = dict(zip(sheet["cell_type"], sheet["mean_abs_ig_residual"]))
    assert got == pytest.approx(expected)

    # total_abs_ig_residual stays the panel SUM, a genuinely different quantity,
    # so it must NOT equal the mean column.
    totals = dict(zip(sheet["cell_type"], sheet["total_abs_ig_residual"]))
    assert not any(totals[ct] == pytest.approx(expected[ct]) for ct in expected)
