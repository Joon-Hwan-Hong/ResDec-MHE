"""Which Wasserstein summary each panel of Supplementary Figure S3 ranks.

Both panels place a Wasserstein-1 row in the same eleven-method heatmap, so the
two rows are only comparable if they are the same statistic. Two files on disk
answer to the ``per_cell_type`` / ``wasserstein_per_gene_mean`` schema the row
reads: the model-free distance between resilient and vulnerable raw pseudobulk
expression, and that same distance computed on an attribution tensor, which is a
summary of a different method's output. Both the global and the residual target
carry the pseudobulk summary. These tests pin that both panels read it, and that
the other file is refused by path rather than silently ranked.

Pure JSON read plus ranking: no model and no figure render.
"""
from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import pytest

from scripts.resdec_mhe.resilience_ops import fig_s3_interpretability_panel as mod
from src.analysis.whole_model.inputs import CorruptInputError
from tests.conftest import WORKTREE_ROOT

_PSEUDOBULK_RELPATH = "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
_ATTRIBUTION_WASSERSTEIN = "outputs/canonical/interpretability/wasserstein_per_celltype.json"

# The files load_method_scores reads besides the Wasserstein summary.
_OTHER_INPUTS = (
    "captum_ig",
    "captum_robustness",
    "attention_attribution",
    "conditional_mi_per_celltype_raw_max.json",
    "loco_zero_out",
)


# The composite target reads the REFRESHED consensus summary, which was produced for
# that target alone. A residual target reads its own target-relative summary, which has
# not been refreshed. Both must be the pseudobulk statistic; only the location differs.
_REFRESHED_RELPATH = (
    "whole_model/consensus_refresh/rosmap/distributional_resilience/"
    "wasserstein_per_celltype_pseudobulk.json"
)


def _expected_relpath(root: Path) -> str:
    return _REFRESHED_RELPATH if root == mod._GLOBAL_ROOT else _PSEUDOBULK_RELPATH


def _pseudobulk_means(root: Path) -> dict[str, float]:
    payload = json.loads((root / _expected_relpath(root)).read_text())
    return {
        str(e["cell_type"]): float(e["wasserstein_per_gene_mean"])
        for e in payload["per_cell_type"]
    }


@pytest.fixture
def swapped_root(tmp_path: Path) -> Path:
    """A global interpretability root whose Wasserstein slot holds the other file.

    Every other per-method input is the real one, so a refusal here is the
    Wasserstein guard and not a missing-file error from some other method.
    """
    root = tmp_path / "interpretability"
    root.mkdir()
    for name in _OTHER_INPUTS:
        (root / name).symlink_to(mod._GLOBAL_ROOT / name)
    swapped = root / _PSEUDOBULK_RELPATH
    swapped.parent.mkdir()
    swapped.write_text((WORKTREE_ROOT / _ATTRIBUTION_WASSERSTEIN).read_text())
    return root


def test_load_method_scores_takes_only_the_target_root():
    """The target root is the ONLY input: any per-target difference is derived from it.

    Two methods do resolve to different locations per target, but that is decided
    inside ``_relpaths_for`` from the root itself, so no caller can select a source
    independently of the root whose panel it is drawing.
    """
    assert list(inspect.signature(mod.load_method_scores).parameters) == ["root"]
    assert "is_global" not in Path(mod.__file__).read_text()


@pytest.mark.parametrize("root_attr", ["_GLOBAL_ROOT", "_RESIDUAL_ROOT"])
def test_both_panels_rank_the_pseudobulk_wasserstein(root_attr: str):
    root = getattr(mod, root_attr)
    assert mod._relpaths_for(root)["wasserstein"] == _expected_relpath(root)
    payload = json.loads((root / _expected_relpath(root)).read_text())
    assert payload["provenance"]["source"] == "pseudobulk"

    scores = mod.load_method_scores(root)
    assert scores["Wasserstein"] == _pseudobulk_means(root)


def test_global_panel_no_longer_ranks_the_attribution_wasserstein():
    """The two files disagree on the ordering, so the row's identity is testable."""
    attribution = json.loads((WORKTREE_ROOT / _ATTRIBUTION_WASSERSTEIN).read_text())
    attribution_means = {
        str(e["cell_type"]): float(e["wasserstein_per_gene_mean"])
        for e in attribution["per_cell_type"]
    }
    scores = mod.load_method_scores(mod._GLOBAL_ROOT)
    _, ranks = mod.build_rank_table(scores)
    assert ranks["Wasserstein"] != mod._rank_cell_types(attribution_means)


def test_refuses_the_attribution_wasserstein_by_path(swapped_root: Path):
    expected = str(swapped_root / _PSEUDOBULK_RELPATH)
    with pytest.raises(CorruptInputError, match=re.escape(expected)):
        mod.load_method_scores(swapped_root)
