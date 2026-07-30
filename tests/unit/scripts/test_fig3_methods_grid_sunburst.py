"""The sunburst SELECTS by one statistic and DRAWS by another, on purpose.

Which cell types appear is the registry's per-cell-type estimand, the same one
every rank in the paper uses. How wide each sector is drawn is the attribution
MASS over the whole gene panel, because an arc length is an area and a top-K mean
is not one. Two statistics in one panel is unusual enough that it needs a test
saying which is which, or a later reader will "fix" one of them.
"""
from __future__ import annotations

import json

import pytest

from scripts.resdec_mhe.interpretability import make_readme_fig3_methods_grid as mod
from src.analysis.whole_model.method_registry import resolve_method_paths, score_captum

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_PATHS = resolve_method_paths("rosmap")


def _summary(method: str) -> dict:
    return json.loads((mod._WORKTREE_ROOT / _PATHS[method]).read_text())


@pytest.mark.parametrize("method", ["captum_ig", "gradientshap", "smoothgrad"])
def test_sectors_are_selected_by_the_registry_estimand(method: str):
    summary = _summary(method)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    try:
        top_cts, _values, _genes = mod._draw_sunburst(
            ax, summary, ct_color_map={}, method_label=method, top_k_cts=15
        )
    finally:
        plt.close(fig)

    expected = [
        ct for ct, _v in sorted(score_captum(summary).items(), key=lambda kv: -kv[1])
    ][:15]
    assert top_cts == expected


@pytest.mark.parametrize("method", ["captum_ig", "gradientshap", "smoothgrad"])
def test_arc_weights_are_the_panel_mass_not_the_selection_statistic(method: str):
    summary = _summary(method)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    try:
        top_cts, values, _genes = mod._draw_sunburst(
            ax, summary, ct_color_map={}, method_label=method, top_k_cts=15
        )
    finally:
        plt.close(fig)

    mass = {
        str(e["cell_type"]): float(e["total_abs_attribution"])
        for e in summary["cell_types_ranked_by_total_attribution"]
    }
    assert values == pytest.approx([mass[ct] for ct in top_cts])

    # And the two really are different statistics here, so a test that passed
    # under either one would be vacuous: the drawn weights must NOT be the
    # selection scores.
    selection = score_captum(summary)
    assert values != pytest.approx([selection[ct] for ct in top_cts])
