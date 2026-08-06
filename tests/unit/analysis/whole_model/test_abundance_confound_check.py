"""Unit tests for the abundance-confound check.

The two things a wrong answer turns on are pinned here: that top-N membership is
counted over the FULL roster rather than the consensus figure's retained rows, and
that the partial correlation actually removes the covariate. A test that only
checked the raw correlation would pass on an implementation that silently
conditioned on selection, which is the error this analysis exists to avoid.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.analysis.whole_model.method_registry import RANK_CONSENSUS_METHODS
from tests.conftest import WORKTREE_ROOT

from scripts.resdec_mhe.whole_model import run_abundance_confound_check as mod

_REAL_PROFILE = (
    WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/data_profile_transport"
    / "data_profile_transport.json"
)


def _profile_payload(values: dict[str, dict[str, float]]) -> dict:
    return {"results": {k: {"rosmap_profile": v} for k, v in values.items()}}


def test_load_profiles_reads_every_reduction(tmp_path):
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(_profile_payload({
        "cell_abundance": {"A": 1.0, "B": 2.0},
        "mean_expression": {"A": 3.0, "B": 4.0},
        "gene_variance": {"A": 5.0, "B": 6.0},
    })))
    out = mod.load_profiles(p)
    assert sorted(out) == ["cell_abundance", "gene_variance", "mean_expression"]
    assert out["cell_abundance"] == {"A": 1.0, "B": 2.0}


def test_a_reduction_without_a_rosmap_profile_is_refused(tmp_path):
    """A reduction present but carrying no per-cell-type vector must name the
    problem rather than yield an empty profile that silently correlates to nan."""
    p = tmp_path / "prof.json"
    p.write_text(json.dumps({"results": {"cell_abundance": {"region_matrix": {}}}}))
    with pytest.raises(ValueError, match="rosmap_profile"):
        mod.load_profiles(p)


def test_a_payload_with_no_results_block_is_refused(tmp_path):
    p = tmp_path / "prof.json"
    p.write_text(json.dumps({"reductions": {}}))
    with pytest.raises(ValueError, match="results"):
        mod.load_profiles(p)


def test_a_payload_with_no_expected_reduction_is_refused(tmp_path):
    p = tmp_path / "prof.json"
    p.write_text(json.dumps({"results": {"something_else": {"rosmap_profile": {}}}}))
    with pytest.raises(ValueError, match="none of the expected reductions"):
        mod.load_profiles(p)


def test_partial_spearman_removes_the_covariate():
    """When y is a monotone function of z alone, the partial correlation of x with y
    given z must vanish even though the raw correlation does not."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal(60)
    x = z + 0.05 * rng.standard_normal(60)
    y = z * 3.0 + 1.0  # y carries NOTHING beyond z
    raw = abs(np.corrcoef(x, y)[0, 1])
    partial = abs(mod._partial_spearman(x, y, z))
    assert raw > 0.9, f"raw correlation should be strong, got {raw:.3f}"
    assert partial < 0.2, f"partial should collapse once z is removed, got {partial:.3f}"


def test_partial_spearman_keeps_signal_independent_of_the_covariate():
    """The converse, so the previous test cannot pass on an implementation that
    always returns roughly zero."""
    rng = np.random.default_rng(1)
    z = rng.standard_normal(60)
    shared = rng.standard_normal(60)
    x = z + 2.0 * shared
    y = z + 2.0 * shared
    assert abs(mod._partial_spearman(x, y, z)) > 0.8


@pytest.mark.skipif(
    not _REAL_PROFILE.exists(), reason="data-profile transport artifact not present"
)
def test_real_artifacts_full_roster_beats_the_selected_subset():
    """THE central guard. Counting top-N membership on the consensus figure's
    retained rows conditions on selection; on this substrate it inverts the SIGN of
    the abundance correlation. This pins that the analysis uses the full roster and
    that the two really do disagree, so the shortcut cannot be reintroduced.
    """
    from scipy.stats import spearmanr

    summary = mod.assess(_REAL_PROFILE, "rosmap", None)
    # Pinned to the VOTING set, not to a literal. The consensus vector this check
    # correlates against abundance must be counted over the same methods the figures
    # report, or the correlation describes a consensus nothing else publishes.
    assert summary["n_methods"] == len(RANK_CONSENSUS_METHODS)
    assert summary["n_cell_types_full_roster"] == 31

    full_rho = summary["consensus_vs_profile"]["cell_abundance"]["spearman"]
    assert full_rho > 0, f"full-roster abundance correlation should be positive, got {full_rho}"

    # Recompute the SELECTED-subset version the analysis deliberately avoids.
    cons_path = (
        WORKTREE_ROOT
        / "outputs/canonical/interpretability/figures/consensus_heatmap"
        / "consensus_heatmap_data.json"
    )
    if cons_path.exists():
        payload = json.loads(cons_path.read_text())
        # `top5_counts` is keyed on the FULL roster, so restricting to `row_cts` (the
        # figure's display rows) is what reintroduces the selection. Reading
        # `top5_counts` wholesale would recompute the full-roster number under the
        # name of the subset and the two sides would agree by construction.
        counts, rows = payload["top5_counts"], payload["row_cts"]
        selected = {ct: counts[ct] for ct in rows if ct in counts}
        assert 0 < len(selected) < len(counts), (
            "the display rows must be a PROPER subset of the full roster, else this "
            f"guard compares a vector against itself; got {len(selected)} rows of "
            f"{len(counts)} cell types"
        )
        profile = mod.load_profiles(_REAL_PROFILE)["cell_abundance"]
        shared = sorted(set(selected) & set(profile))
        sel_rho = spearmanr(
            [float(selected[c]) for c in shared], [profile[c] for c in shared]
        ).statistic
        assert sel_rho < 0 < full_rho, (
            "the selected-subset and full-roster correlations are expected to differ "
            f"in SIGN; got selected {sel_rho:+.4f} and full {full_rho:+.4f}"
        )


@pytest.mark.skipif(
    not _REAL_PROFILE.exists(), reason="data-profile transport artifact not present"
)
def test_real_artifacts_headline_types_are_not_the_most_abundant():
    """The substantive conclusion: if the consensus were an abundance readout, the
    most abundant cell type would be top-attributed. It is not."""
    summary = mod.assess(_REAL_PROFILE, "rosmap", None)
    pos = summary["positions"]
    most_abundant = pos["most_abundant_cell_types"][0]
    assert most_abundant["abundance_rank"] == 1
    assert most_abundant["top_n_count"] == 0, (
        "the single most abundant cell type carries zero top-5 votes; if this ever "
        "becomes nonzero the abundance-readout alternative is back in play"
    )
    headline = pos["headline_cell_types"][0]
    assert headline["abundance_rank"] > 5, (
        "the top-attributed cell type should not also be among the most abundant"
    )


@pytest.mark.skipif(
    not _REAL_PROFILE.exists(), reason="data-profile transport artifact not present"
)
def test_real_artifacts_method_agreement_survives_removing_abundance():
    """If the methods agreed only because they all track abundance, the partial
    correlations would collapse. They do not, except for CMI, whose column is
    independently established as carrying no resolvable ranking."""
    summary = mod.assess(_REAL_PROFILE, "rosmap", None)
    per = summary["per_method"]
    survivors = [
        m for m, b in per.items()
        if b["partial_vs_consensus_given_abundance"] > 0.4
    ]
    assert len(survivors) >= 8, f"only {len(survivors)} methods survive: {survivors}"
    assert per["CMI"]["partial_vs_consensus_given_abundance"] < 0.2
