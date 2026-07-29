"""Unit tests for the CMI ranking-identifiability assessment.

The assessment exists to decide whether a per-cell-type RANK is meaningful, so
the tests pin the two things a wrong answer would turn on: that the subsample SD
is converted to a full-sample SE by the producer's own ``sqrt(m/n)`` scaling, and
that a negative implied variance is REPORTED rather than silently clipped away.
A test that only checked the clipped reliability would pass on an implementation
that hid the negative, which is the single most informative output here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (
    assess_cmi_ranking_identifiability as mod,
)

_REAL_BOOTSTRAP = (
    WORKTREE_ROOT
    / "outputs/canonical/interpretability/ct_ranking_nulls"
    / "cmi_subsample_bootstrap_ci.json"
)
_REAL_DEPLOYED = (
    WORKTREE_ROOT
    / "outputs/canonical/interpretability/conditional_mi_per_celltype_raw_max.json"
)


def _bootstrap_payload(
    values: dict[str, tuple[float, float]], n_subsample: int = 400, n_subjects: int = 500
) -> dict:
    """Build a bootstrap artifact from ``{ct: (observed, subsample_std)}``."""
    per_ct = {}
    for ct, (obs, sd) in values.items():
        scale = float(np.sqrt(n_subsample / n_subjects))
        se = scale * sd
        per_ct[ct] = {
            "observed_cmi": obs,
            "subsample_std": sd,
            "n_valid_boots": 200,
            "ci_pr_lo": obs - 1.96 * se,
            "ci_pr_hi": obs + 1.96 * se,
            "ci_se_lo": obs - 1.96 * se,
            "ci_se_hi": obs + 1.96 * se,
        }
    return {
        "n_boot": 200,
        "n_subjects": n_subjects,
        "n_subsample": n_subsample,
        "method": "politis_romano_subsampling",
        "per_ct": per_ct,
    }


def test_subsample_sd_is_scaled_to_a_full_sample_se(tmp_path):
    """The SE must be the subsample SD times sqrt(m/n), not the SD itself.

    Pinned with a literal expected value rather than by recomputing the scaling,
    so an implementation that dropped the scaling (or inverted it to sqrt(n/m))
    fails here instead of quietly reporting intervals of the wrong width.
    """
    payload = _bootstrap_payload(
        {"A": (0.20, 0.02), "B": (0.21, 0.02)}, n_subsample=400, n_subjects=1600
    )
    path = tmp_path / "boot.json"
    path.write_text(json.dumps(payload))
    summary = mod.assess(path, "conditional_mi_given_pathology")
    # sqrt(400/1600) = 0.5 exactly, so the SE is exactly half the subsample SD.
    assert summary["estimation_se"]["median"] == pytest.approx(0.01, abs=1e-12)


def test_a_negative_implied_variance_is_reported_not_hidden(tmp_path):
    """Noise far larger than the spread must surface as a NEGATIVE implied
    variance and a flag, while the prediction is clipped to [0, 1]."""
    # Spread of 0.001 against an SE of 0.05: noise dwarfs signal.
    payload = _bootstrap_payload(
        {"A": (0.200, 0.05), "B": (0.201, 0.05), "C": (0.202, 0.05)},
        n_subsample=500, n_subjects=500,
    )
    path = tmp_path / "boot.json"
    path.write_text(json.dumps(payload))
    summary = mod.assess(path, "conditional_mi_given_pathology")
    vd = summary["variance_decomposition"]
    assert vd["implied_true_between_cell_type_variance"] < 0
    assert vd["implied_true_variance_is_negative"] is True
    assert summary["reliability"]["raw"] < 0
    assert summary["reliability"]["clipped_to_unit_interval"] == 0.0
    assert summary["reliability"]["predicted_replicate_correlation"] == 0.0


def test_a_resolvable_ranking_gives_positive_reliability(tmp_path):
    """The converse case, so the negative result above cannot be an artifact of
    the decomposition always going negative."""
    # Wide spread against a tiny SE: the ranking is resolvable.
    payload = _bootstrap_payload(
        {"A": (0.10, 0.001), "B": (0.50, 0.001), "C": (0.90, 0.001)},
        n_subsample=500, n_subjects=500,
    )
    path = tmp_path / "boot.json"
    path.write_text(json.dumps(payload))
    summary = mod.assess(path, "conditional_mi_given_pathology")
    vd = summary["variance_decomposition"]
    assert vd["implied_true_between_cell_type_variance"] > 0
    assert vd["implied_true_variance_is_negative"] is False
    assert summary["reliability"]["clipped_to_unit_interval"] > 0.99
    # Every pair separates when the SE is this small.
    pr = summary["pairwise_resolvability"][0]
    assert pr["n_pairs_separated"] == pr["n_pairs"] == 3


def test_missing_scale_metadata_is_refused(tmp_path):
    """Without n_subsample/n_subjects the SD cannot be converted to an SE, and
    guessing a scale would silently mis-size every interval."""
    payload = _bootstrap_payload({"A": (0.2, 0.02), "B": (0.3, 0.02)})
    del payload["n_subsample"]
    path = tmp_path / "boot.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="n_subsample"):
        mod.assess(path, "conditional_mi_given_pathology")


def test_absent_scored_field_is_refused(tmp_path):
    """A vintage that does not carry the scored field must name the field rather
    than raise a bare KeyError."""
    payload = _bootstrap_payload({"A": (0.2, 0.02), "B": (0.3, 0.02)})
    boot = tmp_path / "boot.json"
    boot.write_text(json.dumps(payload))
    vintage = tmp_path / "vintage.json"
    vintage.write_text(json.dumps({"per_cell_type": [{"cell_type": "A", "other": 1.0}]}))
    with pytest.raises(ValueError, match="no_such_field"):
        mod.assess(boot, "no_such_field", {"v": vintage})


def test_bootstrap_vintage_match_identifies_which_vintage_the_cis_describe(tmp_path):
    """The intervals belong to ONE vintage. The match count is what stops a
    later refresh being compared against widths that do not describe it."""
    payload = _bootstrap_payload({"A": (0.20, 0.02), "B": (0.30, 0.02)})
    boot = tmp_path / "boot.json"
    boot.write_text(json.dumps(payload))
    same = tmp_path / "same.json"
    same.write_text(json.dumps({"per_cell_type": [
        {"cell_type": "A", "conditional_mi_given_pathology": 0.20},
        {"cell_type": "B", "conditional_mi_given_pathology": 0.30},
    ]}))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"per_cell_type": [
        {"cell_type": "A", "conditional_mi_given_pathology": 0.25},
        {"cell_type": "B", "conditional_mi_given_pathology": 0.35},
    ]}))
    summary = mod.assess(
        boot, "conditional_mi_given_pathology", {"same": same, "other": other}
    )
    matched = summary["bootstrap_vintage_match"]["n_cell_types_matched_exactly"]
    assert matched["same"] == 2
    assert matched["other"] == 0


@pytest.mark.skipif(
    not _REAL_BOOTSTRAP.exists() or not _REAL_DEPLOYED.exists(),
    reason="deployed CMI bootstrap artifacts not present",
)
def test_real_artifacts_show_an_unresolvable_ranking():
    """The real deployed artifacts, so the conclusion is pinned against the
    files it was drawn from and not only against synthetic fixtures."""
    summary = mod.assess(
        _REAL_BOOTSTRAP,
        "conditional_mi_given_pathology",
        {"deployed": _REAL_DEPLOYED},
    )
    assert summary["n_cell_types"] == 31
    vd = summary["variance_decomposition"]
    assert vd["implied_true_variance_is_negative"] is True
    assert vd["noise_sd_over_observed_sd"] > 1.5
    pr = summary["pairwise_resolvability"][0]
    assert pr["n_pairs"] == 465
    assert pr["n_pairs_separated"] == 0
    # The bootstrap was run on the deployed vintage, so all 31 must match it.
    matched = summary["bootstrap_vintage_match"]["n_cell_types_matched_exactly"]
    assert matched["deployed"] == 31
