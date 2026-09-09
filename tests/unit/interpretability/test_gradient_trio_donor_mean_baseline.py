"""GradientSHAP's baseline STACK must move to the donor-mean as a whole, not just its anchor.

The spec (`docs/plans/2026-08-21-next-goal-spec.md` lines 68-70) says GradientSHAP "takes a baseline
DISTRIBUTION, currently a stack of `[zeros, 5 gaussian baselines]`. Replace the zeros anchor with the
donor-mean and keep 5 gaussians drawn AROUND it."

Each test names the wrong implementation it fails on. The one that matters most is the half-move:
replacing the anchor while leaving the gaussians centred on zero passes any test that only inspects
`stack[0]`, and produces a stack straddling two different reference points.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/resdec_mhe/interpretability/gradient_shap_smoothgrad_attribution.py"

N_CT, N_GENES, N_BASE = 3, 40, 5


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("_gsg_under_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _inputs():
    torch.manual_seed(0)
    x = torch.rand(1, N_CT, N_GENES) * 4.0
    anchor = torch.rand(1, N_CT, N_GENES) * 2.0 + 6.0    # far from zero, so a half-move shows
    return x, anchor


def _stack(m, x, anchor):
    return m._make_gradient_shap_baselines(
        x, n_baselines=N_BASE, stdev_scale=0.1,
        rng=torch.Generator().manual_seed(7), anchor=anchor,
    )


def test_zero_anchor_path_is_unchanged(mod):
    """DEFECT: the new anchor argument perturbing the historical arm.

    Every artifact on record was produced with `anchor=None`. That path must be identical, and the
    generator must be consumed identically so the gaussians are the same draw.
    """
    x, _ = _inputs()
    a = _stack(mod, x, None)
    b = mod._make_gradient_shap_baselines(
        x, n_baselines=N_BASE, stdev_scale=0.1, rng=torch.Generator().manual_seed(7), anchor=None,
    )
    assert a.shape == (1 + N_BASE, N_CT, N_GENES)
    torch.testing.assert_close(a[0], torch.zeros_like(x[0]), rtol=0, atol=0)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_the_whole_stack_moves_not_only_the_anchor(mod):
    """DEFECT: replacing the anchor but leaving the gaussians drawn around ZERO.

    That half-move satisfies `stack[0] == anchor` and still leaves the cloud at the old reference,
    so the stack spans two of them. The cloud's own centre is what this checks.
    """
    x, anchor = _inputs()
    stack = _stack(mod, x, anchor)

    torch.testing.assert_close(stack[0], anchor[0], rtol=0, atol=0)
    cloud_centre = stack[1:].mean(dim=0)
    # the gaussians are small (stdev_scale 0.1 of the input std) next to an anchor at ~6-8, so the
    # cloud must sit on the anchor and nowhere near zero
    assert (cloud_centre - anchor[0]).abs().max() < (anchor[0] - 0.0).abs().min(), (
        "the gaussian cloud is not centred on the anchor; it looks centred on zero, which is the "
        "half-move defect"
    )


def test_moving_the_anchor_shifts_the_cloud_by_exactly_the_anchor(mod):
    """DEFECT: recentring by something other than the anchor (e.g. the anchor's scalar mean).

    With the same generator seed, the only difference between the zero-anchor and donor-mean stacks
    must be the anchor itself, added elementwise.
    """
    x, anchor = _inputs()
    zero_stack = _stack(mod, x, None)
    moved_stack = _stack(mod, x, anchor)
    torch.testing.assert_close(moved_stack[1:] - zero_stack[1:],
                               anchor.expand_as(zero_stack[1:]), rtol=1e-6, atol=1e-6)


def test_cloud_width_still_comes_from_the_INPUT_not_the_anchor(mod):
    """DEFECT: an unrequested second change riding along, scaling the cloud by the ANCHOR's std.

    The spec moves where the cloud sits, not how wide it is, and the width is defined as
    `pseudobulk.std() * stdev_scale`. The anchor here is deliberately far from zero and much
    tighter than the input, so scaling by it instead would be plainly visible.

    Measured against the anchor rather than against the zero-anchor stack: that comparison is
    already pinned exactly by `test_moving_the_anchor_shifts_the_cloud_by_exactly_the_anchor`, so
    repeating it would assert nothing new. Tolerance is loose because 5 x 3 x 40 draws give a
    sample std, not the population one.
    """
    x, anchor = _inputs()
    moved = _stack(mod, x, anchor)
    got = float((moved[1:] - anchor).std())
    want_from_input = float(x.std()) * 0.1
    want_from_anchor = float(anchor.std()) * 0.1
    assert abs(got - want_from_input) / want_from_input < 0.15, (
        f"cloud width {got:.5f} does not track the INPUT std ({want_from_input:.5f}); "
        f"the anchor std would give {want_from_anchor:.5f}"
    )


def test_producer_exposes_the_same_baseline_flags_as_the_ig_producer(mod):
    """DEFECT: the trio producer silently lacking a flag the IG producer has, so a grid run would
    produce a 'donor-mean' IG arm beside two zero-baseline arms and average them together."""
    dests = {a.dest for a in mod.build_parser()._actions}
    for flag in ("ig_baseline", "seaad_baseline_source", "shuffle_baseline"):
        assert flag in dests, f"--{flag.replace('_', '-')} missing from the trio producer"


class TestRefusesAMismatchedReferencePoint:
    """The IG comparison axis must refuse an npz taken against a DIFFERENT reference point.

    THE DEFECT THIS NAMES. Until 2026-08-21 the arm guard checked cohort, region and
    `input_shuffle` but NOT the baseline. A donor-mean run pointed at a zero-baseline IG npz matches
    on every one of those and sails through, so a REFERENCE-POINT difference would be reported as a
    method-robustness Spearman. It surfaces as a plausible number rather than an error, which is
    exactly the failure mode the region and shuffle checks exist to prevent.

    Absent means legacy: every artifact written before the flag existed used the hardwired zero
    reference, so a missing key must read as "zeros" rather than as "matches anything".
    """

    @staticmethod
    def _artifact(tmp_path, **summary):
        import numpy as np
        np.savez(tmp_path / "composite_attributions.npz", attributions=np.zeros((2, 3, 4)))
        base = {"region": None, "input_shuffle": "none"}
        (tmp_path / "composite_attribution_summary.json").write_text(
            __import__("json").dumps({**base, **summary}))
        return tmp_path / "composite_attributions.npz"

    def _call(self, mod, npz, run_baseline):
        return mod._refuse_mismatched_ig_arm(
            npz, require_fold_ensembled=False, require_input_shuffle="none",
            require_region=None, require_ig_baseline=run_baseline,
        )

    def test_legacy_artifact_is_allowed_for_a_zero_baseline_run(self, mod, tmp_path):
        assert self._call(mod, self._artifact(tmp_path), "zeros") is True

    def test_legacy_artifact_is_REFUSED_for_a_donor_mean_run(self, mod, tmp_path):
        """The headline defect: a legacy zero-baseline npz silently compared against donor-mean."""
        with pytest.raises(ValueError, match="reference"):
            self._call(mod, self._artifact(tmp_path), "donor_mean")

    def test_matching_donor_mean_artifact_is_allowed(self, mod, tmp_path):
        npz = self._artifact(tmp_path, ig_baseline="donor_mean")
        assert self._call(mod, npz, "donor_mean") is True

    def test_donor_mean_artifact_is_REFUSED_for_a_zero_baseline_run(self, mod, tmp_path):
        """The mismatch must be refused in BOTH directions, not only the one I happened to hit."""
        npz = self._artifact(tmp_path, ig_baseline="donor_mean")
        with pytest.raises(ValueError, match="reference"):
            self._call(mod, npz, "zeros")

    def test_the_refusal_names_the_reference_points_rather_than_a_decision_id(self, mod, tmp_path):
        """Operator-facing text must stand alone: no D-numbers or EXP ids a reader cannot resolve."""
        with pytest.raises(ValueError) as e:
            self._call(mod, self._artifact(tmp_path), "donor_mean")
        msg = str(e.value)
        assert "donor_mean" in msg and "zeros" in msg
        assert "--ig-baseline" in msg, "the message must name the flag that fixes it"
        for token in ("D-1", "D-5", "EXP-2", "D65"):
            assert token not in msg, f"operator-facing text carries an unresolvable id: {token}"


class TestRefusesAMismatchedTrainedModel:
    """The IG comparison axis must refuse an npz taken off a DIFFERENT trained model.

    THE DEFECT THIS NAMES. The arm guard checked cohort, region, input_shuffle and the reference
    point, but not which model the attributions came off, and this producer's default
    ``--ig-npz-path`` is the level arm's tree. A run on a model trained against a different target
    that does not override it passes the (C, G) shape check and every stamp check, and records a
    cross-arm correlation as a method-robustness rho with ``ig_loaded: true``.

    Two independent axes close it. The stamp is authoritative where present, and absent reads as
    the default arm because that is what every artifact written before the stamp came off. The
    donor roster is carried by every artifact ever written, stamp or no stamp, and it is what
    catches a file that predates the seam. The roster must match EXACTLY: the decline arm's 468
    donors are a strict subset of the level arm's 516, so a subset-tolerant check passes the very
    case this exists for.
    """

    OTHER_ARM = "outputs/canonical/cogn_residual/panel_slope_cogn_global/p5_seed42"

    @staticmethod
    def _artifact(tmp_path, subjects=("a", "b"), **summary):
        import numpy as np
        np.savez(
            tmp_path / "composite_attributions.npz",
            attributions=np.zeros((len(subjects), 3, 4)),
            subject_ids=np.array(list(subjects), dtype=object),
        )
        base = {"region": None, "input_shuffle": "none"}
        (tmp_path / "composite_attribution_summary.json").write_text(
            __import__("json").dumps({**base, **summary}))
        return tmp_path / "composite_attributions.npz"

    def _call(self, mod, npz, arm=None, subjects=None):
        from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
            DEFAULT_PRED_ROOT,
        )
        return mod._refuse_mismatched_ig_arm(
            npz, require_fold_ensembled=False, require_input_shuffle="none",
            require_region=None, require_ig_baseline="zeros",
            require_model_arm=arm or DEFAULT_PRED_ROOT,
            require_subject_ids=subjects,
        )

    def test_an_unstamped_artifact_is_REFUSED_for_a_run_on_another_model(self, mod, tmp_path):
        with pytest.raises(ValueError, match="model"):
            self._call(mod, self._artifact(tmp_path), arm=self.OTHER_ARM)

    def test_an_unstamped_artifact_is_allowed_for_a_run_on_the_default_model(self, mod, tmp_path):
        assert self._call(mod, self._artifact(tmp_path)) is True

    def test_a_stamped_artifact_is_REFUSED_for_a_run_on_the_default_model(self, mod, tmp_path):
        """Both directions, not only the one the default path happens to produce."""
        npz = self._artifact(tmp_path, model_arm=self.OTHER_ARM)
        with pytest.raises(ValueError, match="model"):
            self._call(mod, npz)

    def test_a_stamped_artifact_is_allowed_for_a_run_on_that_same_model(self, mod, tmp_path):
        npz = self._artifact(tmp_path, model_arm=self.OTHER_ARM)
        assert self._call(mod, npz, arm=self.OTHER_ARM) is True

    def test_a_roster_that_STRICTLY_CONTAINS_the_run_is_refused(self, mod, tmp_path):
        """The real shape of the defect: 468 decline donors inside 516 level donors."""
        npz = self._artifact(tmp_path, subjects=("a", "b", "c"))
        with pytest.raises(ValueError, match="donors"):
            self._call(mod, npz, subjects={"a", "b"})

    def test_a_matching_roster_passes(self, mod, tmp_path):
        npz = self._artifact(tmp_path, subjects=("a", "b"))
        assert self._call(mod, npz, subjects={"a", "b"}) is True

    def test_a_roster_check_is_skipped_when_the_caller_passes_none(self, mod, tmp_path):
        """SEA-AD passes None: its rosters are nested views of one donor set."""
        assert self._call(mod, self._artifact(tmp_path, subjects=("x",)), subjects=None) is True

    def test_the_refusal_names_the_flag_rather_than_a_decision_id(self, mod, tmp_path):
        with pytest.raises(ValueError) as e:
            self._call(mod, self._artifact(tmp_path), arm=self.OTHER_ARM)
        msg = str(e.value)
        assert "--ig-npz-path" in msg, "the message must name the flag that fixes it"
        for token in ("D-1", "D-5", "EXP-3", "D65"):
            assert token not in msg
