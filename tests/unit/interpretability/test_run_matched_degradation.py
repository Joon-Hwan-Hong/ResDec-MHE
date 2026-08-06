"""The matched-degradation driver's own logic: the R2 currency and the weight knob.

The driver exists because `random_model_control` perturbs LABELS for the base target and
WEIGHTS for the residual target, so its cross-target comparison is not like-for-like
(D213/EXP-100). The fix is to calibrate both knobs to the same composite-R2 cost. These
tests cover the two pieces that live in the driver rather than in the library.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.resdec_mhe.whole_model import run_matched_degradation as mod


def test_r2_matches_the_textbook_definition_and_its_edge_cases():
    true = np.array([1.0, 2.0, 3.0, 4.0])
    assert mod._r2(true, true) == pytest.approx(1.0)
    # Predicting the mean gives exactly 0.
    assert mod._r2(np.full(4, true.mean()), true) == pytest.approx(0.0)
    # Worse than the mean is negative, which the SEA-AD arms genuinely produce.
    assert mod._r2(np.array([4.0, 3.0, 2.0, 1.0]), true) < 0
    # A constant target has no variance to explain.
    assert np.isnan(mod._r2(np.ones(4), np.ones(4)))


def _tiny_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.Linear(4, 1))


def test_zero_scale_is_a_no_op():
    m = _tiny_model()
    before = [p.detach().clone() for p in m.parameters()]
    mod._perturb_weights(m, 0.0, seed=1)
    for b, p in zip(before, m.parameters()):
        torch.testing.assert_close(b, p)


def test_perturbation_is_reproducible_from_its_seed():
    a, b = _tiny_model(), _tiny_model()
    mod._perturb_weights(a, 0.3, seed=7)
    mod._perturb_weights(b, 0.3, seed=7)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb)


def test_a_larger_scale_perturbs_more():
    base = _tiny_model()
    ref = [p.detach().clone() for p in base.parameters()]

    def moved(scale):
        m = _tiny_model()
        mod._perturb_weights(m, scale, seed=3)
        return sum(float((p - r).abs().sum()) for p, r in zip(m.parameters(), ref))

    small, large = moved(0.05), moved(0.5)
    assert 0 < small < large


def test_the_knob_is_scaled_PER_TENSOR_not_by_one_absolute_sigma():
    """THE property the docstring claims, and the reason it matters.

    Two layers whose weights differ in scale by 1000x must be disturbed by a similar
    RELATIVE amount. A single absolute sigma would obliterate the small layer and barely
    touch the large one, turning the knob into a layer selector rather than a degradation
    dial, and the calibration would then be meaningless.
    """
    m = torch.nn.Sequential(torch.nn.Linear(50, 50), torch.nn.Linear(50, 50))
    with torch.no_grad():
        params = list(m.parameters())
        params[0].normal_(0, 1e-3)   # small-scale layer
        params[2].normal_(0, 1.0)    # large-scale layer
        ref_small = params[0].detach().clone()
        ref_large = params[2].detach().clone()

    mod._perturb_weights(m, 0.25, seed=11)
    params = list(m.parameters())
    rel_small = float((params[0] - ref_small).std() / ref_small.std())
    rel_large = float((params[2] - ref_large).std() / ref_large.std())
    assert rel_small == pytest.approx(rel_large, rel=0.35), (
        f"relative disturbance must be comparable across scales; "
        f"small {rel_small:.4f} vs large {rel_large:.4f}"
    )
    assert rel_small == pytest.approx(0.25, rel=0.4)


def test_driver_is_rosmap_only_and_says_so():
    p = mod.build_parser()
    assert p.parse_args([]).cohort == "rosmap"
    with pytest.raises(SystemExit):
        p.parse_args(["--cohort", "seaad"])


def _cfg_args(tmp_path):
    """Args built from the REAL parser, so a new argument arrives populated."""
    args = mod.build_parser().parse_args([])
    args.metadata_path = tmp_path / "meta"
    args.precomputed_dir = tmp_path / "pre"
    return args


def test_build_cfg_merges_default_yaml_rather_than_only_assigning_the_two_paths(tmp_path):
    """The defect that kept this driver unrun: `canonical.yaml` alone lacks
    `data.metadata_path`, so the fold loader died on it.

    Asserting only that the two assigned keys exist CANNOT catch a dropped merge,
    because `set_struct(False)` creates them on assignment. So this pins a key that
    ONLY `configs/default.yaml` supplies and that the driver never assigns.
    """
    cfg = mod.build_cfg(_cfg_args(tmp_path))
    assert cfg.data.cell_type_column == "supercluster_name", (
        "a key supplied only by configs/default.yaml is missing, so the merge was "
        "dropped; the two assigned data paths would still be present without it"
    )


def test_build_cfg_forces_a_deterministic_head_over_the_inherited_bayesian(tmp_path):
    """The merged config would be `head.type: bayesian` without the override.

    It comes from `configs/default.yaml`; `canonical.yaml` does not set it at all, so
    the value is INHERITED rather than declared by the canonical config. A stochastic
    head would put sampling noise into the very composite R2 the knob calibration
    targets, and would differ from the occlusion arms this control exists to license.
    """
    from omegaconf import OmegaConf

    merged = OmegaConf.merge(
        OmegaConf.load(mod._WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(mod._WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml"),
    )
    assert merged.model.head.type == "bayesian", (
        "the merged config no longer inherits a bayesian head, so this test no longer "
        "proves the override does anything; re-derive the expected value"
    )
    assert mod.build_cfg(_cfg_args(tmp_path)).model.head.type == "deterministic"


def test_build_cfg_takes_both_data_paths_from_the_args(tmp_path):
    """default.yaml ships PLACEHOLDER paths, so the args must win. `_load_base_context`
    reads the args directly while the fold loader reads cfg, so the two routes have to
    agree or the run silently mixes cohorts."""
    args = _cfg_args(tmp_path)
    cfg = mod.build_cfg(args)
    assert cfg.data.metadata_path == str(args.metadata_path)
    assert cfg.data.precomputed_dir == str(args.precomputed_dir)
    assert "path/to/your" not in cfg.data.metadata_path
