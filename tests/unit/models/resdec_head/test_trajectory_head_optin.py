"""The trajectory head is opt-in, and the checkpoint seam in both directions.

THE FAILURE THIS FILE EXISTS FOR HAS ALREADY HAPPENED IN THIS PROJECT. A module that only ever ran
during training still entered the checkpoint, because ``state_dict()`` walks every registered
submodule, and ``strict=True`` then broke in every deployed loader. So the tests below are not about
whether the rate readout works; they are about what it does to the checkpoint of an arm that never
asked for it, and what happens when the two arms' checkpoints cross.
"""
from __future__ import annotations

import pytest
import torch

from src.models.resdec_head.resdec_mhe_head import ResDecMHEHead


def _head(trajectory: bool, seed: int = 7) -> ResDecMHEHead:
    torch.manual_seed(seed)
    h = ResDecMHEHead(d_subject=16, d_metadata=8, n_heads=2, trajectory=trajectory)
    h.eval()
    return h


def _inputs(B: int = 6, d: int = 16):
    g = torch.Generator().manual_seed(3)
    return torch.randn(B, d, generator=g), torch.randn(B, 8, generator=g)


def test_default_head_builds_no_rate_module_and_gains_no_state_key():
    """The opt-in contract, at the level of the checkpoint rather than the forward."""
    plain, traj = _head(False), _head(True)
    assert not hasattr(plain, "rate_readout")
    assert hasattr(traj, "rate_readout")

    plain_keys = set(plain.state_dict())
    traj_keys = set(traj.state_dict())
    assert not any(k.startswith("rate_readout") for k in plain_keys)
    assert traj_keys - plain_keys == {"rate_readout.weight", "rate_readout.bias"}
    assert plain_keys - traj_keys == set()


def test_default_head_emits_no_rate_key_and_the_trajectory_head_does():
    z, md = _inputs()
    with torch.no_grad():
        plain_out = _head(False)(z, md)
        traj_out = _head(True)(z, md)
    assert "rate" not in plain_out
    assert traj_out["rate"].shape == (z.shape[0],)


def test_turning_the_arm_on_does_not_move_the_level_output():
    """The rate readout is a second head on the SAME latent, not a change to the level path.

    Both heads are seeded identically and the rate readout is constructed LAST, so the level path's
    parameters are drawn from the same RNG state in both. If that stops being true the level half
    of this arm is no longer comparable with the deployed arm, and the comparison the arm exists
    for quietly stops meaning what it says.
    """
    z, md = _inputs()
    with torch.no_grad():
        plain_out = _head(False)(z, md)
        traj_out = _head(True)(z, md)
    assert torch.equal(plain_out["prediction"], traj_out["prediction"])
    assert torch.equal(plain_out["latent_1"], traj_out["latent_1"])


def test_a_deployed_checkpoint_loads_strict_into_a_trajectory_head_only_with_the_new_keys():
    """Forward direction: the level-only checkpoint is missing the rate readout, and says so."""
    plain, traj = _head(False), _head(True)
    with pytest.raises(RuntimeError, match="rate_readout"):
        traj.load_state_dict(plain.state_dict(), strict=True)
    # and non-strict leaves the level path loadable, which is what an inference driver needs
    missing, unexpected = traj.load_state_dict(plain.state_dict(), strict=False)
    assert sorted(missing) == ["rate_readout.bias", "rate_readout.weight"]
    assert unexpected == []


def test_a_trajectory_checkpoint_into_a_level_only_head_is_the_case_the_module_hook_handles():
    """Reverse direction, and the reason ResDecLightningModule.on_load_checkpoint exists.

    A level-only head refuses the extra keys under strict loading. The fix belongs in the module's
    load hook, which drops them, and NEVER in a consumer loosened to strict=False: loosening would
    also stop catching every other unexpected key, which is the whole value of the check.
    """
    plain, traj = _head(False), _head(True)
    with pytest.raises(RuntimeError, match="rate_readout"):
        plain.load_state_dict(traj.state_dict(), strict=True)

    dropped = {k: v for k, v in traj.state_dict().items()
               if not k.startswith("rate_readout.")}
    plain.load_state_dict(dropped, strict=True)


def test_the_rate_reads_the_last_present_stage_latent():
    """At n_stages 1 that is h_1, the same latent the level readout reads."""
    torch.manual_seed(5)
    h = ResDecMHEHead(d_subject=16, d_metadata=8, n_heads=2, n_stages=2, trajectory=True)
    h.eval()
    z, md = _inputs()
    with torch.no_grad():
        out = h(z, md)
    want = h.rate_readout(out["latent_2"]).squeeze(-1)
    assert torch.equal(out["rate"], want)
