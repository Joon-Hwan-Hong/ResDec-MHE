"""Capture, or check, the deployed arm's forward output around the trajectory-head change.

WHY THIS EXISTS AND WHY IT IS A VALUE COMPARISON. The trajectory head is opt-in: an arm that does
not set ``model.resdec_head.trajectory`` must run the code path it runs today. That claim is about a
COMPUTED VALUE after pure code motion, with no arithmetic reordered, no device change and no RNG
change, so the correct instrument is equality on the value rather than a tolerance and rather than a
digest of a serialised file. Both halves are recorded here:

  * the HEAD forward, ``ResDecMHEHead(z, metadata)``, on a fixed seed and a fixed input;
  * the whole MODULE forward, encoder included, on the canonical dummy batch.

The head half is the tight one, since that is the module the change edits. The module half exists
because a config-driven branch can be added in the head and still change what the module builds.

Also captured: the full ``state_dict()`` KEY LIST, because the failure this project has already paid
for is a submodule entering the checkpoint and breaking ``strict=True`` in every deployed loader.
A key list that grows for an arm that did not ask for the feature is that failure, and it is checked
here rather than asserted in prose.

THE THREAD COUNT IS PART OF THE COMPARISON AND IT FALSE-ALARMED ONCE. The encoder half runs CPU
BLAS and OpenMP kernels whose reduction ORDER depends on how many threads they use, so the same code
at ``OMP_NUM_THREADS=2`` and ``=4`` differs at about 1e-7. That is reassociation, not a code change,
and reading it as one wastes exactly the kind of time this project has already lost to a byte-level
comparison. So the thread count is recorded in the baseline and a mismatched check is REFUSED with
the reason rather than reported as a difference.

RUN, before the change:  ./py scripts/audit/trajectory_head_unchanged_check.py --write
RUN, after the change:   ./py scripts/audit/trajectory_head_unchanged_check.py --check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from src.models.resdec_head.resdec_mhe_head import ResDecMHEHead  # noqa: E402
from src.training.resdec_lightning_module import ResDecLightningModule  # noqa: E402
from tests.conftest import _build_canonical_batch  # noqa: E402

OUT = _ROOT / ("outputs/canonical/cogn_residual/trajectory_copath_all/verify/"
               "deployed_forward_baseline.npz")
SEED = 20260909


def _canonical_config():
    """The deployed-shaped config the existing module tests build, with no trajectory key."""
    base = OmegaConf.load(_ROOT / "configs/default.yaml")
    OmegaConf.set_struct(base, False)
    OmegaConf.set_struct(base.model, False)
    base.model.n_genes = 4785
    base.model.n_cell_types = 31
    base.model.head = OmegaConf.create({"type": "deterministic", "d_hidden": 32})
    base.model.resdec_head = OmegaConf.create({"d_metadata": 8, "n_heads": 4})
    base.training.lr = 0.0015
    base.training.weight_decay = 5.6e-6
    return base


def capture() -> dict[str, np.ndarray]:
    torch.manual_seed(SEED)
    head = ResDecMHEHead(d_subject=64, d_metadata=8, n_heads=4)
    head.eval()
    g = torch.Generator().manual_seed(SEED)
    z = torch.randn(24, 64, generator=g)
    md = torch.randn(24, 8, generator=g)
    with torch.no_grad():
        head_out = head(z, md)

    torch.manual_seed(SEED)
    mod = ResDecLightningModule(_canonical_config())
    mod.eval()
    batch = _build_canonical_batch(
        batch_size=2, n_genes=4785, cells_per_ct=10, edges_per_subj=50,
    )
    with torch.no_grad():
        mod_out = mod(batch)

    return {
        "torch_num_threads": np.array([torch.get_num_threads()]),
        "head_prediction": head_out["prediction"].numpy(),
        "head_stage_1": head_out["stage_1"].numpy(),
        "head_latent_1": head_out["latent_1"].numpy(),
        "head_out_keys": np.array(sorted(head_out), dtype=object),
        "head_state_keys": np.array(sorted(head.state_dict()), dtype=object),
        "module_prediction": mod_out["prediction"].numpy(),
        "module_latent_1": mod_out["latent_1"].numpy(),
        "module_state_keys": np.array(sorted(mod.state_dict()), dtype=object),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Capture the baseline and write it.")
    ap.add_argument("--check", action="store_true", help="Recapture and compare against it.")
    args = ap.parse_args()
    if args.write == args.check:
        ap.error("pass exactly one of --write / --check")

    cur = capture()
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        np.savez(OUT, **cur)
        print(f"[WROTE] {OUT}")
        for k, v in cur.items():
            if v.dtype == object:
                print(f"  {k}: {len(v)} entries")
            else:
                print(f"  {k}: shape {v.shape} sum {float(v.sum()):+.10f}")
        return 0

    if not OUT.exists():
        raise FileNotFoundError(f"no baseline at {OUT}; run with --write before the change")
    ref = np.load(OUT, allow_pickle=True)
    if "torch_num_threads" in ref.files:
        want, got = int(ref["torch_num_threads"][0]), int(cur["torch_num_threads"][0])
        if want != got:
            print(
                f"REFUSING TO COMPARE: the baseline was captured with torch using {want} threads "
                f"and this run uses {got}. CPU BLAS and OpenMP reductions associate differently at "
                f"different thread counts, so the two would differ at about 1e-7 for reasons that "
                f"have nothing to do with the code. Re-run with OMP_NUM_THREADS set so "
                f"torch.get_num_threads() is {want}."
            )
            return 2
    bad: list[str] = []
    for k in sorted(cur):
        if k == "torch_num_threads":
            continue
        if k not in ref.files:
            bad.append(f"{k}: absent from the baseline")
            continue
        a, b = ref[k], cur[k]
        if a.dtype == object or b.dtype == object:
            la, lb = [str(x) for x in a], [str(x) for x in b]
            if la != lb:
                bad.append(f"{k}: added {sorted(set(lb) - set(la))} removed "
                           f"{sorted(set(la) - set(lb))}")
            else:
                print(f"  {k}: {len(lb)} entries, identical")
            continue
        if a.shape != b.shape:
            bad.append(f"{k}: shape {a.shape} -> {b.shape}")
        elif not np.array_equal(a, b):
            bad.append(f"{k}: values differ, max |delta| {np.abs(a - b).max():.3e}")
        else:
            print(f"  {k}: shape {b.shape} EQUAL")
    for k in sorted(set(ref.files) - set(cur) - {"torch_num_threads"}):
        bad.append(f"{k}: present in the baseline, absent now")

    if bad:
        print("\nUNCHANGED CHECK FAILED:")
        for line in bad:
            print(f"  {line}")
        return 1
    print("\nUNCHANGED CHECK PASSED: every value and every state_dict key is identical.")
    print(json.dumps({"baseline": str(OUT), "seed": SEED}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
