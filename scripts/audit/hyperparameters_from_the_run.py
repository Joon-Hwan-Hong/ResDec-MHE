"""Check the ledger's training hyperparameters against what the RUN recorded, not what a file says.

THE DEFECT THIS ANSWERS. `gradient_clip = 1.0` certified green for the life of the manuscript
because it sourced from `training.gradient_clip_val` in `configs/default.yaml`, and the ledger's
contract is that a number reproduces from a named artifact. A config file is a valid artifact
whether or not the deployed code reads it, and `scripts/resdec_mhe/training/train.py` never passes
that key to its Trainer. The gate certified a hyperparameter that was not in force.

WHAT I TRIED FIRST AND THREW AWAY. Searching the deployed sources for a read of each config key.
It reported every key as read, `gradient_clip_val` included, whose only match was a validation
table in `src/utils/config.py`. A grep cannot tell a mention from a consumption, so that check
would have certified the defect it was written to find. It is deleted rather than weakened.

WHAT IS ACTUALLY CHECKABLE. A run leaves its own record. The deployed checkpoint's optimizer state
carries the learning rate and weight decay the optimiser was built with, so those two can be read
back from the run instead of from a file. Where the run records a value, the ledger should source
it there, and this reports every case where the two disagree.

WHAT IT CANNOT REACH, stated so the coverage is not overread. Batch size, epoch caps, patience,
warmup and dropout leave no trace in the checkpoint, so for those the config remains the only
source and the gap the gradient-clip defect exposed is still open for them. Naming them here is
the point: the reader learns which numbers are run-verified and which are file-declared.

RUN: .venv/bin/python scripts/audit/hyperparameters_from_the_run.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "docs/manuscript/derived_numbers.json"
OUT = ROOT / "outputs/canonical/hyperparameters_from_the_run.json"

# What the optimizer state actually carries, mapped to the ledger entry that claims it.
FROM_OPTIMIZER = {"learning_rate": "initial_lr", "weight_decay": "weight_decay"}
# Stated in the Methods, recorded nowhere the run leaves behind.
FILE_DECLARED_ONLY = ["max_epochs", "early_stopping_patience", "batch_size", "warmup_epochs",
                      "dropout", "hvg_per_population", "counts_per_nucleus", "min_cells_per_gene",
                      "max_nuclei_per_cell_type", "d_embed", "inducing_points"]


def main() -> None:
    cfg = json.loads(DERIVED.read_text())["configuration"]
    ck = sorted(glob.glob(str(ROOT / "outputs/canonical/p5_canonical_seed42/fold0/checkpoints/best*.ckpt")))
    if not ck:
        raise RuntimeError("no deployed seed-42 fold-0 checkpoint found")
    state = torch.load(ck[0], map_location="cpu", weights_only=False)
    pg = state["optimizer_states"][0]["param_groups"][0]

    checked, disagree = [], []
    for entry, key in FROM_OPTIMIZER.items():
        claimed = cfg[entry]["value"]
        recorded = pg[key]
        ok = abs(float(claimed) - float(recorded)) <= 1e-12 * max(1.0, abs(float(recorded)))
        checked.append({"entry": entry, "ledger_value": claimed, "run_value": recorded,
                        "agrees": bool(ok)})
        if not ok:
            disagree.append(entry)

    payload = {
        "estimand": "Whether each training hyperparameter the ledger certifies matches what the "
                    "deployed run recorded, for the ones a run records at all.",
        "checkpoint": str(Path(ck[0]).relative_to(ROOT)),
        "run_verified": checked,
        "n_disagreements": len(disagree),
        "file_declared_only": FILE_DECLARED_ONLY,
        "why_that_list_matters": "These leave no trace in the checkpoint, so the config file is "
                                 "their only source and the gap that let gradient_clip certify a "
                                 "hyperparameter the trainer never applied is still open for them.",
        "gradient_clip": "removed from the ledger and from the manuscript: the deployed entry "
                         "point scripts/resdec_mhe/training/train.py passes no gradient_clip_val, "
                         "and pytorch-lightning's default is None.",
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    for c in checked:
        print(f"  {c['entry']:24s} ledger {c['ledger_value']:<10} run {c['run_value']:<10} "
              f"{'agree' if c['agrees'] else 'DISAGREE'}")
    print(f"  {len(FILE_DECLARED_ONLY)} further entries are file-declared and not run-verified")
    if disagree:
        raise RuntimeError(f"ledger disagrees with the run on: {disagree}")


if __name__ == "__main__":
    main()
