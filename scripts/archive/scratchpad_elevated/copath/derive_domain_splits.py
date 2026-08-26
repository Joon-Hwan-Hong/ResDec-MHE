"""Derive per-domain fold splits for the five cognitive-domain resilience arms.

THE PROBLEM THIS SOLVES. Three of the five domain residual targets are undefined for a few donors
(cogn_po_lv 509 of 516, cogn_ps_lv 511, cogn_se_lv 514; cogn_ep_lv and cogn_wo_lv are complete). The
default `outputs/splits.json` assumes all 516. Training against it would hand the model folds
containing donors with no target.

The launcher's own head comment states the house rule for exactly this case: "a target can be
undefined for some subjects ... and the honest handling is to drop them from the folds rather than
impute or silently fall back". The cognitive-slope arm already follows it via
`outputs/splits_slope468.json`. This script does the same, per domain.

WHAT IT DOES NOT DO. It does not re-stratify or re-balance. It takes the EXISTING folds and removes
the undefined donors from each list, so fold membership for every retained donor is byte-identical to
the shipped 516-donor splits. That keeps the domain arms comparable to copath_all on fold assignment,
which is the whole point of an arm that differs in one variable. Re-drawing folds would add a second
difference.

A per-fold n is printed for every arm because the fold sizes now differ between arms, and any
downstream number must carry the n it was computed on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
BASE_SPLITS = ROOT / "outputs/splits.json"
DOMAINS = ["cogn_ep_lv", "cogn_po_lv", "cogn_ps_lv", "cogn_se_lv", "cogn_wo_lv"]


def defined_subjects(cache: Path) -> set[str]:
    """Donors whose residual target is present AND finite in every fold of this arm.

    Every fold is checked, not just fold 0: a donor dropped from one fold's residualisation but not
    another would otherwise slip through and appear in folds where it has no target.
    """
    keep: set[str] | None = None
    for f in range(5):
        z = np.load(cache / f"residual_target_fold{f}.npz", allow_pickle=True)
        ids = np.array([str(s) for s in z["subject_ids"]])
        tgt = np.asarray(z["target"], dtype=float)
        ok = set(ids[np.isfinite(tgt)])
        keep = ok if keep is None else (keep & ok)
    return keep or set()


def main() -> None:
    base = json.loads(BASE_SPLITS.read_text())
    n_base = len(base["train_val_pool"])
    print(f"base splits: {n_base} donors, {len(base['folds'])} folds")

    for d in DOMAINS:
        cache = ROOT / f"outputs/canonical/cogn_residual/domain_{d}/cache"
        keep = defined_subjects(cache)
        dropped = n_base - len(set(base["train_val_pool"]) & keep)

        if dropped == 0:
            print(f"  domain_{d}: {len(keep)} defined, 0 dropped -> reuse outputs/splits.json")
            continue

        out = {
            "holdout_test": [s for s in base["holdout_test"] if s in keep],
            "train_val_pool": [s for s in base["train_val_pool"] if s in keep],
            "folds": [
                {"train": [s for s in f["train"] if s in keep],
                 "val": [s for s in f["val"] if s in keep]}
                for f in base["folds"]
            ],
            "metadata": {
                **base.get("metadata", {}),
                "derived_from": "outputs/splits.json",
                "derived_for": f"domain_{d}",
                "rule": (
                    "donors whose residual target is non-finite or absent in ANY fold are removed "
                    "from every list; fold membership of retained donors is unchanged"
                ),
                "n_before": n_base,
                "n_after": len(out_pool := [s for s in base["train_val_pool"] if s in keep]),
                "n_dropped": n_base - len(out_pool),
            },
        }
        path = ROOT / f"outputs/splits_domain_{d}.json"
        path.write_text(json.dumps(out, indent=2))
        per_fold = [len(f["val"]) for f in out["folds"]]
        print(
            f"  domain_{d}: {len(out['train_val_pool'])} kept, {dropped} dropped "
            f"-> {path.name} | per-fold val n {per_fold}"
        )


if __name__ == "__main__":
    main()
