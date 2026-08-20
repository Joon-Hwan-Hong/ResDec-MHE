"""Build a NESTED splits file so checkpoint selection stops happening on the scored fold.

THE DEFECT THIS FIXES (D568, D570). `train.py` builds `ModelCheckpoint(monitor="val/r2")` and the
early-stopping callback monitors the same key, while `val` IS the fold that the reported R2 is
computed on. `outputs/splits.json` carries `n_test: 0`, so nothing external bounds it. The proof is
in the filename: fold 0's checkpoint is `best-3-0.4824.ckpt` and fold 0's reported R2 is 0.4824.

Measured cost of that selection, across all five canonical seeds on raw cognition:

    best-epoch (reported) 0.4656    final-epoch 0.3787    TabPFN 0.4189
    reported margin over TabPFN +0.0467, like-for-like -0.0402. THE SIGN FLIPS.

And on the residual arms it is worse: copath_all falls from +0.1685 to +0.0075 with three of five
folds negative, against its own stacked TabPFN base of +0.1407.

THE FIX, AND WHY IT IS THIS ONE. Three options were available.
  * Report final-epoch. No code change, but final-epoch has no early stopping at all and the training
    comment in `train.py` records that every fold overfits past about epoch 8, so this is a different
    bias, not an unbiased answer.
  * Split each fold's VAL set in two, half for selection and half for scoring. This halves the scored
    n from 103 to about 51 and would make every downstream comparison noisier.
  * NESTED INNER VALIDATION, taken here. Carve the selection set out of the fold's TRAIN portion. The
    scored fold is untouched at its full n, and the checkpoint is chosen on donors the score never
    sees. This is the standard construction and it costs only training rows.

WHAT THIS SCRIPT DOES AND DOES NOT DO. It writes a splits file ONLY. It does not train, and it does
not change any existing artifact. The scored fold definitions are copied VERBATIM from the canonical
file, so a run against this file is directly comparable to the canonical one on the same donors.

HOW THE FULL FIX RUNS, since this file is only step one:
  1. this script                -> outputs/splits_nested.json
  2. train.py --splits-path outputs/splits_nested.json
       checkpoint and early stopping now monitor the INNER val, disjoint from the scored fold
  3. reinfer_best_ckpt.py with the CANONICAL splits
       scores that checkpoint on the true fold val, giving an honest R2 at the full n
  4. re-score every baseline the same way, because a margin is only meaningful between two arms
     measured with the same selection rule

THE GUARDS BELOW ARE THE POINT. A nested split is worthless if the inner set leaks into the scored
fold, so disjointness is ASSERTED per fold rather than assumed, and the script refuses to write if
any assertion fails.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SRC = ROOT / "outputs/splits.json"
DST = ROOT / "outputs/splits_nested.json"
INNER_FRAC = 0.15          # of the fold's TRAIN portion
SEED = 20260819


def main() -> int:
    s = json.loads(SRC.read_text())
    folds = s["folds"]
    rng = np.random.default_rng(SEED)
    out_folds, report = [], []

    for k, f in enumerate(folds):
        train = list(f["train"])
        val = list(f["val"])                       # the SCORED fold, copied verbatim, never touched
        n_inner = int(round(len(train) * INNER_FRAC))
        idx = rng.permutation(len(train))
        inner_val = sorted(train[i] for i in idx[:n_inner])
        inner_train = sorted(train[i] for i in idx[n_inner:])

        # ---- guards. Any failure means the nested design is broken, so refuse to write. ----
        assert set(inner_val) & set(val) == set(), f"fold {k}: inner-val leaks into the SCORED fold"
        assert set(inner_train) & set(val) == set(), f"fold {k}: inner-train leaks into the SCORED fold"
        assert set(inner_train) & set(inner_val) == set(), f"fold {k}: inner train/val overlap"
        assert set(inner_train) | set(inner_val) == set(train), f"fold {k}: inner split lost donors"
        assert len(inner_val) > 0, f"fold {k}: empty inner-val"

        out_folds.append({"train": inner_train, "val": inner_val,
                          "scored_val_from_canonical": val})
        report.append({"fold": k, "canonical_train": len(train), "canonical_scored_val": len(val),
                       "inner_train": len(inner_train), "inner_val": len(inner_val),
                       "inner_val_x_scored_val": 0})

    payload = {
        "holdout_test": s.get("holdout_test", []),
        "train_val_pool": s.get("train_val_pool", []),
        "folds": out_folds,
        "metadata": {
            **s.get("metadata", {}),
            "derived_from": str(SRC),
            "purpose": ("NESTED selection split. 'val' here is an INNER validation set carved from the "
                        "canonical fold's TRAIN portion, used ONLY for ModelCheckpoint and early "
                        "stopping. It is disjoint from the canonical scored fold, which is preserved "
                        "verbatim under 'scored_val_from_canonical'. Score with reinfer against the "
                        "CANONICAL splits, never against this file."),
            "inner_frac": INNER_FRAC,
            "seed": SEED,
            "fixes": "D568 / D570 epoch-selection on the scored fold",
        },
    }
    DST.write_text(json.dumps(payload, indent=2))

    print(f"wrote {DST}")
    print(f"{'fold':>4s} {'canon_train':>12s} {'scored_val':>11s} {'inner_train':>12s} {'inner_val':>10s} {'leak':>5s}")
    for r in report:
        print(f"{r['fold']:4d} {r['canonical_train']:12d} {r['canonical_scored_val']:11d} "
              f"{r['inner_train']:12d} {r['inner_val']:10d} {r['inner_val_x_scored_val']:5d}")
    tot_scored = sum(r["canonical_scored_val"] for r in report)
    print(f"\n  scored donors preserved at full n: {tot_scored} (canonical total)")
    print(f"  training rows given up per fold  : {report[0]['inner_val']} of {report[0]['canonical_train']}"
          f" ({100*INNER_FRAC:.0f} percent)")
    print("  every inner-val x scored-val intersection asserted EMPTY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
