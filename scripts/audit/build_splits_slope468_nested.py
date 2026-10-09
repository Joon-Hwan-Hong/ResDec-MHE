"""Nested selection splits for the 468-donor historical-decline target.

The cognitive-level nested headline (outputs/audit_nested_v2, `run_nested_pilot_v2.sh`) selects
epochs on an INNER validation set carved from each canonical fold's training donors
(`outputs/splits_nested.json`: inner_frac 0.15, seed 20260819), and scores the canonical fold,
which selection never saw. The decline target is undefined for the 48 donors with fewer than three
dated assessments, and `outputs/splits_slope468.json` drops them from every fold without moving
anyone. This file applies the same restriction to the nested splits: every inner-train, inner-val
and scored donor sits exactly where it sat in `splits_nested.json`, minus the 48. Re-carving the
inner set on the 468 would change which donors select the epoch for a reason unrelated to the
target; restricting keeps the selection rule the headline's.

Asserted: for every fold, inner-train and inner-val are disjoint, their union is the slope468
fold's training set, and the scored set equals the slope468 fold's validation set.

RUN: .venv/bin/python scripts/audit/build_splits_slope468_nested.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NESTED = ROOT / "outputs/splits_nested.json"
SLOPE = ROOT / "outputs/splits_slope468.json"
OUT = ROOT / "outputs/splits_slope468_nested.json"


def derive(nested: dict, slope: dict) -> dict:
    keep = {str(s) for s in slope["train_val_pool"]}
    folds = []
    for f, (nf, sf) in enumerate(zip(nested["folds"], slope["folds"])):
        tr = [s for s in nf["train"] if str(s) in keep]
        va = [s for s in nf["val"] if str(s) in keep]
        sc = [s for s in nf["scored_val_from_canonical"] if str(s) in keep]
        if set(tr) & set(va):
            raise AssertionError(f"fold {f}: inner train and inner val overlap")
        if set(tr) | set(va) != set(sf["train"]):
            raise AssertionError(f"fold {f}: inner train + inner val != slope468 training donors")
        if set(sc) != set(sf["val"]):
            raise AssertionError(f"fold {f}: scored donors != slope468 validation donors")
        folds.append({"train": tr, "val": va, "scored_val_from_canonical": sc})
    meta = dict(nested["metadata"])
    meta.update({"n_subjects": len(keep), "derived_from": [str(NESTED.relative_to(ROOT)),
                                                          str(SLOPE.relative_to(ROOT))],
                 "derivation": "splits_nested.json restricted to the 468 donors of "
                               "splits_slope468.json; no donor moved between inner train, inner "
                               "val or scored fold",
                 "n_excluded": len(nested["train_val_pool"]) - len(keep)})
    return {"holdout_test": [], "train_val_pool": [s for s in nested["train_val_pool"] if str(s) in keep],
            "folds": folds, "metadata": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    out = derive(json.loads(NESTED.read_text()), json.loads(SLOPE.read_text()))
    if a.out.exists():
        if json.loads(a.out.read_text()) != out:
            raise SystemExit(f"{a.out} exists with different content; refusing to overwrite")
        print(f"{a.out} already current")
        return
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for f, fo in enumerate(out["folds"]):
        print(f"  fold {f}: inner train {len(fo['train'])}, inner val {len(fo['val'])}, "
              f"scored {len(fo['scored_val_from_canonical'])}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
