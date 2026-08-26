"""Did the deployed interpretability suite RECOVER the planted cell type?

THE READOUT. For each arm, run the deployed residual-arm LOCO (occlude the encoder's input, TabPFN base
held fixed) using THAT ARM's checkpoints against THAT ARM's tensors, then compare the planted cell
type's importance to its value in the unplanted CONTROL arm trained through the identical code path.

    recovery = LOCO(planted cell type | planted arm) - LOCO(planted cell type | control arm)

**READ IT AGAINST THE OBSERVED SPAN, NOT AGAINST ZERO.** The real per-cell-type LOCO deltas span
0.00409 across the whole roster, so a recovery far larger than that proves only that the pipeline works
in a regime no real signal occupies. The reportable question is whether recovery is detectable at
planted effect sizes COMPARABLE to the observed span.

**AND AGAINST THE OTHER CELL TYPES IN THE SAME ARM.** A planted arm whose every cell type moves is
showing drift, not recovery. The rank of the planted cell type within its own arm is therefore reported
beside the magnitude, and the non-planted cell types' movement is the arm's own internal null.

**WHY --precomputed-dir IS EXPLICIT HERE.** `loco_rank_stability.py` hardcodes `data/precomputed`,
which is correct for its own use and wrong for this one: pairing planted checkpoints with unplanted
tensors would silently score the wrong thing at rc=0. This is the third parameterisation of that shape
found in two days, so the argument is required rather than defaulted.

NO TRAINING. Reads checkpoints produced by `.scratchpad/planted/train_lane.sh`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))

from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402
from _fold_loader import load_fold_model_and_val_batches  # noqa: E402

import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location('lrs', ROOT / 'scripts/audit/loco_rank_stability.py')
LRS = _ilu.module_from_spec(_spec)
try:
    _spec.loader.exec_module(LRS)
except SystemExit:
    pass

COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/plant_signal_readout.json"
OBSERVED_SPAN = 0.00409     # the real roster's per-cell-type LOCO span, control doc 1.4


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def loco_for_arm(pred_root: Path, precomputed_dir: Path, splits: str, folds: int,
                 device) -> np.ndarray:
    """Per-cell-type mean-over-folds LOCO delta (canonical minus occluded) for one arm."""
    n_ct, acc = None, None
    for fold in range(folds):
        cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"),
                              OmegaConf.load("configs/resdec_mhe/canonical.yaml"))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
        cfg.data.precomputed_dir = str(precomputed_dir)
        ck = pick_max_r2_ckpt(Path(pred_root) / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, splits, fold, device, to_float=True, collect_val_batches=True)
        model.eval()
        base = np.load(ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
        bmap = {str(s): float(v) for s, v in zip(base["val_subject_ids"], base["y_tabpfn"])}
        sids = [str(s) for b in batches for s in b["subject_ids"]]
        b_arr = np.array([bmap[s] for s in sids])
        y = np.concatenate([b["cognition"].detach().cpu().numpy().reshape(-1) for b in batches])

        # REUSE the deployed residual-arm predictor rather than reimplementing occlusion.
        # The first version of this script did reimplement it and got TWO things wrong: the model
        # returns a DICT (the prediction is out["prediction"]), and the batch key is
        # `region_pseudobulk`, not the `region_<N>_pseudobulk` that appears in the .pt files on disk.
        # Globbing for the on-disk name matched nothing in the batch, so the region path would have
        # been left UNOCCLUDED and the arm would have scored a partial occlusion at rc=0.
        def predict(drop=()):
            return LRS.predict(model, batches, device, drop=drop)

        if n_ct is None:
            n_ct = int(batches[0]["pseudobulk"].shape[1])
            acc = np.zeros(n_ct)
        canon_r2 = r2(y, b_arr + predict())
        for c in range(n_ct):
            acc[c] += (canon_r2 - r2(y, b_arr + predict(drop=(c,)))) / folds
        print(f"    fold {fold}: {len(y)} donors, canonical R2 {canon_r2:+.4f}", flush=True)
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return acc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms-root", type=Path, default=ROOT / "outputs/planted")
    ap.add_argument("--planted-root", type=Path, default=ROOT / "data/planted")
    ap.add_argument("--splits-path", default="outputs/splits.json")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]

    arms = sorted(p.name for p in args.arms_root.iterdir() if p.is_dir())
    if "CONTROL" not in arms:
        raise SystemExit(f"no CONTROL arm under {args.arms_root}; the comparison needs it.")
    print(f"arms: {arms}\n", flush=True)

    loco, meta = {}, {}
    for arm in arms:
        pre = ROOT / "data/precomputed" if arm == "CONTROL" else args.planted_root / arm
        if not pre.exists():
            print(f"  {arm}: {pre} missing, skipped"); continue
        # COUNT FOLDS WITH A USABLE CHECKPOINT, NOT CHECKPOINT FILES. Each fold writes TWO files
        # (best-*.ckpt and last.ckpt), so a file count of >= folds passes after only 3 of 5 folds and
        # would score a partly-trained arm at rc=0. Every fold this readout will actually load must
        # have a best-* checkpoint before the arm is eligible.
        missing = [f for f in range(args.folds)
                   if not list((args.arms_root / arm / f"fold{f}" / "checkpoints").glob("best-*.ckpt"))]
        if missing:
            print(f"  {arm}: folds {missing} have no best-* checkpoint yet, skipped"); continue
        print(f"  {arm} (tensors {pre.name})", flush=True)
        loco[arm] = loco_for_arm(args.arms_root / arm, pre, args.splits_path, args.folds, device)
        if arm != "CONTROL":
            meta[arm] = json.loads((args.planted_root / arm / "PLANTED.json").read_text())

    if "CONTROL" not in loco:
        raise SystemExit("the CONTROL arm produced no LOCO vector; stop.")
    ctrl = loco["CONTROL"]

    rows = {}
    print(f"\n{'arm':<22}{'planted CT':<26}{'alpha':>7}{'control':>10}{'planted':>10}"
          f"{'recovery':>11}{'/span':>8}{'rank':>6}")
    for arm in sorted(meta):
        c = meta[arm]["cell_type_index"]
        rec = float(loco[arm][c] - ctrl[c])
        order = sorted(present, key=lambda k: -loco[arm][k])
        rank = order.index(c) + 1
        others = np.array([loco[arm][k] - ctrl[k] for k in present if k != c])
        rows[arm] = {
            "planted_cell_type": meta[arm]["cell_type"], "cell_type_index": c,
            "alpha_achieved": meta[arm]["alpha_achieved_mean"],
            "median_cells": meta[arm]["median_cells"],
            "loco_control": float(ctrl[c]), "loco_planted": float(loco[arm][c]),
            "recovery": rec, "recovery_over_observed_span": rec / OBSERVED_SPAN,
            "rank_within_arm": rank, "n_present": len(present),
            "other_cell_types_shift_mean": float(others.mean()),
            "other_cell_types_shift_sd": float(others.std()),
            "z_against_other_cell_types": float((rec - others.mean()) / others.std())
            if others.std() > 0 else float("nan"),
        }
        print(f"{arm:<22}{meta[arm]['cell_type'][:25]:<26}"
              f"{meta[arm]['alpha_achieved_mean']:>+7.3f}{ctrl[c]:>+10.5f}{loco[arm][c]:>+10.5f}"
              f"{rec:>+11.5f}{rec/OBSERVED_SPAN:>8.1f}{rank:>4}/{len(present)}")

    print(f"\n  'recovery' is planted minus control for the SAME cell type. '/span' expresses it in "
          f"units of the real roster's observed LOCO span ({OBSERVED_SPAN}).")
    print(f"  'rank' is the planted cell type's position within its own arm, so a recovery that does "
          f"not move it up the ordering is not a recovery the suite would report.")
    print(f"  Every arm's OTHER cell types also shift; that is the arm's internal null and its mean "
          f"and sd are in the artifact, with the planted type's z against it.")

    OUT.write_text(json.dumps({
        "observed_span_reference": OBSERVED_SPAN,
        "per_arm": rows,
        "loco_vectors": {a: {names[k]: float(v[k]) for k in present} for a, v in loco.items()},
        "estimand": ("Residual-arm LOCO (encoder input occluded, TabPFN base FIXED) computed per arm "
                     "with that arm's own checkpoints AND that arm's own tensors. Recovery is the "
                     "planted cell type's LOCO delta minus its value in the unplanted CONTROL arm "
                     "trained through the identical code path."),
        "bounds": ("The planted signal lives in the pseudobulk row and its region images, which is "
                   "exactly what LOCO occludes, so this calibrates the instrument ON THE ROUTE IT "
                   "USES and is silent about the cell_data and CCC-edge routes occlusion leaves open "
                   "(D635). One seed per arm, so arm-to-arm differences carry the seed variance "
                   "measured at +0.3415 cross-seed ordering agreement (EXP-269); read the effect-size "
                   "TREND across alpha rather than any single arm."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
