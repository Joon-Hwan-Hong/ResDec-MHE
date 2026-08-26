"""Empirical per-sample-independence check for the SEA-AD residual (encoder) forward.

Verifies `deployed_residual_forward` (= f_hat_1, the residual sum the occlusion uses) gives
IDENTICAL per-donor output whether a region's donors are processed (a) as one batch, (b) in
sub-batches, or (c) one-at-a-time. If max|diff| ~ 0 across these, sub-batching the roster (the
proposed MEC-OOM fix) is results-identical / faithful, not a method change. Uses the EXACT
model-load + batch-build path of the real occlusion driver (eval mode -> dropout off).
"""
import os
os.environ.setdefault("SCIPY_ARRAY_API", "1")
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf

import scripts.resdec_mhe.whole_model.run_occlusion as rocc
from src.analysis.whole_model.occlusion import deployed_residual_forward
from src.analysis.whole_model.batch_provider import build_seaad_region_batch

REGION = "LEC"          # small region (34 donors) -> no OOM risk for the whole-batch arm
FOLD = 0
DEVICE = "cuda:0"
CONFIG = "configs/resdec_mhe/canonical.yaml"
PRED_ROOT = "outputs/canonical/p5_canonical_seed42"
SPLITS = "outputs/splits.json"
METADATA = "data/metadata_ROSMAP"
PRECOMP = "data/precomputed"
N = 12                  # donors to test (1 whole vs 3x4 sub vs 12x1 singleton)

pb_dir = Path("outputs/replication/seaad/pseudobulk") / REGION
donors = sorted(p.stem for p in pb_dir.glob("*.pt"))[:N]
print(f"[cfg] region={REGION} fold={FOLD} n_donors={len(donors)}")
print(f"[cfg] donors={donors}")

# Replicate run_occlusion.main() cfg construction EXACTLY (default.yaml base + canonical
# override + deterministic head + per-fold data.fold), else model.d_embed is missing.
cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.load(CONFIG))
OmegaConf.set_struct(cfg, False)
cfg.model.head.type = "deterministic"
cfg.data.fold = FOLD
cfg.data.metadata_path = METADATA
cfg.data.precomputed_dir = PRECOMP

ckpt = rocc.pick_max_r2_ckpt(Path(PRED_ROOT) / f"fold{FOLD}" / "checkpoints")
print(f"[load] {ckpt.name}")
model, _dm, _vb = rocc.load_fold_model_and_val_batches(
    cfg, ckpt, SPLITS, FOLD, DEVICE, collect_val_batches=False
)
print(f"[load] model.training={model.training} (expect False = eval, dropout off)")

splits = rocc.load_splits(SPLITS)
train_ids = splits["folds"][FOLD]["train"]
age_mean, age_std = rocc.compute_age_stats_from_training(Path(METADATA) / "metadata.csv", train_ids)
cohort = rocc.SeaadCohort.from_config(rocc._SEAAD_COHORT_CONFIG, region=REGION)


def fhat1(donor_list):
    batch = build_seaad_region_batch(
        REGION, cohort, donors=donor_list, age_mean=age_mean, age_std=age_std
    )
    batch_d = rocc.move_batch_to_device(batch, DEVICE)
    f = deployed_residual_forward(model, batch_d)
    sids = [str(s) for s in batch["subject_ids"]]
    return dict(zip(sids, np.asarray(f).ravel().astype(np.float64)))


whole = fhat1(donors)
sub = {}
for chunk in (donors[0:4], donors[4:8], donors[8:12]):
    sub.update(fhat1(chunk))
singleton = {}
for d in donors:
    singleton.update(fhat1([d]))


def cmp(a, b, name):
    common = sorted(set(a) & set(b))
    av = np.array([a[s] for s in common])
    bv = np.array([b[s] for s in common])
    md = float(np.max(np.abs(av - bv))) if common else float("nan")
    ok5 = bool(np.allclose(av, bv, atol=1e-5))
    ok4 = bool(np.allclose(av, bv, atol=1e-4))
    print(f"[{name}] n={len(common)} max|diff|={md:.3e} allclose(1e-5)={ok5} allclose(1e-4)={ok4}")
    return md


sf = sorted(whole)
print(f"[values] whole f_hat1 (first 6): {[round(whole[s], 6) for s in sf[:6]]}")
print(f"[values] f_hat1 range: min={min(whole.values()):.5f} max={max(whole.values()):.5f} "
      f"std={np.std(list(whole.values())):.5f}  (non-degenerate => spread > 0)")
cmp(whole, sub, "whole-vs-sub(4x3)")
cmp(whole, singleton, "whole-vs-singleton(1x12)")
cmp(sub, singleton, "sub-vs-singleton")
print("[done]")
