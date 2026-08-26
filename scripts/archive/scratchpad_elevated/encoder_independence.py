"""Option-1 prerequisite: is z = out["attended"] (the pre-NPT encoder embedding, incl. the
HGT graph step) per-subject-INDEPENDENT (batch-composition-invariant)? forward() computes
`z = enc_out["attended"]` BEFORE `self.head(z, metadata)` (the NPT), so testing z isolates the
ENCODER from the batch-coupled NPT head. If z is identical whole vs sub-batched vs singleton,
then Option 1 (sub-batch the encoder/graph-step exactly, then NPT the full cohort) is EXACT,
and 'tackling the graph step by sub-batching' is faithful.
"""
import os
os.environ.setdefault("SCIPY_ARRAY_API", "1")
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf

import scripts.resdec_mhe.whole_model.run_occlusion as rocc
from src.analysis.whole_model.batch_provider import build_seaad_region_batch

REGION = "LEC"
FOLD = 0
DEVICE = "cuda:0"
CONFIG = "configs/resdec_mhe/canonical.yaml"
PRED_ROOT = "outputs/canonical/p5_canonical_seed42"
SPLITS = "outputs/splits.json"
METADATA = "data/metadata_ROSMAP"
PRECOMP = "data/precomputed"

pb_dir = Path("outputs/replication/seaad/pseudobulk") / REGION
donors = sorted(p.stem for p in pb_dir.glob("*.pt"))
print(f"[cfg] region={REGION} fold={FOLD} n_donors={len(donors)}")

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

splits = rocc.load_splits(SPLITS)
train_ids = splits["folds"][FOLD]["train"]
age_mean, age_std = rocc.compute_age_stats_from_training(Path(METADATA) / "metadata.csv", train_ids)
cohort = rocc.SeaadCohort.from_config(rocc._SEAAD_COHORT_CONFIG, region=REGION)


def z_embed(donor_list):
    batch = build_seaad_region_batch(
        REGION, cohort, donors=donor_list, age_mean=age_mean, age_std=age_std
    )
    batch_d = rocc.move_batch_to_device(batch, DEVICE)
    with torch.no_grad():
        out = model(batch_d)                       # full forward; we read the PRE-NPT z
    z = out["attended"].detach().cpu().numpy().astype(np.float64)   # [n, d_subject]
    sids = [str(s) for s in batch["subject_ids"]]
    return {s: z[i] for i, s in enumerate(sids)}


print("[run] whole roster ...")
whole = z_embed(donors)
print("[run] sub-batched (chunks of 12) ...")
sub = {}
for i in range(0, len(donors), 12):
    sub.update(z_embed(donors[i:i + 12]))
print("[run] singleton (batch of 1 each) ...")
singleton = {}
for d in donors:
    singleton.update(z_embed([d]))

dref = np.stack(list(whole.values()))
print(f"[z] shape per donor = {dref.shape[1]}  scale: std={np.std(dref):.4e} max|z|={np.max(np.abs(dref)):.4e}")
for name, other in [("sub(12)", sub), ("singleton(1)", singleton)]:
    common = sorted(set(whole) & set(other))
    A = np.stack([whole[s] for s in common])
    B = np.stack([other[s] for s in common])
    md = float(np.max(np.abs(A - B)))
    print(f"[z whole-vs-{name}] n={len(common)} max|diff|={md:.3e} "
          f"allclose(1e-6)={np.allclose(A, B, atol=1e-6)} "
          f"allclose(1e-5)={np.allclose(A, B, atol=1e-5)} "
          f"allclose(1e-4)={np.allclose(A, B, atol=1e-4)}")
print("[verdict] encoder per-sample-independent IFF max|diff| ~ float noise (<=1e-5). "
      "Then Option 1 (sub-batch encoder + full-cohort NPT) is EXACT.")
print("[done]")
