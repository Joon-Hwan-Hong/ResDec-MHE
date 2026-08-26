"""Delta-invariance diagnostic: raw f_hat_1 is NPT-batch-dependent, but is the occlusion
RESIDUAL DELTA (f_hat_1(occluded_c) - f_hat_1(unoccluded), which shares the NPT context) and,
more importantly, the per-CT IMPORTANCE VECTOR (mean_donors |delta|, what feeds the 2.7
concordance) batch-composition-invariant? If yes, sub-batching MEC is faithful for the reported
result even though the raw forward is not. Full LEC roster (34) vs sub-batched, fold 0.
"""
import os
os.environ.setdefault("SCIPY_ARRAY_API", "1")
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr

import scripts.resdec_mhe.whole_model.run_occlusion as rocc
from src.analysis.whole_model.occlusion import residual_ct_deltas, per_ct_importance_from_deltas
from src.analysis.whole_model.batch_provider import build_seaad_region_batch

REGION = "LEC"
FOLD = 0
DEVICE = "cuda:0"
CONFIG = "configs/resdec_mhe/canonical.yaml"
PRED_ROOT = "outputs/canonical/p5_canonical_seed42"
SPLITS = "outputs/splits.json"
METADATA = "data/metadata_ROSMAP"
PRECOMP = "data/precomputed"
CHUNK = 12  # sub-batch size (34 donors -> 12,12,10)

pb_dir = Path("outputs/replication/seaad/pseudobulk") / REGION
donors = sorted(p.stem for p in pb_dir.glob("*.pt"))
print(f"[cfg] region={REGION} fold={FOLD} n_donors={len(donors)} chunk={CHUNK}")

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


def deltas(donor_list):
    batch = build_seaad_region_batch(
        REGION, cohort, donors=donor_list, age_mean=age_mean, age_std=age_std
    )
    batch_d = rocc.move_batch_to_device(batch, DEVICE)
    d = np.asarray(residual_ct_deltas(model, batch_d))  # [n, 31]
    sids = [str(s) for s in batch["subject_ids"]]
    return {s: d[i] for i, s in enumerate(sids)}


print("[run] whole roster ...")
whole = deltas(donors)
print("[run] sub-batched ...")
sub = {}
for i in range(0, len(donors), CHUNK):
    sub.update(deltas(donors[i:i + CHUNK]))

common = sorted(set(whole) & set(sub))
A = np.stack([whole[s] for s in common])   # [n, 31]
B = np.stack([sub[s] for s in common])
print(f"[n] common donors = {len(common)}")

# (1) raw per-(donor,CT) residual delta
print(f"[delta] per-(donor,CT) max|diff| = {np.max(np.abs(A - B)):.3e} "
      f"(delta scale: std={np.std(A):.3e}, max|delta|={np.max(np.abs(A)):.3e})")

# (2) per-CT importance vector = the driver's per_ct_importance_from_deltas (abs-before-mean)
impA = np.asarray(per_ct_importance_from_deltas(A))  # [31]
impB = np.asarray(per_ct_importance_from_deltas(B))
imp_md = float(np.max(np.abs(impA - impB)))
imp_rel = imp_md / (np.max(impA) + 1e-12)
rho = float(spearmanr(impA, impB).statistic)
print(f"[importance] per-CT max|diff| = {imp_md:.3e} (rel to max = {imp_rel:.2%}) | ranking Spearman = {rho:.6f}")

from src.data.constants import CELL_TYPE_ORDER as CTS
topA = np.argsort(-impA)[:6]
print("[top-6 CT by importance]  whole  vs  sub")
for r, c in enumerate(topA):
    name = CTS[c] if c < len(CTS) else str(c)
    print(f"  {r+1}. {name:<34} whole={impA[c]:.4e}  sub={impB[c]:.4e}")
print("[done]")
