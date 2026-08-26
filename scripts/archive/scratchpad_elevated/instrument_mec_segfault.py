"""Instrumented reproduce of the MEC per-gene SEGFAULT (rc=139), user-chosen "reproduce +
instrument first". Mirrors per_gene.per_gene_occlusion_deltas_chunked EXACTLY (MEC, chunk-20
cached: the crashing config) but adds faulthandler (native trace on SIGSEGV) + per-25-gene GPU
(allocated/reserved/max_reserved) and CPU-RSS logging, running the full fold-0 gene loop until it
crashes (~gene 3-4k, ~20 min) or completes. GOAL: confirm the cause. If memory_RESERVED climbs
steadily above memory_ALLOCATED over genes -> CUDA-allocator FRAGMENTATION (expandable_segments
fix). If flat + still crashes -> not fragmentation (illegal-access / mmap; add CUDA_LAUNCH_BLOCKING
next). NO expandable_segments here (baseline = reproduce the crash as it happened). GPU0.
"""
import os, sys, time, faulthandler, resource
os.environ.setdefault("SCIPY_ARRAY_API", "1")
faulthandler.enable()  # dumps a Python+native traceback on SIGSEGV/SIGABRT/SIGFPE
from pathlib import Path
import numpy as np, torch
from omegaconf import OmegaConf
import scripts.resdec_mhe.whole_model.run_occlusion as rocc
from src.analysis.whole_model.occlusion import deployed_residual_forward_chunked_cached
from src.analysis.whole_model.per_gene import zero_gene_in_batch, _cache_cell_branch
from src.analysis.whole_model.batch_provider import build_seaad_region_batch, seaad_region_roster

REGION, FOLD, DEVICE, CHUNK = "MEC", 0, "cuda:0", 20

def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)  # KB->GB on linux

def _log(g, t0):
    torch.cuda.synchronize()
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    mr = torch.cuda.max_memory_reserved() / 1e9
    print(f"[mem] gene {g:4d} | t={time.time()-t0:6.1f}s | alloc={a:6.2f} GB reserved={r:6.2f} GB "
          f"max_reserved={mr:6.2f} GB | frag(reserved-alloc)={r-a:5.2f} GB | cpu_rss_peak={_rss_gb():5.1f} GB",
          flush=True)

print(f"[cfg] MEC segfault instrument: region={REGION} fold={FOLD} chunk={CHUNK} device={DEVICE}", flush=True)
print(f"[cfg] PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF','(unset=baseline)')}", flush=True)
cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.load("configs/resdec_mhe/canonical.yaml"))
OmegaConf.set_struct(cfg, False)
cfg.model.head.type = "deterministic"; cfg.data.fold = FOLD
cfg.data.metadata_path = "data/metadata_ROSMAP"; cfg.data.precomputed_dir = "data/precomputed"
ck = rocc.pick_max_r2_ckpt(Path("outputs/canonical/p5_canonical_seed42/fold0/checkpoints"))
model, _, _ = rocc.load_fold_model_and_val_batches(cfg, ck, "outputs/splits.json", FOLD, DEVICE, collect_val_batches=False)
sp = rocc.load_splits("outputs/splits.json")
am, asd = rocc.compute_age_stats_from_training(Path("data/metadata_ROSMAP") / "metadata.csv", sp["folds"][FOLD]["train"])

# Build MEC chunk-20 batches EXACTLY like _seaad_chunk_batches (the crashing config).
co = rocc.SeaadCohort.from_config(rocc._SEAAD_COHORT_CONFIG, region=REGION)
roster = seaad_region_roster(co)
chunks = [roster[i:i + CHUNK] for i in range(0, len(roster), CHUNK)]
chunk_batches = [
    rocc.move_batch_to_device(
        build_seaad_region_batch(REGION, co, donors=ch, age_mean=am, age_std=asd), DEVICE
    )
    for ch in chunks
]
n_genes = int(chunk_batches[0]["pseudobulk"].shape[2])
print(f"[cfg] MEC roster N={len(roster)} -> {len(chunk_batches)} chunks of <= {CHUNK}; n_genes={n_genes}", flush=True)

# Mirror per_gene_occlusion_deltas_chunked VERBATIM, logging every 25 genes.
cell_embs, meta_full = _cache_cell_branch(model, chunk_batches)
print(f"[setup] cached cell branch for {len(cell_embs)} chunks", flush=True)
unocc = np.asarray(
    deployed_residual_forward_chunked_cached(model, chunk_batches, cell_embs, meta_full), dtype=np.float64
)
n = unocc.shape[0]
print(f"[setup] unoccluded forward OK: N={n} predictions, finite={np.all(np.isfinite(unocc))}", flush=True)
deltas = np.empty((n, n_genes), dtype=np.float64)
t0 = time.time()
_log(0, t0)
for g in range(n_genes):
    occ_chunks = [zero_gene_in_batch(cb, g) for cb in chunk_batches]
    occ = np.asarray(
        deployed_residual_forward_chunked_cached(model, occ_chunks, cell_embs, meta_full), dtype=np.float64
    )
    deltas[:, g] = occ - unocc
    if (g + 1) % 25 == 0:
        _log(g + 1, t0)
print(f"[DONE] fold 0 completed ALL {n_genes} genes WITHOUT crash in {(time.time()-t0)/60:.1f} min "
      f"(deltas finite={np.all(np.isfinite(deltas))}) -> the segfault was NOT deterministic on this pass", flush=True)
