#!/usr/bin/env bash
# Lane B, physical GPU 1. Train p5 seeds 21 and 67 for copath_all, ~64 min each.
#
# Four new seeds across the two lanes (21 and 67 here, 426 and 2000 in lane A) which, with
# the existing seed 42, give the resilience arm the same five independently trained models
# the cognition arm's ablation stability claim rests on.
#
# CUDA_VISIBLE_DEVICES=1 pins the physical card and the launcher then sees ONE device,
# renumbered to 0, which is why GPU_LIST says 0 rather than 1. Passing GPU_LIST=1 instead
# puts every fold on physical GPU 0, because run_5fold_parallel.sh:99 only prepends
# CUDA_VISIBLE_DEVICES when more than one GPU is in play.
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna
LOG="${LOG:-outputs/canonical/interpretability/resilience_arm/logs}"
mkdir -p "$LOG"

echo "=== $(date -Is) lane B start (physical GPU 1) ==="

for S in 21 67; do
  echo "--- train copath_all p5 seed $S on physical GPU 1 ---"
  CUDA_VISIBLE_DEVICES=1 \
  CONFIG=configs/resdec_mhe/cogn_residual/copath_all.yaml \
  OUTROOT=outputs/canonical/cogn_residual/copath_all/p5_seed$S \
  SEED=$S GPU_LIST=0 N_GPUS=1 \
  METADATA_PATH=data/metadata_ROSMAP PRECOMPUTED_DIR=data/precomputed \
    bash scripts/resdec_mhe/training/run_5fold_parallel.sh \
      > "$LOG/train_copath_all_seed$S.log" 2>&1
  echo "$(date -Is) train seed $S rc=$?"
done

echo "=== $(date -Is) lane B done ==="
