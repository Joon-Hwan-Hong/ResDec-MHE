#!/usr/bin/env bash
# In silico ablation on the copath_all resilience arm, for the seeds trained on 2026-08-30.
#
# Seed 42's ablation ran inside run_resilience_arm_gpu0.sh. This covers the other four, so the
# resilience arm carries the same five independently trained models the cognition arm's ordering
# stability claim rests on.
#
# SEEDS and GPU are environment overrides, so the four split across both cards:
#   SEEDS="21 67"   GPU=0   bash scripts/audit/run_resilience_ablation_sweep.sh
#   SEEDS="426 2000" GPU=1  bash scripts/audit/run_resilience_ablation_sweep.sh
#
# --no-check-base IS REQUIRED AND THE DRIFT IS UNDERSTOOD. copath_all's deployed base is a
# TabPFN + RandomForest stack stored under the same `y_tabpfn` key, measured to differ from the
# pure-TabPFN cache at Spearman 0.963 on fold 0, while run_occlusion.py recomputes TabPFN alone.
# The RESIDUAL arm is the encoder forward and never reads the base, so it is unaffected, and it is
# the arm every ordering claim uses. See occlusion_resilience/READ_THIS_FIRST.md.
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna
SEEDS="${SEEDS:?set SEEDS, e.g. \"21 67\"}"
GPU="${GPU:-0}"
LOG="${LOG:-outputs/canonical/interpretability/resilience_arm/logs}"
OUT="${OUT:-outputs/canonical/interpretability/whole_model/occlusion_resilience}"
mkdir -p "$LOG"

echo "=== $(date -Is) ablation sweep start, seeds [$SEEDS] on physical GPU $GPU ==="
for S in $SEEDS; do
  PRED="outputs/canonical/cogn_residual/copath_all/p5_seed$S"
  if [ ! -d "$PRED/fold4/checkpoints" ]; then
    echo "$(date -Is) SKIP seed $S: $PRED is not a complete 5-fold run"
    continue
  fi
  echo "--- seed $S ---"
  CUDA_VISIBLE_DEVICES="$GPU" SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 \
    .venv/bin/python scripts/resdec_mhe/whole_model/run_occlusion.py \
      --cohort rosmap \
      --config configs/resdec_mhe/cogn_residual/copath_all.yaml \
      --pred-root "$PRED" \
      --top-k-dir data/canonical \
      --base-oof-dir outputs/canonical/cogn_residual/copath_all/stacked_cache \
      --metadata-path data/metadata_ROSMAP \
      --precomputed-dir data/precomputed \
      --seed "$S" --device cuda:0 --no-check-base \
      --out-dir "$OUT/p5_seed$S" \
      > "$LOG/abl_resilience_seed$S.log" 2>&1
  echo "$(date -Is) seed $S rc=$?"
done
echo "=== $(date -Is) ablation sweep done, seeds [$SEEDS] ==="
