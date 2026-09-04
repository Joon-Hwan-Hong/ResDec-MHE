#!/usr/bin/env bash
# Lane A, physical GPU 0. Resilience-target work on the copath_all arm.
#
#   1. in silico ablation on the EXISTING copath_all p5 seed 42        ~20 min
#   2. train p5 seeds 426 and 2000 for copath_all                      ~64 min each
#
# copath_all is the manuscript's 15-column resilience target, checked against the Methods:
# 7 continuous pathology axes, 2 binarised sparse axes, 6 missingness indicators.
#
# TWO THINGS THIS SCRIPT GETS RIGHT THAT A FIRST ATTEMPT GOT WRONG.
#
# GPU PINNING IS THE CALLER'S JOB. run_5fold_parallel.sh only prepends
# CUDA_VISIBLE_DEVICES when it sees more than one GPU (its line 99), so passing GPU_LIST=1
# names a GPU it never sets and every fold lands on device 0. Pin with the environment
# variable and hand the launcher the renumbered single device, which is always 0.
#
# --no-check-base IS REQUIRED HERE AND THE DRIFT IS UNDERSTOOD. The base self-check
# compares a recomputed TabPFN-only base against the deployed cache. copath_all's deployed
# base is a TabPFN+RandomForest STACK stored under the same `y_tabpfn` key, measured to
# differ from the pure-TabPFN cache at Spearman 0.963 on fold 0, so the check fails at
# 0.907 by construction. The RESIDUAL arm is computed from the encoder forward alone
# (`residual_ct_deltas`) and never reads the base, so it is unaffected. Every ordering
# claim in the manuscript uses the residual arm.
#
# READ ONLY THE RESIDUAL ARM FROM THIS OUTPUT. Its `base` and `composite` vectors are
# computed against a TabPFN-only base that this arm does not deploy, and are not comparable
# to the canonical-arm figures.
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna
LOG="${LOG:-outputs/canonical/interpretability/resilience_arm/logs}"
mkdir -p "$LOG"

echo "=== $(date -Is) lane A start (physical GPU 0) ==="

echo "--- step 1: ablation on copath_all p5_seed42 ---"
CUDA_VISIBLE_DEVICES=0 SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 \
  .venv/bin/python scripts/resdec_mhe/whole_model/run_occlusion.py \
    --cohort rosmap \
    --config configs/resdec_mhe/cogn_residual/copath_all.yaml \
    --pred-root outputs/canonical/cogn_residual/copath_all/p5_seed42 \
    --top-k-dir data/canonical \
    --base-oof-dir outputs/canonical/cogn_residual/copath_all/stacked_cache \
    --metadata-path data/metadata_ROSMAP \
    --precomputed-dir data/precomputed \
    --seed 42 --device cuda:0 --no-check-base \
    --out-dir outputs/canonical/interpretability/whole_model/occlusion_resilience/p5_seed42 \
    > "$LOG/abl_resilience_seed42.log" 2>&1
echo "$(date -Is) step 1 rc=$?"

for S in 426 2000; do
  echo "--- step 2: train copath_all p5 seed $S on physical GPU 0 ---"
  CUDA_VISIBLE_DEVICES=0 \
  CONFIG=configs/resdec_mhe/cogn_residual/copath_all.yaml \
  OUTROOT=outputs/canonical/cogn_residual/copath_all/p5_seed$S \
  SEED=$S GPU_LIST=0 N_GPUS=1 \
  METADATA_PATH=data/metadata_ROSMAP PRECOMPUTED_DIR=data/precomputed \
    bash scripts/resdec_mhe/training/run_5fold_parallel.sh \
      > "$LOG/train_copath_all_seed$S.log" 2>&1
  echo "$(date -Is) train seed $S rc=$?"
done

echo "=== $(date -Is) lane A done ==="
