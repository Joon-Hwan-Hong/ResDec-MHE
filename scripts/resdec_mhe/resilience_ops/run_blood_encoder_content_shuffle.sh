#!/usr/bin/env bash
# The five-assay blood encoder (Fig. 4B, raw cognition) with each donor's BLOOD content replaced by
# another same-coverage-pattern donor's, pathology, covariates and outcome left with the donor.
# Same config, folds, seeds and splits as the observed arm (run_blood_encoder_arm.sh and
# run_blood_encoder_seeds.sh) and its outcome-shuffled control (run_blood_encoder_cogn_perm.sh); the
# only flag that differs is --precomputed-dir, which points at the per-seed shuffled tree written by
# build_blood_content_shuffled_precomputed.py.
#
# MODE=content_shuffle (default) trains the control into outputs/canonical/blood_encoder_content_shuffle.
# MODE=observed_rerun retrains the observed arm unchanged on today's tree into
#   outputs/canonical/review_cycle_20261009/gpu_queue/blood/observed_rerun, so the observed-minus-
#   control contrast can also be read between two arms trained on the same code.
# GPU: the card index (default 0). Log lines "=== fold F seed S" are what blood_encoder_vs_null.py parses.
set -uo pipefail
cd "$(dirname "$0")/../../.."
MODE="${MODE:-content_shuffle}"
GPU="${GPU:-0}"
CFG=configs/resdec_mhe/blood_encoder.yaml
case "$MODE" in
  content_shuffle)
    TREE_ROOT=data/blood_precomputed_contentshuffle
    OUT_ROOT=outputs/canonical/blood_encoder_content_shuffle
    [ -f "$TREE_ROOT/MANIFEST.json" ] || { echo "FATAL: $TREE_ROOT/MANIFEST.json missing"; exit 2; } ;;
  observed_rerun)
    TREE_ROOT=data/blood_precomputed
    OUT_ROOT=outputs/canonical/review_cycle_20261009/gpu_queue/blood/observed_rerun ;;
  *) echo "FATAL: MODE must be content_shuffle or observed_rerun"; exit 2 ;;
esac
fail=0
for SEED in 42 21 67 2000; do
  for F in 0 1 2 3 4; do
    if [ "$MODE" = content_shuffle ]; then PRE="$TREE_ROOT/seed${SEED}/fold${F}"; else PRE="$TREE_ROOT/fold${F}"; fi
    OUT="$OUT_ROOT/fold${F}_seed${SEED}"
    if [ -f "$OUT/fold${F}/summary.json" ]; then
      echo "=== skip fold $F seed $SEED: $OUT/fold${F}/summary.json exists"; continue
    fi
    echo "=== fold $F seed $SEED $(date -Is)"
    CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. .venv/bin/python scripts/resdec_mhe/training/train.py \
       --config "$CFG" --fold "$F" --seed "$SEED" \
       --precomputed-dir "$PRE" \
       --splits-path outputs/splits_blood.json \
       --output-dir "$OUT"
    rc=$?
    echo "    fold $F seed $SEED rc=$rc"
    [ "$rc" -ne 0 ] && fail=1
  done
done
exit "$fail"
