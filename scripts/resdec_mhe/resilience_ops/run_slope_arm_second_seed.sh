#!/usr/bin/env bash
# A second seed for the decline-resilience arm, so its numbers can be quoted.
#
# WHY. `panel_slope_cogn_global` predicts each donor's own SLOPE of the global cognitive composite,
# residualised on the same fifteen pathology columns as the deployed target, over the 468 donors with
# at least three dated visits. It reaches a Fisher-z Pearson of +0.2747 with all five folds positive
# and a permutation null 4.39 standard deviations below (EXP-363). It carries ONE seed where the
# deployed target carries two, and a single seed is not enough to put a number in the Results, so
# this runs seed 21 against the seed-42 result.
#
# THE SPLITS ARE LOAD-BEARING. `outputs/splits_slope468.json` is the parent splits with exactly the
# 48 slope-less donors removed from every fold, fold assignment preserved subject for subject. The
# config refuses a run made with the parent splits, because this target would otherwise report the
# wrong estimand silently.
#
# NOTHING IS REBUILT. The residual cache and both TabPFN caches are seed-independent and already on
# disk under the arm's own directory, so this is the encoder only.
#
# COST, from the deployed measurement of 8.65 min per fold-seed: five folds, about 43 min, two per
# card.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_slope_arm_second_seed.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

CFG=configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml
SPLITS=outputs/splits_slope468.json
OUT=outputs/canonical/cogn_residual/panel_slope_cogn_global/p5_seed21
LOG=outputs/logs/slope_seed21
SEED=21
mkdir -p "$LOG"
FAILED=0

[ -f "$SPLITS" ] || { echo "FATAL: $SPLITS missing; this target needs the derived 468 splits"; exit 1; }

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

one(){
  local F="$1" GPU="$2"
  say "=== fold $F on gpu $GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -u scripts/resdec_mhe/training/train.py \
    --config "$CFG" --fold "$F" --seed "$SEED" --splits-path "$SPLITS" \
    --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
    --output-dir "$OUT" \
    > "$LOG/fold${F}.log" 2>&1
  rc=$?
  say "    fold $F rc=$rc"
  return $rc
}

for PAIR in "0 1" "2 3"; do
  set -- $PAIR
  one "$1" 0 & P1=$!
  one "$2" 1 & P2=$!
  wait $P1 || FAILED=$((FAILED + 1))
  wait $P2 || FAILED=$((FAILED + 1))
done
one 4 0 || FAILED=$((FAILED + 1))

if [ "$FAILED" -ne 0 ]; then
  say "SLOPE SEED 21 FAILED: $FAILED of 5 folds; see $LOG/*.log"
  exit 1
fi
say "SLOPE SEED 21 COMPLETE"
