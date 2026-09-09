#!/usr/bin/env bash
# The deployed model with ante-mortem serum conditioning the encoder.
#
# THE QUESTION. Every serum result in the manuscript is a regression fitted beside the deep model and
# compared to it at the end. This puts the serum signature into the FiLM vector that modulates the
# encoder, so the donor representation is FORMED knowing the living measurement. Two things then
# become askable that are not askable today: whether the model predicts better when it knows the
# blood, and whether what it reads in the TISSUE moves, which the existing cell-type occlusion can
# answer by being pointed at this arm's checkpoints.
#
# NOTHING IS REBUILT. `serum_signature_per_fold.npz` already exists and is standardised within each
# fold's own training donors. The metadata vector gained an optional appended block, the datamodule
# selects the fold's row, and the config declares the wider `d_metadata`. Every arm that does not
# set `data.serum_film` is byte-unchanged.
#
# PARTIAL COVERAGE IS THE SAMPLE. 253 of 516 donors carry a serum metabolome; the rest get a zero
# block and a missingness bit, the same encoding a donor with no recorded age already gets.
#
# COST, from the deployed measurement of 8.65 min per fold-seed: five folds, about 45 min.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_serum_film_arm.sh          # all five folds
#      FOLDS="0" bash scripts/resdec_mhe/resilience_ops/run_serum_film_arm.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

CFG="${CFG:-configs/resdec_mhe/serum_film.yaml}"
ARMNAME="${ARMNAME:-serum_film}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
OUT=outputs/canonical/${ARMNAME}/p5_seed${SEED}
LOG=outputs/logs/${ARMNAME}_seed${SEED}
mkdir -p "$LOG"
FAILED=0

[ -f outputs/canonical/serum_signature_per_fold.npz ] || {
  echo "FATAL: the serum signature is missing; build it before this arm"; exit 1; }

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

for F in $FOLDS; do
  say "=== fold $F, seed $SEED, gpu $GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -u scripts/resdec_mhe/training/train.py \
    --config "$CFG" --fold "$F" --seed "$SEED" \
    --splits-path outputs/splits.json \
    --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
    --output-dir "$OUT" \
    > "$LOG/fold${F}.log" 2>&1
  rc=$?
  say "    fold $F rc=$rc"
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
done

if [ "$FAILED" -ne 0 ]; then
  say "SERUM FiLM ARM FAILED: $FAILED fold(s); see $LOG/*.log"
  exit 1
fi
say "SERUM FiLM ARM COMPLETE (seed $SEED)"
