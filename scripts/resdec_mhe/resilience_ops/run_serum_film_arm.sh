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
# WHICH TREE THIS TRAINS IS A PARAMETER, BECAUSE IT HAS TO BE. `cd`-ing to the main checkout and
# calling `.venv/bin/python` was right while every arm in this family was a config with no code
# behind it. An arm built in a worktree is not: the editable install pins an absolute path, so a
# script run by path imports the MAIN checkout's `src` and an edit under `src/` is silently ignored.
# A worktree arm run through the unparameterised form would train the deployed model and report it
# as the arm. ROOT and PY default to the main checkout, so every existing caller is unchanged.
#
# REQUIRE_NPZ is the artifact this arm cannot run without, checked before a 28-minute chain starts
# rather than at its first fold. It defaults to the metabolome signature this runner was written
# for; an arm on another block names its own.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_serum_film_arm.sh          # all five folds
#      FOLDS="0" bash scripts/resdec_mhe/resilience_ops/run_serum_film_arm.sh
#      ROOT=<worktree> PY=./py CFG=<yaml> ARMNAME=<name> SEED=42 GPU=0 bash <this>
set -uo pipefail
ROOT="${ROOT:-/host/milan/tank/Joon/proj_ml_snrna}"
cd "$ROOT" || { echo "FATAL: ROOT=$ROOT is not a directory"; exit 1; }
PY="${PY:-.venv/bin/python}"

CFG="${CFG:-configs/resdec_mhe/serum_film.yaml}"
ARMNAME="${ARMNAME:-serum_film}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
REQUIRE_NPZ="${REQUIRE_NPZ:-outputs/canonical/serum_signature_per_fold.npz}"
REINFER="${REINFER:-1}"
OUT=outputs/canonical/${ARMNAME}/p5_seed${SEED}
LOG=outputs/logs/${ARMNAME}_seed${SEED}
mkdir -p "$LOG"
FAILED=0

[ -f "$REQUIRE_NPZ" ] || {
  echo "FATAL: $REQUIRE_NPZ is missing; build it before this arm"; exit 1; }
[ -f "$CFG" ] || { echo "FATAL: $CFG does not exist under $ROOT"; exit 1; }

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

# DECLARE THE CARD FOR THE WHOLE CHAIN. A five-fold run is five processes, and between one fold's
# exit and the next fold's allocation the card reports no compute process and a few tens of MiB,
# which is true and not predictive. The reservation is owned by THIS shell and released on exit,
# including on a kill, and `release` refuses to drop a live reservation that is not its own.
#
# HOLD_CARD=0 is for an outer driver that already holds the card across several invocations. A
# release here would drop THAT reservation, because this shell is its descendant and the release
# rule admits a caller's own ancestry, and the card would read as unheld while a job was on it.
if [ "${HOLD_CARD:-1}" = "1" ]; then
  $PY scripts/audit/gpu_reservation.py hold "$GPU" "${ARMNAME} seed ${SEED}" --pid $$ || \
    say "WARNING: could not declare card $GPU; continuing"
  trap '$PY scripts/audit/gpu_reservation.py release "'"$GPU"'" --pid $$ || true' EXIT
fi

for F in $FOLDS; do
  say "=== train fold $F, seed $SEED, card $GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT" \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY -u scripts/resdec_mhe/training/train.py \
    --config "$CFG" --fold "$F" --seed "$SEED" \
    --splits-path outputs/splits.json \
    --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
    --output-dir "$OUT" \
    > "$LOG/fold${F}.log" 2>&1
  rc=$?
  say "    train fold $F rc=$rc"
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
done

if [ "$FAILED" -ne 0 ]; then
  say "ARM ${ARMNAME} FAILED: $FAILED fold(s); see $LOG/*.log"
  exit 1
fi

# RE-INFERENCE IS PART OF THE ARM, NOT A SEPARATE ERRAND. Training writes
# `val_predictions_final.npz`, the LAST epoch; every arm's record is `val_predictions_best.npz`, the
# epoch its own validation score selected. Scoring one arm's best against another's final flatters
# whichever is read at its peak, which this project has done twice. Leaving the re-inference to a
# second driver is how an arm ends up scored at its final epoch by accident.
if [ "$REINFER" = "1" ]; then
  for F in $FOLDS; do
    [ -d "$OUT/fold${F}/checkpoints" ] || {
      say "FATAL: $OUT/fold${F} has no checkpoints"; exit 1; }
    say "=== re-infer fold $F at its best checkpoint ==="
    CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT" \
    TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
    $PY -u scripts/resdec_mhe/training/reinfer_best_ckpt.py \
      --config "$CFG" --fold "$F" --seed "$SEED" --output-dir "$OUT" \
      --splits-path outputs/splits.json --precomputed-dir data/precomputed \
      --metadata-path data/metadata_ROSMAP \
      > "$LOG/reinfer_fold${F}.log" 2>&1
    rc=$?
    say "    re-infer fold $F rc=$rc"
    [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
  done
  [ "$FAILED" -eq 0 ] || {
    say "RE-INFERENCE FAILED on $FAILED fold(s); see $LOG/reinfer_*.log"; exit 1; }
fi
say "ARM ${ARMNAME} COMPLETE (seed $SEED)"
