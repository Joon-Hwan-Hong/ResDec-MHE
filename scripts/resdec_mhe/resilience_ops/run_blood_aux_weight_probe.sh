#!/usr/bin/env bash
# Ask whether the auxiliary blood task learns at a weight that actually moves its head.
#
# WHAT EXP-359 LEFT OPEN. At weight 0.1 the head finished within 16 percent of its initialisation and
# read the true serum signature at chance, so the transport null says nothing about blood. Two things
# could produce that and only one is a fact about blood: the target may be unlearnable from this
# representation, or the head may simply not have been pushed. This separates them.
#
# WHY MORE EPOCHS IS NOT THE KNOB, checked rather than assumed. Early stopping monitors `val/r2`, the
# MAIN task, at patience 5, and `save_last` links to the best checkpoint rather than the final epoch,
# so every run stopped between epoch 3 and 12 of a 20-epoch budget and NO checkpoint on disk holds a
# later head. The head's distance from its initialisation tracks that stopping epoch at Spearman
# +0.9290. Reading a different checkpoint therefore cannot answer this; only retraining can.
#
# THE WEIGHTS. 1.0 and 10.0 against the deployed 0.1. Both arms at each, because the permuted control
# is what separates blood from the head's own regularisation and that does not stop being true at a
# higher weight. One fold and one seed: this is a probe of whether the task CAN learn, not a
# measurement of what it buys, and a probe that needs five folds is not a probe.
#
# WHAT IT COSTS THE MAIN TASK IS PART OF THE ANSWER. A weight that teaches the head by wrecking
# `val/r2` has not solved anything, so `summary.json` is read beside the head readout.
#
# COST, from EXP-358's measured 8.65 min per fold-seed: four runs, two per card, about 18 min.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_blood_aux_weight_probe.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

SIG=outputs/canonical/serum_signature_per_fold.npz
OUT=outputs/blood_aux_weight_probe
LOG=outputs/logs/blood_aux_weight_probe
FOLD="${FOLD:-0}"
SEED="${SEED:-42}"
mkdir -p "$LOG"
FAILED=0

[ -f "$SIG" ] || { echo "FATAL: $SIG missing"; exit 1; }

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

one(){
  local ARM="$1" WEIGHT="$2" GPU="$3" EXTRA="$4"
  say "=== $ARM weight=$WEIGHT gpu=$GPU fold=$FOLD seed=$SEED ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -u scripts/resdec_mhe/training/train.py \
    --config configs/resdec_mhe/canonical.yaml --fold "$FOLD" --seed "$SEED" \
    --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
    --blood-signature-npz "$SIG" --blood-aux-weight "$WEIGHT" $EXTRA \
    --output-dir "$OUT/w${WEIGHT}/$ARM/seed$SEED" \
    > "$LOG/${ARM}_w${WEIGHT}.log" 2>&1
  rc=$?
  say "    $ARM w=$WEIGHT rc=$rc"
  return $rc
}

one blood   1.0  0 ""                    & P1=$!
one control 1.0  1 "--blood-aux-permute"  & P2=$!
wait $P1 || FAILED=$((FAILED + 1))
wait $P2 || FAILED=$((FAILED + 1))

one blood   10.0 0 ""                    & P3=$!
one control 10.0 1 "--blood-aux-permute"  & P4=$!
wait $P3 || FAILED=$((FAILED + 1))
wait $P4 || FAILED=$((FAILED + 1))

if [ "$FAILED" -ne 0 ]; then
  say "PROBE FAILED: $FAILED of 4; see $LOG/*.log"
  exit 1
fi
say "WEIGHT PROBE COMPLETE"
