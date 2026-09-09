#!/usr/bin/env bash
# Train the encoder with ante-mortem blood as an auxiliary target, and its capacity-matched control.
#
# WHY TWO ARMS AND NOT ONE. A second head adds capacity and adds a regulariser. If the blood arm
# transports better than the deployed model, that alone cannot say whether blood contributed
# anything. The CONTROL trains the identical head on a PERMUTED signature: same parameters, same
# gradient traffic, same number of supervised donors, no correspondence between donor and blood.
# The comparison that means something is BLOOD against CONTROL, not blood against the baseline.
#
# THE WEIGHT IS CHOSEN, NOT TUNED. 0.1 is set here and stated, deliberately not selected on the
# transport that scores the result. Tuning it against SEA-AD or PsychAD would make the payoff
# measurement circular.
#
# NOTHING AT INFERENCE. The head lives in the LightningModule, not in FullModel, so no inference
# path constructs or calls it. Lightning does write it into the checkpoint, which
# ResDecLightningModule.on_load_checkpoint drops when the loading module has no head. SEA-AD and
# PsychAD have no blood and are scored by exactly the model that exists today.
#
# COST, measured not projected: 23.83 s/epoch on 42.5 s of fixed overhead (EXP-358), so 8.65 min per
# fold-seed, 10 runs per arm, ~1.5 h wall clock with the two arms on separate cards.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_blood_auxiliary_arms.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

SIG=outputs/canonical/serum_signature_per_fold.npz
WEIGHT="${WEIGHT:-0.1}"
SEEDS="${SEEDS:-42 21}"
FOLDS="${FOLDS:-0 1 2 3 4}"
OUT=outputs/blood_aux
LOG=outputs/logs/blood_aux
mkdir -p "$LOG"

[ -f "$SIG" ] || { echo "FATAL: $SIG missing; run build_serum_signature.py first"; exit 1; }

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

run_arm(){
  local ARM="$1" GPU="$2" EXTRA="$3"
  say "=== arm=$ARM gpu=$GPU weight=$WEIGHT ==="
  for SEED in $SEEDS; do
    for F in $FOLDS; do
      say "  $ARM seed=$SEED fold=$F"
      CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
      TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      .venv/bin/python -u scripts/resdec_mhe/training/train.py \
        --config configs/resdec_mhe/canonical.yaml --fold "$F" --seed "$SEED" \
        --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
        --blood-signature-npz "$SIG" --blood-aux-weight "$WEIGHT" $EXTRA \
        --output-dir "$OUT/$ARM/seed$SEED" \
        > "$LOG/${ARM}_s${SEED}_f${F}.log" 2>&1
      rc=$?
      say "    rc=$rc"
      [ "$rc" -ne 0 ] && grep -E 'Error|Exception|raise ' "$LOG/${ARM}_s${SEED}_f${F}.log" | tail -3
    done
  done
  say "=== arm=$ARM done ==="
}

run_arm blood   0 ""                    &
run_arm control 1 "--blood-aux-permute" &
wait
say "BOTH ARMS COMPLETE"
