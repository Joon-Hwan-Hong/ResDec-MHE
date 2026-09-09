#!/usr/bin/env bash
# Transport both blood-auxiliary arms to SEA-AD with the deployed full-stack driver.
#
# WHY THE DEPLOYED DRIVER UNCHANGED. run_fullstack_transport.py already takes --ckpt-root, and the
# arms were written in the layout it expects (<root>/fold{F}/checkpoints/best-*.ckpt), so the four
# runs differ from the published transport only in which checkpoints are loaded. Everything else,
# the SEA-AD inputs, the base term, the donor order and the metric, is shared and on disk.
#
# ONLY THE PRIMARY CONFIG. The sensitivity grid perturbs pathology, metadata, bracket and region,
# which are properties of the SEA-AD side and identical across arms. Running them again would cost
# four times the GPU and answer nothing about blood.
#
# TWO SEEDS PER ARM, because the second seed is the control for the arm difference: it measures what
# gap identical code on identical data produces on its own.
#
# ONE RUN PER CARD. A single forward over 77 donors' cells asks for an 11.2 GiB allocation and the
# process peaks near 34 GiB, so two on one card die with CUDA OOM. Each run takes under a minute
# once the cell tensors are in page cache, so the two waves cost nothing.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_blood_aux_transport.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

LOG=outputs/logs/blood_aux_transport
mkdir -p "$LOG"
FAILED=0

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

one(){
  local ARM="$1" SEED="$2" GPU="$3"
  say "=== $ARM seed$SEED on gpu $GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -u scripts/resdec_mhe/resilience_ops/run_fullstack_transport.py \
    --configs primary \
    --ckpt-root "outputs/blood_aux/$ARM/seed$SEED" \
    --out-dir "outputs/blood_aux/transport/${ARM}_seed${SEED}" \
    > "$LOG/${ARM}_seed${SEED}.log" 2>&1
  rc=$?
  say "    $ARM seed$SEED rc=$rc"
  return $rc
}

# Wave 1, then wave 2. `wait -n`-free so the failure count is exact.
one blood   42 0 & P1=$!
one control 42 1 & P2=$!
wait $P1 || FAILED=$((FAILED + 1))
wait $P2 || FAILED=$((FAILED + 1))

one blood   21 0 & P3=$!
one control 21 1 & P4=$!
wait $P3 || FAILED=$((FAILED + 1))
wait $P4 || FAILED=$((FAILED + 1))

# A completion line that ignores exit codes reads identically whether every arm ran or none did.
if [ "$FAILED" -ne 0 ]; then
  say "TRANSPORTS FAILED: $FAILED of 4; see $LOG/*.log"
  exit 1
fi
say "ALL FOUR TRANSPORTS COMPLETE"
