#!/usr/bin/env bash
# The full-rank ante-mortem panels through the CONDITIONING (FiLM) seam, arm and matched control.
# One card each, the pair concurrently, as EXP-415 ran the token pair.
set -uo pipefail
cd "$(dirname "$0")/../../.."
R=scripts/resdec_mhe/resilience_ops/run_serum_film_arm.sh
echo "=== launch $(date -Is)"
CFG=configs/resdec_mhe/antemortem_panels_film.yaml ARMNAME=am_panels_film SEED=42 GPU=0 \
  bash "$R" > logs/am_panels_film.log 2>&1 &
a=$!
CFG=configs/resdec_mhe/antemortem_panels_film_shuffled.yaml ARMNAME=am_panels_film_shuffled SEED=42 GPU=1 \
  bash "$R" > logs/am_panels_film_shuffled.log 2>&1 &
b=$!
wait $a; ra=$?
wait $b; rb=$?
echo "arm rc=$ra  shuffled rc=$rb  $(date -Is)"
