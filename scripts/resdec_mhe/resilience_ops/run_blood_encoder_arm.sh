#!/usr/bin/env bash
# The cross-attention encoder reading five ante-mortem assay platforms in place of 31 cell types.
# One feature directory per fold, because each fold's rotation is fitted on its own training donors.
set -uo pipefail
cd "$(dirname "$0")/../../.."
CFG="${CFG:-configs/resdec_mhe/blood_encoder.yaml}"
SEED="${SEED:-42}"
ARM="${ARMNAME:-blood_encoder}"
for F in 0 1 2 3 4; do
  echo "=== fold $F seed $SEED $(date -Is)"
  .venv/bin/python scripts/resdec_mhe/training/train.py \
     --config "$CFG" --fold "$F" --seed "$SEED" \
     --precomputed-dir "data/blood_precomputed/fold${F}" \
     --splits-path outputs/splits_blood.json \
     --output-dir "outputs/canonical/${ARM}/fold${F}_seed${SEED}"
  echo "    fold $F rc=$?"
done
