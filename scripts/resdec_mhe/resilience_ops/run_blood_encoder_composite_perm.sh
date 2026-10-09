#!/usr/bin/env bash
# The blood encoder against the co-pathology resilience residual, four seeds, five folds each.
# This is the target every blood arm in the manuscript reports, so it is the one a comparison needs.
set -uo pipefail
cd "$(dirname "$0")/../../.."
CFG=configs/resdec_mhe/blood_encoder_composite_perm.yaml
for SEED in 42 21 67 2000; do
  for F in 0 1 2 3 4; do
    echo "=== fold $F seed $SEED $(date -Is)"
    .venv/bin/python scripts/resdec_mhe/training/train.py \
       --config "$CFG" --fold "$F" --seed "$SEED" \
       --precomputed-dir "data/blood_precomputed/fold${F}" \
       --splits-path outputs/splits_blood.json \
       --output-dir "outputs/canonical/blood_encoder_composite_perm/fold${F}_seed${SEED}"
    echo "    fold $F seed $SEED rc=$?"
  done
done
