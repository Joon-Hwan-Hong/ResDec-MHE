#!/usr/bin/env bash
# Permutation null for the blood encoder on cogn_global. The residual arm's null sat at +0.1114
# rather than zero, so this asks whether that is a property of the residual target at this sample
# size or of the design. cogn_global comes from the metadata, so the permutation is a metadata copy
# with the column shuffled among the 272 donors the arm uses.
set -uo pipefail
cd "$(dirname "$0")/../../.."
for SEED in 42 21 67 2000; do
  for F in 0 1 2 3 4; do
    echo "=== fold $F seed $SEED $(date -Is)"
    .venv/bin/python scripts/resdec_mhe/training/train.py \
       --config configs/resdec_mhe/blood_encoder.yaml --fold "$F" --seed "$SEED" \
       --precomputed-dir "data/blood_precomputed/fold${F}" \
       --splits-path outputs/splits_blood.json \
       --metadata-path data/metadata_ROSMAP_bloodperm/ \
       --output-dir "outputs/canonical/blood_encoder_cogn_perm/fold${F}_seed${SEED}"
    echo "    fold $F seed $SEED rc=$?"
  done
done
