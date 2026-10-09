#!/usr/bin/env bash
# The blood encoder across its remaining seeds. A single-seed reading at n 272 is not an arm.
set -uo pipefail
cd "$(dirname "$0")/../../.."
for SEED in 21 67 2000; do
  SEED=$SEED ARMNAME=blood_encoder bash scripts/resdec_mhe/resilience_ops/run_blood_encoder_arm.sh
done
