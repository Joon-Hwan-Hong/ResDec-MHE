#!/usr/bin/env bash
# Train the planted arms at INTERMEDIATE sampling depth.
#
# WHY. The existing planted-signal calibration covers two depths only, Splatter at 2 median nuclei
# per donor and Astrocyte at 519. The seven cell types that clear the moderation comparison sit
# between 36 and 1,037. So there is currently no depth at which the removal instrument and the
# moderation comparison are BOTH demonstrated, and a dissociation between two instruments with
# non-overlapping windows is a property of the instruments. These three fill the gap:
#   Deep-layer near-projecting          36 median nuclei
#   Deep-layer corticothalamic and 6b   60
#   Oligodendrocyte precursor          140
# One alpha, 0.2, which is the middle of the three the existing arms used.
set -uo pipefail
cd "$(dirname "$0")/../../.."
for ARM in "$@"; do
  D="data/planted/${ARM}"
  [ -d "$D" ] || { echo "SKIP ${ARM}: tree not built"; continue; }
  for F in 0 1 2 3 4; do
    echo "=== ${ARM} fold $F $(date -Is)"
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
    TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
    .venv/bin/python -u scripts/resdec_mhe/training/train.py \
      --config configs/resdec_mhe/canonical.yaml --fold "$F" --seed 42 \
      --precomputed-dir "$D" --splits-path outputs/splits.json \
      --metadata-path data/metadata_ROSMAP \
      --output-dir "outputs/planted/${ARM}"
    echo "    ${ARM} fold $F rc=$?"
  done
done
echo "=== all arms done $(date -Is)"
