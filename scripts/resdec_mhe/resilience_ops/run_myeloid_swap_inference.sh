#!/usr/bin/env bash
# The deployed model, unchanged, reading three versions of the microglia slot.
#   ref   the donor's real brain myeloid row, restricted to the genes the monocyte panel carries
#   swap  that donor's own ante-mortem blood myeloid row, rescaled per gene onto the real row
#   ctrl  a DIFFERENT donor's blood myeloid row, so a gain has to be donor-specific to count
# Checkpoints are read in place from the deployed tree; only the input and the output name change.
set -uo pipefail
cd "$(dirname "$0")/../../.."
OUT=outputs/canonical/p5_canonical_seed42
for ARM in ref swap ctrl; do
  for F in 0 1 2 3 4; do
    echo "=== $ARM fold $F $(date -Is)"
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
    TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
    .venv/bin/python -u scripts/resdec_mhe/training/reinfer_best_ckpt.py \
      --config configs/resdec_mhe/canonical.yaml --fold "$F" --seed 42 \
      --output-dir "$OUT" --splits-path outputs/splits.json \
      --precomputed-dir "data/precomputed_myeloid_${ARM}" \
      --metadata-path data/metadata_ROSMAP \
      --out-name "val_predictions_myeloid_${ARM}.npz"
    echo "    $ARM fold $F rc=$?"
  done
done
