#!/usr/bin/env bash
# Re-infer the serum-FiLM arm at each fold's best checkpoint, then score it against the deployed arm.
#
# WHY THE RE-INFERENCE IS NOT OPTIONAL. Training writes `val_predictions_final.npz`, the LAST epoch.
# The deployed arm's record is `val_predictions_best.npz`, the epoch its own validation score
# selected. Scoring one arm's best against the other's final flatters whichever is read at its peak,
# which this project has done twice, so both arms are read at their best or neither is.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_serum_film_readout.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

CFG=configs/resdec_mhe/serum_film.yaml
OUT=outputs/canonical/serum_film/p5_seed42
LOG=outputs/logs/serum_film_seed42
GPU="${GPU:-1}"
FAILED=0

for F in 0 1 2 3 4; do
  [ -d "$OUT/fold${F}/checkpoints" ] || { echo "FATAL: $OUT/fold${F} has no checkpoints"; exit 1; }
  echo "[$(date -Is)] re-infer fold $F at its best checkpoint"
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  .venv/bin/python -u scripts/resdec_mhe/training/reinfer_best_ckpt.py \
    --config "$CFG" --fold "$F" --output-dir "$OUT" \
    --splits-path outputs/splits.json --precomputed-dir data/precomputed \
    --metadata-path data/metadata_ROSMAP \
    > "$LOG/reinfer_fold${F}.log" 2>&1
  rc=$?
  echo "[$(date -Is)]   fold $F rc=$rc"
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
done

[ "$FAILED" -eq 0 ] || { echo "RE-INFERENCE FAILED on $FAILED fold(s); see $LOG/reinfer_*.log"; exit 1; }
echo "[$(date -Is)] scoring against the deployed arm"
PYTHONPATH=. .venv/bin/python -u scripts/resdec_mhe/resilience_ops/score_serum_film_arm.py
