#!/usr/bin/env bash
# Does the model read the TISSUE differently when it knows the donor's blood?
#
# THE QUESTION ACCURACY DOES NOT ANSWER. The serum-FiLM arm may predict no better than the deployed
# arm and still be the more interesting object, because the two can reach the same accuracy while
# relying on different cell types. Every cell-type claim in this manuscript comes from an occlusion
# of the deployed arm; running the SAME occlusion on the serum-conditioned arm and differencing the
# two orderings asks what the living measurement changes about what the tissue is read for. That is
# a blood-to-brain result produced by the model, in the instrument the paper already uses, rather
# than a correlation placed beside it.
#
# NOTHING NEW IS BUILT. `run_loco_zero_out.py` takes the arm as arguments, and the fold loader
# builds BOTH the datamodule and the module from the config it is given, so `--config serum_film.yaml`
# hands the datamodule the fold's serum block and the module its 17-dim head with no other change.
#
# THIS ARM'S BASE IS THE DEPLOYED ONE. `serum_film.yaml` points `tabpfn_outer_dir` at `data/canonical`,
# a plain TabPFN OOF, so the default `--base-estimator tabpfn` is correct here and all three occlusion
# targets are defined, unlike the decline arm whose base is a TabPFN+RandomForest stack.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_serum_film_loco.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

ARM=outputs/canonical/serum_film/p5_seed42
OUT=outputs/canonical/serum_film/interpretability/loco
LOG=outputs/logs/serum_film_loco
GPU="${GPU:-1}"
mkdir -p "$LOG" "$OUT"

for f in 0 1 2 3 4; do
  [ -d "$ARM/fold${f}/checkpoints" ] || { echo "FATAL: $ARM/fold${f} has no checkpoints"; exit 1; }
done

echo "[$(date -Is)] LOCO over 31 cell types x 5 folds on the serum-conditioned arm"
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u scripts/resdec_mhe/interpretability/run_loco_zero_out.py \
  --config configs/resdec_mhe/serum_film.yaml \
  --canonical-dir "$ARM" \
  --tabpfn-dir data/canonical \
  --splits-path outputs/splits.json \
  --metadata-path data/metadata_ROSMAP \
  --precomputed-dir data/precomputed \
  --out-dir "$OUT" \
  --device cuda:0 \
  > "$LOG/loco.log" 2>&1
rc=$?
echo "[$(date -Is)] rc=$rc"
[ "$rc" -eq 0 ] || { echo "LOCO FAILED; see $LOG/loco.log"; tail -20 "$LOG/loco.log"; exit 1; }
echo "SERUM FiLM LOCO COMPLETE"
