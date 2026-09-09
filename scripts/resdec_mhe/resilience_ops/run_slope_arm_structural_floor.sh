#!/usr/bin/env bash
# The abundance-preserving structural floor for the DECLINE arm's cell-type ordering.
#
# WHAT IT DECIDES. The decline arm's LOCO puts CGE interneuron, Astrocyte, Committed oligodendrocyte
# precursor and Microglia ahead of the SST/NPY/NOS1 population the manuscript leads on. That ordering
# is only a biological claim if it is not what the same occlusion produces from an input with the
# donor-to-outcome relation removed and the abundance structure intact. The level arm carries exactly
# this control: its residual ordering agrees with its own floor at +0.2647 (gene_axis) and +0.3176
# (marginal_matched) over the 16 present cell types, which is what "the floor does not reproduce it"
# means there (EXP-283).
#
# NOTHING IS REBUILT. `run_structural_floor.py` is fully parameterised and every input the decline arm
# needs is on disk. Both pinned shuffles are computed by the same producer that wrote the deployed
# floor: gene-axis permutation within each (donor, cell type), which preserves the row multiset and
# scrambles gene identity, and marginal-matched random input, which preserves per-(cell type, gene)
# mean and variance and destroys all joint structure. Each is seeded by the fold index.
#
# THE BASE CACHE IS THE ARM'S OWN AND SO IS THE ESTIMATOR THAT REBUILDS IT. `--tabpfn-dir` and
# `--base-oof-dir` point at the decline arm's `stacked_cache`, and `--base-estimator stacked` makes
# the recompute the same (TabPFN + RandomForest) / 2 that built it. A TabPFN-only recompute
# reproduces that cache at Spearman 0.834 against a 0.999 self-check, which would make the floor
# differ from the arm it bounds in the ESTIMATOR as well as in the shuffle, and the floor's residual
# arm uses its own recomputed base by design so that a real base is never mixed with floored deltas.
#
# COST, from the deployed floor's own record: 112.78 min on 516 donors, so about 100 on 468.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_slope_arm_structural_floor.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

ARM=outputs/canonical/cogn_residual/panel_slope_cogn_global
MODEL_SEED="${MODEL_SEED:-42}"
GPU="${GPU:-0}"
OUT=$ARM/interpretability/structural_floor_loco
LOG=outputs/logs/slope_structural_floor
mkdir -p "$LOG"

for f in "$ARM/p5_seed${MODEL_SEED}/fold0" "$ARM/stacked_cache/tabpfn_outer_fold0.npz" outputs/splits_slope468.json; do
  [ -e "$f" ] || { echo "FATAL: $f missing"; exit 1; }
done

echo "[$(date -Is)] structural floor, decline arm, model seed $MODEL_SEED -> $OUT"
SCIPY_ARRAY_API=1 PYTHONPATH=. OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="$GPU" \
TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u scripts/resdec_mhe/whole_model/run_structural_floor.py \
  --config configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml \
  --pred-root "$ARM/p5_seed${MODEL_SEED}" \
  --splits-path outputs/splits_slope468.json \
  --metadata-path data/metadata_ROSMAP \
  --precomputed-dir data/precomputed \
  --tabpfn-dir "$ARM/stacked_cache" \
  --base-oof-dir "$ARM/stacked_cache" \
  --out-dir "$OUT" \
  --cohort rosmap \
  --base-estimator stacked \
  --device cuda:0 \
  > "$LOG/floor.log" 2>&1
rc=$?
echo "[$(date -Is)] rc=$rc"
[ "$rc" -eq 0 ] || { echo "FLOOR FAILED; see $LOG/floor.log"; tail -30 "$LOG/floor.log"; exit 1; }
echo "SLOPE STRUCTURAL FLOOR COMPLETE (model seed $MODEL_SEED)"
