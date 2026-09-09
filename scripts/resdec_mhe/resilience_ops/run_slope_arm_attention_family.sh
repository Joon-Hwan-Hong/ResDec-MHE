#!/usr/bin/env bash
# The ATTENTION attribution family on the DECLINE-supervised checkpoints.
#
# WHY IT EXISTS. Every cell-type claim in the manuscript comes from a model trained on cognition at
# one instant, and the one ante-mortem-supervised counterpart of those claims rested on a SINGLE
# instrument, the leave-one-cell-type-out occlusion. A second instrument was never run on this arm.
# Nothing new is built here: `run_attention_attribution.py` is fully parameterised and every input is
# on disk, so this is argument plumbing over the deployed producer, which is what keeps the decline
# and level readings comparable.
#
# THE SPLITS ARE LOAD-BEARING. `outputs/splits_slope468.json` drops exactly the 48 donors with fewer
# than three dated visits. Against the parent splits the datamodule refuses the run rather than
# silently swapping the estimand, which is verified behaviour, not an expectation.
#
# THE SECOND MODEL SEED IS A FLOOR, NOT AN EXTRA. A cross-target ordering agreement is only readable
# against what the same instrument reaches on the SAME target across a retrain, so MODEL_SEED=21 is
# the arm that makes the seed-42 comparison interpretable.
#
# AND THE STRUCTURAL FLOOR DECIDES WHETHER THE INSTRUMENT READS BIOLOGY AT ALL. INPUT_SHUFFLE
# recomputes the same attribution on an input whose biological structure is destroyed and whose
# stated marginal is preserved, into the sibling directory the producer derives. On the level arm the
# attention family's per-cell-type ordering is reproduced by that floor at +0.85 to +1.00 over the 16
# present cell types, so this arm's own floor is what says whether the same holds here.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_slope_arm_attention_family.sh
#      MODEL_SEED=21 bash scripts/resdec_mhe/resilience_ops/run_slope_arm_attention_family.sh
#      INPUT_SHUFFLE=gene_axis bash scripts/resdec_mhe/resilience_ops/run_slope_arm_attention_family.sh
#
# Env: MODEL_SEED (default 42), INPUT_SHUFFLE (default none), GPU (default 0),
#      MIN_FREE_MIB (default 18432).
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

MODEL_SEED="${MODEL_SEED:-42}"
INPUT_SHUFFLE="${INPUT_SHUFFLE:-none}"
GPU="${GPU:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-18432}"
ARM=outputs/canonical/cogn_residual/panel_slope_cogn_global
CKPT_DIR="$ARM/p5_seed${MODEL_SEED}"
# seed 42 keeps the unsuffixed path, matching how the occlusion arm names its two seeds. The producer
# appends its own _shuffle_<kind> suffix, so --out-dir stays the OBSERVED path on every arm.
if [ "$MODEL_SEED" = "42" ]; then OUT=$ARM/interpretability/attention_attribution
else OUT=$ARM/interpretability/attention_attribution_seed${MODEL_SEED}; fi
RESOLVED="$OUT"
[ "$INPUT_SHUFFLE" = "none" ] || RESOLVED="${OUT}_shuffle_${INPUT_SHUFFLE}"
LOG=outputs/logs/slope_attn_attr
TAG="seed${MODEL_SEED}_${INPUT_SHUFFLE}"
mkdir -p "$LOG"

for f in "$CKPT_DIR/fold0" outputs/splits_slope468.json data/metadata_ROSMAP/metadata.csv; do
  [ -e "$f" ] || { echo "FATAL: $f missing"; exit 1; }
done

# The card must have room for this run WITHOUT displacing anything already on it. Read, never assumed,
# and never resolved by shrinking the batch to fit.
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
if [ "$free_mib" -lt "$MIN_FREE_MIB" ]; then
  echo "FATAL: GPU $GPU has ${free_mib} MiB free, below the ${MIN_FREE_MIB} MiB floor; not starting."
  exit 1
fi
echo "[$(date -Is)] GPU $GPU has ${free_mib} MiB free; attention family, model seed $MODEL_SEED, shuffle $INPUT_SHUFFLE -> $RESOLVED"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u scripts/resdec_mhe/interpretability/run_attention_attribution.py \
  --config configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml \
  --pred-root "$CKPT_DIR" \
  --splits-path outputs/splits_slope468.json \
  --metadata-path data/metadata_ROSMAP \
  --precomputed-dir data/precomputed \
  --out-dir "$OUT" \
  --input-shuffle "$INPUT_SHUFFLE" \
  --cohort rosmap \
  > "$LOG/attn_${TAG}.log" 2>&1
rc=$?
echo "[$(date -Is)] rc=$rc"
[ "$rc" -eq 0 ] || { echo "ATTENTION FAILED; see $LOG/attn_${TAG}.log"; tail -20 "$LOG/attn_${TAG}.log"; exit 1; }
# Verify by ARTIFACT, not by rc.
[ -f "$RESOLVED/attention_attribution_summary.json" ] || {
  echo "FAILED: rc=0 but no summary at $RESOLVED"; exit 1; }
echo "ATTENTION FAMILY COMPLETE (seed $MODEL_SEED, shuffle $INPUT_SHUFFLE) -> $RESOLVED"
