#!/usr/bin/env bash
# Which cell types does the DECLINE prediction rely on, and are they the ones the LEVEL prediction
# relies on?
#
# THE QUESTION THIS PAPER IS ABOUT, ASKED OF A PHENOTYPE IT HAS NEVER BEEN ASKED OF. The manuscript's
# first sentence is which cell populations account for the difference in cognition among people
# carrying the same pathology. Every cell-type answer in it, the SST/NPY/NOS1 population included,
# comes from a model trained on cognition AT ONE INSTANT. `panel_slope_cogn_global` predicts the RATE
# a donor's cognition fell, and slope-versus-level is Spearman +0.726, so 47 percent of the rank
# variance is a different ordering of the same donors. Whether the same cell types carry it is open.
#
# NOTHING NEW IS BUILT. `run_loco_zero_out.py` is fully parameterised and every input the slope arm
# needs is on disk: five fold checkpoints under `p5_seed42`, both TabPFN caches including the
# `tabpfn_outer` maps the FIXED base reads, and the derived 468-donor splits. This is argument
# plumbing over the deployed producer, which is what keeps the two arms comparable: the same
# occlusion primitives, the same three targets, the same seed.
#
# THE SPLITS ARE LOAD-BEARING. `outputs/splits_slope468.json` drops exactly the 48 donors with fewer
# than three dated visits, preserving every other donor's fold. Running this against the parent
# splits would score the wrong cohort.
#
# READ THE RESIDUAL ARM. Of the three targets it writes, residual-LOCO is the deployed behaviour and
# the arm behind every ordering claim in the Results; base-LOCO runs the other way across the roster
# by construction (EXP-122 lineage). Compare like with like against the deployed arm's residual LOCO.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_slope_arm_loco.sh
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

ARM=outputs/canonical/cogn_residual/panel_slope_cogn_global
OUT=$ARM/interpretability/loco
LOG=outputs/logs/slope_loco
mkdir -p "$LOG" "$OUT"

for f in "$ARM/p5_seed42/fold0" "$ARM/stacked_cache/tabpfn_outer_fold0.npz" outputs/splits_slope468.json; do
  [ -e "$f" ] || { echo "FATAL: $f missing"; exit 1; }
done

echo "[$(date -Is)] LOCO over 31 cell types x 5 folds on the decline-resilience arm"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u scripts/resdec_mhe/interpretability/run_loco_zero_out.py \
  --config configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml \
  --canonical-dir "$ARM/p5_seed42" \
  --tabpfn-dir "$ARM/stacked_cache" \
  --splits-path outputs/splits_slope468.json \
  --metadata-path data/metadata_ROSMAP \
  --precomputed-dir data/precomputed \
  --out-dir "$OUT" \
  --device cuda:0 \
  > "$LOG/loco.log" 2>&1
rc=$?
echo "[$(date -Is)] rc=$rc"
[ "$rc" -eq 0 ] || { echo "LOCO FAILED; see $LOG/loco.log"; tail -20 "$LOG/loco.log"; exit 1; }
echo "SLOPE LOCO COMPLETE"
