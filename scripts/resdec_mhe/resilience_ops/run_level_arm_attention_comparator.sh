#!/usr/bin/env bash
# The LEVEL arm's attention family, recomputed at HEAD, as the code-version control for the
# decline-versus-level ordering comparison.
#
# WHY IT IS NEEDED. The committed level-arm attention artifact was written 2026-07-28 at commit
# c26f989. The decline arm's was written today. Between them sit two commits under `src/models`, one
# of which the variant-trio launcher itself names as being on the attribution hot path, plus eight
# under `src/data`. So a decline-versus-level ordering agreement computed across those two artifacts
# differs in TWO variables, the target and the code, and this project's rule is that a comparison must
# differ from its reference in the SAME variable as the claim it carries.
#
# WHAT IT SETTLES, EITHER WAY. Recomputing the level arm at HEAD from the SAME frozen checkpoints
# either reproduces the committed ordering, in which case the churn is inert and the committed
# artifact is the right comparator, or it does not, in which case this one is. It costs about ninety
# seconds because the attention family runs one forward and one backward per val batch.
#
# IT DOES NOT TOUCH THE COMMITTED TREE. The output goes under the decline arm's own interpretability
# directory, named as a comparator, so nothing the consensus figures or the fidelity anchor read is
# rewritten.
#
# RUN: bash scripts/resdec_mhe/resilience_ops/run_level_arm_attention_comparator.sh
#
# Env: GPU (default 0), MIN_FREE_MIB (default 18432).
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

GPU="${GPU:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-18432}"
OUT=outputs/canonical/cogn_residual/panel_slope_cogn_global/interpretability/_level_comparator_at_head/attention_attribution
LOG=outputs/logs/slope_attn_attr
mkdir -p "$LOG"

for f in outputs/canonical/p5_canonical_seed42/fold0 outputs/splits.json configs/resdec_mhe/canonical.yaml; do
  [ -e "$f" ] || { echo "FATAL: $f missing"; exit 1; }
done

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
if [ "$free_mib" -lt "$MIN_FREE_MIB" ]; then
  echo "FATAL: GPU $GPU has ${free_mib} MiB free, below the ${MIN_FREE_MIB} MiB floor; not starting."
  exit 1
fi
echo "[$(date -Is)] GPU $GPU has ${free_mib} MiB free; level-arm attention at HEAD -> $OUT"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u scripts/resdec_mhe/interpretability/run_attention_attribution.py \
  --config configs/resdec_mhe/canonical.yaml \
  --pred-root outputs/canonical/p5_canonical_seed42 \
  --splits-path outputs/splits.json \
  --metadata-path data/metadata_ROSMAP \
  --precomputed-dir data/precomputed \
  --out-dir "$OUT" \
  --cohort rosmap \
  > "$LOG/attn_level_comparator.log" 2>&1
rc=$?
echo "[$(date -Is)] rc=$rc"
[ "$rc" -eq 0 ] || { echo "LEVEL COMPARATOR FAILED; see $LOG/attn_level_comparator.log"; tail -20 "$LOG/attn_level_comparator.log"; exit 1; }
[ -f "$OUT/attention_attribution_summary.json" ] || {
  echo "FAILED: rc=0 but no summary at $OUT"; exit 1; }
echo "LEVEL ATTENTION COMPARATOR COMPLETE -> $OUT"
