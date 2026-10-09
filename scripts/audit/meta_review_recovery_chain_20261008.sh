#!/usr/bin/env bash
# Recovery after GPU 0 contention: rerun MGE seeds 21 and 67 once lane 0 exits, and the nine
# remaining SEA-AD zero-pathology regions on card 1 once lane 1 exits.
cd /host/milan/tank/Joon/proj_ml_snrna
B=outputs/canonical/meta_review_20261008
(
  tail --pid=342676 -f /dev/null
  echo "=== $(date +%F_%T) lane 1 exited; SEA-AD zeros on card 1 ==="
  rm -rf "$B/seaad_zero_pathology/MTG"
  CUDA_VISIBLE_DEVICES=1 scripts/audit/meta_review_seaad_zero_pathology_run.sh MTG MEC AnG FI HIP ITG LEC STG V1C \
    >> "$B/seaad_zero_pathology/run.log" 2>&1
  echo "=== $(date +%F_%T) SEA-AD zeros rc=$? ==="
) &
(
  tail --pid=342675 -f /dev/null
  echo "=== $(date +%F_%T) lane 0 exited; rerunning MGE seeds 21 67 ==="
  rm -rf "$B/countmatched/MGE_interneuron/seed21" "$B/countmatched/MGE_interneuron/seed67"
  bash scripts/audit/meta_review_countmatched_train_lane.sh 0 MGE_interneuron 21 67 \
    > "$B/countmatched/logs/lane_gpu0_recovery.log" 2>&1
  echo "=== $(date +%F_%T) MGE recovery rc=$? ==="
) &
wait
