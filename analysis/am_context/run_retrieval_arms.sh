#!/usr/bin/env bash
# Build the context arms of rung 1, one process per (arm, fold).
#
# WHY ONE PROCESS PER FOLD AND NOT PER ARM. A retrieval arm pays one TabPFN forward pass per covered
# query donor, about 69 per fold, and the pass is what the run is priced in. Folds are independent,
# so short jobs fill the machine where long ones would leave it idle for most of the run. Each job
# writes its own fold npz into the arm's shared tree, which cannot collide because the filename
# carries the fold, and its own part report, which merge_fold_reports.py assembles afterwards.
#
# THE CARD IS PINNED AND THE PIN IS CHECKED FROM INSIDE THE PROCESS. Card 0 on this host carries
# another user's job. CUDA_VISIBLE_DEVICES is a statement of intent; each part report records the
# UUID torch actually saw, which is what a reader can check against `nvidia-smi --query-gpu=uuid`.
#
# THE CPU ARM IS NOT AN ACCIDENT. `full_context_cpu` is the same design, context, code path and seed
# on the other processor, and it is the only CPU-against-GPU comparison in the family. It prices the
# device directly so that no retrieval contrast has to argue about it.
#
# ARMS selects what to build: `all`, `full` for the full-context reference alone, or a
# space-separated list of retrieval keys. The default is NOT `all`, because the cost of the two is
# three orders of magnitude apart: the reference is one forward pass per fold and a retrieval arm is
# one per covered query donor. Naming what to build is cheap; discovering the difference by
# launching a two-hour run you meant to be four minutes is not.
#
# Usage: run_retrieval_arms.sh K DEVICE ARMS [N_JOBS] [N_THREADS] [CUDA_DEV] [TAG] [SIG]
# TAG distinguishes rungs that share a k, e.g. _stacked; SIG is the signature npz the key
# comes from, which is the whole interface between a rung and this driver.
set -u
K="${1:?pass the context size k}"
DEVICE="${2:?pass cpu or cuda}"
ARMS="${3:?pass 'all', 'full', or a space-separated list of retrieval keys}"
N_JOBS="${4:-4}"
N_THREADS="${5:-4}"
CUDA_DEV="${6:-1}"
TAG="${7:-}"
SIG_ARG="${8:-}"

case "$ARMS" in
  all)  BUILD_FULL=1; KEYS="antemortem random tissue antemortem-scrambled supervised-matched" ;;
  full) BUILD_FULL=1; KEYS="" ;;
  *)    BUILD_FULL=0; KEYS="$ARMS" ;;
esac

W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$W/outputs/canonical"
PARTS="$W/analysis/am_context/parts_k${K}${TAG}_${DEVICE}"
LOGS="$W/analysis/am_context/logs"
mkdir -p "$PARTS" "$LOGS"

SIG="${SIG_ARG:-$OUT/multiassay_signature_per_fold.npz}"
[ -f "$SIG" ] || { echo "signature npz not found: $SIG"; exit 2; }

run_one() {
  local arm="$1" fold="$2" dir="$3"; shift 3
  local log="$LOGS/${arm}${TAG}_${DEVICE}_fold${fold}.log"
  CUDA_VISIBLE_DEVICES="$CUDA_DEV" \
  OMP_NUM_THREADS="$N_THREADS" MKL_NUM_THREADS="$N_THREADS" \
    "$W/py" -u "$W/scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py" \
      --device "$DEVICE" --serum-npz "$SIG" --signature-as-key-only --no-compare \
      --folds "$fold" \
      --out-dir "$OUT/$dir/raw" --report "$PARTS/${arm}_fold${fold}.json" \
      "$@" > "$log" 2>&1
  local rc=$?
  echo "$(date +%H:%M:%S) done $arm fold $fold rc=$rc"
}

if [ "$BUILD_FULL" = 1 ]; then
  for fold in 0 1 2 3 4; do
    run_one full_context "$fold" "am_context_full${TAG}_${DEVICE}" &
    while [ "$(jobs -rp | wc -l)" -ge "$N_JOBS" ]; do wait -n; done
  done
fi

for key in $KEYS; do
  for fold in 0 1 2 3 4; do
    run_one "retrieval_${key//-/_}" "$fold" "am_context_${key//-/_}_k${K}${TAG}_${DEVICE}" \
      --retrieval-key "$key" --context-k "$K" &
    while [ "$(jobs -rp | wc -l)" -ge "$N_JOBS" ]; do wait -n; done
  done
done
wait
echo "finished on $DEVICE: full=$BUILD_FULL keys=[$KEYS]"
