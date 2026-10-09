#!/bin/bash
# One GPU lane for the count-matched sparse-row control.
#   $1 = physical GPU index; $2 = arm tag (a tree under data/countmatched_20261008/); rest = seeds.
#
# The training command is the planted lane's (.scratchpad/planted/train_lane.sh) with --seed
# varied, which is the canonical Fig. 2A configuration: configs/resdec_mhe/canonical.yaml, the
# frozen outputs/splits.json folds, and the TabPFN caches at data/canonical UNCHANGED. Only the
# encoder input tree differs. After each seed's five folds, the same GPU runs that model's
# expression zeroing (scripts/audit/meta_review_countmatched_zeroing.py).
cd /host/milan/tank/Joon/proj_ml_snrna
gpu=$1; arm=$2; shift 2
PRE="data/countmatched_20261008/$arm"
BASE="outputs/canonical/meta_review_20261008/countmatched"
LOGS="$BASE/logs"
mkdir -p "$LOGS"
for seed in "$@"; do
  OUT="$BASE/$arm/seed$seed"
  mkdir -p "$OUT"
  for F in 0 1 2 3 4; do
    echo "=== $(date +%F_%T) $arm seed $seed fold $F gpu$gpu ==="
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=. SCIPY_ARRAY_API=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    .venv/bin/python -u scripts/resdec_mhe/training/train.py \
        --config configs/resdec_mhe/canonical.yaml --fold "$F" --seed "$seed" \
        --splits-path outputs/splits.json \
        --tabpfn-oof-dir data/canonical --tabpfn-outer-dir data/canonical \
        --metadata-path data/metadata_ROSMAP --precomputed-dir "$PRE" \
        --output-dir "$OUT" \
        > "$LOGS/train_${arm}_seed${seed}_f${F}.log" 2>&1
    rc=$?
    echo "$arm seed$seed f$F rc=$rc" >> "$LOGS/train_exitcodes.txt"
  done
  n=$(find "$OUT" -name "best-*.ckpt" 2>/dev/null | wc -l)
  echo "=== $(date +%F_%T) $arm seed $seed trained, $n best ckpts; zeroing ==="
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=. SCIPY_ARRAY_API=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv/bin/python -u scripts/audit/meta_review_countmatched_zeroing.py --arm "$arm" --seed "$seed" \
      > "$LOGS/zeroing_${arm}_seed${seed}.log" 2>&1
  rc=$?
  echo "$arm seed$seed zeroing rc=$rc" >> "$LOGS/train_exitcodes.txt"
done
echo "=== $(date +%F_%T) lane gpu$gpu $arm DONE ==="
