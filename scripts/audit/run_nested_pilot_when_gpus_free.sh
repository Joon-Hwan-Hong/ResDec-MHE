#!/usr/bin/env bash
# Run the nested early-stopping pilot AFTER the domain-arm chain releases the GPUs.
#
# WHY THIS IS QUEUED AND NOT RUN NOW (D577). The pilot was launched once against a `nvidia-smi`
# reading of `0 % / 28 MiB` on both GPUs. That reading was TRUE and NOT PREDICTIVE: the domain-arm
# trainers were NFS-blocked, had released their allocation, and reclaimed 39.24 GiB when the I/O
# completed. The pilot OOMed. D540 recorded the identical failure with 0%/31MiB and 41.6 GiB.
#
# So this script does NOT trust the gauge. It waits on the CHAIN DRIVER PID, which is the thing that
# actually predicts whether the GPUs are spoken for, and only then checks memory as a second gate.
#
# WHAT IT TESTS. `train.py` selects its checkpoint with `ModelCheckpoint(monitor="val/r2")` where
# `val` IS the fold being scored, and `outputs/splits.json` has `n_test: 0`. The reported R2 is
# therefore the maximum over epochs of the metric it reports. `outputs/splits_nested.json` carves a
# 62-donor INNER validation set out of each fold's TRAIN portion, leak-verified disjoint from the
# scored fold, so selection happens on donors the score never sees. The scored fold is untouched at
# its full n.
#
# TWO SEEDS, NOT ONE, AND THE REASON IS MEASURED (D576). At n=5 folds the detectable difference is
# 0.0760 R2 while the effects in question are 0.028 to 0.068, so a single seed provably cannot
# resolve this. Seeds 42 and 21 are run: 42 is the canonical, 21 is the seed with the clearest
# final-epoch deficit.
#
# BATCH SIZE IS NOT TOUCHED. Shrinking it to fit a scheduling constraint would change the training
# regime and void the comparison against the canonical 0.4824 this exists to test.
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

CHAIN_PID="${CHAIN_PID:-1814642}"        # domain-arm chain driver
SEEDS="${SEEDS:-42 21}"
FOLD="${FOLD:-0}"
OUT=outputs/audit_nested
LOG=.scratchpad/evidence
mkdir -p "$LOG"
say() { echo "[$(date -Is)] $*"; }

say "waiting on domain-arm chain pid $CHAIN_PID to exit (GPUs are its until then)"
while kill -0 "$CHAIN_PID" 2>/dev/null; do sleep 300; done
say "chain exited"

# Second gate: nobody is HOLDING GPU memory. Both gates must pass.
for _ in $(seq 1 60); do
  held=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  [ "$held" -eq 0 ] && break
  say "still $held process(es) holding GPU memory; waiting"
  sleep 120
done
say "GPU memory clear; starting pilot"

for SEED in $SEEDS; do
  say "=== seed $SEED fold $FOLD : TRAIN on nested splits (selection on the INNER val) ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/host/milan/tank/Joon/proj_ml_snrna \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  .venv/bin/python -u scripts/resdec_mhe/training/train.py \
      --config configs/resdec_mhe/canonical.yaml \
      --fold "$FOLD" --seed "$SEED" \
      --splits-path outputs/splits_nested.json \
      --metadata-path data/metadata_ROSMAP \
      --precomputed-dir data/precomputed \
      --output-dir "$OUT/seed$SEED" \
      > "$LOG/nested_s${SEED}_f${FOLD}_train.log" 2>&1
  rc=$?; say "seed $SEED train rc=$rc"
  [ "$rc" -ne 0 ] && { say "TRAIN FAILED, skipping reinfer for seed $SEED"; continue; }

  ck=$(ls -1 "$OUT/seed$SEED/fold$FOLD/checkpoints/" 2>/dev/null | grep -v last | head -1)
  say "seed $SEED selected checkpoint: ${ck:-NONE}  (its name carries the INNER-val R2)"

  # SCORE against the CANONICAL splits: the true fold, full n, donors the selection never saw.
  say "=== seed $SEED : REINFER against canonical splits ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/host/milan/tank/Joon/proj_ml_snrna \
  .venv/bin/python -u scripts/resdec_mhe/training/reinfer_best_ckpt.py \
      --config configs/resdec_mhe/canonical.yaml \
      --fold "$FOLD" \
      --splits-path outputs/splits.json \
      --metadata-path data/metadata_ROSMAP \
      --precomputed-dir data/precomputed \
      --output-dir "$OUT/seed$SEED" \
      > "$LOG/nested_s${SEED}_f${FOLD}_reinfer.log" 2>&1
  say "seed $SEED reinfer rc=$?"
done

say "=== RESULT: nested-selection R2 on the TRUE fold, against the canonical comparators ==="
say "  canonical fold-0 best-epoch (selected ON the scored fold) : 0.4824"
say "  canonical fold-0 final-epoch                              : 0.4364"
.venv/bin/python - <<'PY'
import json, glob
from pathlib import Path
import numpy as np
from sklearn.metrics import r2_score
for d in sorted(glob.glob('outputs/audit_nested/seed*/fold0')):
    for tag in ('best','final'):
        f=Path(d)/f'val_predictions_{tag}.npz'
        if f.exists():
            z=np.load(f,allow_pickle=True)
            print(f"  {d} {tag:5s}: R2 {r2_score(z['targets'],z['predictions']):+.4f}  n={len(z['targets'])}")
PY
say "DONE"
