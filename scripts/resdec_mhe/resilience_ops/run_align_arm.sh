#!/usr/bin/env bash
# The alignment arm and its permuted-pairing control, five folds on one card.
#
# THE QUESTION. Four ante-mortem seams are on record and every one of them puts blood somewhere the
# representation has already been formed. Nothing has ever trained the 64-dim donor representation
# to be READABLE by blood. This arm does that with a symmetric InfoNCE between two projections, and
# its primary readout is the representation rather than accuracy.
#
# TWO RUN MECHANICS THAT HAVE COST THIS PROJECT TIME, BOTH FIXED HERE RATHER THAN REMEMBERED.
#
# ONE, THE INTERPRETER. `run_serum_film_arm.sh` cd's to a literal main-checkout path and calls
# `.venv/bin/python`. Run from a worktree that would train the MAIN checkout's `src` and every edit
# under this branch would be silently ignored, because the editable install pins an absolute path
# and sys.path[0] is the script's own directory. The root here is derived from the script's own
# location and every python call goes through that root's `./py`, which exports PYTHONPATH.
#
# TWO, THE CARD. A five-fold run is five processes in a chain, and between one fold exiting and the
# next allocating the card reads as free while it is not. The reservation is taken HERE with this
# script's own PID so it lives exactly as long as the chain does, and it is released on exit
# including a failure. Taking it from a short-lived shell would leave a reservation whose owner is
# already gone, which the reader treats as stale and ignores.
#
# THE STOPPING RULE IS PART OF THE ARM, AND OMITTING THE BLOCK FROM THE CONFIG DOES NOT REMOVE IT.
# `configs/default.yaml` carries its own `training.early_stopping`, monitoring `val_nll` at
# min_epochs 25, and a phase config that simply leaves the key out INHERITS it rather than
# disabling it. Checked by merging the two before this arm ran, and the block was there. So the
# removal is explicit: `--es-patience 0` pops it and logs that it did. With `--save-every-epoch`
# beside it every epoch is kept, so the projections can be read past the main task's val/r2 peak.
# `best-*.ckpt` is then NOT written and a consumer using pick_max_r2_ckpt must be pointed at an
# epoch explicitly.
#
# RUN: CFG=configs/resdec_mhe/stacked_key_align.yaml ARMNAME=stacked_key_align SEED=42 GPU=1 \
#        bash scripts/resdec_mhe/resilience_ops/run_align_arm.sh
#      FOLDS="0" ... for a single fold
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

CFG="${CFG:-configs/resdec_mhe/stacked_key_align.yaml}"
ARMNAME="${ARMNAME:-stacked_key_align}"
SEED="${SEED:-42}"
GPU="${GPU:-1}"
FOLDS="${FOLDS:-0 1 2 3 4}"
KEY="${KEY:-outputs/canonical/antemortem_stacked_key_per_fold.npz}"
OUT=outputs/canonical/${ARMNAME}/p5_seed${SEED}
LOG=outputs/logs/${ARMNAME}_seed${SEED}
mkdir -p "$LOG"
FAILED=0

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

[ -x "$ROOT/py" ] || { echo "FATAL: $ROOT/py is missing; this arm must not run through a bare "\
"interpreter, which would import the main checkout's src"; exit 1; }
[ -f "$KEY" ] || { echo "FATAL: the ante-mortem block is missing at $KEY"; exit 1; }

"$ROOT/py" scripts/audit/gpu_reservation.py hold "$GPU" \
  "am-align arm A: ${ARMNAME} seed ${SEED}, five folds" --pid $$
trap '"$ROOT/py" scripts/audit/gpu_reservation.py release "$GPU" --pid $$ || true' EXIT

say "=== ${ARMNAME}, seed ${SEED}, card ${GPU}, folds ${FOLDS} ==="
for F in $FOLDS; do
  say "--- fold $F ---"
  CUDA_VISIBLE_DEVICES="$GPU" \
  TABPFN_MODEL_CACHE_DIR=/host/milan/tank/Joon/__external_programs/tabpfn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$ROOT/py" -u scripts/resdec_mhe/training/train.py \
    --config "$CFG" --fold "$F" --seed "$SEED" \
    --splits-path outputs/splits.json \
    --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
    --save-every-epoch --es-patience 0 \
    --output-dir "$OUT" \
    > "$LOG/fold${F}.log" 2>&1
  rc=$?
  say "    fold $F rc=$rc"
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
done

if [ "$FAILED" -ne 0 ]; then
  say "${ARMNAME} FAILED: $FAILED fold(s); see $LOG/*.log"
  exit 1
fi
say "${ARMNAME} COMPLETE (seed $SEED)"
