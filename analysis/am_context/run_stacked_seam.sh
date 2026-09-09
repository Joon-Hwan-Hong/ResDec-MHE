#!/usr/bin/env bash
# The tabular-base seam on the stacked representation: fused plus its two controls.
#
# EXPLICIT DESTINATIONS, NOT THE DEFAULTS. The producer's default fused tree is EXP-367's arm, and
# a run pointed there would overwrite the comparator this run is read against. The producer refuses
# that on its own through the signature-file guard, and these paths mean it never has to.
#
# CPU, because each arm is one forward pass per fold against the full training context: minutes,
# and no card is taken from anyone.
set -eu
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$W/outputs/canonical"
KEY="$OUT/antemortem_stacked_key_per_fold.npz"
LOGS="$W/analysis/am_context/logs"; mkdir -p "$LOGS"

run () {
  local tag="$1"; shift
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$W/py" -u \
    "$W/scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py" \
    --device cpu --serum-npz "$KEY" --no-compare \
    --out-dir "$OUT/stacked_fused_base${tag}/raw" \
    --report "$OUT/stacked_fused_base${tag}.json" "$@" > "$LOGS/stacked_seam${tag}.log" 2>&1
  echo "$(date +%H:%M:%S) done stacked_fused_base${tag} rc=$?"
}

run ""            &
run "_shuffled"   --shuffle-serum    &
run "_scrambled"  --scramble-coverage &
wait
echo "all three arms finished"
