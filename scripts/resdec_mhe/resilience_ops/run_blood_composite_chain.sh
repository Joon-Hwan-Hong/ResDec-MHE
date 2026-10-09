#!/usr/bin/env bash
# Wait on the composite runner BY PID, then run its permutation null. A pattern would match this
# waiter's own command line; a pid is the process.
set -uo pipefail
cd "$(dirname "$0")/../../.."
tail --pid=2897608 -f /dev/null
echo "=== composite finished, starting its null $(date -Is)"
bash scripts/resdec_mhe/resilience_ops/run_blood_encoder_composite_perm.sh
echo "=== null finished $(date -Is)"
