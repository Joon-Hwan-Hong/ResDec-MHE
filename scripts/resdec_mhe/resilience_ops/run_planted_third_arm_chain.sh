#!/usr/bin/env bash
# Wait on the two-arm runner BY PID, then train the third depth, then read out the band.
# A pid is the process; a pattern would match this waiter's own command line.
set -uo pipefail
cd "$(dirname "$0")/../../.."
tail --pid=3621112 -f /dev/null
echo "=== two-arm runner exited $(date -Is)"
bash scripts/resdec_mhe/resilience_ops/run_planted_intermediate_depths.sh Oligodendrocyte_precursor__a0.2
echo "=== third arm done $(date -Is)"
.venv/bin/python scripts/audit/plant_signal_readout.py 2>&1 | tail -40
echo "=== readout done $(date -Is)"
