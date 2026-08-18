#!/usr/bin/env bash
# Sequential weekend queue: run several residual-variant chains back to back, unattended.
#
# WHY SEQUENTIAL AND NOT PARALLEL. Each chain's permutation null ALREADY shards across both
# GPUs (10 perms per shard, one shard pinned per GPU). Two chains at once would contend for the
# same two cards and the same NFS mount, and the measured effect of NFS contention on this
# workload is not small: T2's per-perm time went from 24 to 60 minutes when one unrelated reader
# started pulling 534 GB off /tank. Sequential is both simpler and, on the measurement, faster.
#
# COST, from the measured record and NOT estimated. A full chain is caches + train/reinfer +
# an N=20 permutation null. T1 took about 8 h; T2 ran 15:34 to 00:21 = 8 h 47 m under contention,
# about 52.7 min per perm per shard. So budget ~9 h per variant, and expect 4 variants to fill a
# weekend with room to spare.
#
# Env:
#   QUEUE     space-separated variant names, run in order. Each needs
#             configs/resdec_mhe/cogn_residual/<name>.yaml and
#             outputs/canonical/cogn_residual/<name>/cache/summary.json to exist.
#   N_PERMS   default 20, passed through to each chain.
#   SEED      default 42.
#
# Usage:
#   tmux new -s weekend 'QUEUE="panel_cts_mmse30_lv copath_axis_caa_4gp" \
#     bash scripts/resdec_mhe/cogn_residual/_launch_weekend_queue.sh'
#
# Each chain skips any step whose terminal artifact exists, so re-launching after a failure
# recomputes nothing that succeeded. A failing chain does NOT stop the queue: the next variant
# still runs, because one variant's failure says nothing about the next one's inputs.
set -uo pipefail

if [ -z "${TMUX:-}" ]; then
    echo "ERROR: this queue runs for DAYS and must be in tmux to survive SSH disconnect." >&2
    exit 1
fi

: "${QUEUE:?QUEUE required, e.g. QUEUE=\"panel_cts_mmse30_lv copath_axis_caa_4gp\"}"
N_PERMS="${N_PERMS:-20}"
SEED="${SEED:-42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ROOT"
export PYTHONPATH="$ROOT"

SENTINEL_DIR="$ROOT/outputs/canonical/cogn_residual/_chain_sentinels"
LOG_DIR="$ROOT/outputs/canonical/cogn_residual/_chain_logs"
mkdir -p "$SENTINEL_DIR" "$LOG_DIR"
MASTER="$LOG_DIR/weekend_queue.log"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$MASTER"; }

# ---- preflight the WHOLE queue before starting any of it ---------------------
# A missing config on variant 4 should surface now, not eight hours from now.
fail=0
for v in $QUEUE; do
    cfg="$ROOT/configs/resdec_mhe/cogn_residual/${v}.yaml"
    sum="$ROOT/outputs/canonical/cogn_residual/${v}/cache/summary.json"
    [ -f "$cfg" ] || { log "PREFLIGHT FAIL: missing $cfg"; fail=1; }
    [ -f "$sum" ] || { log "PREFLIGHT FAIL: missing $sum"; fail=1; }
done
[ "$fail" -eq 0 ] || { log "queue NOT started"; exit 1; }
log "PREFLIGHT ok for: $QUEUE  (N_PERMS=$N_PERMS, SEED=$SEED)"

# A stamping run rewrites provenance, so record the SHA the queue started from. Any commit made
# while this runs will make artifacts disagree with it, which is the point of writing it down.
log "launch SHA: $(git rev-parse HEAD)  (do NOT commit while this queue runs)"
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | tee -a "$MASTER"

# ---- run ---------------------------------------------------------------------
done_list=""; failed_list=""
for v in $QUEUE; do
    log "=================================================================="
    log "QUEUE: starting $v"
    log "=================================================================="
    VARIANT_NAME="$v" N_PERMS="$N_PERMS" SEED="$SEED" \
        bash "$ROOT/scripts/resdec_mhe/cogn_residual/_launch_variant_chain.sh"
    rc=$?
    summary="$ROOT/outputs/canonical/cogn_residual/${v}/permutation_test_n${N_PERMS}_stacked/permutation_summary.json"
    if [ "$rc" -eq 0 ] && [ -f "$summary" ]; then
        log "QUEUE: $v OK (rc=0, summary present)"
        "$ROOT/.venv/bin/python" -c "
import json,sys
d=json.load(open('$summary'))
print('    obs R2 %+.4f  N %d  null %+.4f +/- %.4f  #>=obs %d  z %.2f  p %.4f (min %.4f)' % (
 d['canonical_mean_r2'], d['n_permutations'], d['null_mean'], d['null_std'],
 d['n_null_ge_canonical'], d['z_under_null'], d['p_value_one_sided'], d['p_min_achievable_at_n']))
" 2>&1 | tee -a "$MASTER"
        done_list="$done_list $v"
    else
        # Verify by ARTIFACT, not by rc alone: a chain can exit 0 with no summary written.
        log "QUEUE: $v FAILED (rc=$rc, summary present: $([ -f "$summary" ] && echo yes || echo no))"
        failed_list="$failed_list $v"
    fi
done

log "=================================================================="
log "QUEUE COMPLETE. ok:${done_list:- none}  failed:${failed_list:- none}"
touch "$SENTINEL_DIR/WEEKEND_QUEUE_DONE"
log "sentinel $SENTINEL_DIR/WEEKEND_QUEUE_DONE"
