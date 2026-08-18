#!/usr/bin/env bash
# Keeps docs/handoffs/residual-variant-index.md current while the weekend queue runs, and
# stamps the finish. Independent of any agent session.
#
# WHY NOT A CRON OR A CHAT-SIDE WAITER. This session's scheduler is session-only: its jobs are
# "gone when this agent session ends". A conversation-side background waiter has the same
# lifetime. A run that outlives the session therefore needs its recording to live on the box,
# which is what this is. It is also why the reporter it calls is stateless and idempotent:
# whoever reads the ledger next gets the truth from the artifacts, not from a process that had
# to still be alive.
#
# It only READS. It never launches, mutates, or kills a run, so it is safe to start, stop, or
# restart at any point, including mid-queue.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ROOT"
export PYTHONPATH="$ROOT"

INTERVAL="${INTERVAL:-900}"          # 15 min; the runs are ~9 h, so this is plenty
MAX_HOURS="${MAX_HOURS:-96}"         # hard stop so a forgotten watcher cannot live forever
SENTINEL="$ROOT/outputs/canonical/cogn_residual/_chain_sentinels/WEEKEND_QUEUE_DONE"
LOG="$ROOT/outputs/canonical/cogn_residual/_chain_logs/weekend_watcher.log"
mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

# The sentinel may already exist from a PREVIOUS queue. Gate on its mtime advancing, not on
# its existence, or the watcher would declare victory before this queue has run at all.
BEFORE=$(stat -c %Y "$SENTINEL" 2>/dev/null || echo 0)
log "watcher started; sentinel baseline mtime=$BEFORE; interval=${INTERVAL}s; cap=${MAX_HOURS}h"

deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
while :; do
    "$ROOT/.venv/bin/python" "$ROOT/.scratchpad/copath/report_queue_results.py" >/dev/null 2>&1
    rc=$?
    [ "$rc" -ne 0 ] && log "WARN: reporter exited rc=$rc"

    NOW=$(stat -c %Y "$SENTINEL" 2>/dev/null || echo 0)
    if [ "$NOW" -gt "$BEFORE" ]; then
        log "SENTINEL ADVANCED: the weekend queue finished"
        "$ROOT/.venv/bin/python" "$ROOT/.scratchpad/copath/report_queue_results.py" 2>&1 | tee -a "$LOG"
        {
            echo ""
            echo "---"
            echo ""
            echo "## QUEUE FINISHED $(date '+%Y-%m-%d %H:%M:%S')"
            echo ""
            echo "The weekend queue wrote its completion sentinel. Its own per-variant verdicts"
            echo "are in \`outputs/canonical/cogn_residual/_chain_logs/weekend_queue.log\`; the"
            echo "table above is regenerated from the artifacts themselves."
            echo ""
            echo "**Nothing has been registered yet.** No EXP entry, no D-log decision and no"
            echo "handoff update is written automatically. Each COMPLETE variant above still needs"
            echo "registering, and each carries the same two bounds: \`p\` is floored by N, and the"
            echo "per-cell-type ordering was floor-reproduced on every arm tested (D461), so a"
            echo "completed null licenses a predictability claim and nothing per-cell-type."
        } >> "$ROOT/docs/handoffs/residual-variant-index.md"
        log "stamped the finish into docs/handoffs/residual-variant-index.md"
        break
    fi

    if ! tmux has-session -t weekend 2>/dev/null; then
        log "tmux session 'weekend' is GONE and the sentinel never advanced."
        log "The queue died or was killed. Ledger regenerated one last time; investigate"
        log "outputs/canonical/cogn_residual/_chain_logs/weekend_queue.log"
        "$ROOT/.venv/bin/python" "$ROOT/.scratchpad/copath/report_queue_results.py" 2>&1 | tee -a "$LOG"
        break
    fi

    if [ "$(date +%s)" -ge "$deadline" ]; then
        log "watcher hit its ${MAX_HOURS}h cap and is exiting; the queue may still be running"
        break
    fi
    sleep "$INTERVAL"
done
log "watcher exiting"
