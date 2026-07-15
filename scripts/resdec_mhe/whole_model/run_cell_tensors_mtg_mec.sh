#!/usr/bin/env bash
#
# Whole-model D10 gap-fix driver: build cell_data / cell_offsets tensors for MTG
# and MEC. These were NOT built in Phase 4.1 (4.1 built ONLY DFC's cell-tensors;
# the 4.1 multi-region transport used pseudobulk slots, not per-cell tensors), and
# they are out of scope for run_cell_tensors_10region.sh (which covers the 7 new
# regions). G0 requires all 10 regions to have cell-tensors, so this closes the gap
# with the SAME builder + defaults as the other 8 regions (recipe fixed inside
# build_seaad_cell_tensors.py; this driver only orchestrates + drops sentinels).
#
# RAM-HEAVY (MTG ~1.18M cells, MEC ~970K): strictly ONE region at a time, no
# parallelism. Run only when no other heavy job is active (i.e. AFTER the LIANA
# run finishes) to respect one-heavy-job-at-a-time.
#
# Usage:  run_cell_tensors_mtg_mec.sh [SENTINEL_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SENTINEL_DIR="${1:-$REPO_ROOT/outputs/replication/seaad/_sentinels}"
PY="/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"

REGIONS=(MTG MEC)

mkdir -p "$SENTINEL_DIR"
cd "$REPO_ROOT"
echo "[celltensors_mtgmec] REPO_ROOT=$REPO_ROOT  SENTINEL_DIR=$SENTINEL_DIR"
echo "[celltensors_mtgmec] regions=${REGIONS[*]} (RAM-heavy; strictly serial; D10 gap-fix)"

for R in "${REGIONS[@]}"; do
    echo "=================================================================="
    echo "[celltensors_mtgmec] START region $R  ($(date -Iseconds))"
    env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
        "$PY" scripts/resdec_mhe/resilience_ops/build_seaad_cell_tensors.py --region "$R" \
        || { rc=$?; echo "[celltensors_mtgmec] ERROR: cell-tensors failed for $R (rc=$rc)" >&2; exit "$rc"; }
    date -Iseconds > "$SENTINEL_DIR/celltensors_${R}.done"
    echo "[celltensors_mtgmec] DONE region $R  -> $SENTINEL_DIR/celltensors_${R}.done"
done

date -Iseconds > "$SENTINEL_DIR/CELLTENSORS_MTG_MEC_DONE"
echo "[celltensors_mtgmec] MTG+MEC complete -> $SENTINEL_DIR/CELLTENSORS_MTG_MEC_DONE"
