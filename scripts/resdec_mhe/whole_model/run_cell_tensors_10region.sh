#!/usr/bin/env bash
#
# Whole-model Task 0.3 driver: build cell_data / cell_offsets tensors for the 7
# not-yet-built SEA-AD regions (build_seaad_cell_tensors.py), ONE region at a
# time. DFC was built in Phase 4.1 and is deliberately NOT rebuilt here. MTG/MEC
# were NOT built in 4.1 (4.1 built only DFC's cell-tensors; the multi-region
# transport used pseudobulk slots, not per-cell tensors), so they are built by the
# separate run_cell_tensors_mtg_mec.sh (decision D10), NOT this 7-region driver.
#
# RAM-HEAVY: the per-cell tensor build materializes many cells per region (the
# largest new regions, V1C/STG/ITG, have 400K-640K nuclei), so this runs strictly
# ONE region at a time (no backgrounding, no parallelism) to avoid OOM. The
# cell-tensor RECIPE is fixed inside build_seaad_cell_tensors.py; this driver only
# orchestrates.
#
# Usage:  run_cell_tensors_10region.sh [SENTINEL_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SENTINEL_DIR="${1:-$REPO_ROOT/outputs/replication/seaad/_sentinels}"
PY="/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"

REGIONS=(AnG FI HIP ITG LEC STG V1C)

mkdir -p "$SENTINEL_DIR"
cd "$REPO_ROOT"
echo "[celltensors10] REPO_ROOT=$REPO_ROOT  SENTINEL_DIR=$SENTINEL_DIR"
echo "[celltensors10] regions=${REGIONS[*]} (RAM-heavy; strictly serial)"

for R in "${REGIONS[@]}"; do
    echo "=================================================================="
    echo "[celltensors10] START region $R  ($(date -Iseconds))"
    env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
        "$PY" scripts/resdec_mhe/resilience_ops/build_seaad_cell_tensors.py --region "$R" \
        || { rc=$?; echo "[celltensors10] ERROR: cell-tensors failed for $R (rc=$rc)" >&2; exit "$rc"; }
    date -Iseconds > "$SENTINEL_DIR/celltensors_${R}.done"
    echo "[celltensors10] DONE region $R  -> $SENTINEL_DIR/celltensors_${R}.done"
done

date -Iseconds > "$SENTINEL_DIR/CELLTENSORS_10REGION_DONE"
echo "[celltensors10] ALL ${#REGIONS[@]} regions complete -> $SENTINEL_DIR/CELLTENSORS_10REGION_DONE"
