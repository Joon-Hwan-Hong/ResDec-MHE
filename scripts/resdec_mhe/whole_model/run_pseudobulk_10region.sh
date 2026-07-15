#!/usr/bin/env bash
#
# Whole-model Task 0.2 driver: build per-(donor,CT) pseudobulk on the 4785 panel
# for the 7 not-yet-built SEA-AD regions (build_seaad_pseudobulk.py), ONE region
# at a time. DFC/MTG/MEC were built in Phase 3.1 and are deliberately NOT rebuilt.
#
# The pseudobulk RECIPE is fixed inside build_seaad_pseudobulk.py (subset to the
# 4785 panel FIRST, then normalize_total(1e4) -> log1p, per-(donor,CT)
# mean-of-log1p; streamed CSR). This driver only orchestrates; it passes no
# recipe flags.
#
# Serial by design: streamed CSR, ~minutes/region. Per-region + final sentinels
# let an external waiter poll a file instead of sleep+tail.
#
# Usage:  run_pseudobulk_10region.sh [SENTINEL_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SENTINEL_DIR="${1:-$REPO_ROOT/outputs/replication/seaad/_sentinels}"
PY="/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"

REGIONS=(AnG FI HIP ITG LEC STG V1C)

mkdir -p "$SENTINEL_DIR"
cd "$REPO_ROOT"
echo "[pseudobulk10] REPO_ROOT=$REPO_ROOT  SENTINEL_DIR=$SENTINEL_DIR"
echo "[pseudobulk10] regions=${REGIONS[*]}"

for R in "${REGIONS[@]}"; do
    echo "=================================================================="
    echo "[pseudobulk10] START region $R  ($(date -Iseconds))"
    env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
        "$PY" scripts/resdec_mhe/resilience_ops/build_seaad_pseudobulk.py --region "$R" \
        || { rc=$?; echo "[pseudobulk10] ERROR: pseudobulk failed for $R (rc=$rc)" >&2; exit "$rc"; }
    date -Iseconds > "$SENTINEL_DIR/pseudobulk_${R}.done"
    echo "[pseudobulk10] DONE region $R  -> $SENTINEL_DIR/pseudobulk_${R}.done"
done

date -Iseconds > "$SENTINEL_DIR/PSEUDOBULK_10REGION_DONE"
echo "[pseudobulk10] ALL ${#REGIONS[@]} regions complete -> $SENTINEL_DIR/PSEUDOBULK_10REGION_DONE"
