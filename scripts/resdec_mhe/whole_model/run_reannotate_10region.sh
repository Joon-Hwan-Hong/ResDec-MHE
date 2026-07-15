#!/usr/bin/env bash
#
# Whole-model Task 0.1 driver: re-annotate the 7 not-yet-built SEA-AD regions to
# the Siletti-31 supercluster taxonomy (reannotate_seaad.py) and run the advisory
# QC gate (qc_reannotation.py), ONE region at a time. The three Phase-2 regions
# were already built and are deliberately NOT re-annotated here.
#
# The re-annotation METHOD is fixed inside reannotate_seaad.py (cell_type_mapper
# 1.6.1, normalization="raw", bootstrap_factor=0.5, map_to_ensembl=False, the
# Siletti reference). This driver only orchestrates; it passes no method flags and
# no QC-threshold overrides (qc_reannotation.py keeps its P7 defaults: coherence
# 0.70, min-cells [5,10,20,50]).
#
# Serial by design: each region is a multi-hour CPU run; no backgrounding and no
# parallelism (overlapping runs would contend for memory/CPU). A per-region
# sentinel and a final done-sentinel are written so an external waiter can poll a
# file instead of sleep+tail.
#
# Usage:  run_reannotate_10region.sh [SENTINEL_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SENTINEL_DIR="${1:-$REPO_ROOT/outputs/replication/seaad/_sentinels}"
PY="/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"

# The 7 regions to build, in order. (The three already-built Phase-2 regions are
# intentionally absent so this driver never re-annotates them.)
REGIONS=(AnG FI HIP ITG LEC STG V1C)

mkdir -p "$SENTINEL_DIR"
cd "$REPO_ROOT"

echo "[reannot10] REPO_ROOT=$REPO_ROOT"
echo "[reannot10] SENTINEL_DIR=$SENTINEL_DIR"
echo "[reannot10] PY=$PY"
echo "[reannot10] regions=${REGIONS[*]}"

for R in "${REGIONS[@]}"; do
    echo "=================================================================="
    echo "[reannot10] START region $R  ($(date -Iseconds))"
    echo "=================================================================="

    echo "[reannot10] $R: re-annotate -> Siletti-31 (reannotate_seaad.py)"
    env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
        "$PY" scripts/resdec_mhe/resilience_ops/reannotate_seaad.py --region "$R" \
        || { rc=$?; echo "[reannot10] ERROR: reannotate failed for $R (rc=$rc)" >&2; exit "$rc"; }

    date -Iseconds > "$SENTINEL_DIR/reannot_${R}.done"
    echo "[reannot10] DONE region $R re-annotation  -> $SENTINEL_DIR/reannot_${R}.done"
done

# QC ONCE over all 7 regions. qc_reannotation.py writes a single consolidated
# qc_report.json keyed only by the regions passed, so a per-region call inside the
# loop would overwrite it (leaving only the last region's verdict). Call it once
# with the full region list; P7 defaults kept (coherence 0.70, min_cells
# [5,10,20,50]). The per-region re-annotation stdout already prints coverage +
# mean confidence + substrate counts, so early per-region signal is not lost.
echo "[reannot10] QC gate over all ${#REGIONS[@]} regions (qc_reannotation.py, P7 defaults)"
env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
    "$PY" scripts/resdec_mhe/resilience_ops/qc_reannotation.py --regions "${REGIONS[@]}" \
    || { rc=$?; echo "[reannot10] ERROR: qc failed (rc=$rc)" >&2; exit "$rc"; }

date -Iseconds > "$SENTINEL_DIR/REANNOT_10REGION_DONE"
echo "[reannot10] ALL ${#REGIONS[@]} regions complete -> $SENTINEL_DIR/REANNOT_10REGION_DONE"
