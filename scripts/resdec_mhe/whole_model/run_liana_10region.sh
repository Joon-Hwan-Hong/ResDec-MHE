#!/usr/bin/env bash
#
# Whole-model Task 0.4 driver: build per-donor LIANA+ cell-cell communication
# edges for ALL 10 SEA-AD regions (LIANA was never built for any of them), ONE
# region at a time.
#
# Per region, two steps:
#   1. Build the region's LIANA-input AnnData (seaad_liana_input.py): raw UMI
#      counts in .raw (what LIANA reads via use_raw=True), var_names = gene
#      symbols, obs joined to the Phase-0 re-annotation (supercluster_name +
#      donor_id). Written to a temp .h5ad under outputs/replication/seaad/_work/.
#   2. Run run_liana.py --adata <temp> with the PINNED ROSMAP CellChatDB recipe
#      (li.mt.rank_aggregate CellChatDB / expr_prop 0.1 / min_cells 10 / n_perms
#      100 / seed 42 / use_raw True / --n-jobs 8 [ROSMAP run_full_pipeline.sh:138 --
#      n_jobs distributes the permutations so it is faithfulness-relevant, not just
#      speed]), keyed by --subject-column donor_id, writing per-donor parquet to
#      data/liana_cache/seaad_<R>/.
# Then the temp input is deleted (each is large; DFC is ~1.36M cells x 36601 genes).
#
# The rank_aggregate recipe is fixed inside run_liana.py and is byte-identical to
# the ROSMAP CCC build; this driver only orchestrates and passes the pinned flags
# explicitly for provenance.
#
# Serial by design: heavy (multi-hour/region). Per-region + final sentinels let an
# external waiter poll a file instead of sleep+tail.
#
# Usage:  run_liana_10region.sh [SENTINEL_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SENTINEL_DIR="${1:-$REPO_ROOT/outputs/replication/seaad/_sentinels}"
WORK_DIR="$REPO_ROOT/outputs/replication/seaad/_work"
PY="/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"

# LIANA was never built for any SEA-AD region -> build all 10 here. DFC is LAST
# because it is by far the largest (~1.36M cells) and the memory peak; running it
# last means an unexpected DFC OOM does not waste the other 9 regions' hours of
# compute (each region resumes-skips cached donors on re-run).
REGIONS=(MTG MEC AnG FI HIP ITG LEC STG V1C DFC)

mkdir -p "$SENTINEL_DIR" "$WORK_DIR"
cd "$REPO_ROOT"
echo "[liana10] REPO_ROOT=$REPO_ROOT  SENTINEL_DIR=$SENTINEL_DIR  WORK_DIR=$WORK_DIR"
echo "[liana10] regions=${REGIONS[*]}"

for R in "${REGIONS[@]}"; do
    echo "=================================================================="
    echo "[liana10] START region $R  ($(date -Iseconds))"
    TMP_H5AD="$WORK_DIR/liana_input_${R}.h5ad"
    mkdir -p "$REPO_ROOT/data/liana_cache/seaad_${R}"

    # Step 1: build the LIANA-input AnnData (raw counts -> .raw, symbols, joined obs).
    env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
        "$PY" src/analysis/replication/seaad_liana_input.py --region "$R" --out "$TMP_H5AD" \
        || { rc=$?; echo "[liana10] ERROR: build LIANA input failed for $R (rc=$rc)" >&2; exit "$rc"; }

    # Step 2: run LIANA+ per donor with the pinned ROSMAP CellChatDB recipe.
    env SCIPY_ARRAY_API=1 PYTHONPATH="$REPO_ROOT" OMP_NUM_THREADS=16 \
        "$PY" scripts/data/run_liana.py \
        --adata "$TMP_H5AD" \
        --config configs/default.yaml \
        --output-dir "data/liana_cache/seaad_${R}/" \
        --subject-column donor_id \
        --resource CellChatDB \
        --min-cells 10 \
        --n-perms 100 \
        --seed 42 \
        --n-jobs 8 \
        || { rc=$?; echo "[liana10] ERROR: run_liana failed for $R (rc=$rc)" >&2; exit "$rc"; }

    # Delete the (large) temp LIANA-input h5ad.
    rm -f "$TMP_H5AD"

    date -Iseconds > "$SENTINEL_DIR/liana_${R}.done"
    echo "[liana10] DONE region $R  -> $SENTINEL_DIR/liana_${R}.done"
done

date -Iseconds > "$SENTINEL_DIR/LIANA_10REGION_DONE"
echo "[liana10] ALL ${#REGIONS[@]} regions complete -> $SENTINEL_DIR/LIANA_10REGION_DONE"
