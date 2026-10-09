#!/usr/bin/env bash
# Rerun the Table S6 cogn-residual permutation nulls on the observed model's own base.
#
# WHY: every observed Table S6 model is trained on the stacked base ((TabPFN + RF) / 2, sigma the
# element-wise max; _launch_variant_chain.sh steps 2-4), while the original nulls
# (permutation_test_n{20,50}_stacked) rebuilt only TabPFN per permutation. The fixed
# run_permutation_test_cogn_residual.py reads the base from the observed config and rebuilds it.
# Folds, permutation seeds (0..N-1), training seed 42, epochs, selection rule and scoring against the
# TRUE per-fold residualized target are unchanged. Outputs go to NEW directories
# permutation_test_n{N}_rfbase; the old nulls are left in place.
#
# Each target: sharded null over GPU 0 and 1 (_launch_permnull_cogn_residual_shard.sh, as before),
# then aggregation against the seed-42 observed summary. The queue stops at the first failure.
# A target whose permutation_summary.json already exists is skipped, and the shard script resumes
# completed permutations, so a relaunch recomputes nothing that succeeded.
#
# Env:
#   TARGETS  space-separated <variant>:<n_perms>. Default: the five Table S6 targets after the
#            primary, copath_all:20, which was launched separately on 2026-10-09.
#   QUEUE_NAME  log name suffix (default s6_remaining) -> review_cycle_20261009/nulls/queue_<name>.log
#   RF_MAX_CORES  per-shard RF core cap (default 16, as in the observed chain; numerically inert).
#
# Usage (detached):
#   tmux new-session -d -s nullrf_queue 'bash scripts/resdec_mhe/cogn_residual/_launch_permnull_rfbase_queue.sh'
set -uo pipefail

if [ -z "${TMUX:-}" ]; then
    echo "ERROR: this queue runs for many hours and must be in tmux." >&2
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

DEFAULT_TARGETS="copath_axis_tdp_st4:20 panel_cts_mmse30_lv:20 panel_slope_cogn_global:20 gpath_only:50 multi_axis:50"
TARGETS="${TARGETS:-$DEFAULT_TARGETS}"

LOG_DIR="$ROOT/outputs/canonical/review_cycle_20261009/nulls"
mkdir -p "$LOG_DIR"
QLOG="$LOG_DIR/queue_${QUEUE_NAME:-s6_remaining}.log"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$QLOG"; }

log "=== rfbase null queue: $TARGETS ==="
for spec in $TARGETS; do
    variant="${spec%%:*}"
    n_perms="${spec##*:}"
    var_dir="$ROOT/outputs/canonical/cogn_residual/$variant"
    out="$var_dir/permutation_test_n${n_perms}_rfbase"
    # The slope target is undefined for the 48 donors with fewer than 3 visits; its observed model
    # and its original null both ran on the derived 468-donor splits.
    case "$variant" in
        panel_slope_cogn_global) splits="$ROOT/outputs/splits_slope468.json" ;;
        *) splits="$ROOT/outputs/splits.json" ;;
    esac

    if [ -f "$out/permutation_summary.json" ]; then
        log "$variant: skip, $out/permutation_summary.json exists"
        continue
    fi
    mkdir -p "$out"
    log "$variant: N=$n_perms splits=$splits -> $out"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tee -a "$QLOG"

    N_PERMS="$n_perms" \
    VARIANT_CONFIG="$ROOT/configs/resdec_mhe/cogn_residual/${variant}.yaml" \
    RESIDUAL_CACHE_DIR="$var_dir/cache" \
    OUT_BASE="$out" \
    SPLITS_PATH="$splits" \
        bash "$ROOT/scripts/resdec_mhe/cogn_residual/_launch_permnull_cogn_residual_shard.sh" \
        >> "$QLOG" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        log "$variant: shards FAILED rc=$rc; queue stopping"
        exit "$rc"
    fi

    uv run python scripts/resdec_mhe/cogn_residual/aggregate_permnull_cogn_residual.py \
        --shards-dir "$out" \
        --canonical-summary "$var_dir/p5_seed42/best_vs_tabpfn_summary.json" \
        --out-json "$out/permutation_summary.json" >> "$QLOG" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        log "$variant: aggregation FAILED rc=$rc; queue stopping"
        exit "$rc"
    fi
    log "$variant: done"
done
log "=== rfbase null queue COMPLETE ==="
