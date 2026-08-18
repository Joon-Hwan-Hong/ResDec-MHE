#!/usr/bin/env bash
# Parameterized residual-variant chain: caches -> train+reinfer -> permutation null -> aggregate.
#
# WHY THIS EXISTS instead of a fourth copy of _launch_phaseN_variant*_*.sh: those launchers hardcode
# their variant in three places each. The co-pathology work needs this chain for T1 and then once per
# axis for the T2 loop, so copying it again would be building the duplication this project's own rules
# warn about. Everything variant-specific is an argument; the step order and the recorded default
# arguments below are unchanged from the audited sequence in
# docs/plans/2026-06-27-v8-full-revalidation.md lines 110-123.
#
# Env:
#   VARIANT_NAME  required, e.g. copath_all. Names the config and the outputs/ subtree.
#   N_PERMS       default 20 (variant B's N; variant A used 50).
#   SEED          default 42.
#   ROOT          default auto-derived.
#
# Usage:
#   tmux new -s t1chain 'VARIANT_NAME=copath_all bash scripts/resdec_mhe/cogn_residual/_launch_variant_chain.sh'
#
# Every step is SKIPPED when its terminal artifact already exists, so a re-launch after a failure
# recomputes nothing that succeeded.
set -uo pipefail

if [ -z "${TMUX:-}" ]; then
    echo "ERROR: this chain runs for hours and must be in tmux to survive SSH disconnect." >&2
    exit 1
fi

: "${VARIANT_NAME:?VARIANT_NAME required (e.g. copath_all)}"
N_PERMS="${N_PERMS:-20}"
SEED="${SEED:-42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ROOT"
export PYTHONPATH="$ROOT"

# NOTE: this block MUST stay below ROOT. Its default expands $ROOT, and under `set -u` an
# unbound ROOT aborts the script. That failure is INVISIBLE when the caller passes
# SPLITS_PATH (the default is then never evaluated), so it shipped while the slope run
# passed one explicitly and only appeared on the next run that omitted it.
# SPLITS_PATH lets a variant run on a DERIVED cohort. It exists because a target can be
# undefined for some subjects (the cognitive-slope target has no value for the 48 donors with
# fewer than 3 visits), and the honest handling is to drop them from the folds rather than
# impute or silently fall back. Every step below that needs fold membership takes it;
# build_stacked_cache_cogn_residual.py does NOT, because it reads subject ids straight out of
# the TabPFN and RF cache npz files it averages.
SPLITS_PATH="${SPLITS_PATH:-$ROOT/outputs/splits.json}"
# EXPORTED, not merely assigned: steps 5 and 6 hand off to sibling scripts
# (run_5fold_parallel.sh, _launch_permnull_cogn_residual_shard.sh) that read it from the
# ENVIRONMENT. Leaving it a plain shell variable would silently work when the caller passed
# it as an env var and silently fall back to the 516-subject default when it did not, which
# is the worst of both: a cohort mismatch between the caches and the model that no step
# would report.
export SPLITS_PATH

VAR_DIR="$ROOT/outputs/canonical/cogn_residual/$VARIANT_NAME"
CONFIG="$ROOT/configs/resdec_mhe/cogn_residual/${VARIANT_NAME}.yaml"
RESID_CACHE="$VAR_DIR/cache"
TABPFN_CACHE="$VAR_DIR/tabpfn_cache"
RF_CACHE="$VAR_DIR/rf_cache"
STACKED_CACHE="$VAR_DIR/stacked_cache"
TRAIN_OUT="$VAR_DIR/p5_seed${SEED}"
PERM_OUT="$VAR_DIR/permutation_test_n${N_PERMS}_stacked"
SENTINEL_DIR="$ROOT/outputs/canonical/cogn_residual/_chain_sentinels"
LOG_DIR="$ROOT/outputs/canonical/cogn_residual/_chain_logs"
mkdir -p "$SENTINEL_DIR" "$LOG_DIR" "$VAR_DIR"

MASTER="$LOG_DIR/${VARIANT_NAME}_chain.log"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$MASTER"; }

fail() {
    local step="$1" rc="$2"
    log "STEP $step FAILED rc=$rc; chain stopping. See $MASTER"
    touch "$SENTINEL_DIR/${VARIANT_NAME}_FAIL_${step}_${rc}"
    exit "$rc"
}

[ -f "$CONFIG" ] || { log "ERROR: no config at $CONFIG"; exit 2; }

log "=== variant chain: $VARIANT_NAME (N_PERMS=$N_PERMS SEED=$SEED) ==="
log "config = $CONFIG"
log "GPUs:"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tee -a "$MASTER"

# ---------------------------------------------------------------------------
# STEP 1: residual target cache. NOT built here on purpose.
# The axis flags are variant-specific (which axes are binarized, the missing policy, the fill), and
# inventing them generically would be guessing at the estimand. The chain REQUIRES the target and
# refuses to proceed without it, so the target is always built and verified deliberately.
# ---------------------------------------------------------------------------
if [ ! -f "$RESID_CACHE/summary.json" ]; then
    log "ERROR: no residual target at $RESID_CACHE."
    log "  Build it with scripts/resdec_mhe/cogn_residual/compute_residual_target.py using the axis"
    log "  flags recorded in the head comment of $CONFIG, then re-launch."
    exit 2
fi
log "STEP 1 residual target present: $(python3 -c "import json,sys;print(len(json.load(open('$RESID_CACHE/summary.json'))['axes']))" 2>/dev/null || echo '?') axes"

# ---------------------------------------------------------------------------
# STEP 2: TabPFN-on-residual cache (GPU, measured 3.5 min for a 5-fold variant).
# --top-k-dir defaults to data/canonical and --model-version to V2_6; both are the audited defaults
# (the variant injects the residual TARGET while FEATURES stay the canonical top-2000), so passing
# them explicitly would only create a second place for them to drift.
# ---------------------------------------------------------------------------
if [ -f "$TABPFN_CACHE/tabpfn_outer_fold4.npz" ]; then
    log "STEP 2 skip: TabPFN cache already complete"
else
    log "STEP 2 building TabPFN-on-residual cache -> $TABPFN_CACHE"
    uv run python scripts/resdec_mhe/cogn_residual/build_tabpfn_cache_cogn_residual.py \
        --variant-name "$VARIANT_NAME" \
        --residual-cache-dir "$RESID_CACHE" \
        --out-dir "$TABPFN_CACHE" \
        --folds 0 1 2 3 4 \
        --splits-path "$SPLITS_PATH" >> "$MASTER" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || fail "2_tabpfn_cache" "$rc"
    log "STEP 2 done"
fi

# ---------------------------------------------------------------------------
# STEP 3: RF-on-residual cache (CPU, measured 10-15 min). Mirrors the TabPFN cache schema.
#
# RF_KWARGS sets n_jobs=-1, which takes every core on the box. RF_MAX_CORES caps that through
# joblib's LOKY_MAX_CPU_COUNT (verified: cpu_count 64 -> 16, effective_n_jobs(-1) 64 -> 16) so the
# chain does not saturate a shared machine. The cap is NUMERICALLY INERT: random_state is fixed and
# the trees are independent, so thread count changes scheduling only, never the fitted forest.
# Raise RF_MAX_CORES on an idle box; it only trades wall-clock for citizenship.
# ---------------------------------------------------------------------------
RF_MAX_CORES="${RF_MAX_CORES:-16}"
if [ -f "$RF_CACHE/tabpfn_outer_fold4.npz" ]; then
    log "STEP 3 skip: RF cache already complete"
else
    log "STEP 3 building RF-on-residual cache -> $RF_CACHE (capped at $RF_MAX_CORES cores)"
    LOKY_MAX_CPU_COUNT="$RF_MAX_CORES" OMP_NUM_THREADS="$RF_MAX_CORES" \
    uv run python scripts/resdec_mhe/cogn_residual/build_rf_cache_cogn_residual.py \
        --residual-cache-dir "$RESID_CACHE" \
        --out-dir "$RF_CACHE" \
        --folds 0 1 2 3 4 \
        --splits-path "$SPLITS_PATH" >> "$MASTER" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || fail "3_rf_cache" "$rc"
    log "STEP 3 done"
fi

# ---------------------------------------------------------------------------
# STEP 4: stacked cache = 50/50 average of the two above (CPU, ~1 min).
# ---------------------------------------------------------------------------
if [ -f "$STACKED_CACHE/tabpfn_outer_fold4.npz" ]; then
    log "STEP 4 skip: stacked cache already complete"
else
    log "STEP 4 building stacked cache -> $STACKED_CACHE"
    uv run python scripts/resdec_mhe/cogn_residual/build_stacked_cache_cogn_residual.py \
        --tabpfn-cache-dir "$TABPFN_CACHE" \
        --rf-cache-dir "$RF_CACHE" \
        --out-dir "$STACKED_CACHE" \
        --folds 0 1 2 3 4 >> "$MASTER" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || fail "4_stacked_cache" "$rc"
    log "STEP 4 done"
fi

# ---------------------------------------------------------------------------
# STEP 5: 5-fold train across both GPUs, then reinfer (which writes the
# best_vs_tabpfn_summary.json that step 6's aggregator reads `ours.r2` out of).
#
# TABPFN_DIR is EXPORTED rather than passed, because run_5fold_parallel.sh does not forward it and
# run_reinfer_parallel.sh defaults it to data/canonical. That default would make the summary's tab_*
# columns a TabPFN trained on RAW cognition sitting beside a model predicting the RESIDUAL, i.e. two
# different estimands in one table. It does not touch `ours.r2`, which is the only value consumed
# downstream, but a coherent table costs nothing. Exporting keeps this out of a shared script.
# ---------------------------------------------------------------------------
if [ -f "$TRAIN_OUT/best_vs_tabpfn_summary.json" ]; then
    log "STEP 5 skip: training + reinfer already complete"
else
    log "STEP 5 training 5 folds on both GPUs -> $TRAIN_OUT"
    export TABPFN_DIR="$STACKED_CACHE"
    CONFIG="$CONFIG" OUTROOT="$TRAIN_OUT" SEED="$SEED" RUN_REINFER=1 \
        METADATA_PATH="data/metadata_ROSMAP" PRECOMPUTED_DIR="data/precomputed" \
        bash "$ROOT/scripts/resdec_mhe/training/run_5fold_parallel.sh" >> "$MASTER" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || fail "5_train" "$rc"
    log "STEP 5 done"
fi

# ---------------------------------------------------------------------------
# STEP 6: permutation null, sharded one GPU per shard, then aggregate.
# ---------------------------------------------------------------------------
if [ -f "$PERM_OUT/permutation_summary.json" ]; then
    log "STEP 6 skip: permutation summary already present"
else
    mkdir -p "$PERM_OUT"
    log "STEP 6 permutation null N=$N_PERMS -> $PERM_OUT"
    N_PERMS="$N_PERMS" VARIANT_CONFIG="$CONFIG" RESIDUAL_CACHE_DIR="$RESID_CACHE" \
        OUT_BASE="$PERM_OUT" SPLITS_PATH="$SPLITS_PATH" \
        bash "$ROOT/scripts/resdec_mhe/cogn_residual/_launch_permnull_cogn_residual_shard.sh" \
        >> "$MASTER" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || fail "6_permnull_shards" "$rc"

    log "STEP 6 aggregating"
    uv run python scripts/resdec_mhe/cogn_residual/aggregate_permnull_cogn_residual.py \
        --shards-dir "$PERM_OUT" \
        --canonical-summary "$TRAIN_OUT/best_vs_tabpfn_summary.json" \
        --out-json "$PERM_OUT/permutation_summary.json" >> "$MASTER" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || fail "6_permnull_aggregate" "$rc"
    log "STEP 6 done"
fi

log "=== variant chain COMPLETE: $VARIANT_NAME ==="
touch "$SENTINEL_DIR/${VARIANT_NAME}_CHAIN_DONE"
