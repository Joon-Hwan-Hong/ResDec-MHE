#!/usr/bin/env bash
# Structural-floor TRIO for a residual variant's Captum IG attribution:
#   observed  +  gene_axis floor  +  marginal_matched floor,  all with the SAME code.
#
# WHY THIS RUNS THE OBSERVED ARM AGAIN INSTEAD OF REUSING THE ONE ON DISK.
# `outputs/canonical/cogn_residual/<variant>/interpretability/captum_ig/` already holds an
# observed arm, dated 2026-06-28 (gpath_only) and 2026-06-29 (multi_axis). Since then
# EIGHTEEN commits have touched captum_composite_attribution.py, and more have touched
# src/models and the datamodule the attribution runs through. Several are on the
# attribution hot path by their own description: 07cb7a2 added the --input-shuffle seam
# that did not exist when those arms were made, da81feb caches the cell branch on the
# ROSMAP gradient attribution path, 6ba298f declines the discarded attention weights
# there, cf06239 moves the encoder branches under no_grad, 130dfb9 changes how often the
# all-masked flag is read. That is at minimum a REASSOCIATING change and in places a
# METHOD change.
#
# Pairing a floor produced today against an observed arm produced in June would therefore
# differ in TWO variables, the shuffle and eighteen commits, and this project's rule is
# that a floor must differ from its reference in the SAME variables as the arm it bounds.
# So the trio is regenerated whole. The June arms are NOT touched and NOT overwritten:
# this writes under .../interpretability/gradient_trio/, mirroring the ROSMAP layout at
# outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/.
#
# WHAT IT IS FOR. Track 2 established on the raw-cognition arm that the attribution
# DIRECTION channel is floor-reproduced (the floors assign the same sign to 96% to 98% of
# the observed directional pairs). The resilience arms have no floor, so that conclusion
# currently rests on a measurement for raw cognition plus an inference for resilience.
# This closes the inference. See docs/plans/2026-08-13-track2-directional-targets-scoping.md
# and decision D458.
#
# COST, measured off the ROSMAP trio's own timing blocks rather than estimated:
#   observed          load 73.8s + attribute 355.4s
#   gene_axis         load 43.4s + attribute 398.3s
#   marginal_matched  load 11.2s + attribute 191.1s
# about 18 minutes of GPU for one trio, so about 36 minutes for both variants.
#
# Env:
#   VARIANTS      space-separated, default "gpath_only multi_axis".
#   GATE_SENTINEL optional path. When set, the script BLOCKS until that file exists before
#                 touching a GPU. Use it to queue behind a running chain rather than
#                 contending with it. Waits on the file, never polls with sleep+pgrep.
#   GATE_TIMEOUT  seconds to wait for the gate before giving up. Default 43200 (12 h).
#   SEED          default 42, selects the p5_seed<SEED> checkpoint root.
#
# Usage, queued behind the T2 permutation chain:
#   tmux new -s floortrio 'GATE_SENTINEL=outputs/canonical/cogn_residual/_chain_sentinels/copath_axis_tdp_st4_CHAIN_DONE \
#     bash scripts/resdec_mhe/cogn_residual/_launch_variant_attribution_trio.sh'
#
# Every arm is SKIPPED when its own composite_attributions.npz already exists, so a
# re-launch after a failure recomputes nothing that succeeded.
set -uo pipefail

if [ -z "${TMUX:-}" ]; then
    echo "ERROR: this runs for tens of minutes on a GPU and must be in tmux." >&2
    exit 1
fi

VARIANTS="${VARIANTS:-gpath_only multi_axis}"
SEED="${SEED:-42}"
GATE_TIMEOUT="${GATE_TIMEOUT:-43200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ROOT"
export PYTHONPATH="$ROOT"

SENTINEL_DIR="$ROOT/outputs/canonical/cogn_residual/_chain_sentinels"
LOG_DIR="$ROOT/outputs/canonical/cogn_residual/_chain_logs"
mkdir -p "$SENTINEL_DIR" "$LOG_DIR"
MASTER="$LOG_DIR/variant_attribution_trio.log"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$MASTER"; }

# ---- gate ------------------------------------------------------------------
if [ -n "${GATE_SENTINEL:-}" ]; then
    log "GATE: waiting for $GATE_SENTINEL (timeout ${GATE_TIMEOUT}s)"
    waited=0
    while [ ! -e "$GATE_SENTINEL" ]; do
        if [ "$waited" -ge "$GATE_TIMEOUT" ]; then
            log "GATE TIMEOUT after ${waited}s; NOT starting. The gated run is still live."
            exit 1
        fi
        sleep 60
        waited=$((waited + 60))
    done
    log "GATE: $GATE_SENTINEL present after ${waited}s; proceeding"
fi

# ---- preflight -------------------------------------------------------------
# A failure here is cheaper than a failure 6 minutes into an attribution, and far cheaper
# than one that surfaces hours later when the gate finally opens and nobody is watching.
#
# THE DATA PATHS ARE THE REASON THIS BLOCK EXISTS. configs/default.yaml ships PLACEHOLDERS
# ("path/to/your/metadata_dir/", "path/to/your/precomputed_dataset_cache/") and the
# cogn_residual variant configs do not override them, so a run driven from a variant config
# alone resolves data.metadata_path and data.precomputed_dir to paths that do not exist.
# The producer's --metadata-path / --precomputed-dir flags exist for exactly this, and the
# values below are the ones scripts/run_benchmarks.py:135,137 uses.
METADATA_PATH="${METADATA_PATH:-$ROOT/data/metadata_ROSMAP}"
PRECOMPUTED_DIR="${PRECOMPUTED_DIR:-$ROOT/data/precomputed}"
[ -f "$METADATA_PATH/metadata.csv" ] || {
    log "PREFLIGHT FAIL: no metadata.csv under $METADATA_PATH"; exit 1; }
n_pt=$(find "$PRECOMPUTED_DIR" -maxdepth 1 -name '*.pt' 2>/dev/null | wc -l)
[ "$n_pt" -ge 1 ] || {
    log "PREFLIGHT FAIL: no .pt files under $PRECOMPUTED_DIR"; exit 1; }
log "PREFLIGHT ok: metadata $METADATA_PATH, precomputed $PRECOMPUTED_DIR ($n_pt .pt files)"
# SPLITS_PATH is load-bearing for any variant whose cohort is DERIVED. panel_slope_cogn_global
# is defined on 468 donors (the 48 with an undefined cognitive slope removed), so running it
# against the parent 516 splits feeds the datamodule 38 subjects whose target is NaN and
# outside holdout_test, and its guard correctly refuses rather than silently swapping the
# estimand. That is exactly how the 2026-08-17 trio run failed all three slope arms.
SPLITS_PATH="${SPLITS_PATH:-$ROOT/outputs/splits.json}"
[ -f "$SPLITS_PATH" ] || {
    log "PREFLIGHT FAIL: missing splits $SPLITS_PATH"; exit 1; }
log "SPLITS: $SPLITS_PATH"

for v in $VARIANTS; do
    cfg="$ROOT/configs/resdec_mhe/cogn_residual/${v}.yaml"
    pred="$ROOT/outputs/canonical/cogn_residual/${v}/p5_seed${SEED}"
    [ -f "$cfg" ] || { log "PREFLIGHT FAIL: missing config $cfg"; exit 1; }
    n_ckpt=$(find "$pred" -name 'best-*.ckpt' 2>/dev/null | wc -l)
    if [ "$n_ckpt" -lt 5 ]; then
        log "PREFLIGHT FAIL: $pred holds $n_ckpt best-*.ckpt, need one per fold (>=5)"
        exit 1
    fi
    log "PREFLIGHT ok: $v (config, $n_ckpt checkpoints)"
done

nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | tee -a "$MASTER"

# ---- the trio --------------------------------------------------------------
run_arm() {
    local variant="$1" kind="$2"
    local base="$ROOT/outputs/canonical/cogn_residual/${variant}/interpretability/gradient_trio/captum_ig"
    local resolved="$base"
    local flag=()
    if [ "$kind" != "none" ]; then
        resolved="${base}_shuffle_${kind}"
        flag=(--input-shuffle "$kind")
    fi
    if [ -f "$resolved/composite_attributions.npz" ]; then
        log "SKIP $variant/$kind: $resolved/composite_attributions.npz exists"
        return 0
    fi
    log "RUN $variant/$kind -> $resolved"
    "$ROOT/.venv/bin/python" \
        "$ROOT/scripts/resdec_mhe/interpretability/captum_composite_attribution.py" \
        --config "$ROOT/configs/resdec_mhe/cogn_residual/${variant}.yaml" \
        --pred-root "$ROOT/outputs/canonical/cogn_residual/${variant}/p5_seed${SEED}" \
        --out-dir "$base" \
        --cohort rosmap \
        --metadata-path "$METADATA_PATH" \
        --precomputed-dir "$PRECOMPUTED_DIR" \
        --splits-path "$SPLITS_PATH" \
        "${flag[@]}" 2>&1 | tee -a "$MASTER"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        log "FAILED $variant/$kind rc=$rc"
        return "$rc"
    fi
    if [ ! -f "$resolved/composite_attributions.npz" ]; then
        log "FAILED $variant/$kind: rc=0 but no npz at $resolved (verify by ARTIFACT, not rc)"
        return 1
    fi
    log "OK $variant/$kind"
    return 0
}

# FAIL FAST ON THE FIRST ARM. This producer has no smoke arm (it says so at
# captum_composite_attribution.py:1491), so the invocation below cannot be validated
# cheaply and is first exercised for real here. If arm 1 fails it is almost certainly the
# INVOCATION rather than that arm, and grinding through five more identical failures wastes
# half an hour and buries the one log line that matters. Later arms do not abort the run,
# because by then the invocation is proven and a single failure is arm-specific.
failures=0
attempted=0
for v in $VARIANTS; do
    for kind in none gene_axis marginal_matched; do
        run_arm "$v" "$kind"
        rc=$?
        attempted=$((attempted + 1))
        if [ "$rc" -ne 0 ]; then
            failures=$((failures + 1))
            if [ "$attempted" -eq 1 ]; then
                log "ABORT: the FIRST arm failed, so this is the invocation and not the arm."
                log "       Fix the command in this script, then re-launch; completed arms skip."
                exit 1
            fi
        fi
    done
done

if [ "$failures" -ne 0 ]; then
    log "DONE WITH $failures FAILED ARM(S); no sentinel written"
    exit 1
fi

touch "$SENTINEL_DIR/VARIANT_ATTRIBUTION_TRIO_DONE"
log "ALL ARMS OK; sentinel $SENTINEL_DIR/VARIANT_ATTRIBUTION_TRIO_DONE"
log "NEXT: point .scratchpad/copath/track2_direction_vs_floor.py at each variant's"
log "      gradient_trio/ dir to read the direction-vs-floor result per resilience arm."
