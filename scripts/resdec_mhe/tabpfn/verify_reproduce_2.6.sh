#!/usr/bin/env bash
# ============================================================================
# Verify-reproduce runner for the frozen TabPFN-2.6 canonical baseline.
#
# Confirms the TabPFN-2.6 pipeline reproduces within tolerance and establishes
# the A/B noise floor BEFORE the TabPFN-2.6 -> v3 migration. Three stages:
#
#   Stage 1  Regenerate the canonical (feature-set A, seed 42, top_k 2000)
#            TabPFN-2.6 caches via the existing producers
#            (compute_top_k_features -> compute_oof -> compute_outer), writing
#            ALL artifacts to a SCRATCH dir.
#   Stage 2  Re-run the canonical deep-model train+reinfer per fold reading the
#            SCRATCH caches, writing to a SCRATCH run dir.
#   Stage 3  Compute noise_floor.json: regenerated-vs-archived cache deltas +
#            reproduced composite R2 vs 0.4436 + standalone TabPFN R2 vs 0.3994.
#
# SAFETY: writes ONLY under outputs/verify_repro_2.6/. Never writes data/canonical
# or outputs/canonical. The producers' --output-dir/--top-k-dir/--csv-output-dir
# and the trainer's --output-dir + --tabpfn-{oof,outer}-dir are all redirected to
# the scratch tree (see the explicit args below). A guard at the top of Stage 1
# fails loud if any redirect resolves inside data/canonical or outputs/canonical.
#
# Env overrides (all optional):
#   TABPFN_MODEL_CACHE_DIR  TabPFN-2.6 weights dir
#                           (default: /host/milan/tank/Joon/__external_programs/tabpfn)
#   REF_CACHES_DIR          archived reference caches for the noise-floor compare
#                  (default: /host/milan/tank/Joon/__ARCHIVE/frozen-pre-tabpfn3-2026-06-25/data/canonical)
#   GPU_LIST                comma-separated GPUs for Stage 2 (default: "0,1")
#   STAGE1_GPU              single GPU index for the serial Stage-1 producers (default: 0)
#   SKIP_STAGE1 / SKIP_STAGE2  set to 1 to skip (resume / debug)
#
# Usage (mate, in tmux):
#   tmux new -s verify_repro 'bash scripts/resdec_mhe/tabpfn/verify_reproduce_2.6.sh \
#       2>&1 | tee outputs/verify_repro_2.6/runner.log'
# ============================================================================
set -euo pipefail

# ---- tmux preflight (feedback_long_runs_need_tmux.md): Stage 2 trains 5 folds
# end-to-end (~1-2 hr) plus reinfer; Stage 1 adds TabPFN inference. Total is well
# above the 30-min SIGHUP threshold, so a bare SSH session would lose the run.
if [ -z "${TMUX:-}" ]; then
    echo "ERROR: This runner takes >30 min and must run inside tmux to survive SSH disconnect." >&2
    echo "  tmux new -s verify_repro 'bash $0 2>&1 | tee outputs/verify_repro_2.6/runner.log'" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ROOT"

# ---- Determinism + environment ------------------------------------------- #
# SCIPY_ARRAY_API=1 is REQUIRED by this venv (scikit-learn array-API support is
# enabled; importing sklearn/tabpfn without it raises). PYTHONPATH pins imports
# to THIS checkout (feedback_subprocess_pythonpath_leak.md). Thread caps mirror
# the test-hygiene determinism recipe.
export SCIPY_ARRAY_API=1
export PYTHONPATH="${PYTHONPATH:-$ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TABPFN_MODEL_CACHE_DIR="${TABPFN_MODEL_CACHE_DIR:-/host/milan/tank/Joon/__external_programs/tabpfn}"

# ---- Fixed canonical knobs (NOT configurable: this is a faithful repro) ---- #
SEED=42
FEATURE_SET="A"
TOP_K=2000
CONFIG="configs/resdec_mhe/canonical.yaml"
SPLITS="outputs/splits.json"
PRECOMPUTED_DIR="data/precomputed"
METADATA_DIR="data/metadata_ROSMAP"
METADATA_CSV="${METADATA_DIR}/metadata.csv"

# ---- Scratch output tree (the ONLY writable destinations) ----------------- #
VERIFY_ROOT="outputs/verify_repro_2.6"
SCRATCH_CACHES="${VERIFY_ROOT}/caches"     # regenerated TabPFN caches + top-k JSON
SCRATCH_RUN="${VERIFY_ROOT}/run"           # deep-model train+reinfer outputs
SCRATCH_CSV="${VERIFY_ROOT}/pipeline"      # producer baseline CSV (paper-table schema)
NOISE_FLOOR_JSON="${VERIFY_ROOT}/noise_floor.json"

REF_CACHES_DIR="${REF_CACHES_DIR:-/host/milan/tank/Joon/__ARCHIVE/frozen-pre-tabpfn3-2026-06-25/data/canonical}"
GPU_LIST="${GPU_LIST:-0,1}"
STAGE1_GPU="${STAGE1_GPU:-0}"

mkdir -p "$SCRATCH_CACHES" "$SCRATCH_RUN" "$SCRATCH_CSV"

# ---- Hard safety guard: refuse any write target under the live reference ---- #
# Resolve the scratch dirs and assert none is inside data/canonical or
# outputs/canonical. This is the last line of defense against a future edit
# accidentally pointing a redirect back at the live 2.6 reference.
abspath() { python -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$1"; }
LIVE_DATA="$(abspath data/canonical)"
LIVE_OUT="$(abspath outputs/canonical)"
for d in "$SCRATCH_CACHES" "$SCRATCH_RUN" "$SCRATCH_CSV" "$NOISE_FLOOR_JSON"; do
    rp="$(abspath "$d")"
    case "$rp" in
        "$LIVE_DATA"/*|"$LIVE_DATA"|"$LIVE_OUT"/*|"$LIVE_OUT")
            echo "FATAL: write target $rp is inside the live reference. Aborting." >&2
            exit 2
            ;;
    esac
done
echo "[safety] all write targets confirmed outside data/canonical and outputs/canonical"
echo "[env] TABPFN_MODEL_CACHE_DIR=$TABPFN_MODEL_CACHE_DIR"
echo "[env] GPU_LIST=$GPU_LIST  STAGE1_GPU=$STAGE1_GPU"
nvidia-smi -L || true
date

# ============================================================================ #
# STAGE 1 — regenerate canonical TabPFN-2.6 caches into SCRATCH_CACHES         #
# ============================================================================ #
# The three producers loop over all 5 folds internally (no --fold flag), so this
# stage is serial on a single GPU. compute_oof + compute_outer run TabPFN
# inference (~412 train / ~104 val subjects x 2000 feats x 5 folds), which is the
# fast part of the pipeline. top-k uses XGBoost on CPU.
if [ "${SKIP_STAGE1:-0}" != "1" ]; then
    echo ""
    echo "=== STAGE 1: regenerate TabPFN-2.6 caches (seed=$SEED feature_set=$FEATURE_SET top_k=$TOP_K) ==="
    date

    echo "[1a] compute_top_k_features -> $SCRATCH_CACHES"
    CUDA_VISIBLE_DEVICES="$STAGE1_GPU" uv run python \
        scripts/resdec_mhe/tabpfn/compute_top_k_features.py \
        --splits-path "$SPLITS" \
        --precomputed-dir "$PRECOMPUTED_DIR" \
        --metadata-csv "$METADATA_CSV" \
        --output-dir "$SCRATCH_CACHES" \
        --feature-set "$FEATURE_SET" \
        --top-k "$TOP_K" \
        --seed "$SEED" \
        2>&1 | tee "$VERIFY_ROOT/stage1a_top_k.log"

    echo "[1b] compute_oof -> $SCRATCH_CACHES (reads top-k from same scratch dir)"
    CUDA_VISIBLE_DEVICES="$STAGE1_GPU" uv run python \
        scripts/resdec_mhe/tabpfn/compute_oof.py \
        --splits-path "$SPLITS" \
        --precomputed-dir "$PRECOMPUTED_DIR" \
        --metadata-csv "$METADATA_CSV" \
        --top-k-dir "$SCRATCH_CACHES" \
        --output-dir "$SCRATCH_CACHES" \
        --feature-set "$FEATURE_SET" \
        --top-k "$TOP_K" \
        --n-inner-folds 5 \
        --seed "$SEED" \
        2>&1 | tee "$VERIFY_ROOT/stage1b_oof.log"

    echo "[1c] compute_outer -> $SCRATCH_CACHES (npz) + $SCRATCH_CSV (baseline CSV)"
    CUDA_VISIBLE_DEVICES="$STAGE1_GPU" uv run python \
        scripts/resdec_mhe/tabpfn/compute_outer.py \
        --splits-path "$SPLITS" \
        --precomputed-dir "$PRECOMPUTED_DIR" \
        --metadata-csv "$METADATA_CSV" \
        --top-k-dir "$SCRATCH_CACHES" \
        --output-dir "$SCRATCH_CACHES" \
        --csv-output-dir "$SCRATCH_CSV" \
        --feature-set "$FEATURE_SET" \
        --top-k "$TOP_K" \
        --seed "$SEED" \
        2>&1 | tee "$VERIFY_ROOT/stage1c_outer.log"

    echo "=== STAGE 1 done ==="
    date
else
    echo "[skip] STAGE 1 skipped (SKIP_STAGE1=1)"
fi

# ============================================================================ #
# STAGE 2 — deep-model train + reinfer reading SCRATCH caches                  #
# ============================================================================ #
# Folds are sharded across GPU_LIST. Each train.py invocation redirects BOTH the
# OOF and outer TabPFN caches to SCRATCH_CACHES and writes to SCRATCH_RUN. We
# replicate run_5fold_parallel.sh's batch-of-N-GPUs pattern here because that
# driver does not forward --tabpfn-{oof,outer}-dir; reinfer is then delegated to
# run_reinfer_parallel.sh (which DOES accept TABPFN_OOF_DIR / TABPFN_OUTER_DIR).
if [ "${SKIP_STAGE2:-0}" != "1" ]; then
    echo ""
    echo "=== STAGE 2: deep-model train (5 folds across GPUs $GPU_LIST) reading scratch caches ==="
    date

    IFS=',' read -ra GPUS <<< "$GPU_LIST"
    N_GPUS_EFF=${#GPUS[@]}
    FOLDS=(0 1 2 3 4)
    N_FAILED=0

    idx=0
    while (( idx < ${#FOLDS[@]} )); do
        PIDS=()
        DESCR=()
        for ((g = 0; g < N_GPUS_EFF; g++)); do
            if (( idx >= ${#FOLDS[@]} )); then break; fi
            fold=${FOLDS[$idx]}
            gpu=${GPUS[$g]}
            out="$SCRATCH_RUN/fold${fold}"
            mkdir -p "$out"
            # Skip-on-success resume (mirrors run_5fold_parallel.sh).
            if [[ -f "$out/summary.json" ]]; then
                echo "[$(date '+%H:%M:%S')] fold $fold already trained — skipping"
                idx=$((idx + 1)); continue
            fi
            echo "[$(date '+%H:%M:%S')] train fold $fold -> GPU $gpu"
            CUDA_VISIBLE_DEVICES="$gpu" uv run python \
                scripts/resdec_mhe/training/train.py \
                --config "$CONFIG" \
                --fold "$fold" \
                --seed "$SEED" \
                --splits-path "$SPLITS" \
                --precomputed-dir "$PRECOMPUTED_DIR" \
                --metadata-path "$METADATA_DIR" \
                --tabpfn-oof-dir "$SCRATCH_CACHES" \
                --tabpfn-outer-dir "$SCRATCH_CACHES" \
                --output-dir "$SCRATCH_RUN" \
                > "$out/fold${fold}_train.log" 2>&1 &
            PIDS+=($!)
            DESCR+=("fold${fold}:gpu${gpu}:pid=$!")
            idx=$((idx + 1))
        done
        for i in "${!PIDS[@]}"; do
            if wait "${PIDS[$i]}"; then
                echo "[$(date '+%H:%M:%S')] done ${DESCR[$i]}"
            else
                echo "[$(date '+%H:%M:%S')] FAILED ${DESCR[$i]}"
                N_FAILED=$((N_FAILED + 1))
            fi
        done
    done
    if (( N_FAILED > 0 )); then
        echo "FATAL: $N_FAILED training fold(s) failed; see $SCRATCH_RUN/fold*/fold*_train.log" >&2
        exit 1
    fi

    echo ""
    echo "=== STAGE 2: reinfer best-epoch predictions (reads scratch caches) ==="
    date
    # run_reinfer_parallel.sh writes val_predictions_best.npz into $OUTROOT/foldN/
    # and a best_vs_tabpfn_summary.json comparing against TABPFN_DIR. Point both
    # the LightningModule caches (TABPFN_OOF_DIR/TABPFN_OUTER_DIR) and the summary
    # comparison (TABPFN_DIR) at the scratch caches so nothing reads data/canonical.
    OUTROOT="$SCRATCH_RUN" \
    CONFIG="$CONFIG" \
    TABPFN_DIR="$SCRATCH_CACHES" \
    TABPFN_OOF_DIR="$SCRATCH_CACHES" \
    TABPFN_OUTER_DIR="$SCRATCH_CACHES" \
    METADATA_PATH="$METADATA_DIR" \
    PRECOMPUTED_DIR="$PRECOMPUTED_DIR" \
    GPU_LIST="$GPU_LIST" \
        bash scripts/resdec_mhe/training/run_reinfer_parallel.sh \
        2>&1 | tee "$VERIFY_ROOT/stage2_reinfer.log"

    echo "=== STAGE 2 done ==="
    date
else
    echo "[skip] STAGE 2 skipped (SKIP_STAGE2=1)"
fi

# ============================================================================ #
# STAGE 3 — noise floor                                                        #
# ============================================================================ #
echo ""
echo "=== STAGE 3: compute noise_floor.json ==="
date
uv run python scripts/resdec_mhe/tabpfn/verify_repro_noise_floor.py \
    --new-caches-dir "$SCRATCH_CACHES" \
    --ref-caches-dir "$REF_CACHES_DIR" \
    --run-root "$SCRATCH_RUN" \
    --out "$NOISE_FLOOR_JSON" \
    2>&1 | tee "$VERIFY_ROOT/stage3_noise_floor.log"

echo ""
echo "=== ALL DONE. Noise floor at: $NOISE_FLOOR_JSON ==="
date
