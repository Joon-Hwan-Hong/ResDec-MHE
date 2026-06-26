#!/usr/bin/env bash
# ============================================================================
# Reusable A/B ARM runner for the TabPFN-2.6 -> v3 migration.
#
# Runs ONE arm of the A/B: a single (model_version, top_k) corner of the
# canonical ResDec-MHE pipeline, holding EVERYTHING else fixed (seed 42,
# feature-set A, canonical.yaml, the same frozen top-k feature subset, the same
# input data). The ONLY intended A/B variable is --model-version (V2_6 vs V3).
# --top-k selects which frozen feature corner (2000 or 4000) the arm runs on.
#
# Three stages, mirroring verify_reproduce_2.6.sh but with NO top-k regeneration
# (the slow XGBoost step is skipped: the frozen canonical top-k JSONs are reused
# read-only, which isolates the TabPFN version as the sole moving part):
#
#   Stage 1  Regenerate ONLY the TabPFN caches (compute_oof + compute_outer) with
#            --model-version $MV, pointing --top-k-dir at the FROZEN top-k JSONs
#            and writing the npz caches to <out-root>/caches.
#   Stage 2  Train the deep model per fold (canonical.yaml) reading the arm's
#            scratch caches, across both GPUs, then reinfer best-epoch preds
#            (delegated to run_reinfer_parallel.sh with the arm scratch paths).
#   Stage 3  Write <out-root>/arm_metrics.json: per-fold + mean-of-folds + pooled
#            composite R2/RMSE, standalone TabPFN R2/RMSE, the resolved
#            model_version / top_k / loaded ckpt filename, and peak VRAM only if a
#            stage wrote peak_vram_mib.txt (none does by default; null otherwise).
#
# SAFETY: writes ONLY under outputs/tabpfn3_ab/. The frozen top-k JSONs and the
# main-checkout input data (precomputed / metadata / splits) are READ-ONLY. A
# guard at the top of Stage 1 fails loud if --out-root resolves anywhere outside
# outputs/tabpfn3_ab/ (so a future edit cannot point a write back at
# data/canonical, outputs/canonical, or the main checkout's data tree).
#
# Required args:
#   --model-version {V2_6,V3}   the ONLY A/B variable
#   --top-k {2000,4000}         the frozen feature corner
#   --out-root <dir>            per-arm scratch root (must be under outputs/tabpfn3_ab/)
#
# Env overrides (all optional):
#   TABPFN_MODEL_CACHE_DIR  weights dir holding BOTH the 2.6 and v3 ckpts
#                           (default: /host/milan/tank/Joon/__external_programs/tabpfn)
#   TOP_K_DIR_2000          frozen top-k JSON dir for k=2000
#                           (default: <MAIN>/data/canonical)
#   TOP_K_DIR_4000          frozen top-k JSON dir for k=4000
#                           (default: <MAIN>/data/canonical/top_k_variants/k4000)
#   GPU_LIST                comma-separated GPUs for Stage 2 (default: "0,1")
#   STAGE1_GPU              single GPU for the serial Stage-1 producers (default: 0)
#   SKIP_STAGE1 / SKIP_STAGE2  set to 1 to skip (resume / debug)
#
# Usage (mate, in tmux) -- one arm per launch, both GPUs:
#   tmux new -s ab_v3_k2000 \
#     'bash scripts/resdec_mhe/tabpfn/run_ab_arm.sh \
#        --model-version V3 --top-k 2000 \
#        --out-root outputs/tabpfn3_ab/V3_k2000 \
#        2>&1 | tee outputs/tabpfn3_ab/V3_k2000/runner.log'
# ============================================================================
set -euo pipefail

# ---- Argument parsing ----------------------------------------------------- #
MODEL_VERSION=""
TOP_K=""
OUT_ROOT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-version) MODEL_VERSION="$2"; shift 2 ;;
        --top-k)         TOP_K="$2"; shift 2 ;;
        --out-root)      OUT_ROOT="$2"; shift 2 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ -z "$MODEL_VERSION" || -z "$TOP_K" || -z "$OUT_ROOT" ]]; then
    echo "ERROR: --model-version, --top-k and --out-root are all required." >&2
    echo "  e.g. --model-version V3 --top-k 2000 --out-root outputs/tabpfn3_ab/V3_k2000" >&2
    exit 2
fi
case "$MODEL_VERSION" in
    V2_6|V3) ;;
    *) echo "ERROR: --model-version must be V2_6 or V3 (got '$MODEL_VERSION')." >&2; exit 2 ;;
esac
case "$TOP_K" in
    2000|4000) ;;
    *) echo "ERROR: --top-k must be 2000 or 4000 (got '$TOP_K')." >&2; exit 2 ;;
esac

# ---- tmux preflight (feedback_long_runs_need_tmux.md): Stage 2 trains 5 folds
# end-to-end plus reinfer, well above the 30-min SIGHUP threshold, so a bare SSH
# session would lose the run.
if [ -z "${TMUX:-}" ]; then
    echo "ERROR: This runner takes >30 min and must run inside tmux to survive SSH disconnect." >&2
    echo "  tmux new -s ab_arm 'bash $0 --model-version $MODEL_VERSION --top-k $TOP_K --out-root $OUT_ROOT 2>&1 | tee $OUT_ROOT/runner.log'" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$ROOT"

# ---- Main checkout (input data + frozen top-k live here, not in the worktree).
# The worktree's own data/ is empty/gitignored, so every input path is pinned to
# the main checkout explicitly.
MAIN_CHECKOUT="/host/milan/tank/Joon/proj_ml_snrna"

# ---- Determinism + environment (mirrors verify_reproduce_2.6.sh) ---------- #
# SCIPY_ARRAY_API=1 is REQUIRED by this venv. PYTHONPATH pins imports to THIS
# worktree (feedback_subprocess_pythonpath_leak.md): without it `import src.*`
# falls through to the main checkout's src/. Thread caps mirror the test-hygiene
# determinism recipe.
export SCIPY_ARRAY_API=1
export PYTHONPATH="${PYTHONPATH:-$ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TABPFN_MODEL_CACHE_DIR="${TABPFN_MODEL_CACHE_DIR:-/host/milan/tank/Joon/__external_programs/tabpfn}"

# ---- Fixed canonical knobs (held constant across BOTH arms) ---------------- #
# These MUST equal the verify-reproduce values that produced
# outputs/verify_repro_2.6/noise_floor.json; the floor comparison is invalid
# otherwise. The noise floor measures run-to-run wobble at exactly this
# (seed, feature-set, config), so any change here would compare the A/B delta
# against a floor measured under different conditions.
SEED=42
FEATURE_SET="A"
CONFIG="configs/resdec_mhe/canonical.yaml"

# ---- READ-ONLY main-checkout input data ----------------------------------- #
SPLITS="${MAIN_CHECKOUT}/outputs/splits.json"
PRECOMPUTED_DIR="${MAIN_CHECKOUT}/data/precomputed"
METADATA_DIR="${MAIN_CHECKOUT}/data/metadata_ROSMAP"
METADATA_CSV="${METADATA_DIR}/metadata.csv"

# ---- READ-ONLY frozen top-k JSON dir (selected by --top-k) ----------------- #
# Reuse the canonical frozen top-k feature subset so the TabPFN version is the
# only thing that moves. k=2000 -> the canonical fold JSONs; k=4000 -> the
# canonical k4000 variant. Overridable via TOP_K_DIR_2000 / TOP_K_DIR_4000.
TOP_K_DIR_2000="${TOP_K_DIR_2000:-${MAIN_CHECKOUT}/data/canonical}"
TOP_K_DIR_4000="${TOP_K_DIR_4000:-${MAIN_CHECKOUT}/data/canonical/top_k_variants/k4000}"
if [[ "$TOP_K" == "2000" ]]; then
    TOP_K_DIR="$TOP_K_DIR_2000"
else
    TOP_K_DIR="$TOP_K_DIR_4000"
fi

# ---- TabPFN >2000-feature override (k4000 corner ONLY) --------------------- #
# TabPFN's prior was trained on <=2000 features and fit() raises a
# TabPFNValidationError above that, unless ignore_pretraining_limits=True. The
# k4000 corner feeds 4000 features, so it MUST pass --ignore-pretraining-limits
# to both producers; the k2000 corner stays exactly as-is (flag absent ->
# producer default False), preserving the canonical 2000-feature path. Build an
# array so the empty-string case adds NO argument to the k2000 command line.
IGNORE_LIMITS_ARGS=()
if (( TOP_K > 2000 )); then
    IGNORE_LIMITS_ARGS=(--ignore-pretraining-limits)
fi

# ---- Scratch output tree (the ONLY writable destinations) ------------------ #
SCRATCH_CACHES="${OUT_ROOT}/caches"     # regenerated TabPFN npz caches
SCRATCH_RUN="${OUT_ROOT}/run"           # deep-model train+reinfer outputs
SCRATCH_CSV="${OUT_ROOT}/pipeline"      # producer baseline CSV (paper-table schema)
ARM_METRICS_JSON="${OUT_ROOT}/arm_metrics.json"

GPU_LIST="${GPU_LIST:-0,1}"
STAGE1_GPU="${STAGE1_GPU:-0}"

mkdir -p "$SCRATCH_CACHES" "$SCRATCH_RUN" "$SCRATCH_CSV"

# ---- Hard safety guard: every write target MUST resolve under outputs/tabpfn3_ab/
# Resolve the AB root and assert each write target is inside it. This is the last
# line of defense against a future edit pointing a redirect at data/canonical,
# outputs/canonical, or the main checkout's data tree.
abspath() { python -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$1"; }
AB_ROOT="$(abspath outputs/tabpfn3_ab)"
for d in "$SCRATCH_CACHES" "$SCRATCH_RUN" "$SCRATCH_CSV" "$ARM_METRICS_JSON"; do
    rp="$(abspath "$d")"
    case "$rp" in
        "$AB_ROOT"/*) ;;  # ok: strictly inside outputs/tabpfn3_ab/
        *)
            echo "FATAL: write target $rp is OUTSIDE outputs/tabpfn3_ab/. Aborting." >&2
            exit 2
            ;;
    esac
done
# Confirm the frozen top-k JSONs exist for all 5 folds before any compute.
for f in 0 1 2 3 4; do
    tkj="${TOP_K_DIR}/top_${TOP_K}_features_fold${f}.json"
    if [[ ! -f "$tkj" ]]; then
        echo "FATAL: frozen top-k JSON missing: $tkj" >&2
        exit 2
    fi
done
echo "[safety] all write targets confirmed strictly inside outputs/tabpfn3_ab/"
echo "[safety] frozen top-k dir (READ-ONLY): $TOP_K_DIR  (top_${TOP_K}_features_fold{0..4}.json present)"
echo "[safety] input data (READ-ONLY): $PRECOMPUTED_DIR | $METADATA_CSV | $SPLITS"
echo "[arm] model_version=$MODEL_VERSION  top_k=$TOP_K  feature_set=$FEATURE_SET  seed=$SEED"
if (( ${#IGNORE_LIMITS_ARGS[@]} > 0 )); then
    echo "[arm] top_k>2000: passing --ignore-pretraining-limits to the TabPFN producers (>2000-feature override)."
else
    echo "[arm] top_k<=2000: TabPFN 2000-feature safety check left ENABLED (no override)."
fi
echo "[env] TABPFN_MODEL_CACHE_DIR=$TABPFN_MODEL_CACHE_DIR"
echo "[env] GPU_LIST=$GPU_LIST  STAGE1_GPU=$STAGE1_GPU  PYTHONPATH=$PYTHONPATH"
nvidia-smi -L || true
date

# ============================================================================ #
# STAGE 1 -- regenerate ONLY the TabPFN caches (model-version = $MODEL_VERSION) #
# ============================================================================ #
# compute_oof + compute_outer loop over all 5 folds internally (no --fold flag),
# so this stage is serial on a single GPU. NO top-k regeneration: --top-k-dir is
# the frozen read-only canonical dir. This is the fast part of the pipeline.
if [ "${SKIP_STAGE1:-0}" != "1" ]; then
    echo ""
    echo "=== STAGE 1: regenerate TabPFN caches (model_version=$MODEL_VERSION top_k=$TOP_K) ==="
    date

    echo "[1a] compute_oof -> $SCRATCH_CACHES (reads frozen top-k from $TOP_K_DIR)"
    CUDA_VISIBLE_DEVICES="$STAGE1_GPU" uv run python \
        scripts/resdec_mhe/tabpfn/compute_oof.py \
        --splits-path "$SPLITS" \
        --precomputed-dir "$PRECOMPUTED_DIR" \
        --metadata-csv "$METADATA_CSV" \
        --top-k-dir "$TOP_K_DIR" \
        --output-dir "$SCRATCH_CACHES" \
        --feature-set "$FEATURE_SET" \
        --top-k "$TOP_K" \
        --model-version "$MODEL_VERSION" \
        --n-inner-folds 5 \
        --seed "$SEED" \
        "${IGNORE_LIMITS_ARGS[@]}" \
        2>&1 | tee "$OUT_ROOT/stage1a_oof.log"

    echo "[1b] compute_outer -> $SCRATCH_CACHES (npz) + $SCRATCH_CSV (baseline CSV)"
    CUDA_VISIBLE_DEVICES="$STAGE1_GPU" uv run python \
        scripts/resdec_mhe/tabpfn/compute_outer.py \
        --splits-path "$SPLITS" \
        --precomputed-dir "$PRECOMPUTED_DIR" \
        --metadata-csv "$METADATA_CSV" \
        --top-k-dir "$TOP_K_DIR" \
        --output-dir "$SCRATCH_CACHES" \
        --csv-output-dir "$SCRATCH_CSV" \
        --feature-set "$FEATURE_SET" \
        --top-k "$TOP_K" \
        --model-version "$MODEL_VERSION" \
        --seed "$SEED" \
        "${IGNORE_LIMITS_ARGS[@]}" \
        2>&1 | tee "$OUT_ROOT/stage1b_outer.log"

    echo "=== STAGE 1 done ==="
    date
else
    echo "[skip] STAGE 1 skipped (SKIP_STAGE1=1)"
fi

# ============================================================================ #
# STAGE 2 -- deep-model train + reinfer reading the arm scratch caches         #
# ============================================================================ #
# Folds are sharded across GPU_LIST. Each train.py invocation redirects BOTH the
# OOF and outer TabPFN caches to SCRATCH_CACHES and writes to SCRATCH_RUN. We
# replicate run_5fold_parallel.sh's batch-of-N-GPUs pattern here because that
# driver does not forward --tabpfn-{oof,outer}-dir; reinfer is then delegated to
# run_reinfer_parallel.sh (which DOES accept TABPFN_OOF_DIR / TABPFN_OUTER_DIR).
# The deep model consumes only the npz caches, so the TabPFN version is already
# baked into them; train.py takes no --model-version.
if [ "${SKIP_STAGE2:-0}" != "1" ]; then
    echo ""
    echo "=== STAGE 2: deep-model train (5 folds across GPUs $GPU_LIST) reading arm caches ==="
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
                echo "[$(date '+%H:%M:%S')] fold $fold already trained -- skipping"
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
    echo "=== STAGE 2: reinfer best-epoch predictions (reads arm caches) ==="
    date
    # run_reinfer_parallel.sh writes val_predictions_best.npz into $OUTROOT/foldN/
    # and a best_vs_tabpfn_summary.json comparing against TABPFN_DIR. Point both
    # the LightningModule caches (TABPFN_OOF_DIR/TABPFN_OUTER_DIR) and the summary
    # comparison (TABPFN_DIR) at the arm caches so nothing reads data/canonical.
    OUTROOT="$SCRATCH_RUN" \
    CONFIG="$CONFIG" \
    TABPFN_DIR="$SCRATCH_CACHES" \
    TABPFN_OOF_DIR="$SCRATCH_CACHES" \
    TABPFN_OUTER_DIR="$SCRATCH_CACHES" \
    SPLITS_PATH="$SPLITS" \
    METADATA_PATH="$METADATA_DIR" \
    PRECOMPUTED_DIR="$PRECOMPUTED_DIR" \
    GPU_LIST="$GPU_LIST" \
        bash scripts/resdec_mhe/training/run_reinfer_parallel.sh \
        2>&1 | tee "$OUT_ROOT/stage2_reinfer.log"

    echo "=== STAGE 2 done ==="
    date
else
    echo "[skip] STAGE 2 skipped (SKIP_STAGE2=1)"
fi

# ============================================================================ #
# STAGE 3 -- arm metrics                                                       #
# ============================================================================ #
echo ""
echo "=== STAGE 3: write arm_metrics.json ==="
date
# Resolve the ckpt filename actually loaded for THIS model_version from the
# weights cache (the producer logs it implicitly; here we resolve the on-disk
# filename for the version so arm_metrics records the exact weights used).
uv run python scripts/resdec_mhe/tabpfn/ab_arm_metrics.py \
    --caches-dir "$SCRATCH_CACHES" \
    --run-root "$SCRATCH_RUN" \
    --model-version "$MODEL_VERSION" \
    --top-k "$TOP_K" \
    --feature-set "$FEATURE_SET" \
    --tabpfn-cache-dir "$TABPFN_MODEL_CACHE_DIR" \
    --seed "$SEED" \
    --top-k-dir "$TOP_K_DIR" \
    --precomputed-dir "$PRECOMPUTED_DIR" \
    --splits-path "$SPLITS" \
    --out "$ARM_METRICS_JSON" \
    2>&1 | tee "$OUT_ROOT/stage3_arm_metrics.log"

echo ""
echo "=== ARM DONE ($MODEL_VERSION k=$TOP_K). Metrics at: $ARM_METRICS_JSON ==="
date
