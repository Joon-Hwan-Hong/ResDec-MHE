#!/usr/bin/env bash
# After both arms finish: pick each fold's epoch under BOTH named rules, re-infer at each, and
# score. Nothing here trains.
#
# WHY RE-INFERENCE IS NEEDED AT ALL. Each fold's val_predictions_final.npz holds the LAST epoch,
# because the module overwrites it every validation epoch. Reading a last-epoch file while reporting
# a selected-epoch number would be two different estimators in one sentence, so the selected epoch's
# checkpoint is re-run and its predictions written under a name that carries the rule.
#
# AS RUN, 2026-09-09, both arms sequentially on card 1 because a sibling run had declared card 0:
#   bash run_trajectory_readout.sh 1 \
#     outputs/canonical/cogn_residual/trajectory_copath_all/p5_seed42 \
#     configs/resdec_mhe/cogn_residual/trajectory_copath_all.yaml \
#     outputs/canonical/cogn_residual/trajectory_copath_all/visit_cache arm
#   bash run_trajectory_readout.sh 1 \
#     outputs/canonical/cogn_residual/trajectory_copath_all_lagfloor/p5_seed42 \
#     configs/resdec_mhe/cogn_residual/trajectory_copath_all_lagfloor.yaml \
#     outputs/canonical/cogn_residual/trajectory_copath_all/visit_cache floor
# then, for each rule, scripts/audit/trajectory_floor_gap.py with --npz-name
# val_predictions_<rule>.npz, which is what makes both arms read at the SAME rule's epoch.
#
# THE VISIT CACHE IS THE REAL ONE FOR BOTH ARMS. The floor trains against its own permuted cache,
# named by its config, but it is SCORED against the real record; scoring it against its own
# scrambled targets would measure how well it fits noise.
#
# DO NOT EDIT WHILE RUNNING: bash reads a script by byte offset and an edit mid-run resumes at the
# wrong place. Copy it to another name and launch the copy.
set -u
CARD="$1"; ARM_ROOT="$2"; CONFIG="$3"; VISIT_CACHE="$4"; TAG="$5"
OUT="outputs/canonical/cogn_residual/trajectory_copath_all/verify"
mkdir -p "$OUT"

# Declare the card for the whole chain of re-inference jobs, for the same reason the training runner
# does: between one job exiting and the next allocating, the card looks idle and is not.
OMP_NUM_THREADS=1 ./py scripts/audit/gpu_reservation.py hold "$CARD" \
    "trajectory readout $TAG, driver pid $$" --pid $$ >/dev/null
trap 'OMP_NUM_THREADS=1 ./py scripts/audit/gpu_reservation.py release "$CARD" >/dev/null 2>&1' EXIT INT TERM

# 1. Which epoch each rule picks. No GPU, no re-inference.
OMP_NUM_THREADS=2 ./py scripts/audit/trajectory_arm_report.py \
    --arm "$ARM_ROOT" --visit-cache "$VISIT_CACHE" \
    --out-json "$OUT/${TAG}_epoch_selection.json" > /dev/null || exit 1

# 2. Re-infer at each rule's epoch, one prediction file per rule.
for RULE in within_donor_r2 pearson_rate; do
    for F in 0 1 2 3 4; do
        CKPT=$(OMP_NUM_THREADS=1 ./py - "$OUT/${TAG}_epoch_selection.json" "$RULE" "$F" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["epoch_selection"][sys.argv[2]]["per_fold"]
print(next(r["ckpt"] for r in d if r["fold"] == int(sys.argv[3])))
PY
)
        CUDA_VISIBLE_DEVICES="$CARD" OMP_NUM_THREADS=4 ./py \
            scripts/resdec_mhe/training/reinfer_best_ckpt.py \
            --config "$CONFIG" --fold "$F" --output-dir "$ARM_ROOT" \
            --splits-path outputs/splits.json --precomputed-dir data/precomputed \
            --metadata-path data/metadata_ROSMAP \
            --ckpt-path "$CKPT" --selection-rule "$RULE" \
            --out-name "val_predictions_${RULE}.npz" \
            >> "outputs/logs/am_trajectory/${TAG}_reinfer_${RULE}.log" 2>&1
        rc=$?
        [ "$rc" -eq 0 ] || { echo "reinfer failed: $TAG $RULE fold $F rc=$rc"; exit "$rc"; }
    done
    echo "$(date '+%F %T') $TAG re-inferred under $RULE"
done

# 3. Score under each rule.
for RULE in within_donor_r2 pearson_rate; do
    OMP_NUM_THREADS=2 ./py scripts/audit/trajectory_arm_report.py \
        --arm "$ARM_ROOT" --visit-cache "$VISIT_CACHE" --rule "$RULE" \
        --out-json "$OUT/${TAG}_report_${RULE}.json" > /dev/null || exit 1
done
echo "$(date '+%F %T') $TAG readout complete"
