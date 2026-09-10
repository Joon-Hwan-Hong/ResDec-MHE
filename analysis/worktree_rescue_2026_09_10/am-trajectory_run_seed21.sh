#!/usr/bin/env bash
# The seed-21 MATCHED PAIR: the arm and its lag-permutation floor, SEQUENTIALLY on one card.
#
# WHY SEQUENTIAL RATHER THAN ONE PER CARD. A second seed of the arm read against a first-seed floor
# is not a matched comparison, and the gap is the quantity that matters. Both halves therefore run
# under the same seed, and if that costs an hour of wall clock it is worth more than the hour.
#
# WHY CARD 1 ONLY. A sibling run holds the other card. Both cards can READ idle between one fold of
# a chain exiting and the next allocating, which is true and not predictive, so an idle gauge is not
# taken as permission. See scripts/audit/gpu_reservation.py.
#
# DO NOT EDIT WHILE RUNNING: bash reads a script by byte offset and an edit mid-run resumes at the
# wrong place. Copy it to another name and launch the copy.
set -u
CARD="${CARD:-1}"
SEED=21
for ARM in trajectory_copath_all trajectory_copath_all_lagfloor; do
    echo "$(date '+%F %T') === $ARM seed $SEED starting on card $CARD ==="
    SEED="$SEED" bash run_trajectory_arm.sh "$CARD" \
        "configs/resdec_mhe/cogn_residual/${ARM}.yaml" \
        "outputs/canonical/cogn_residual/${ARM}/p5_seed${SEED}" \
        "outputs/logs/am_trajectory/${ARM}_seed${SEED}"
    rc=$?
    echo "$(date '+%F %T') === $ARM seed $SEED rc=$rc ==="
    [ "$rc" -eq 0 ] || { echo "ABORTING: $ARM seed $SEED failed"; exit "$rc"; }
done
echo "$(date '+%F %T') SEED $SEED MATCHED PAIR COMPLETE"
