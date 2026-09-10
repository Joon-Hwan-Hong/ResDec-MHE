#!/usr/bin/env bash
# The alignment arm and its permuted-pairing control, in that order, on one card.
# Serial rather than concurrent: the two are 21 GB each on a 48 GB card and the host bottleneck is
# NFS and CPU rather than the GPU, so running them together buys little and risks losing both.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
SEED="${SEED:-42}"
GPU="${GPU:-1}"
say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "ARM"
CFG=configs/resdec_mhe/stacked_key_align.yaml ARMNAME=stacked_key_align SEED="$SEED" GPU="$GPU" \
  bash scripts/resdec_mhe/resilience_ops/run_align_arm.sh
arm_rc=$?
say "arm rc=$arm_rc"

say "CONTROL"
CFG=configs/resdec_mhe/stacked_key_align_permuted.yaml ARMNAME=stacked_key_align_permuted \
  SEED="$SEED" GPU="$GPU" bash scripts/resdec_mhe/resilience_ops/run_align_arm.sh
ctl_rc=$?
say "control rc=$ctl_rc"
say "PAIR DONE arm=$arm_rc control=$ctl_rc"
