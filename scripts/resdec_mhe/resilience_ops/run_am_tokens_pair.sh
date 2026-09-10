#!/usr/bin/env bash
# The blood-token arm and its content-shuffled control, in sequence on one card, then scored.
#
# WHY THE PAIR IS ONE DRIVER. The primary contrast is arm minus content-shuffled control at a
# MATCHED seed, on the same folds and the same donors, because no encoder-seam entry on record
# carries a content control and the seed spread at this seam (0.0142 for the 45-column arm, 0.0113
# for the stacked arm) is larger than any point estimate the family has produced. Running the two
# halves as separate errands is how one of them ends up at a different seed, a different fold list,
# or a different re-inference rule.
#
# WHY THEY ARE SEQUENTIAL AND NOT CONCURRENT. One card, and the host is already carrying the second
# arm of this design. Two five-fold chains on one card contend for it and neither goes faster.
#
# THE CARD IS DECLARED ONCE, FOR THE WHOLE CHAIN. Between one fold's exit and the next fold's
# allocation the card reports no compute process and a few tens of MiB, which is true and not
# predictive; and between the arm and the control there is a whole re-inference pass. The inner
# runner's own hold is turned off so its release cannot drop this one.
#
# RUN: GPU=0 SEED=42 bash scripts/resdec_mhe/resilience_ops/run_am_tokens_pair.sh
set -uo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$ROOT" || exit 1
PY="${PY:-./py}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
ARM="${ARM:-am_tokens}"
CTRL="${CTRL:-am_tokens_shuffled}"
KEY=outputs/canonical/antemortem_stacked_key_per_fold.npz

say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

$PY scripts/audit/gpu_reservation.py hold "$GPU" \
  "am-tokens arm T: ${ARM} + ${CTRL} seed ${SEED}, five folds each" --pid $$ || \
  say "WARNING: could not declare card $GPU; continuing"
trap '$PY scripts/audit/gpu_reservation.py release "'"$GPU"'" --pid $$ || true' EXIT

run_one(){  # $1 = arm name, $2 = config
  say "########## ${1} : ${2} ##########"
  ROOT="$ROOT" PY="$PY" HOLD_CARD=0 REQUIRE_NPZ="$KEY" \
  CFG="$2" ARMNAME="$1" SEED="$SEED" GPU="$GPU" FOLDS="$FOLDS" \
    bash scripts/resdec_mhe/resilience_ops/run_serum_film_arm.sh
  local rc=$?
  say "########## ${1} rc=${rc} ##########"
  return $rc
}

run_one "$ARM"  configs/resdec_mhe/stacked_key_tokens.yaml           || exit 1
run_one "$CTRL" configs/resdec_mhe/stacked_key_tokens_shuffled.yaml  || exit 1

# THE PRIMARY CONTRAST: arm against its content-shuffled control, paired by fold and by donor.
# `--deployed` names the REFERENCE side of the scorer, whatever that reference is, and the labels
# make the written report say which one it used rather than inheriting the default sentence.
say "=== primary: ${ARM} minus ${CTRL}, matched seed ${SEED} ==="
PYTHONPATH="$ROOT" $PY -u scripts/resdec_mhe/resilience_ops/score_serum_film_arm.py \
  --deployed "outputs/canonical/${CTRL}/p5_seed${SEED}" \
  --serum    "outputs/canonical/${ARM}/p5_seed${SEED}" \
  --signature "$KEY" \
  --folds $FOLDS \
  --reference-label "the content-shuffled control at the same seed, same folds and same donors" \
  --arm-label "the stacked ante-mortem key" \
  --seam-label "as TOKENS on the key-value side of both pairwise cross-attentions, with each platform's missingness bit as an attention mask and the head's FiLM held blood-free" \
  --out "outputs/canonical/${ARM}_vs_shuffled_seed${SEED}.json"
say "    primary rc=$?"

# SECONDARY: the same arm against the deployed model at seed 42. Reported as the different thing it
# is, since the deployed reference carries no ante-mortem block at all and the seam's own seed
# spread exceeds every point estimate this family has produced.
say "=== secondary: ${ARM} minus the deployed model at seed 42 ==="
PYTHONPATH="$ROOT" $PY -u scripts/resdec_mhe/resilience_ops/score_serum_film_arm.py \
  --deployed outputs/canonical/p5_canonical_seed42 \
  --serum    "outputs/canonical/${ARM}/p5_seed${SEED}" \
  --signature "$KEY" \
  --folds $FOLDS \
  --reference-label "the deployed model at seed 42, which carries no ante-mortem block" \
  --arm-label "the stacked ante-mortem key" \
  --seam-label "as TOKENS on the key-value side of both pairwise cross-attentions, with each platform's missingness bit as an attention mask and the head's FiLM held blood-free" \
  --out "outputs/canonical/${ARM}_vs_deployed_seed${SEED}.json"
say "    secondary rc=$?"
say "PAIR COMPLETE (seed $SEED)"
