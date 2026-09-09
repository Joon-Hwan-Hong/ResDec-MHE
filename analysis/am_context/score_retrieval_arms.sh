#!/usr/bin/env bash
# Score the retrieval family on ONE paired bootstrap over the same 516 donors and 5 folds.
#
# THE FAMILY IS SCORED AGAINST ITS OWN REFERENCE. `full_context` is the same tissue-only design with
# every training donor in the context, built by the same code path on the same processor as the
# retrieval arms, so every retrieval contrast is within-device. The stored serum design-block arms
# are deliberately absent (--no-fused, --no-shuffled): they were built on CPU and they change the
# design rather than the context set, so putting them on this bootstrap would let a device
# difference and a design difference both look like retrieval.
#
# THE ONE CROSS-DEVICE CONTRAST IS THE DEVICE PRICE ITSELF. `full_context_cpu` is the same arm on
# the other processor, and `full_context_minus_full_context_cpu` bounds how much of anything below
# could be the machine.
#
# Usage: analysis/am_context/score_retrieval_arms.sh K DEVICE
set -eu
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$W/outputs/canonical"
K="${1:?pass the context size k the arms were built at}"
DEVICE="${2:-cuda}"
TAG="${3:-}"          # empty for rung 1, e.g. _stacked for rung 2
SIG="${4:-$OUT/multiassay_signature_per_fold.npz}"

"$W/py" -u "$W/scripts/resdec_mhe/resilience_ops/score_serum_fused_arms.py" \
  --serum-npz "$SIG" \
  --deployed-dir "$W/data/canonical" \
  --no-fused --no-shuffled \
  --full-context-dir "$OUT/am_context_full_${DEVICE}/raw" \
  --full-context-cpu-dir "$OUT/am_context_full_cpu/raw" \
  --retrieval-am-dir "$OUT/am_context_antemortem_k${K}${TAG}_${DEVICE}/raw" \
  --retrieval-random-dir "$OUT/am_context_random_k${K}${TAG}_${DEVICE}/raw" \
  --retrieval-tissue-dir "$OUT/am_context_tissue_k${K}${TAG}_${DEVICE}/raw" \
  --retrieval-matched-dir "$OUT/am_context_supervised_matched_k${K}${TAG}_${DEVICE}/raw" \
  --retrieval-scrambled-key-dir "$OUT/am_context_antemortem_scrambled_k${K}${TAG}_${DEVICE}/raw" \
  --report "$OUT/am_context_arms_scores_k${K}${TAG}_${DEVICE}.json"
